"""Is the board's NPU quiet enough to start a measurement or a gate on?

A hung job leaves the device unsettled for a moment, and that state crosses
processes: a gate started right after one (a deliberate repro, an aborted run,
another session) can have its *first* case fail for reasons that have nothing
to do with it, and a timing started then measures the recovery rather than
the model. Every board-side tool waits here first, so "the first case hangs"
becomes either a clean start or an explicit complaint about the board.

Two signals, chosen by the NPU's devfreq governor:

- **Runtime PM** (no devfreq, or any governor but `performance`): quiet once
  every core's `power/runtime_status` reads `suspended`, i.e. autosuspend has
  cycled the power domain since the last job.
- **The kernel log** (`performance`): that governor holds every core
  runtime-active for as long as it is set, so `runtime_status` reads `active`
  on a healthy idle board and can never pass. Quiet instead means no
  `NPU job timed out` in the last `settle_seconds`, read from `journalctl -k`
  (the `systemd-journal` group is enough) or `dmesg`. The patched driver
  resets the core on a timeout (`kernel-patches/7.3/` `0007`), so the settle
  only has to outlast the reset. If neither log is readable, the check says
  so and is skipped rather than passing silently.

The probe is one shell function run over one ssh round trip. The board-side
bench scripts (`tools/bench/*.sh`) carry a copy of `PROBE`; keep them in step.

    import npu_quiet
    npu_quiet.wait_for_quiet_npu(host, budget_seconds=20,
                                 consequence="which shows up as the FIRST case failing")
"""

from __future__ import annotations

import subprocess

# The kernel's message for a job the scheduler's watchdog killed.
TIMEOUT_MESSAGE = "NPU job timed out"

# Prints one word: quiet, busy, missing (no NPU in sysfs) or nolog (the
# `performance` governor with no readable kernel log). $1 = budget in whole
# seconds, $2 = settle in whole seconds.
PROBE = r"""
npu_quiet() {
  budget=$1; settle=$2
  [ -n "$(cat /sys/devices/platform/*.npu/power/runtime_status 2>/dev/null)" ] \
    || { echo missing; return 0; }
  gov=$(cat /sys/class/devfreq/*.npu/governor 2>/dev/null | head -n 1)
  src=pm
  if [ "$gov" = performance ]; then
    if journalctl -k -q --no-pager -o cat -n 1 2>/dev/null | grep -q .; then
      src=journal
    elif dmesg 2>/dev/null | head -n 1 | grep -q .; then
      src=dmesg
    else
      echo nolog; return 0
    fi
  fi
  i=0
  while :; do
    case $src in
      pm)
        case "$(cat /sys/devices/platform/*.npu/power/runtime_status 2>/dev/null)" in
          *active*) ;;
          *) echo quiet; return 0 ;;
        esac ;;
      journal)
        journalctl -k -q --no-pager -o cat --since=-${settle}s 2>/dev/null \
          | grep -q 'NPU job timed out' || { echo quiet; return 0; } ;;
      dmesg)
        last=$(dmesg 2>/dev/null | grep 'NPU job timed out' | tail -n 1 \
          | sed -n 's/^\[ *\([0-9.]*\)\].*/\1/p')
        [ -z "$last" ] && { echo quiet; return 0; }
        awk -v l="$last" -v s="$settle" '{ exit !($1 - l >= s) }' /proc/uptime \
          && { echo quiet; return 0; } ;;
    esac
    i=$((i + 1))
    [ "$i" -ge "$budget" ] && { echo "busy $src"; return 0; }
    sleep 1
  done
}
"""


def probe_command(budget_seconds: float, settle_seconds: float) -> str:
    """The remote command: the function, then one call to it."""
    return f"{PROBE}\nnpu_quiet {max(1, int(budget_seconds))} {max(1, int(settle_seconds))}"


def wait_for_quiet_npu(
    host: str,
    budget_seconds: float = 20.0,
    settle_seconds: float = 5.0,
    consequence: str = "",
) -> str:
    """Blocks until the NPU on `host` is quiet, or `budget_seconds` pass.

    Returns the probe's state (`quiet`, `busy`, `missing`, `nolog`, or
    `unreachable`). Never raises and never waits past the budget: a board that
    does not settle is reported, and the caller carries on, because a missing
    sysfs path or log permission should not stop a developer's run.
    `consequence` finishes the warning's sentence for the caller's context.
    """
    result = subprocess.run(
        ["ssh", host, probe_command(budget_seconds, settle_seconds)],
        capture_output=True,
        text=True,
    )
    words = (result.stdout.strip().splitlines() or ["unreachable"])[-1].split()
    state, source = words[0], (words[1] if len(words) > 1 else "")
    tail = f", {consequence}" if consequence else ""
    if state == "quiet":
        pass
    elif state == "missing":
        print(
            "  note: no NPU runtime_status on the board; skipping the quiet-device check",
            flush=True,
        )
    elif state == "nolog":
        print(
            "  note: the NPU's devfreq governor is `performance`, which keeps every "
            "core runtime-active, and the kernel log is not readable here (join the "
            "`systemd-journal` group, or set kernel.dmesg_restrict=0), so a recent "
            "hang cannot be ruled out; skipping the quiet-device check",
            flush=True,
        )
    elif state == "busy" and source in ("journal", "dmesg"):
        print(
            f"  WARNING: '{TIMEOUT_MESSAGE}' kept appearing in the kernel log for "
            f"{budget_seconds:.0f}s. Something is hanging NPU jobs right now, and "
            f"the device may be sick{tail}. Re-run from a quiet board before "
            "believing what follows.",
            flush=True,
        )
    elif state == "busy":
        print(
            f"  WARNING: the NPU was still active after {budget_seconds:.0f}s. A job "
            f"hung recently and the device may still be sick{tail}. Re-run from a "
            "quiet board before believing what follows.",
            flush=True,
        )
    else:
        print(
            f"  note: could not run the quiet-device check on {host} "
            f"(ssh exit {result.returncode}); skipping it",
            flush=True,
        )
    return state
