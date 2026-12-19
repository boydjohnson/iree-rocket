# Board setup (RK3588)

What the board has to be before any number from this repository reproduces,
how to check what it currently is, and how to read the three failure
signatures a wrong setup produces. [`onnx-to-numbers.md`](onnx-to-numbers.md)
starts where this page ends.

**Read the kernel section first.** Every result in this repository was
taken on a `rocket` module carrying out-of-tree patches. On a stock module,
pooling jobs are killed by the watchdog, NPU-bound times roughly double,
and a job timeout can corrupt the submitting process. None of that is subtle
and all of it looks like a bug in this stack.

## The measured baseline

| | What was measured |
|---|---|
| SoC | RK3588. One board under two names: `planck` (its name in older measurements, when it ran 7.1.0-edge) is the host now reached as `ssh orangepi`. Only the `orangepi` alias exists, so every command below uses it. |
| OS | Armbian `7.3.8-edge-rockchip64` (since 2026-12-18; from 2026-11-27 it was 7.3.6, and earlier measurements are 7.3.5). Debian 13 userland, glibc 2.41, which is above the release's and the nightly artifacts' 2.39 floor. |
| Kernel driver | Mainline `rocket` (`drivers/accel/rocket`), as Armbian ships it -- upstream plus Armbian's RK3576 series and, from 7.3.8, Armbian's copy of the DVFS series -- **plus the patches in [`kernel-patches/7.3/`](../kernel-patches/7.3/README.md)** that the kernel lacks, from the set approved for v0.1.0: all eight on 7.3.6, `0006`-`0008` on 7.3.8. |
| Device tree | The [`rocket-npu-dvfs`](../kernel-patches/7.3/rocket-npu-dvfs.dts) user overlay: the NPU's OPP table (200 MHz to 1 GHz) and passive cooling. Armbian 7.3.8's own devicetree has the same table and cooling map; the board still loads the overlay. |
| Device node | `/dev/accel/accel0`. The driver opens it once per worker context. |
| NPU clock | 1 GHz requested (about 850 MHz delivered): devfreq on the `performance` governor, set at boot by [`70-rocket-npu-devfreq.rules`](../kernel-patches/7.3/70-rocket-npu-devfreq.rules). Mainline boots it pinned at 200 MHz. Results before the 0.1.0 release survey were taken at 600 MHz on the earlier three-patch module (`rocket_npu_clk_hz=600000000`). |
| Governor | `performance` on all three CPU clusters. |

Anything else is untested rather than unsupported. Armbian's module carries
an RK3576 series, so the driver reaches that part too; nothing in this
repository has been measured on it.

## The kernel patches

All eight are in [`kernel-patches/7.3/`](../kernel-patches/7.3/README.md)
with instructions for applying them, the overlay and the udev rule, and that
directory's README is the detailed account, including authorship: `0001`-`0005`
are Igor Paunovic's DVFS series, `0006` and `0008` are this project's, and `0007` is
Greg Tomko's, from the external
[`gregordinary/patches`](https://github.com/gregordinary/patches) series. Only
`0001` is upstream, in 7.3.8 stable, and Armbian's 7.3.8 kernel carries
`0002`-`0005` itself, so on 7.3.8 only `0006`-`0008` are applied.

| Change | What it does | Without it |
|---|---|---|
| **DVFS** (`0001`-`0005` and the overlay) | devfreq for the NPU over a nine-OPP table, a devfreq cooling device bound to `npu-thermal`, and stable core numbering. | `clk_npu` stays pinned at 200 MHz -- mainline `rocket` has no NPU devfreq and the DT sets `assigned-clock-rates = <200000000>`. In the OPP sweep (200 MHz against 1 GHz) ResNet50-224 fp16 ran 2.1x slower and MobileNetV2 2.5x ([`kernel-patches/7.3/`](../kernel-patches/7.3/README.md#opps-2026-11-30)). Output is bit-identical at every clock; only the time changes. |
| **Unconditional PPU completion** (`0006`, written against `drm-misc-next`, rebased onto Armbian) | Arms the PPU *and* DPU interrupts for every job, and accepts the PPU bits in the IRQ handler's raw-status check. The flag-gated `093` variant is not enough, because this repo never sets `DRM_ROCKET_JOB_PPU_DONE`. | Armbian's stock module arms only the DPU interrupts, so **every pooling job is watchdog-killed at ~500 ms**. A single-tile pool still returns the right answer; a tiled one fails (`tiled_pooling_matches_oracle`), because only its first task runs before the kill. |
| **Reset before IOMMU detach** (`0007`) | Resets the core before detaching the IOMMU, instead of after. | Armbian's `rocket_reset` detaches the IOMMU while the core is still running, so the stall handshake times out on every timeout and one burst can be followed by **page-table corruption in the submitting process** (ISSUES.md C17). With it, a timeout recovers with nothing logged but `NPU job timed out`. |
| **Buffers of 2 GiB and over** (`0008`) | Keeps `iommu_map_sgtable`'s byte count in an `ssize_t` in `rocket_ioctl_create_bo`. | Every buffer of 2 GiB or more fails with `ENOMEM`, and the next one on the same file descriptor fails with `EADDRINUSE`. A model whose NPU weights pack into one such buffer (Gemma 4 E2B fp16, 3.28 GiB) cannot load. The workaround is `--iree-flag=--iree-stream-resource-max-allocation-size=1073741824`. |

Two traps when installing a module by hand: `updates/` only wins over
`kernel/drivers/` after `depmod -a`, so a `.ko` dropped there without it is
inert; and an Armbian kernel bump installs a fresh `/lib/modules/<version>/` with
**no `updates/`**, so the board silently boots the stock module again -- how
7.3.6 was found on 2026-11-27, and 7.3.8 on 2026-12-18 (rebuild it for the new kernel:
[`kernel-patches/7.3/README.md`](../kernel-patches/7.3/README.md#when-armbian-bumps-the-kernel)).
A board moving from the earlier three-patch module must also drop
`rocket_npu_clk_hz` from `/etc/modprobe.d/`: the two clock mechanisms must not
be stacked.

## What does this board actually have?

One round trip, the same probe `tools/model_survey.py` records into every
`result.json`, plus the NPU's devfreq state:

```sh
ssh orangepi 'ls -l /dev/accel/accel0
  uname -r
  for c in 0 4 6; do printf "cpu%s:%s " $c \
    "$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor)"; done; echo
  for i in $(grep -E "\.npu$" /proc/interrupts | cut -d: -f1); do
    printf "irq%s:%s " $i "$(cat /proc/irq/$i/smp_affinity_list 2>/dev/null)"
  done; echo
  cat /sys/devices/platform/*.npu/power/runtime_status | tr "\n" " "; echo
  grep . /sys/class/devfreq/fdab0000.npu/{governor,cur_freq} 2>/dev/null
  sudo npu-freq cru'
```

What each line has to say:

- **`/dev/accel/accel0` exists.** If not, the module is not loaded (or `depmod`
  was never run after dropping it into `updates/`).
- **The devfreq governor reads `performance` and `cur_freq` 1000000000.** No
  `fdab0000.npu` under `/sys/class/devfreq/` means the module is stock or the
  overlay is not loaded: the NPU is at 200 MHz, and if the module is stock the
  pooling behaviour below is what you will see. `simple_ondemand` means the
  udev rule did not run.
- **`npu-freq cru` shows `clk_npu` on the PVTPLL.** (`npu-freq` reads
  `/dev/mem`, so it needs root; the board has a NOPASSWD sudoers line for it.) Trust this over
  `cur_freq`: a rate the firmware refuses is silent. On the GPLL, the NPU is at
  the 200 MHz boot rate whatever devfreq says.
- **The governors read `performance`.** `ondemand` makes every host-side phase
  noisy; the governor has silently moved between sessions on these boards
  before, which is why the survey records it next to the numbers.
- **The NPU IRQs are on a big core.** Three of them on RK3588 (the numbers move with the kernel build; read them from `/proc/interrupts` as above); pinning them to the
  A76 cluster is what the measured runs did.
- **No recent NPU job timeout.** A hung job leaves the device unsettled for
  a moment, and that state crosses processes, so a benchmark or gate started
  right then measures the recovery rather than the model. Under the
  `performance` devfreq governor all three cores read `runtime_status`
  `active` by design (it holds them runtime-active), so that line cannot tell
  idle from sick here. Read the kernel log instead:
  `journalctl -k --since=-30s | grep "NPU job timed out"` (the
  `systemd-journal` group is enough; `dmesg` needs root on Armbian). Under
  `simple_ondemand`, every core reading `suspended` is the same signal. The
  board tools (`model_survey.py`, the three e2e gates, `mixed_device_gate.py`,
  `tools/bench/*.sh`) all wait on [`tools/npu_quiet.py`](../tools/npu_quiet.py),
  which picks the signal from the governor and waits until no timeout has been
  logged for 5 s, or says why it could not tell.

## Verify the stack before trusting a model

Two of the nightly's artifacts exist for this, and both run on the board with
no host involvement:

```sh
# The crates' own tests, including the hardware ones (all #[ignore]d by
# default; one at a time, they share the NPU). The 7x7 int8 accumulator probe,
# which wedges the NPU until a reboot, skips unless ROCKET_RUN_WEDGING_PROBES=1.
for t in rocket-rust-tests-aarch64/bin/*; do
  "./$t" || echo "FAILED: $t"
  "./$t" --ignored --test-threads=1 || echo "FAILED (hardware): $t"
done

# IREE's HAL CTS against the real rocket driver.
for t in rocket-cts-aarch64/bin/*; do "./$t" || echo "FAILED: $t"; done
```

Then, from the host, the three end-to-end gates. Each cross-builds a probe,
stages it over SSH, runs it on the board and compares against independently
compiled CPU results, so a pass covers the compiler, the driver and the
hardware together:

```sh
python3 tools/e2e_conv_regression.py    --board orangepi
python3 tools/e2e_matmul_regression.py  --board orangepi
python3 tools/e2e_pooling_regression.py --board orangepi
```

The pooling gate is the one that fails loudest on a stock module, since that
is where the PPU interrupt matters. Ten of the matmul gate's eleven cases and
every max-pool case are compared **exactly**, not within a tolerance ---
details in [`developer-tools.md`](developer-tools.md#board-convolution-regression-gate).

## Failure signatures

| What you see | What it is |
|---|---|
| Every pooling dispatch takes ~500 ms (`NPU job timed out` in dmesg) and the HAL refuses it at its 250 ms hung-job floor: `iree-run-module` fails `DEADLINE_EXCEEDED` with a "hung-job floor" message, so a model with NPU pooling (MobileNetV2) fails while one without (ViT-B/16) runs | The PPU patch is missing -- or a kernel bump booted the stock module (no `updates/` for the new version). In the raw hardware tests a single-tile pool still returns the right answer, which makes this easy to misread as a tiling bug. |
| Everything runs, but NPU-bound models (ResNet50-224 fp16) are about 2x README's times | The NPU is at 200 MHz: no overlay, no devfreq, or the firmware refused the rate. Check `sudo npu-freq`, the CRU line especially, not just `cur_freq`. |
| One process times out once, then every later job in **that** process times out; kernel log shows IOMMU faults | C17 with the stock reset path. `0007` is the kernel half; the userspace half (sizing the dense feature read) is already in `rocket-core`. |
| A benchmark is wildly slower than a single run of the same module | The device may still be sick from an earlier hang, or the governor is not `performance`. Check `runtime_status` first. |
| A module you just installed has no effect | `depmod -a` was not run, so `kernel/drivers/` still wins over `updates/` -- or it went into the old kernel's `/lib/modules/<version>/`. |
| `iree-run-module` runs but nothing lands on the NPU | Not a board problem: ask the compiler. `rocket-compiler audit` names the reason per candidate, and `--no-offload` is what a genuinely empty arm looks like. |

## Conditions belong with every number

The governor, the NPU clock and devfreq governor, the IRQ affinity, the kernel
release and the module variant all move results, and all of them have moved silently
between sessions on these boards. `tools/model_survey.py` reads them off the
board and writes them into `result.json` beside the timings; by hand, record
them yourself. A measurement whose conditions are missing cannot be compared
with the next one -- which is why every dated survey in this directory
carries its board, clock, governor and module variant in the first paragraph.
