#!/bin/bash
# Runs on the board. A/B of two runtime binaries on the same model files --
# the regression gate for a driver change that is not supposed to move any
# number (MULTICORE.md M0: the worker pool at N=1 must reproduce the
# thread-per-dispatch driver's numbers before N>1 is built on it).
#
# Same protocol as m4sweep.sh: governor and IRQ affinity echoed in the header,
# the NPU quiet before each run (tools/npu_quiet.py), arms interleaved so drift
# lands evenly, and the binary order alternates each pass so neither is
# always second. Quote medians per (arm, cpuset, bin) across passes.
#
#   A=iree-benchmark-module-pre-m0 B=iree-benchmark-module-m0 \
#     ARMS="mnv2.fp16 mnv2.int8 mnv2.static-int8" ./binab.sh
#
# A_ENV / B_ENV prefix each arm's command with environment settings, so one
# binary can be A/B'd against itself under two configurations:
#
#   A=$B B_ENV="ROCKET_NPU_CORES=3" ./binab.sh
set -u
cd ~
A=${A:-$HOME/iree-benchmark-module-pre-m0}
B=${B:-$HOME/iree-benchmark-module-m0}
A_ENV=${A_ENV:-}
B_ENV=${B_ENV:-}
PASSES=${PASSES:-4}
MINTIME=${MINTIME:-3s}
CPUSETS=${CPUSETS:-"4-7 0-7"}
# Model files in ~, without the .vmfb suffix. All take mnv2_in.npy's
# 1x3x224x224 f32 input, ViT included.
ARMS=${ARMS:-"mnv2.fp16 mnv2.int8 mnv2.static-int8 vit.npu.caps3584"}
INPUT=${INPUT:-mnv2_in.npy}

# Quiet-NPU check: a copy of tools/npu_quiet.py's PROBE (keep them in step).
# Every core `suspended`, or under the `performance` devfreq governor (which
# keeps every core runtime-active) no "NPU job timed out" in the kernel log
# for 5 s.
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

wait_quiet() {
  state=$(npu_quiet 30 5)
  case "$state" in
    quiet) ;;
    nolog) echo "# NOTE: performance governor and no readable kernel log; quiet-NPU check skipped" ;;
    missing) echo "# NOTE: no NPU runtime_status; quiet-NPU check skipped" ;;
    *) echo "# WARNING: NPU not quiet after 30 s ($state)" ;;
  esac
}

echo "# A:        $A ($(md5sum "$A" | cut -c1-8)) ${A_ENV}"
echo "# B:        $B ($(md5sum "$B" | cut -c1-8)) ${B_ENV}"
echo "# governor: $(for c in 0 4 6; do printf 'cpu%s=%s ' $c \
    "$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor)"; done)"
echo "# npu irqs: $(for i in 82 83 84; do printf '%s->%s ' $i "$(cat /proc/irq/$i/smp_affinity_list)"; done)"
echo "# passes:   $PASSES   min_time: $MINTIME   cpusets: $CPUSETS"
echo "# input:    $INPUT ($(md5sum "$INPUT" | cut -c1-8))"
for a in $ARMS; do echo "# arm $a: $(md5sum $a.vmfb | cut -c1-8)"; done
echo

run_one() {
  local bin=$1 label=$2 arm=$3 cpus=$4 p=$5 envs=$6
  wait_quiet
  sleep 1
  out=$(env $envs taskset -c "$cpus" "$bin" \
          --module=$arm.vmfb --device=rocket --device=local-task \
          --function=main_graph --input=@"$INPUT" \
          --benchmark_min_time=$MINTIME 2>&1)
  ips=$(echo "$out" | grep -oE 'items_per_second=[0-9.]+' | cut -d= -f2)
  ms=$(echo "$out" | grep -oE 'real_time[[:space:]]+[0-9.]+ ms' | grep -oE '[0-9.]+')
  hangs=$(echo "$out" | grep -c 'hung-job floor')
  printf '%-18s cpus=%-4s pass%-2s %-3s %8s items/s %9s ms hangs=%s\n' \
      "$arm" "$cpus" "$p" "$label" "${ips:-ABORTED}" "${ms:-?}" "$hangs"
}

for p in $(seq 1 "$PASSES"); do
  for cpus in $CPUSETS; do
    for arm in $ARMS; do
      if [ $((p % 2)) = 1 ]; then
        run_one "$A" A "$arm" "$cpus" "$p" "$A_ENV"
        run_one "$B" B "$arm" "$cpus" "$p" "$B_ENV"
      else
        run_one "$B" B "$arm" "$cpus" "$p" "$B_ENV"
        run_one "$A" A "$arm" "$cpus" "$p" "$A_ENV"
      fi
    done
  done
done
