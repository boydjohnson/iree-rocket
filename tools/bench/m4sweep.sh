#!/bin/bash
# Runs on the board. Measures each offload arm against its like-for-like
# --no-offload baseline at several core allocations, because ISSUES.md M4 and
# P8 together say a deficit quoted without its allocation is arbitrary within
# 2.4x -- so the allocation is a column, not a footnote.
#
# Build the arms on the host first (see README, "The CPU-only baseline"), then
# copy them to ~/bench on the board under the names in ARMS:
#
#   for m in int8 fp16; do
#     cargo run -p rocket-compiler -- compile --input mnv2.$m.mlir #       --llvmcpu-target-triple aarch64-linux-gnu --output $m.landed.vmfb
#     cargo run -p rocket-compiler -- compile --input mnv2.$m.mlir --no-offload #       --llvmcpu-target-triple aarch64-linux-gnu --output $m.cpu.vmfb
#   done
#
# Pin the A76 governors to `performance` and put the NPU IRQs on a big core
# before running; the header echoes both so a result carries its conditions.
set -u
cd ~
BIN=${BIN:-$HOME/iree-benchmark-module}
PASSES=${PASSES:-3}
MINTIME=${MINTIME:-5s}
CPUSETS=${CPUSETS:-"4,5 4-7"}
ARMS=${ARMS:-"int8.cpu int8.landed fp16.cpu fp16.landed"}
# The model's input, in ~. MobileNetV2's by default; ViT and VGG have their
# own, so this is a variable rather than a constant.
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

echo "# bin:      $BIN ($(md5sum "$BIN" | cut -c1-8))"
echo "# governor: $(for c in 0 4 6; do printf 'cpu%s=%s ' $c \
    "$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor)"; done)"
echo "# npu irqs: $(for i in 82 83 84; do printf '%s->%s ' $i "$(cat /proc/irq/$i/smp_affinity_list)"; done)"
echo "# passes:   $PASSES   min_time: $MINTIME   cpusets: $CPUSETS"
echo "# input:    $INPUT ($(md5sum "$INPUT" | cut -c1-8))"
for a in $ARMS; do echo "# arm $a: $(md5sum bench/$a.vmfb | cut -c1-8)"; done
echo

for p in $(seq 1 "$PASSES"); do
  for cpus in $CPUSETS; do
    for arm in $ARMS; do
      wait_quiet
      out=$(taskset -c "$cpus" "$BIN" \
              --module=bench/$arm.vmfb --device=rocket --device=local-task \
              --function=main_graph --input=@"$INPUT" \
              --benchmark_min_time=$MINTIME 2>&1)
      ips=$(echo "$out" | grep -oE 'items_per_second=[0-9.]+' | cut -d= -f2)
      ms=$(echo "$out" | grep -oE 'real_time[[:space:]]+[0-9.]+ ms' | grep -oE '[0-9.]+')
      hangs=$(echo "$out" | grep -c 'hung-job floor')
      printf '%-12s cpus=%-4s pass%-2s %8s items/s %8s ms hangs=%s\n' \
          "$arm" "$cpus" "$p" "${ips:-ABORTED}" "${ms:-?}" "$hangs"
    done
  done
done
