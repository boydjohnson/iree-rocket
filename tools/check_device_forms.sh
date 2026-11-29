#!/usr/bin/env bash
# Phase 1 gate (agent-docs/device-placement-design.md): each device-set
# spelling must build the same bytes as the flag form it stands for.
#
#   (default)    == --npu --cpu
#   --no-offload == --cpu
#   --no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device
#     --iree-flag=--iree-vulkan-target=valhall3 == --gpu       (with --gpu-row)
#   --cpu-device-backend=vulkan --cpu-device-name=gpu_device
#     --iree-flag=--iree-vulkan-target=valhall3 == --npu --gpu (with --gpu-row)
#
# and `--npu` alone must refuse, naming at least one leftover dispatch, and
# `--npu --gpu --cpu` must be refused by contract 3. `--gpu --cpu` has no older
# spelling to match: tools/gpu_cpu_section_gate.py gates it on the board.
#
# usage: tools/check_device_forms.sh [--gpu-row] ROCKET_COMPILER INPUT.mlir [-- EXTRA_FLAGS...]
#
# --gpu-row needs a compiler built with vulkan-spirv (no shipped build has it).
# EXTRA_FLAGS go to every compile. Exit status 0 means every row matched.
set -euo pipefail

gpu_row=0
if [ "${1:-}" = "--gpu-row" ]; then
  gpu_row=1
  shift
fi
if [ $# -lt 2 ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 2
fi
compiler=$1
input=$2
shift 2
if [ "${1:-}" = "--" ]; then
  shift
fi
extra=("$@")

work=$(mktemp -d "${TMPDIR:-/tmp}/rocket-device-forms.XXXXXX")
trap 'rm -rf "$work"' EXIT

build() { # name flags...
  local name=$1
  shift
  "$compiler" compile --input "$input" --output "$work/$name.vmfb" "${extra[@]}" "$@" \
    >"$work/$name.log" 2>&1 || { tail -n 30 "$work/$name.log"; echo "error: $name failed"; exit 3; }
}

status=0
row() { # label old-name new-name
  local a b
  a=$(sha256sum "$work/$2.vmfb" | cut -d' ' -f1)
  b=$(sha256sum "$work/$3.vmfb" | cut -d' ' -f1)
  if [ "$a" = "$b" ]; then
    echo "ok    $1: $a"
  else
    echo "error $1: $a vs $b"
    status=1
  fi
}

build default
build npu-cpu --npu --cpu
row "default == --npu --cpu" default npu-cpu

build no-offload --no-offload
build cpu --cpu
row "--no-offload == --cpu" no-offload cpu

if [ $gpu_row -eq 1 ]; then
  build gpu-old --no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device \
    --iree-flag=--iree-vulkan-target=valhall3
  build gpu --gpu
  row "spike GPU arm == --gpu" gpu-old gpu
  build mixed-old --cpu-device-backend=vulkan --cpu-device-name=gpu_device \
    --iree-flag=--iree-vulkan-target=valhall3
  build mixed --npu --gpu
  row "mixed-device gate's mixed arm == --npu --gpu" mixed-old mixed
fi

if "$compiler" compile --input "$input" --output "$work/npu.vmfb" "${extra[@]}" --npu \
  >"$work/npu.log" 2>&1; then
  echo "note  --npu: every dispatch reached the NPU, so it compiled"
elif grep -q -- "--npu: [0-9]* dispatch(es) have no device in this set" "$work/npu.log"; then
  echo "ok    --npu refuses: $(grep -m1 -- '--npu:' "$work/npu.log" | cut -c8-60)..."
  grep -A3 -- "--npu:" "$work/npu.log" | tail -n 3
else
  tail -n 20 "$work/npu.log"
  echo "error --npu failed without naming what was left over"
  status=1
fi

for refused in "--npu --gpu --cpu"; do
  # shellcheck disable=SC2086 # the device flags are meant to split
  if "$compiler" compile --input "$input" --output "$work/refused.vmfb" "${extra[@]}" $refused \
    >"$work/refused.log" 2>&1; then
    echo "error $refused compiled; contract 3 refuses it"
    status=1
  else
    echo "ok    $refused refused: $(grep -m1 'not supported' "$work/refused.log" | cut -c1-80)..."
  fi
done
exit $status
