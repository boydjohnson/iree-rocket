#!/usr/bin/env bash
# One-command int8 gate (agent-docs/compile-issues.md, issue 10): for an
# import made with `tools/import_onnx.py --for-int8`, the one-command build
#
#   rocket compile --data-type int8 --calibration-file CALIB ...
#
# must write the same ranges file and the same .vmfb, byte for byte, as the
# separate build
#
#   rocket calibrate ... --output R && rocket compile --quantize-ranges R ...
#
# and a second one-command compile must reuse its ranges file (issue 6) and
# build the same bytes again. The build must quantize at least one
# convolution, so a gate that quantized nothing cannot pass. Last,
# `audit --strict-precision` must report every candidate the quantizer asked
# for at int8 as running at int8 (agent-docs/onnx-quantization-dx.md).
#
# usage: tools/check_int8_one_command.sh ROCKET INPUT.mlir \
#          [--quantize OPTION]... [-- COMPILE_FLAGS...]
#
# ROCKET is a `rocket` command: an installed one, or tools/rocket in a source
# checkout.
#
# --quantize options (e.g. --quantize --quantize-classifier) go to both
# `calibrate` and `compile`; COMPILE_FLAGS go to `compile` only (a
# --transform-spec, an --iree-flag). The ONNX model is the one the import's
# `rocket.source_onnx` names. The calibration inputs are 4 seeded random
# samples of the model's input shape, written with numpy ($PYTHON, default
# python3), which also needs onnxruntime's library: $ORT_DYLIB_PATH, or the
# one in $PYTHON's onnxruntime wheel.
#
# Exit status 0 means identical; 1 means a difference; anything else is a
# build that failed.
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 2
fi
compiler=$(realpath "$1")
input=$(realpath "$2")
shift 2
quantize=()
while [ $# -gt 0 ] && [ "$1" = "--quantize" ]; do
  quantize+=("$2")
  shift 2
done
if [ "${1:-}" = "--" ]; then
  shift
fi
compile_flags=("$@")
python=${PYTHON:-python3}

source_onnx=$(head -c 65536 "${input}" | grep -o 'rocket.source_onnx = {path = "[^"]*"' | head -1 \
  | sed 's/.*path = "\(.*\)"/\1/' || true)
if [ -z "${source_onnx}" ]; then
  echo "error: ${input} has no rocket.source_onnx; import it with tools/import_onnx.py --for-int8" >&2
  exit 2
fi
onnx_model="$(dirname "${input}")/${source_onnx}"

if [ -z "${ORT_DYLIB_PATH:-}" ]; then
  ORT_DYLIB_PATH=$("${python}" -c '
import glob, os, onnxruntime
found = sorted(glob.glob(os.path.join(os.path.dirname(onnxruntime.__file__), "capi", "libonnxruntime.so*")))
print(found[-1] if found else "")')
  export ORT_DYLIB_PATH
fi

work=$(mktemp -d)
trap 'rm -rf "${work}"' EXIT
mkdir -p "${work}/calib" "${work}/two" "${work}/one"

# The model's input shape, from the import's function signature.
shape=$(grep -o -m1 'func.func @[^(]*(%arg0: !torch.vtensor<\[[0-9,]*\],f32>' "${input}" \
  | sed 's/.*<\[\([0-9,]*\)\].*/\1/')
"${python}" - "${work}/calib" "${shape}" <<'EOF'
import sys
import numpy as np
out, shape = sys.argv[1], [int(d) for d in sys.argv[2].split(",")]
rng = np.random.default_rng(0)
for i in range(4):
    np.save(f"{out}/calib_{i}.npy", rng.standard_normal(shape).astype(np.float32))
EOF

log() { local name=$1; shift; "$@" >"${work}/${name}.log" 2>&1 || { cat "${work}/${name}.log"; echo "error: ${name} failed" >&2; exit 3; }; }

log calibrate "${compiler}" calibrate "${input}" --onnx "${onnx_model}" \
  --calibration-inputs "${work}/calib" --output "${work}/two/m.ranges.json" "${quantize[@]}"
log two "${compiler}" compile "${input}" --output "${work}/two/m.vmfb" \
  --quantize-ranges "${work}/two/m.ranges.json" "${quantize[@]}" "${compile_flags[@]}"
log one "${compiler}" compile "${input}" --output "${work}/one/m.vmfb" \
  --data-type int8 --calibration-file "${work}/calib" "${quantize[@]}" "${compile_flags[@]}"

status=0
if ! grep -Eq 'rocket-quantize: [0-9]+ tap\(s\), [1-9][0-9]* convolution\(s\) quantized' "${work}/one.log"; then
  echo "FAIL: the one-command build quantized no convolution" >&2
  grep 'rocket-quantize:' "${work}/one.log" >&2 || true
  status=1
fi
cmp "${work}/two/m.ranges.json" "${work}/one/m.ranges.json" \
  || { echo "FAIL: the ranges files differ" >&2; status=1; }
cmp "${work}/two/m.vmfb" "${work}/one/m.vmfb" \
  || { echo "FAIL: the modules differ" >&2; status=1; }

cp "${work}/one/m.vmfb" "${work}/first.vmfb"
log again "${compiler}" compile "${input}" --output "${work}/one/m.vmfb" \
  --data-type int8 --calibration-file "${work}/calib" "${quantize[@]}" "${compile_flags[@]}"
grep -q '^reusing ' "${work}/again.log" \
  || { echo "FAIL: the second compile did not reuse its ranges file" >&2; grep -E '^(calibrat|reusing)' "${work}/again.log" >&2 || true; status=1; }
cmp "${work}/first.vmfb" "${work}/one/m.vmfb" \
  || { echo "FAIL: the reused build differs" >&2; status=1; }

log precision "${compiler}" audit "${input}" --data-type int8 \
  --calibration-file "${work}/calib" --ranges-out "${work}/audit.ranges.json" \
  --strict-precision "${quantize[@]}" "${compile_flags[@]}"
grep -Eq '^Precision: ([1-9][0-9]*) candidate\(s\) asked for int8; \1 run at int8, 0 do not$' \
  "${work}/precision.log" \
  || { echo "FAIL: the audit does not report every int8 candidate at int8" >&2; grep '^Precision' "${work}/precision.log" >&2 || true; status=1; }

if [ "${status}" -eq 0 ]; then
  echo "ok: one command == calibrate + compile --quantize-ranges ($(grep -o 'rocket-quantize: [^,]*, [^,]*' "${work}/one.log")); reused on the second run; $(grep '^Precision' "${work}/precision.log")"
fi
exit "${status}"
