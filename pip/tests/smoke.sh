#!/usr/bin/env bash
# The rocket-compiler wheel as a user gets it: installed into a fresh venv,
# dependencies from the index, every command run with an empty environment.
#
#   pip/tests/smoke.sh dist/rocket_compiler-*.whl
#
# 1. rocket-compiler finds its own library and spec inside the installed
#    package: --no-offload prints the spec it compiles with, which must be
#    the one under site-packages, not the checkout's.
# 2. The whole ONNX path: a small Conv+Relu ONNX model, imported by
#    rocket-import-onnx with the pinned iree-base-compiler, compiled with
#    --strict-offload. That proves the importer's MLIR parses in the bundled
#    compiler and the convolution still reaches the NPU.
# 3. The int8 path on the same model, in one command: rocket-quantize-prepare
#    writes synthetic calibration inputs, rocket-import-onnx --for-int8
#    imports the model, and `compile --data-type int8 --calibration-file
#    --strict-offload` calibrates with the wheel's own onnxruntime (no
#    --onnxruntime-lib: the launcher finds it) and quantizes the conv. It must
#    warn that the inputs were synthetic, a second compile must reuse its
#    ranges file, and `rocket-compiler calibrate` must write the same file.
#
# SMOKE_PYTHON picks the interpreter (default 3.12); uv fetches one it
# does not have.
#
# Needs uv and network access to the package index. Run from the
# repository root (it reads rocket-compiler-plugin/test/).
set -euo pipefail

WHEEL="$(realpath "$1")"
ROOT="$(pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

uv venv --quiet --python "${SMOKE_PYTHON:-3.12}" "${WORK}/venv"
uv pip install --quiet --python "${WORK}/venv/bin/python" "${WHEEL}"
uv pip list --python "${WORK}/venv/bin/python" \
  | grep -E '^(rocket-compiler|iree-base-compiler|onnx|onnxruntime|numpy) '

run() { env -i PATH="${WORK}/venv/bin:/usr/bin:/bin" HOME="${WORK}" "$@"; }
# The compiler prints a lot (remarks, the final IR); keep each command's
# output in a log and show it only when the command fails.
logged() {
  local log="$1"
  shift
  run "$@" >"${log}" 2>&1 || { cat "${log}"; echo "smoke: failed: $*" >&2; exit 1; }
}
cd "${WORK}"

echo "== packaged library and spec"
cp "${ROOT}/rocket-compiler-plugin/test/rocket_conv_layout.mlir" model.mlir
logged offload.log rocket-compiler compile --input model.mlir --output offload.vmfb \
  --llvmcpu-target-triple aarch64-linux-gnu
test -s offload.vmfb
logged no-offload.log rocket-compiler compile --input model.mlir --output cpu.vmfb \
  --llvmcpu-target-triple aarch64-linux-gnu --no-offload
test -s cpu.vmfb
grep -q 'site-packages/rocket_compiler/_native/.*rocket_conv2d_transform_spec.mlir' \
  no-offload.log || { echo "smoke: --no-offload did not use the packaged spec" >&2; exit 1; }
logged audit.log rocket-compiler audit --input model.mlir

echo "== ONNX import through the pinned iree-base-compiler"
mkdir gen
cat > gen/make_model.py <<'EOF'
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(0)
w = numpy_helper.from_array((rng.standard_normal((32, 16, 3, 3)) * 0.1).astype(np.float32), "w")
b = numpy_helper.from_array((rng.standard_normal(32) * 0.1).astype(np.float32), "b")
graph = helper.make_graph(
    [
        helper.make_node("Conv", ["x", "w", "b"], ["c"], name="conv0", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["y"], name="relu0"),
    ],
    "tiny",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 16, 32, 32])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 32, 32, 32])],
    [w, b],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, sys.argv[1])
EOF
run "${WORK}/venv/bin/python" -I gen/make_model.py tiny.onnx
logged import.log rocket-import-onnx tiny.onnx --out-dir out --dim batch=1
logged tiny.log rocket-compiler compile --input out/tiny.mlir --output tiny.vmfb \
  --llvmcpu-target-triple aarch64-linux-gnu --strict-offload
test -s tiny.vmfb

echo "== int8: compile --data-type int8 --calibration-file"
logged prepare.log rocket-quantize-prepare --input tiny.onnx --output q/tiny.prepared.onnx \
  --synthetic-calibration 8 --calibration-out q/calib
logged qimport.log rocket-import-onnx tiny.onnx --out-dir q --for-int8 --skip-oracle
logged int8.log rocket-compiler compile --input q/tiny.mlir --output q/tiny.int8.vmfb \
  --data-type int8 --calibration-file q/calib \
  --llvmcpu-target-triple aarch64-linux-gnu --strict-offload
grep -q 'rocket-quantize: .* 1 convolution(s) quantized' int8.log \
  || { cat int8.log; echo "smoke: the conv was not quantized" >&2; exit 1; }
grep -q 'WARNING: the int8 ranges were calibrated on random inputs' int8.log \
  || { cat int8.log; echo "smoke: no warning for synthetic calibration" >&2; exit 1; }
grep -q '"calibration_source": "synthetic"' q/tiny.int8.ranges.json \
  || { echo "smoke: compile wrote no ranges file next to the module" >&2; exit 1; }
test -s q/tiny.int8.vmfb
logged again.log rocket-compiler compile --input q/tiny.mlir --output q/tiny.int8.vmfb \
  --data-type int8 --calibration-file q/calib \
  --llvmcpu-target-triple aarch64-linux-gnu --strict-offload
grep -q '^reusing ' again.log \
  || { cat again.log; echo "smoke: the second compile did not reuse its ranges" >&2; exit 1; }
logged calibrate.log rocket-compiler calibrate --input q/tiny.mlir \
  --onnx q/tiny.pinned.onnx --calibration-inputs q/calib --output q/cli.ranges.json
cmp q/cli.ranges.json q/tiny.int8.ranges.json \
  || { echo "smoke: calibrate and compile wrote different ranges" >&2; exit 1; }
echo "smoke: ok"
