# rocket-compiler

Compiles ONNX models into IREE `.vmfb` modules that run convolutions,
matmuls, pooling and elementwise work on the Rockchip RK3588 NPU through the
mainline `rocket` accel driver, and everything else on the CPU.

```sh
pip install rocket-compiler

rocket-import-onnx model.onnx --out-dir model --dim batch=1
rocket-compiler compile --input model/model.mlir --output model.vmfb \
  --llvmcpu-target-triple aarch64-linux-gnu
rocket-compiler audit --input model/model.mlir   # why each op did or did not offload
```

The wheel contains its own build of IREE's `libIREECompiler.so` with the
Rocket target plugin compiled in, `iree-lld`, and the transform spec. It also
pulls in `iree-base-compiler` at the exact IREE release that library was
built from, which provides the ONNX importer, and `onnx` and `onnxruntime`
for the import tools.

To run a float model at int8, the compiler quantizes it from ranges it
calibrates with onnxruntime:

```sh
rocket-quantize-prepare --input model.onnx --output model/model.prepared.onnx \
  --calibration-dir images/ --torchvision-weights ResNet50_Weights.DEFAULT \
  --calibration-out model/calib
rocket-import-onnx model/model.prepared.onnx --out-dir model
rocket-compiler calibrate --input model/model.prepared.mlir --onnx model/model.prepared.onnx \
  --calibration-inputs model/calib --output model/ranges.json
rocket-compiler compile --input model/model.prepared.mlir --quantize-ranges model/ranges.json \
  --output model.int8.vmfb --llvmcpu-target-triple aarch64-linux-gnu
```

`rocket-quantize-prepare` pins the batch, runs onnxruntime's
`quant_pre_process`, and writes the calibration inputs as `.npy`
(`--torchvision-weights` needs `pillow` and `torchvision`, which the wheel does
not pull in; `--calibration-npy` takes an array you preprocessed yourself).
`calibrate` uses this environment's onnxruntime library. Give `calibrate` and
`compile` the same `--quantize-residual-skip`, `--quantize-classifier` and
`--quantize-exclude` options. Conv-based classifiers only for now: no
MatMul is quantized. A model onnxruntime already quantized needs none of
this; import and compile it as it is.

Compiling does not need the NPU: build modules on a desktop and copy them to
the board. Run them there with the IREE runtime of the same version
(`iree-rocket-tools` or `libiree-rocket-runtime314` from the project's
Debian packages).

Commands:

- `rocket-compiler`: the compiler (`compile`, `audit`, ...).
- `rocket-import-onnx`: pins symbolic dims, builds an onnxruntime reference
  output, and imports to MLIR while keeping node names
  (`tools/import_onnx.py` in the repository).
- `rocket-qoperator-expand`: rewrites a stock onnxruntime QOperator model to
  QDQ form (`tools/qoperator_expand.py`). `rocket-import-onnx` already does
  this on the way in.
- `rocket-quantize-prepare`: prepares a float model and its calibration
  inputs for `rocket-compiler calibrate` (`tools/quantize_prepare.py`).

Linux only, x86_64 for now. Source and docs:
https://github.com/boydjohnson/iree-rocket
