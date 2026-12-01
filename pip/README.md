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

**Requirements:** x86_64 Linux with glibc 2.39 or newer (the wheel is
`manylinux_2_39`; Ubuntu 24.04 or newer, Debian 13), Python 3.10 to 3.14.

The wheel contains its own build of IREE's `libIREECompiler.so` with the
Rocket target plugin compiled in, `iree-lld`, and the transform spec. It also
pulls in `iree-base-compiler` at the exact IREE release that library was
built from, which provides the ONNX importer, and `onnx` and `onnxruntime`
for the import tools.

To run a float model at int8, the compiler quantizes it itself, calibrating
with onnxruntime on samples you give it:

```sh
rocket-quantize-prepare --calibration-dir images/ \
  --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out model/calib
rocket-import-onnx model.onnx --out-dir model --for-int8
rocket-compiler compile --input model/model.mlir --output model.int8.vmfb \
  --data-type int8 --calibration-file model/calib
```

`rocket-quantize-prepare` writes the calibration inputs as `.npy`
(`--torchvision-weights` needs `pillow` and `torchvision`, which the wheel does
not pull in; `--calibration-npy` takes an array you preprocessed yourself, and
`--calibration-text` tokenizes sentences for a transformer).
`rocket-import-onnx --for-int8` pins the batch and runs onnxruntime's
`quant_pre_process` before importing, and records the file it imported, which
`compile --calibration-file` then runs through this environment's onnxruntime.
For a CNN, `--quantize-residual-skip` and `--quantize-classifier` quantize more
of it. For a model with a MatMul or more than one Gemm (ViT, BERT, ConvNeXt),
`--data-type int8` quantizes those too, as onnxruntime's `quantize_static`
does for a transformer; `--no-quantize-matmul` keeps them float. A model with
several inputs takes one `.npz` per sample. `rocket-compiler calibrate` writes
the ranges once, for several compiles from them (`--quantize-ranges`). A
model onnxruntime already quantized needs none of this; import and compile it
as it is.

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
