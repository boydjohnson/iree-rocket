# rocket-compiler

Compiles ONNX models into IREE `.vmfb` modules that run convolutions,
matmuls, pooling and elementwise work on the Rockchip RK3588 NPU through the
mainline `rocket` accel driver, and everything else on the CPU.

```sh
pip install rocket-compiler

rocket compile model.onnx --output model.vmfb --dim batch=1
rocket audit model.onnx --dim batch=1     # why each op did or did not offload
```

**Requirements:** x86_64 Linux with glibc 2.39 or newer (the wheel is
`manylinux_2_39`; Ubuntu 24.04 or newer, Debian 13), CPython 3.10 to 3.14.

The wheel installs one command, `rocket`. It imports the ONNX model with
IREE's importer (`iree-base-compiler`, pinned to the exact IREE release the
compiler was built from), then compiles it in the same process: the compiler
is an extension module over the wheel's own build of IREE's
`libIREECompiler.so`, with the Rocket target plugin compiled in, `iree-lld`
and the transform spec. `onnx` and `onnxruntime` come along for the import.

To run a float model at int8, the compiler quantizes it itself, calibrating
with onnxruntime on samples you give it:

```sh
rocket prepare --calibration-dir images/ \
  --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out calib
rocket compile model.onnx --output model.int8.vmfb \
  --data-type int8 --calibration-file calib
```

`rocket prepare` writes the calibration inputs as `.npy`
(`--torchvision-weights` needs `pillow` and `torchvision`, which the wheel does
not pull in; `--calibration-npy` takes an array you preprocessed yourself, and
`--calibration-text` tokenizes sentences for a transformer).
`--data-type int8` pins the batch and runs onnxruntime's `quant_pre_process`
before importing, then calibrates that model with this environment's
onnxruntime. For a CNN, `--quantize-residual-skip` and `--quantize-classifier`
quantize more of it. For a model with a MatMul or more than one Gemm (ViT,
BERT, ConvNeXt), `--data-type int8` quantizes those too, as onnxruntime's
`quantize_static` does for a transformer; `--no-quantize-matmul` keeps them
float. A model with several inputs takes one `.npz` per sample.
`rocket calibrate` writes the ranges once, for several compiles from them
(`--quantize-ranges`). A model onnxruntime already quantized needs none of
this; compile it as it is.

Compiling does not need the NPU: build modules on a desktop and copy them to
the board. Run them there with the IREE runtime of the same version
(`iree-rocket-tools` or `libiree-rocket-runtime314` from the project's
Debian packages).

Commands:

- `rocket compile MODEL --output OUT`: an `.onnx` model (imported first) or
  an `.mlir` import, to a `.vmfb`. `--work-dir DIR` keeps the import and an
  onnxruntime reference output on its input.
- `rocket audit MODEL`: where each convolution and matmul runs, and why.
- `rocket import MODEL --out-dir DIR`: pins symbolic dims, builds an
  onnxruntime reference output, and imports to MLIR while keeping node names,
  for compiling one import several ways.
- `rocket calibrate`, `rocket prepare`: int8 calibration as its own step, and
  its inputs.

`rocket <command> --help` lists every option. The compiler half runs once
per `rocket` process.

Linux only, x86_64 for now. Source and docs:
https://github.com/boydjohnson/iree-rocket
