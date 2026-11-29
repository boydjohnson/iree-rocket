# ImageNet accuracy gate (2026-11-28)

Every earlier quantization number in this repo
([quantization-byo-measured.md](quantization-byo-measured.md)) was calibrated
on synthetic inputs and checked against onnxruntime on the *same* quantized
model. That tests "do we match ORT", never "is the model still good". This
measures top-1 on real ImageNet validation images with real calibration, and
splits the loss into the quantization recipe's part and our lowering's part.

## Results

orangepi, 7.3.6 with the patched `rocket.ko`, NPU at 600 MHz, CPU workers on
cpu4-7. Compiler and runtime at `fec865f` (#129) plus this change's
`--per-channel`. 10000 validation images; top-1 in percent; deltas in
percentage points with a 95% interval from the paired (same-image) flips.

| model | variant | ORT top-1 | NPU top-1 | NPU vs fp32 ORT | NPU vs own ORT | agree w/ own ORT | NPU ms/image |
|---|---|---|---|---|---|---|---|
| ResNet50 | fp32 (NPU runs fp16) | 81.27 | 81.23 | -0.04 ± 0.05 | -0.04 ± 0.05 | 99.92% | 52.8 |
| ResNet50 | `ours` | 79.36 | 79.16 | -2.11 ± 0.49 | -0.20 ± 0.30 | 96.35% | 36.1 |
| ResNet50 | `ours_skip_cls` | 79.19 | 79.27 | -2.00 ± 0.48 | +0.08 ± 0.32 | 96.00% | 17.9 |
| ResNet50 | `ours_pc` | 80.77 | 80.63 | -0.64 ± 0.34 | -0.14 ± 0.27 | 96.63% | 37.5 |
| ResNet50 | **`ours_skip_cls_pc`** | 80.60 | **80.92** | **-0.35 ± 0.34** | +0.32 ± 0.29 | 96.43% | **18.6** |
| ResNet50 | `ort_qdq` | 79.10 | 79.29 | -1.98 ± 0.48 | +0.19 ± 0.32 | 95.85% | 17.8 |
| ResNet50 | **`ort_qdq_pc`** | 80.58 | **80.89** | **-0.38 ± 0.35** | +0.31 ± 0.28 | 96.51% | **18.6** |
| MobileNetV2 | fp32 (NPU runs fp16) | 72.03 | 71.97 | -0.06 ± 0.08 | -0.06 ± 0.08 | 99.67% | 9.5 |
| MobileNetV2 | `ours` | 66.86 | 66.86 | -5.17 ± 0.65 | +0.00 ± 0.25 | 96.55% | 9.4 |
| MobileNetV2 | `ours_cls` | 66.89 | 66.87 | -5.16 ± 0.65 | -0.02 ± 0.26 | 96.38% | 9.0 |
| MobileNetV2 | `ours_pc` | 71.78 | 71.94 | -0.09 ± 0.31 | +0.16 ± 0.24 | 97.28% | 9.1 |
| MobileNetV2 | **`ours_cls_pc`** | 71.78 | **71.89** | **-0.14 ± 0.31** | +0.11 ± 0.23 | 97.30% | **8.6** |
| MobileNetV2 | `ort_qdq` | 66.82 | 66.83 | -5.20 ± 0.64 | +0.01 ± 0.26 | 96.38% | 8.2 |
| MobileNetV2 | **`ort_qdq_pc`** | 71.80 | **71.81** | **-0.22 ± 0.32** | +0.01 ± 0.26 | 96.98% | **8.6** |

Variants: `ours` is `tools/quantize_onnx_int8.py` as it was before this
change (QOperator, per-tensor, U8S8, `Conv Relu Clip`; now spelled
`--no-per-channel`); `_skip` adds `--quantize-residual-skip`, `_cls` adds
`--quantize-classifier`, `_pc` is per-channel, which this change makes the
tool's default. `ort_qdq` is
`quantize_static` at every default (QDQ, per-tensor, S8S8); `ort_qdq_pc` adds
`per_channel=True`. The ms column is the runner's per-image median
(push/invoke/pop, from a 10000-image loop, not `bench_board.sh`'s gated
protocol), so compare it within the table only; it agrees with the gated
numbers to about 1 ms.

The baselines check the pipeline: fp32 ORT scores 81.27 / 72.03 on this
subset against torchvision's published 80.86 / 72.15 on all 50000, for the
`IMAGENET1K_V2` weights both ONNX files hold (their classifier weights match
torchvision's V2 checkpoints exactly, and not V1).

## The documented path: `rocket-compiler calibrate` (2026-11-29)

The `rc_*` variants are quantized inside the compiler, the documented way
([onnx-to-numbers.md step 9](onnx-to-numbers.md#9-int8-quantize-inside-the-compiler)):
`tools/quantize_prepare.py`, then `rocket-compiler calibrate` at its default
of one onnxruntime thread, then `compile --quantize-ranges` with the flags
of the `ours_*` variant beside them. They use the same 500 calibration
images. The only difference from the Python model is the ranges:
`quantize_onnx_int8.py` calibrated on one thread per physical core, and
onnxruntime's conv kernels give ranges a few ulp apart at different thread
counts. NPU arm, 10000 images, orangepi at 600 MHz, compiler at `5c295e7`.
There is no ORT arm, because no quantized `.onnx` exists.

| model | variant | NPU top-1 | Python model's NPU top-1 | vs Python model (pp, 95%) | agree w/ Python model | NPU vs fp32 ORT |
|---|---|---|---|---|---|---|
| ResNet50 | **`rc_skip_cls_pc`** | **80.86** | 80.92 (`ours_skip_cls_pc`) | -0.06 ± 0.19 | 98.54% | -0.41 ± 0.34 |
| ResNet50 | `rc_skip_cls` | 79.28 | 79.27 (`ours_skip_cls`) | +0.01 ± 0.12 | 99.48% | -1.99 ± 0.48 |
| MobileNetV2 | **`rc_cls_pc`** | **71.79** | 71.89 (`ours_cls_pc`) | -0.10 ± 0.15 | 98.79% | -0.24 ± 0.32 |
| MobileNetV2 | `rc_cls` | 66.77 | 66.87 (`ours_cls`) | -0.10 ± 0.10 | 99.46% | -5.26 ± 0.65 |

All four are within their 95% interval of the published Python numbers
(MobileNetV2 per-tensor only just: its interval is [-0.20, +0.004]). The two
per-channel rows are bit-identical, image for image, to the 1-thread
measurement in
[quantize-in-compiler-design.md](quantize-in-compiler-design.md#phase-1-results-2026-11-29).
`calibrate --intra-op-threads 0` on the machine that made the Python model
reproduces its logits exactly (same note). So the `ours_*` rows above are
the reference, and these rows are what a user of the documented path gets.

## What it shows

1. **Per-tensor weight scales are the loss, and they were our default.**
   ResNet50 loses 1.9-2.2 points, MobileNetV2 5.2 (its depthwise weight ranges
   differ widely per channel). Per-channel brings both back to within about
   half a point of fp32: ResNet50 -0.35 to -0.64, MobileNetV2 -0.09 to -0.25.
   Since #126 it costs nothing on the NPU (18.6 vs 17.9 ms, 8.6 vs 9.0 ms).
2. **Our lowering adds no measurable loss.** All 14 int8 NPU arms are within
   their 95% interval of zero against their own ORT model, or slightly above
   it (ResNet50 per-channel, +0.31 and +0.32: the NPU is the better of the
   two there). About 3-4% of individual top-1 predictions differ from ORT's
   (96-97% agreement): the two integer implementations round differently
   (the RK3588 rounds ties away from zero) and disagree on near-tied
   images, without a bias either way.
3. **fp16 on the NPU is effectively exact**: -0.04 and -0.06 points.
4. **The tool's extra lossy options cost nothing measurable.** The int8
   residual skip plus the quantized classifier move ResNet50 by -0.17 (per-
   tensor) and -0.17 (per-channel) in ORT, MobileNetV2's classifier by +0.03
   and 0.00 -- all inside the noise -- while halving ResNet50's latency.

**Recommended recipes**, best accuracy at the best NPU latency in this table:

- ResNet50: `--quantize-residual-skip --quantize-classifier` (-0.35,
  18.6 ms), or stock `ort_qdq_pc` (-0.38, 18.6 ms).
- MobileNetV2: `--quantize-classifier` (-0.14, 8.6 ms), or `ort_qdq_pc`
  (-0.22, 8.6 ms).

Since 2026-11-29 those flags go to `rocket-compiler calibrate` and `compile
--quantize-ranges`, which quantize inside the compiler
([onnx-to-numbers.md step 9](onnx-to-numbers.md#9-int8-quantize-inside-the-compiler)).
The table's `ours_*` rows were measured with `tools/quantize_onnx_int8.py`
and its flags of the same names. That script is now the frozen reference.
The compiler path's own rows are in
[the next section](#the-documented-path-rocket-compiler-calibrate-2026-11-29).
Per-channel is the default on both paths, so neither recipe names it.

## `--per-channel` (now the default), and why it is not just `per_channel=True`

Setting ORT's `per_channel=True` on the QOperator path produced models that
verified and compiled cleanly and ran every convolution at **fp16**: torch-mlir
lowers a `QLinearConv` with per-channel weight scales by dequantizing it to an
f32 convolution, with no diagnostic (the fallback the tool's docstring warned
about, still there on IREE 3.14). The report's per-candidate `precision`
showed it: `fp16` for all 52 / 53 convs, against `int8_accumulator` for the
per-tensor build. Those builds are kept in
`survey/accuracy-gate/stale-pc-qoperator/` for reference.

So `--per-channel` respells each per-channel `QLinearConv` after quantizing as
`DequantizeLinear(x)`, `DequantizeLinear(w, axis 0)`,
`DequantizeLinear(bias int32, x_scale * w_scale[c], axis 0)` -> `Conv` ->
`QuantizeLinear`: the QDQ form `rocket-fuse-qdq-conv` already takes to the
requantized int8 path with per-channel scales (#123, #126). onnxruntime gives
bit-identical outputs for the two spellings (max|d| = 0 on 16 images), and the
compiled module places exactly as the per-tensor one does (MobileNetV2 54 NPU
/ 23 CPU dispatch sites against 54 / 24; ResNet50 71 / 4 against 71 / 4 with
the skip and classifier flags). `rocket-fuse-qdq-conv` accepts the tool's
unsigned activations unchanged.

The classifier is the exception. ORT gives a `--quantize-classifier`
`QLinearMatMul` per-column scales too; #129's int8 matmul takes scalar scales,
and a QDQ `MatMul` respelled the same way is not claimed either (it ran
fp16). So under `--per-channel` that one weight is re-quantized per-tensor
from its float original with ORT's own `quantize_data`, byte-identical to the
per-tensor build's. Item 4 above is why that costs nothing.

## Not measured

- **The `--no-offload` arms.** They were to give a second integer
  implementation beside ORT. They run 0.3-0.6 s per ResNet50 image with four
  A76 cores pinned, and the big cores reached 80-82 °C (passive trip at 85 °C)
  12 minutes into the first one, so they were stopped. Item 2 does not need
  them: the NPU already matches ORT within noise. `--cpu-count` (default 2000)
  and `--cpu-ids` set how much of this the next run does.
- **The rest of the validation split.** 10000 of 50000 images; the paired
  intervals above are what that buys (about ±0.3 points on a delta).
- **Calibration size.** 500 images (every 50th validation image, disjoint
  from the eval set by construction); not varied.

## Recipe

Host artifacts go to `survey/accuracy-gate/` in the main checkout (about 7 GB,
gitignored). The dataset is gated: accept the terms at
<https://huggingface.co/datasets/ILSVRC/imagenet-1k> and `hf auth login`
first. The host Python needs `pyarrow` beside the usual `onnx`,
`onnxruntime`, `torch`, `torchvision`.

The board runner is [`tools/accuracy_gate/eval_classifier.cc`](../tools/accuracy_gate/eval_classifier.cc),
built against the `rocket-runtime` package (README there) the way an outside
consumer would:

```sh
cmake --build iree-build/host-aarch64/build --target rocket_runtime_package
cmake --install iree-build/host-aarch64/build --component IreeRocketRuntime --prefix $PKG --strip
PKG_CONFIG_LIBDIR=$PKG/lib/pkgconfig aarch64-linux-gnu-g++ -std=c++17 -O2 \
  tools/accuracy_gate/eval_classifier.cc \
  $(PKG_CONFIG_LIBDIR=$PKG/lib/pkgconfig pkg-config --cflags --libs iree-rocket-runtime) \
  -Wl,-rpath,'$ORIGIN' -o eval_classifier
```

It loads the module once, runs every image, appends each image's logits and
invoke time as it goes, and stops at the first non-OK status. Its logits are
byte-identical to `iree-run-module`'s on the same module and input, NPU and
`--cpu-only` both.

Then, with a `libIREECompiler.so` built from the same sources:

```sh
G=tools/accuracy_gate/accuracy_gate.py
python $G prepare                      # download, split, preprocess (~10 min)
python $G quantize                     # every variant's .onnx (rc_*: the prepared model)
python $G ort                          # host arms
python $G compile --compiler-lib $LIB \
  --compiler-flag=--iree-flag=--iree-llvmcpu-embedded-linker-path=$IREE_LLD
python $G board --arms npu --runner eval_classifier \
  --runtime-lib $PKG/lib/libiree_rocket_runtime.so.314
python $G score                        # writes score.md and score.json
```

Every stage skips what already exists, and `--models` / `--variants` narrow
it. For the `rc_*` variants, `compile` also runs `rocket-compiler
calibrate` with the same `--compiler-lib` and this Python's onnxruntime
(`--onnxruntime-lib` to override) before compiling. They have no `ort` arm. The preprocessing is the weights' own torchvision transform
([`tools/imagenet_preprocess.py`](../tools/imagenet_preprocess.py): resize
232, crop 224, per-channel mean/std), shared with
`quantize_prepare.py --torchvision-weights` (and the frozen
`quantize_onnx_int8.py`'s flag of that name) so calibration and evaluation
cannot drift apart. The tool's old `--calibration-dir` defaults (a scalar
0.5/0.5 normalization and a 256 resize) are the Google MobileNet convention,
not torchvision's.
