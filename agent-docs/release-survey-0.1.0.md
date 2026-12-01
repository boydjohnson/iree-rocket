# Release survey: v0.1.0-rc1 (2026-12-01)

The model survey and the accuracy gates for the first release (issue #218),
run on the release candidate's own packages: the `rocket-compiler`
0.1.0rc1 wheel from the GitHub pre-release compiled every module, and the
board ran the candidate's `.deb`s (`libiree-rocket-runtime314`,
`-dev` and `iree-rocket-tools` at `0.1.0~rc1-1`, installed with apt over the
nightly). Tag `v0.1.0-rc1` is commit `3056ae7`.

## Setup

- **Board:** orangepi (RK3588), Armbian `7.3.6-edge-rockchip64` with the
  [`dvfs-v2`](../kernel-patches/7.3/README.md) patch set (now the whole of `kernel-patches/7.3/`); NPU devfreq governor
  `performance` at **1 GHz**; CPU governor `performance`; NPU interrupts on
  cpu6; 41-42 C at idle.
- **Timing:** `--task_topology_cpu_ids=4,5,6,7` (the four Cortex-A76) unless
  marked; `tools/model_survey.py`'s method for the float rows (six
  repetitions of one call each, the first dropped, median), and
  `iree-rocket-benchmark-module --benchmark_repetitions=5
  --benchmark_min_warmup_time=1`, median of three interleaved rounds, for the
  int8 rows.
- **Inputs:** the float rows reuse `survey/2026-11-27-main`'s exports and
  imports; every compile is new.

## Float models (`tools/model_survey.py`)

Both arms of every model match the f32 ONNX Runtime oracle's top-1; no NPU
job timed out. `cpu` is the same pipeline with `--no-offload`.

| model | NPU 4xA76 | CPU 4xA76 | vs CPU | NPU 8 cores | CPU 8 cores | max abs err, NPU |
|---|---|---|---|---|---|---|
| mobilenet_v2 fp16 | 8.1 ms | 42.6 ms | 5.2x | 8.4 ms | 44.2 ms | 0.064 |
| resnet50 fp16 | 39.6 ms | 839 ms | 21.2x | 41.7 ms | 870 ms | 0.030 |
| resnext50_32x4d fp16 | 44.4 ms | 456 ms | 10.3x | 44.1 ms | 641 ms | 0.031 |
| wide_resnet50_2 fp16 | 74.2 ms | 2016 ms | 27.2x | 74.9 ms | 3488 ms | 0.013 |
| convnext_tiny fp16 | 78.8 ms | 264 ms | 3.4x | 76.6 ms | 245 ms | 0.006 |
| vit_b_16 fp16 | 166 ms | 1570 ms | 9.5x | 150 ms | 1323 ms | 0.004 |
| vit_l_16 fp16 | 472 ms | 11171 ms | 23.7x | 499 ms | 13360 ms | 0.003 |
| blip fp16 | 652 ms | 4363 ms | 6.7x | 590 ms | 3977 ms | 0.030 |
| bert_base f32 | 91.9 ms | 1253 ms | 13.6x | 91.2 ms | 1378 ms | 0.003 |
| bert_base_384 f32 | 370 ms | 4641 ms | 12.5x | 418 ms | 3782 ms | 0.010 |

Top-5 differs from the oracle only on the known near-ties: mobilenet_v2 in
both arms and resnext50's NPU arm, as in every survey since 2026-11-25.

ResNet50 was timed twice. The first pass gave the CPU arm 1025 ms and the
eight-core NPU arm 64 ms, both out of line with every earlier survey and
with nothing else running on the board; a re-time of that model alone, same
harness and modules, gave 839 ms and 41.7 ms (and 839-842 ms again with
`iree-rocket-benchmark-module`). The table uses the re-time.

Against the README's previous table (600 MHz, the three-patch module,
IREE 3.14): every NPU arm is 8-26% faster, ResNeXt and ViT-L the most
(26%), BERT-384 the least (8%). The CPU arms moved by up to 12% on their own
(BLIP and both BERTs 10-12% faster, ConvNeXt 7% slower), so quote ratios
with their date.

## int8 (`compile --data-type int8 --calibration-file`)

Each model is the float32 export, quantized by the candidate's compiler as
the release notes document it: one command, calibrated with onnxruntime on
the samples given. Accuracy is on real data against the same model's f32
ONNX Runtime run on the same inputs; the board ran the candidate's runtime.

| model | recipe | data | f32 | int8 | Δ top-1 | int8 NPU | fp16 NPU |
|---|---|---|---|---|---|---|---|
| ResNet50 | per-channel, `--quantize-residual-skip --quantize-classifier` | ImageNet, 10000 | 81.27 / 95.63 | 80.86 / 95.40 | -0.41 ± 0.34 | 15.0 ms | 39.6 ms |
| MobileNetV2 | per-channel, `--quantize-classifier` | ImageNet, 10000 | 72.03 / 90.72 | 71.79 / 90.66 | -0.24 ± 0.32 | 7.6 ms | 8.1 ms |
| MobileNetV1 (rc2, below) | per-channel, `--quantize-classifier` | ImageNet, 10000 | 75.29 / 92.69 | 72.08 / 90.73 | -3.21 ± 0.56 | 4.1 ms | 6.5 ms |
| VGG19 | defaults | ImageNet, 2000 | 72.15 / 90.70 | 72.05 / 90.60 | -0.10 | 59.4 ms | |
| ViT-B/16 | defaults (MatMul and Gemm quantized) | ImageNet, 2000 | 80.80 / 95.45 | 80.45 / 95.20 | -0.35 | 72.1 ms | 166 ms |
| ConvNeXt-tiny | defaults (Gemm quantized) | ImageNet, 2000 | 82.30 / 95.95 | 81.60 / 95.85 | -0.70 | 54.3 ms | 78.8 ms |
| BERT-base, SST-2, seq 128 | defaults (MatMul and Gemm quantized) | SST-2 validation, 872 | 92.43% | 91.97% | -0.46 | 38.3 ms | 91.9 ms (f32) |

Top-1 / top-5 in percent; ± is the paired 95% interval
(`tools/accuracy_gate/accuracy_gate.py score`). Sampling noise on the
2000-image sets is about ±0.9 points. For comparison, onnxruntime's own
per-channel int8 of the same models scores -0.69 (ResNet50), -0.23
(MobileNetV2) and -3.25 (MobileNetV1) on the same 10000 images, and 91.63%
on SST-2.

The ImageNet sets: ResNet50 and MobileNetV2 use the gate's 10000 images
(`survey/accuracy-gate`, IMAGENET1K_V2 transform); VGG19, ViT-B/16 and
ConvNeXt-tiny each use 2000 images with their own weights' transform
(`accuracy_gate.py prepare --weights`), and 500 disjoint calibration images.
ResNet50 and MobileNetV2 were compiled through the gate's `rc_*` variants,
which are `calibrate` + `compile --quantize-ranges`, byte-identical to the
one-command build (CI's `same model, same bytes` job).

**Calibration follows the installed onnxruntime.** The wheel depends on
`onnxruntime>=1.20`, so a fresh install calibrated with 1.32.0, where the
development tree has 1.29.0. Different versions give slightly different
ranges: ViT-B/16 and ConvNeXt-tiny built by the candidate are not
byte-identical to the same commands run on 2026-12-01 in the development
tree (80.45 / 81.60 top-1 here, 81.00 / 82.10 there; both within noise). The
ranges file records the onnxruntime version, and a build from a saved
ranges file (`--quantize-ranges`) does not run onnxruntime, so that is the
way to reproduce an int8 module exactly.

Artifacts: `survey/2026-12-01-v0.1.0-rc1/` of the main checkout (gitignored):
`survey_all.sh`, per-model logs and `result.json`, `acc-gate/` and `int8/`
(build and board scripts, logs, logits).

## MobileNetV1 (added with rc2)

Added after rc1 because it is the model Mesa's Teflon publishes RK3588
numbers for. Built by the `rocket-compiler` 0.1.0rc2 wheel and run on the
rc2 `.deb`s (`0.1.0~rc2-1`), same board setup as above; tag `v0.1.0-rc2`
differs from rc1 by P16 (#244), the remark fix (#245) and this survey's
release notes (#246).

- **Model:** torchvision has no MobileNetV1, so this is timm's
  `mobilenetv1_100.ra4_e3600_r224_in1k` (`tools/export_onnx.py
  mobilenet_v1`), the same 1.0 / 224 architecture. Its eval transform is
  timm's (bicubic resize to 256, mean = std = 0.5), so the work dir was
  prepared with `accuracy_gate.py prepare --weights
  timm:mobilenetv1_100.ra4_e3600_r224_in1k`: the gate's 10000 eval and 500
  calibration images, in that transform.
- **The loss is the weights', not the lowering's.** All three int8 runs
  of the same images land within 0.1 point of each other:

  | arm | top-1 / top-5 | Δ top-1 vs f32 |
  |---|---|---|
  | f32, onnxruntime | 75.29 / 92.69 | |
  | our recipe (`quantize_onnx_int8.py --per-channel`), onnxruntime | 72.01 / 90.71 | -3.28 ± 0.56 |
  | onnxruntime `quantize_static`, per channel | 72.04 / 90.65 | -3.25 ± 0.56 |
  | `compile --data-type int8`, NPU | 72.07 / 90.77 | -3.22 ± 0.56 |
  | the same with `--quantize-classifier`, NPU | 72.08 / 90.73 | -3.21 ± 0.56 |

  The NPU agrees with our recipe in onnxruntime on 98.55% of top-1
  predictions (paired +0.06 ± 0.17). These weights simply lose about 3
  points to min/max post-training calibration.
- **Timing** (the int8 method above, median of three rounds, 4xA76):
  int8 with `--quantize-classifier` 4.10 ms, int8 defaults 4.50 ms, fp16
  export 6.47 ms, the fp16 export `--no-offload` 59.6 ms (9.2x).
- **Against Teflon.** Mesa's `docs/teflon.rst` lists MobileNet V1 UINT8 at
  ~18 ms on the RK3588 (PINE64 QuartzPro64, the Rocket Gallium driver);
  its ~6.6 and ~7.9 ms entries are etnaviv on the A311D and i.MX8M Plus.
  The clock and timing method behind the 18 ms are not stated. With this
  board's NPU pinned to 200 MHz (`npu-freq 200000000`, the old mainline
  boot rate), the int8 module (classifier at fp16) ran 11.0 ms and the f32
  import at its default fp16 17.3 ms; at 1 GHz the same two modules ran 4.3
  and 5.9 ms in the same session.
  Not like for like: Teflon runs TensorFlow's quantization-aware-trained
  `mobilenet_v1_1.0_224_quant.tflite` (uint8, one scale per tensor),
  where this is timm's weights quantized per channel after training. That
  `.tflite`, converted with tf2onnx, compiles here but every convolution
  runs at fp16: its uint8 weights carry a nonzero zero point, which the
  int8 path does not take.

Artifacts: `survey/2026-12-01-mnv1/` of the main checkout (gitignored):
`build.sh`, `board_run.sh`, `score.py`, the work dir `acc/`, the
onnxruntime references in `ref/`, board logs and logits in `board/`.
