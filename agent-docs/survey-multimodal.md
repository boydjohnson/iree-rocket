# Multimodal survey pilot (2026-11-29)

One model per modality the survey had not covered, chosen for ops the original
ten models lack. The point of a survey is the histogram of *why* candidates
stayed on the CPU, not the speedup ratio, so the pick was by op diversity.
This is the pilot: it says which of the longer list in each family is worth the
bring-up cost.

Built at main `ef75796` (main has moved on since; nothing here was re-run) from the nightly artifacts of run 46295465148 (compiler
`iree-compile-x86_64`, runtime `iree-runtime-aarch64`), run on orangepi (7.3.6,
patched rocket.ko, NPU 600 MHz, governor `performance`, NPU IRQs on cpu6). Every
arm's argmax equals the f32 ONNX Runtime oracle's, and there were no NPU
timeouts. The artifacts are in the gitignored `survey/2026-11-29-multimodal-pilot/`.

## Results

| model | modality | NPU sites | CPU sites | NPU 4xA76 ms | CPU 4xA76 ms | x | NPU 8c | CPU 8c | x |
|---|---|---|---|---|---|---|---|---|---|
| bge_small (f32 import) | text embedder, 12 layers, hidden 384, 128 tokens | 72 | 137 | 51.5 | 171 | 3.32 | 50.2 | 273 | 5.44 |
| whisper_tiny_encoder fp16 | audio, 80x3000 mel in | 24 | 65 | 616 | 829 | 1.35 | 644 | 754 | 1.17 |
| segformer_b0 fp16 | vision, 512x512 semantic segmentation | 62 | 196 | 432 | 600 | 1.39 | 481 | 754 | 1.57 |
| smollm2_360m fp16 | LLM, prefill of 128 tokens | 224 | 771 | 1933 | 4609 | 2.38 | 1608 | 3998 | 2.49 |

Single run each, 3-5 benchmark repetitions with the cold sample discarded.
SmolLM2 waited on another session's `iree-benchmark-module` before one of its
commands (the harness serializes on an idle board); the numbers above are from
runs it started on an idle board, but they have not been repeated.

Max |err| against the f32 oracle, NPU arm / CPU arm: bge_small 0.0042 / 0.0000078
(reference sd 0.47), whisper 0.30 / 0.76 (sd 1.38), segformer 0.091 / 0.091
(sd 3.0), smollm2 0.157 / 0.020 (sd 2.5). Whisper's CPU arm only *looks* less
accurate: both arms' worst element is the same ill-conditioned one, whose fp16
error moves between 0.015 and 0.57 when the input moves by one f16 ulp, and
their mean |err| is the same (0.00182 / 0.00181). See C18 in
[issues-resolved.md](issues-resolved.md).

## What stayed on the CPU, and why

`model_survey.py summarize` over the four models: **15 declined candidates, all
in SegFormer or SmolLM2**; bge_small and Whisper declined none.

| count | reason | where |
|---|---|---|
| 13 | `unvalidated_configuration`: M past the 4096 matmul row ceiling (`CNA_DATA_SIZE0.datain_width` is 11 bits) | SegFormer stage 1 and decode head (M = 128x128 = 16384) |
| 1 | `unvalidated_configuration`: 7x7 stride-4 stem, "automatic planning above 3x3 currently has capture backing only at stride 1" | SegFormer overlap patch embedding |
| 1 | `unvalidated_configuration`: output channels must be 1..=4096 | SmolLM2's 49152-wide `lm_head` |

Op kinds by site (NPU / CPU):

| model | on NPU | left on CPU |
|---|---|---|
| bge_small | matmul 72 | reduction 74, elementwise 38, batch_matmul 24, broadcast 1 |
| whisper_tiny_encoder | matmul 24 | reduction 26, elementwise 16, elementwise_transpose 9, batch_matmul 8, transpose 4, **conv 2** |
| segformer_b0 | matmul 49, depthwise 8, conv2d 5 | reduction 76, elementwise 46, elementwise_transpose 30, **matmul 13**, slow_memcpy 12, batch_matmul 12, broadcast 4, transpose 2, **conv 1** |
| smollm2_360m | matmul 224 | elementwise 256, reduction 129, **slow_memcpy 128**, broadcast 65, transpose 64, elementwise_transpose 64, batch_matmul 64, **matmul 1** |

## Findings

Findings 1, 2 and 3 are tracked as open issues in [ISSUES.md](../ISSUES.md):
P12 (Conv1d), P11 (the M and N ceilings) and P13 (SmolLM2 against Qwen3). The
Whisper CPU-arm error was C18, closed as not a defect.

1. **Whisper's two `Conv1d`s are not candidates at all.** The report counts 24
   candidates, which is exactly the 4 layers x 6 projections; the stem convs
   (`onnx.Conv` over rank-3, lowered to `linalg.conv_1d_nwc_wcf` as
   `conv_3000x384x3x80` and `conv_1500x384x3x384`) never reach a matcher, so
   they do not appear in the decline histogram either. A placement report that
   only counts candidates cannot show a gap like this; it was found by
   comparing the candidate count against the op census. They are about 0.94 G
   MAC of roughly 18 G for the encoder (the rest is projections and attention), so the
   headroom is small here, but
   every audio model that opens with Conv1d (wav2vec2's seven, with kernels up to
   10 and strides up to 5) has far more of its work in them. This is the
   `shape` class: closing it is compiler work (lower rank-3 conv through the
   H=1 2-D path), not a hardware question. **Fixed by ISSUES.md P12**
   (2026-11-29, branch `claude/p12-conv1d-lowering-e85554`): 26 NPU sites, NPU
   arm 625 -> 592 ms, max|err| 0.30 -> 0.096. The report now lists every
   contraction that was not a candidate.
2. **SegFormer's M ceiling is the largest declined class.** 13 matmuls at M =
   16384 stay on the CPU. A tiled-M plan (4 x 4096) would claim them if the
   ceiling is only the 11-bit register; per the repository's rule that a limit is
   policy until `find_structural_limits` says otherwise, that has to be established with `find_structural_limits` before building it.
   The stride-4 7x7 stem is a second, separate limit.
3. **SmolLM2 prefill is slower on the NPU (1.93 s) than Qwen3-0.6B (1.32 s)**,
   despite 40% fewer parameters. This is not explained. The differences that
   could matter: this export uses eager attention, which leaves 64
   `batch_matmul` and 32 softmax as separate CPU dispatches, where Qwen3's ran
   through the decomposed `iree_linalg_ext.attention` path; 128 `slow_memcpy`
   sites (4 per layer, probably the grouped-query head expansion); and the
   49152-wide `lm_head` (about 6 G MAC at M=128) running on the CPU. None of
   these was isolated. The NPU arm is 2.4x the CPU arm, and the CPU arm is
   itself 4.6 s against Qwen3's 10.3 s, so the two models are not on the same
   export path and the comparison above is suggestive only.
4. **bge_small adds almost nothing over bert_base.** Same 72 matmul sites, same
   op histogram, as expected for the same architecture at hidden 384. The ratio
   fell from 11.7x to 3.3x only because the NPU work per dispatch shrank while
   the per-dispatch cost stayed flat.
   More BERT-family text models are not worth bringing up.
5. **Bring-up was cheap.** All four exported with the existing harness and
   imported with no importer or torch-mlir failure. The two traps were
   export-side: a bf16 checkpoint loads as bf16 whatever the requested precision
   (the "f32" export of SmolLM2 came out as a bf16 graph until `dtype=float32`
   was passed), and transformers' packed-sequence check uses `torch.diff`, which
   the legacy ONNX exporter cannot export. `bge_small` also hits the BERT
   mixed-dtype LayerNormalization trap, so it is an f32 import only
   (`bert_encoder_recipe` documents it).

## Not done

Open: P11, P12 and P13 in [ISSUES.md](../ISSUES.md) carry the next steps
for the items below that are about the stack rather than about the survey.

- No Whisper decoder (cross-attention), no decode step for SmolLM2, no Llama-3.2-1B
  (gated, and a 1B fp16 export is past the 2 GB protobuf limit this exporter
  writes), no int8 arms.
- Single runs; the SmolLM2 and Whisper numbers want a paired repeat before being
  quoted as ratios.
- The Whisper CPU arm's larger max error was investigated later (C18): one
  element's fp16 noise, not the arm.

## Reproducing

```sh
tools/model_survey.py run --model whisper_tiny_encoder --work-root survey/X \
    --board orangepi
```

Recipes added to `tools/export_onnx.py`: `bge_small`, `whisper_tiny_encoder`,
`smollm2_360m`, `segformer_b0`. `bge_small` runs with `--precision f32`.
