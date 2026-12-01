# int8 MatMul in our quantizer: the plan (2026-11-30)

Status: **done** (Phases 0-2 2026-11-30, Phase 3 2026-12-01:
[0](#phase-0-results-2026-11-30), [1](#phase-1-results-2026-11-30),
[2](#phase-2-results-2026-11-30), [3](#phase-3-results-2026-12-01)). Follow-up 3 of
[onnx-quantization-dx.md](onnx-quantization-dx.md): bring transformers onto
tier 1, so `compile --data-type int8 --calibration-file` quantizes a BERT the
way it already quantizes a ResNet. Today it refuses one ("calibration found
nothing to quantize"), and the only int8 route for a transformer is a model
quantized elsewhere.

## What exists

**The consumer side is done, for one specific form.** Everything the
transformer levers built (agent-docs/qdq-bert-profile.md) was tuned on one
model: BERT-base through ORT `quantize_static` with QDQ, **S8S8**,
per-channel weights, `op_types_to_quantize = [MatMul, Gemm]`. Measured on
that model (`bert_qdq_128.onnx`):

| | count |
|---|---|
| projections (constant weight): MatMul `[K, N]` / Gemm | 48 / 24 |
| attention MatMuls (both operands activations) | 24 |
| QuantizeLinear / DequantizeLinear | 192 / 288 |
| activation zero points | all INT8 |
| graph inputs | `input_ids`, `attention_mask` (int64) |

What reads that form today:

- `FuseQdqMatmul` (RocketFuseQdqConvPass.cpp) turns each projection into an
  int8 requantized 1x1 the NPU runs: all 72 at int8.
- The int8 attention dot-product path (lever 1), the `[256 x 256]` softmax
  table (lever 4), the GELU LUT pass, and the Q/K/V bias and head-split folds
  (lever 5) all key off ORT's Q/DQ placement and signed codes.

**The producer side has none of it.** `RocketQuantizePass.cpp` ports what
ORT's *QOperator* quantizer does to a CNN: **uint8** asymmetric
activations, per-channel Conv weights, the classifier Gemm as a per-tensor
`QLinearMatMul`. It never plans a MatMul. And `calibrate` feeds one float32
`.npy` per sample, so it refuses any model with two inputs or integer inputs
(`model_input`, issue 8's message).

## The approach

**Produce exactly ORT's transformer form,** the way Phase 0 of
[quantize-in-compiler-design.md](quantize-in-compiler-design.md) produced
exactly the script's CNN form: same Q/DQ placement, same scales, same
rounding, so every consumer above applies unchanged and the gate is
byte-for-byte against a model ORT quantized.

Activation types follow the op, not the model: the CNN path keeps uint8
(its ImageNet numbers were gated on it), MatMul and Gemm projections get
int8 as ORT's S8S8 transformer config writes them. A model with both (ViT:
a Conv patch embedding, then matmuls) gets both, with a boundary Q/DQ where
they meet.

## Phases

### Phase 0: plan and rewrite MatMul/Gemm in the plugin

A new option, `--quantize-matmul`, on `rocket-quantize-taps` and
`rocket-quantize` (and so on `calibrate`, `compile`, and the fingerprint).
With it, the planner also takes, in program order:

- every MatMul and Gemm with a constant 2-D weight: int8 per-channel weight
  (axis 1 of a `[K, N]` MatMul weight; ORT's Gemm convention for `transB`),
  int8 asymmetric activation in, a QuantizeLinear on the product;
- every MatMul whose two operands are activations: both quantized
  per-tensor int8;
- the bias of a Gemm, at `x_scale * w_scale[n]`, int32, with ORT's
  `_adjust_weight_scale_for_int32_bias` as the Conv path already ports it.

It writes ORT's QDQ ops, not QLinear ones. Taps: each quantized activation
input, and each product.

**Gate.** Run ORT `quantize_static` (the config above) on the same f32
model, export its calibrated ranges as a ranges file, and rewrite the f32
import with them: the result must equal ORT's QDQ import op by op
(`qdq_diff.py` from Phase 0), and the two compiled modules byte for byte.
The f32 source must be the one ORT quantized (the ORT-optimized export,
where Q/K/V are Gemms), so step one is regenerating `bert_qdq_128.onnx` from
a recorded recipe.

### Phase 0 results (2026-11-30)

**Gate passed.** Given ORT's own calibrated ranges, `rocket-quantize
matmul=true` rewrites the f32 BERT import into exactly the model ORT's
`quantize_static` writes, and the two compile to NPU modules whose outputs
are bit-identical on the board.

- **The source.** `quant_bert.py` (QDQ, per-channel, QInt8/QInt8, op types
  MatMul and Gemm, 8 seeded random token sequences at length 128), run on
  `survey/bert_base/bert_base.f32.onnx` with onnxruntime 1.29.0, writes
  `bert_qdq_128.onnx` byte for byte, so that file *is* ORT's output for our
  export, Gemms included. Rerun with
  `calibration_cache_path=` it saves the exact ranges ORT used and still
  writes the same bytes.
- **Taps.** `rocket-quantize-taps{matmul=true}` on the f32 import lists 192
  taps, as many as ORT's model has QuantizeLinear nodes: 72 MatMul outputs,
  48 + 24 MatMul activation inputs (the attention matmuls quantize both),
  24 Gemm inputs and 24 Gemm outputs.
- **Ranges.** `tools/ort_ranges.py` maps each tap to its ONNX tensor (op,
  ordinal, slot, checked against the node name) and writes ORT's cached
  min/max as a ranges file.
- **Op by op.** The rewrite with those ranges against the import of
  `bert_qdq_128.onnx`, through Phase 0's `qdq_diff.py` (hash-consed, modulo
  CSE): **identical**, 1533 distinct ops. Every Q/DQ placement, scale, zero
  point, int8 weight code (axis 1 for the MatMuls, axis 0 for the `transB`
  Gemms) and int32 bias code matches. 96 matmuls quantized, no weight scale
  raised for a bias.
- **Modules.** Both NPU builds have the same 7 members and 224 int8
  requantized dispatches. `module.fb` (build record), `_const_0.bin` (same
  size; the weights are named differently, ORT's initializer names against
  `rocket_quantize_matmulN_*`) and the CPU ELF differ in bytes. On the board
  (orangepi, the P14 runtime), three token sets -- the importer's sample, a
  seeded draw from the calibration range, and one with the last 40 positions
  masked -- give **bit-identical outputs** from the two modules.
- **No CNN change.** Every fingerprint and options key without `matmul` is
  what it was; the 88 plugin lit tests pass (the new
  `rocket_quantize_matmul.mlir` among them); the CI int8 gate
  (`tools/check_int8_one_command.sh`) passes; and an mnv2 int8 module built
  with main's library and with this one differs only in `module.fb` (the
  build record's library hash), every executable and the constants
  byte-identical.
- **Precision.** `audit --quantize-ranges ... --quantize-matmul
  --strict-precision` on the BERT import: 72 candidates asked for int8, 72
  at int8 (the projections; the 24 attention matmuls are not planner
  candidates).

**What landed.**

- `QuantizeOptions::matmul` / `--iree-rocket-quantize-matmul` /
  `rocket-quantize{matmul=true}`; `--quantize-matmul` on `compile`, `audit`
  and `calibrate`. In the options key and the tap list only when on.
- Activation parameters carry a signedness: int8 (zero point
  `round(-128 - rmin / scale)`) for anything `--quantize-matmul` creates,
  uint8 as before for convolutions. A tensor wanted both ways is reported
  float rather than given two Q/DQ pairs.
- ORT's QDQ rewiring for int8 tensors: one QuantizeLinear and one
  DequantizeLinear per tensor, and every reader, float ones included, reads
  that DequantizeLinear (`_add_qdq_pair_for_activation`).
- `QdqWeighted` (MatMul `[K, N]` per channel on axis 1; Gemm on axis 0 with
  `transB`; a Gemm bias int32 at `x_scale * w_scale[n]` with the
  weight-scale raise) and `QdqActivations` (a MatMul of two activations).
  Nothing folds into their results.
- `precision.rs`: with `--quantize-matmul`, our quantizer asks for int8 on
  MatMul and Gemm nodes too.
- **A fix the lit test found:** a QuantizeLinear of a *function argument*
  was inserted at the top of the block, ahead of the scale constants it
  reads. The CNN path only ever quantized one argument, which happened to
  land after them; a second one failed verification. Constants are now made
  first and an argument's QuantizeLinear goes after them (the same order as
  before for one argument).

**Not yet.** `calibrate` still feeds one float32 `.npy` per sample, so a
BERT can only be quantized from ranges made elsewhere (Phase 1);
`--quantize-matmul` with `--place` int8 sections reports the matmuls float.

### Phase 1: calibrate models with several or integer inputs

- A calibration sample becomes an `.npz` holding one array per graph input,
  by name; `.npy` stays for single-input models. int64 inputs are fed as
  int64.
- `quantize_prepare.py` gains a text mode: a file of sentences, a Hugging
  Face tokenizer name, a sequence length, and it writes the `.npz` files
  (and `calibration.json`, source `text: <tokenizer>`).

**Gate.** `calibrate`'s ranges equal ORT `MinMaxCalibrater`'s on the same
samples (as Phase 1 of the CNN work did, at one thread).

### Phase 1 results (2026-11-30)

**Gate passed.** `calibrate --quantize-matmul --intra-op-threads 0` on the
f32 BERT import, fed the same 8 token sequences `quant_bert.py` calibrated
on (one `.npz` each), writes **all 192 tap ranges equal** to ORT's own
calibration cache, min and max, same fingerprint, in 2.6 s.

**And the one-command build.** `compile --data-type int8 --quantize-matmul
--calibration-file <those .npz> --calibration-threads 0` gives an NPU module
whose members are byte-identical to the Phase 0 module built from ORT's
ranges, apart from `module.fb` (the build record, which hashes the ranges
file's provenance too); that module's board outputs were bit-identical to
ORT's own QDQ BERT. So the one-command int8 BERT *is* ORT's, given the same
calibration samples. That is most of Phase 2's gate; its latency and
accuracy rows are still to run.

**What landed.**

- Calibration feeds every runtime input of the model, in graph order
  (`model_inputs`; `ort::Session::run_f32` takes a list). An fp16 input
  anywhere is still refused.
- A sample is an `.npy` (single-input model, as before) or an `.npz` from
  `numpy.savez` with one array per input, by name; arrays no input names
  (a tokenizer's `token_type_ids`) are ignored; each array may be a stack,
  and every input's must hold as many samples. `npy::parse_npz` reads the
  zip itself, from the central directory (numpy's local headers carry
  zip64 placeholders), stored entries only: `savez_compressed` is refused
  with the fix. Directories expand to `.npy` and `.npz`.
- `quantize_prepare.py --calibration-text FILE --tokenizer NAME
  --sequence-length N --calibration-out DIR` writes one `.npz` per line
  (`calibration.json` source `text: <tokenizer>`). It refuses a tokenizer
  of under 1000 tokens: with only the model in the Hugging Face cache and
  `HF_HUB_OFFLINE` set, transformers 5 builds a 5-token BertTokenizer that
  maps every word to [UNK], silently.
- The "nothing to quantize" error points a transformer at
  `--quantize-matmul`.

### Phase 2: the one-command build on BERT

`compile --data-type int8 --quantize-matmul --calibration-file <npz dir>` on
the f32 BERT import.

**Gate.**
- Byte-identical to the ORT-QDQ import's build when given the same ranges.
- Board, sequence length 128: latency within noise of the ORT-QDQ build's
  ~48 ms; cosine against ORT's own QDQ model's output at the ~0.99 the ORT
  builds sit at, and against f32.
- `audit --strict-precision`: every projection at int8 (the attention
  matmuls are not planner candidates; they run on the CPU int8 path).

### Phase 2 results (2026-11-30)

**Board, nightly compiler and runtime** (2026-12-01: run 46549009126 at
`9f82e7a`, which includes #215; its `rocket-compiler` and the board's
`libiree-rocket-runtime314` `.deb` from the same run). orangepi, NPU at
**1 GHz** (devfreq, governor `performance`), CPU governor `performance`,
NPU IRQs on cpu6. BERT-base at 128, `iree-rocket-benchmark-module`, three
interleaved rounds of 6 repetitions, medians:

| arm | ms |
|---|---|
| one command (`--data-type int8 --quantize-matmul --calibration-file`) | 51.7-52.0 |
| ORT's `bert_qdq_128.onnx`, same compiler | 51.0-51.4 |
| f32 import (fp16 on the NPU) | 95.2-96.1 |
| `bq_static.mlir` (#215's own QDQ BERT import), same compiler | **37.9-38.4** |

The one-command module's output is bit-identical to ORT's build's on all
three token sets (the P14 lever-6 runtime, a day older, gave the same
51 ms).

**The registry export misses the BERT levers.** `tools/export_onnx.py
bert_base` constant-folds with onnxruntime, whose `MatMulAddFusion` turns
FFN up and FFN down into `Reshape -> Gemm (bias inside) -> Reshape`: 24 of
the 96 projections. #215's `FoldGeluEpilogue` matches `MatMul -> Add(bias)
-> GELU`, so on this export FFN up's GELU stays on the CPU (no
`rocket_dynamic_int8_requant_gelu_executable` in the module) and FFN up and
FFN down are not chained on the NPU. `bq_static.mlir` comes from a
different export (MatMul + Add throughout, a symbolic sequence length
pinned), which is what every P14 lever was measured on: there the same
nightly builds the GELU executable and runs in 38 ms. The ~14 ms gap is
more than lever 2b's 8 ms, so other folds likely key on the MatMul + Add
form too. Either the export should stop fusing (no `MatMulAddFusion`) or
the folds should read the Gemm form; the second also covers ORT-optimized
models from elsewhere.

**Fixed (2026-12-01): `FoldGemmGeluEpilogue`** (rocket-fuse-qdq-conv's
first greedy run, beside `FoldGeluEpilogue`). In the Gemm spelling
`quantize_static` quantizes the bias as the Gemm's int32 input, so the
chain is `Q2(collapse(GELU(expand(DQ1(Q1(matmul + DQ(bq)))))))`; the fold
rebuilds the five GELU ops at rank 2 on `matmul + DQ(bq)` and drops `Q1`, the
same arithmetic change as `FoldGeluEpilogue`. That is `FuseQdqMatmul`'s
rank-2 `Q(GELU(matmul + DQ(bias)))`, which it already put on the
requantized GELU executable. Offload-only, as the MatMul spelling's fold is.
The GELU fold was the whole gap: nothing else needed the Gemm form.

| BERT-base at 128, NPU 1 GHz, nightly runtime 9f82e7a | ms |
|---|---|
| one command, before | 51.4-51.7 |
| **one command, with the fold** | **38.2-38.3** |
| ORT's QDQ of the registry export, with the fold | 37.6-38.1 |
| `bq_static.mlir` | 37.7-38.0 |

The one-command and ORT-QDQ modules give bit-identical outputs on three
token sets; `bq_static` (the MatMul spelling) builds the same module as
before apart from the library hash in `module.fb`. SST-2 with the fold:
91.74% (91.86% without it, one sentence; ORT's int8 91.63%). Lit: two
`rocket_fuse_qdq_conv.mlir` cases, the Gemm spelling with and without the
NPU, the first failing against the previous library.

1 GHz against 600 MHz on `bq_static`: 38 ms against #215's 40.0 ms. BERT at
128 is mostly CPU time and driver host time
(agent-docs/qdq-bert-profile.md), so the clock moves it little.

**Accuracy: SST-2.** `tools/accuracy_gate/sst2_gate.py` scores
`textattack/bert-base-uncased-SST-2` (`tools/export_onnx.py
bert_base_sst2`: the encoder, pooler and classifier, logits out) on SST-2's
872 validation sentences, calibrated on the first 500 training sentences
(`quantize_prepare.py --calibration-text`, no validation sentence among
them):

| arm | top-1 | agrees with f32 |
|---|---|---|
| f32, onnxruntime | 92.43% | -- |
| fp16, NPU | 92.43% | 100% |
| int8, ORT `quantize_static` (CPU) | 91.63% (-0.80 pp) | 97.82% |
| **int8, one command, NPU** | **91.86% (-0.57 pp)** | 97.82% |

Our ranges on those 500 sentences equal ORT's calibration cache on all 196
taps (the pooler and classifier Gemms add four to the encoder's 192), and
the compile's `--strict-precision` passes with 74/74 candidates at int8. The
NPU int8 and ORT's CPU int8 agree on 98.2% of predictions: the same
quantized model, different integer kernels. The int8 cost is in line with
per-tensor-activation int8 on the CNNs (accuracy-gate-imagenet.md).

### Phase 3: the default

Whether `--data-type int8` should turn `--quantize-matmul` on by itself.

### Phase 3 results (2026-12-01)

**Speed** (orangepi, NPU 1 GHz, synthetic calibration, medians of three
interleaved rounds). Both registry exports put their projections in Gemms
(ViT: 49 Gemms and 24 activation x activation MatMuls; ConvNeXt-tiny: 37
Gemms, no MatMul):

| model | fp16 | int8 today | int8 + `--quantize-matmul` |
|---|---|---|---|
| ViT-B/16 | 163-166 ms | 169-172 ms | **80.6-80.8 ms** |
| ConvNeXt-tiny | 83.8-84.5 ms | 84.5-86.0 ms | **69.2-70.0 ms** |

Without it, `--data-type int8` is *slower* than fp16 on both: their
convolutions quantize and leave the NPU (ViT's 16x16 stride-16 patch
embedding and ConvNeXt's 7x7 depthwise convs are refused at int8; they
were fp16 NPU candidates), while the matmuls stay fp16.

**Accuracy**: ImageNet validation, 2000 images with each model's own
transform and the ImageNet gate's 500 calibration images
(`accuracy_gate.py prepare --weights ...`), `eval_classifier` on the
board:

| model | f32 ORT | fp16 NPU | int8 today | int8 + `--quantize-matmul` |
|---|---|---|---|---|
| ViT-B/16 top-1 / top-5 | 80.80 / 95.45 | 80.70 / 95.45 | 80.70 / 95.30 | **80.60 / 95.00** |
| ConvNeXt-tiny top-1 / top-5 | 82.30 / 95.95 | 82.30 / 95.95 | 82.35 / 95.90 | **82.15 / 95.65** |

`--quantize-matmul` costs 0.20 and 0.15 points of top-1 (sampling noise at
2000 images is about +-0.9), with SST-2 BERT's -0.57 from Phase 2.

**The rule** (`quantize::settle_matmul`): under `--data-type int8
--calibration-file`, `--quantize-matmul` is on when the import has any
`onnx.MatMul` or more than one `onnx.Gemm`, so a transformer or a CNN with
MLP blocks, and not a CNN whose one Gemm is its classifier: ResNet50,
MobileNetV2 and the ImageNet gate's numbers do not move. With
`--quantize-ranges` it follows the file's recorded `matmul` option (the
fingerprint would refuse anything else). `--quantize-matmul` and the new
`--no-quantize-matmul` override; the compile says when it turns it on.

### Convolutions int8 refused that fp16 accepts (2026-11-30)

Two kinds, from the int8 compile's placement report:

- **Patchify convolutions** (kernel == stride, unpadded): ViT's 16x16 s16
  patch embedding, ConvNeXt's 4x4 s4 stem and its three 2x2 s2
  downsamples. `rocket-patchify-conv-to-matmul` turned them into matmuls,
  which fp16 claims and int8 has no matcher for (the int8 path claims
  projections as 1x1 convolutions). **Fixed**: an int8 patchify conv now
  becomes the same space-to-depth and a 1x1 convolution over
  `[N, OH, OW, kh*kw*C]`, which the requantized 1x1 matchers take. ViT
  int8 places 1 more dense conv (and all 50 sites under
  `--quantize-matmul`), ConvNeXt 4.
- **ConvNeXt's 18 depthwise 7x7 stride-1 convolutions**: admission has
  characterized int8 depthwise only at kernels 1 and 3
  (`rocket_core::admission`); fp16 7x7 is admitted on
  `depthwise_7x7_convnext_probe`. The int8 twin
  (`depthwise_7x7_int8_probe_hw`, 2026-12-01) splits by form: the
  **requantized** 7x7 (and 5x5) is bit-exact at all four stages, but the
  **accumulator** form -- the one ConvNeXt's convs take, i8 into i32 with
  the dequantize and LayerNorm after it on the CPU -- fails at 5x5 and 7x7
  (most of the output never written) while 3x3 through the same probe is
  exact. Not admitted. Debugged on the board (the probe's doc has the
  full sweep): at 7x7 every task writes only its first 16 output pixels
  whenever the DPU output is wider than int8 -- int16, fp16, int32 and fp32
  alike, values correct -- and no CBUF split, feature-grain count, output
  geometry, bypass or settle time moves it. No setting tried gets an int32
  accumulator out of int8 depthwise above 3x3. The quantizer already
  gives every conv a calibrated output Q (a requant epilogue follows the
  i32 conv), so the requantized form only needed claiming: a 7x7 twin of
  the 3x3 requant depthwise matcher and an `Int8Requant` 7x7 stride-1
  admission entry to 768 channels. All 18 now run on the NPU (CPU
  candidates 18 -> 0). Board, 1 GHz, 2000 images, three interleaved
  rounds:

  | arm | patchify only | + 7x7 depthwise | top-1 / top-5 |
  |---|---|---|---|
  | int8 | 71.5-73.6 ms | 74.3-75.1 ms | 82.15 / 95.95 -> 82.50 / 95.80 |
  | int8 + matmul | 56.3-59.5 ms | 57.5-58.5 ms | 82.10 / 95.80 -> 81.65 / 95.80 |

  Accurate, but no faster: the pad 3 (filled with the input zero point)
  that fused into the CPU conv is now a CPU dispatch of its own in front
  of each NPU one.

  **Pad-3 fold.** `rocket-fold-conv-pad` now marks a 7x7 stride-1 NHWC
  depthwise at pad 3 at *any* int8 fill, and a new pad-3 target takes the
  fill as a runtime `input_zero_point` push constant (every ConvNeXt layer
  has its own; the pad1 targets bake -128). A DAG template can pin a pad
  region's constant but not bind it, so the matcher leaves the pad out of
  its template and the action reads the source and the fill off the pad.
  The CNA pad is exact on the board at fills -2, 37, -128 and 0
  (`depthwise_7x7_int8_probe_hw`, `ROCKET_DW_PAD=3`), and ConvNeXt's logits
  are bit-identical with and without the fold. CPU dispatch sites 130 ->
  115.

  | arm | depthwise on CPU | NPU, CPU pad | NPU + pad fold |
  |---|---|---|---|
  | int8 | 72.6-73.8 ms | 74.5-74.6 ms | 72.7-73.4 ms |
  | int8 + matmul | 55.9-56.0 ms | 57.5-58.3 ms | 54.8-56.1 ms |

  So the 18 depthwise convs break even on the NPU: on four A76 cores the
  CPU's 7x7 depthwise was already about as cheap as an NPU dispatch plus
  its layout traffic. What is left between them is the CPU LayerNorm each
  feeds, which keeps every depthwise edge from chaining NPU-to-NPU.

Board, NPU 1 GHz, real calibration, 2000 ImageNet images, medians of three
interleaved rounds:

| model | arm | before | after | top-1 / top-5 before | after |
|---|---|---|---|---|---|
| ViT-B/16 | int8 | 171-172 ms | **162-163 ms** | 80.70 / 95.30 | 80.70 / 95.30 |
| ViT-B/16 | int8 + matmul | 78.5-82.6 ms | **72.1-73.1 ms** | 80.60 / 95.00 | 81.00 / 95.05 |
| ConvNeXt-tiny | int8 | 83.2-83.8 ms | **71.9-72.5 ms** | 82.35 / 95.90 | 82.15 / 95.95 |
| ConvNeXt-tiny | int8 + matmul | 67.3-68.7 ms | **56.0-56.6 ms** | 82.15 / 95.65 | 82.10 / 95.80 |

Accuracy moves within the +-0.9 sampling noise. `--data-type int8` (which
now means int8 + matmul for both) is 2.3x fp16 on ViT and 1.5x on ConvNeXt.

## Open questions

- **The flag.** Settled in Phase 3: on by default for a model with more
  matmuls than a classifier.
- **The f32 source.** Our `export_onnx.py bert_base` export (MatMul + Add
  bias, no Gemms) is not what ORT quantized. Phase 0 gates against ORT on
  ORT's own preprocessed source; whether our plain export reaches the same
  consumer forms (bias after the output Q/DQ, the head split) is checked in
  Phase 2, not assumed.
- **Activation matmuls on other models.** Settled for ViT (2026-12-01,
  below): `--data-type int8`'s default, int8 attention on the CPU, is the
  fastest placement at no accuracy cost. The premise here was wrong: ViT's
  attention is a 12-head `linalg.batch_matmul` that no matcher claims, so
  it runs on the CPU at fp16 too; only `--batch-matmul` (C15) moves it to
  the NPU.

### ViT int8 attention placement (2026-12-01)

ViT-B/16's 24 attention matmuls (QK^T and P.V, `self_attention/MatMul_1`
and `MatMul_2`) are activation x activation `batch_matmul`s. Every build
leaves them on the CPU (`uncovered: 24`, "no matcher reads
linalg.batch_matmul"), fp16 included. Three placements, same calibration,
main at be68129:

- **A**, `--data-type int8` (the default): attention int8, on IREE's sdot
  ukernel (`--int8-data-tiling attention`).
- **B**, plus `--quantize-exclude` on the 24: attention float on the CPU.
  Fewer CPU dispatches (175 against 259: no Q/DQ glue around them).
- **C**, B plus `--batch-matmul`: attention split per head onto the NPU at
  fp16. 338 NPU sites, 1015 CPU dispatch sites (the slicing glue).

orangepi, NPU 1 GHz, rounds 2 and 3 of three interleaved (round 1 is
warm-up), 2000 ImageNet images:

| arm | time | top-1 / top-5 | agree f32 |
|---|---|---|---|
| A: int8 attention, CPU | **71.0-71.2 ms** | 81.00 / 95.05 | 95.00% |
| B: float attention, CPU | 85.1-87.8 ms | 80.55 / 95.25 | 94.55% |
| C: float attention, NPU | 147-150 ms | -- | -- |
| fp16 build (reference) | 161-162 ms | 80.70 / 95.45 | -- |

The default stays. int8 attention is 14-17 ms faster than float on the
same cores, and no less accurate (A's logits are byte-identical to the
pre-#233 int8 build). Putting attention on the NPU still loses, as C15
found at fp16: `[197, 64] x [64, 197]` per head is a poor shape for the
array, and the activation right-hand operand can never hit the weight
cache. CLIP's attention has the same form and is unmeasured.

## Size

Phase 0 is the bulk: planner and rewrite for two op shapes in
RocketQuantizePass.cpp, a ranges exporter for ORT's run, and a scratch
`libIREECompiler` relink per iteration (~75 s; agent-docs memory). Phases 1
and 2 are driver and Python work like issues 1-8 of compile-issues.md.
