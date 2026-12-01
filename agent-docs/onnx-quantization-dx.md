# ONNX models and quantization: what a user can expect (2026-11-30)

Status: **proposal.** This note sets the contract between rocket-compiler
and someone arriving with an ONNX model: which input forms are supported,
how well, and what each promises about correctness, accuracy and speed. It
records what is true at `ace9029` and names the work that each promise still
needs. The mechanics live elsewhere:
[onnx-to-numbers.md](onnx-to-numbers.md) is the recipe,
[quantize-in-compiler-design.md](quantize-in-compiler-design.md) is how the
quantizer works, [quantization-byo-measured.md](quantization-byo-measured.md)
and [accuracy-gate-imagenet.md](accuracy-gate-imagenet.md) are the evidence.

## The principle

There are two ways in, and they are supported differently.

1. **Float ONNX in, rocket-compiler quantizes.** An f32 (or fp16) ONNX file
   and calibration data are the canonical input. We choose the precision,
   calibrate, quantize, and lay the result out the way the NPU wants it.
   This is the supported path. Its accuracy is gated and its speed is the
   number we publish.
2. **Bring your own quantized ONNX (BYO).** A model someone else already
   quantized. We compile it as given. It is always correct. Its speed is
   best-effort, and its accuracy belongs to whoever quantized it.

Our own path is faster because the quantizer knows the hardware's rules and
writes exactly the form the compiler's matchers claim: symmetric int8
codes, per-channel scales the BS multiplier and shift lanes can carry,
Relu/Clip(0, 6) and padding folded into the conv, signed residual adds,
which ops to leave float. A third-party quantizer makes those choices
without knowing any of that, and every choice that misses a matcher costs a
dequantize, an fp16 op or a CPU fallback.

Between the two sits a third path, proposed below: a BYO model's **scales**
reused as our calibration, so a user keeps their accuracy work and gets the
first path's layout.

## Tier 1: float ONNX, our quantization

### Contract

- **Correct:** the module matches the CPU arm compiled from the same
  quantized import (`--no-offload`). NPU ops are gated bit-exactly against
  it wherever the hardware is exact (atol = rtol = 0).
- **Accurate:** every precision on this path has a measured accuracy cost
  against the f32 model, published for the reference models, so a user can
  choose before running anything.
- **Fast:** this is the configuration the survey numbers describe.
- **Reproducible:** `calibrate` is deterministic on one intra-op thread, the
  ranges file carries a fingerprint of its tap list, and a mismatched
  compile is refused.

### Which data types

The hardware layer runs int4, int8, int16, fp16, bf16, tf32 and fp16 with
an fp32 result ([conv datatype menu](../iree-rocket-hal/src/rocket/conv.rs)).
Only fp16 and int8 are reachable from `rocket-compiler` today. A data type
joins tier 1 only when it has **all three** of:

1. a compiler path from a float model to that precision on the NPU,
2. an accuracy gate against the f32 model (as
   [accuracy-gate-imagenet.md](accuracy-gate-imagenet.md) does for int8),
3. a whole-model run on the board, bit-exact against its CPU arm.

Until then a type is "hardware-validated" and is not advertised to users.

| Type | Today | Worth adding? |
|---|---|---|
| **fp16** | Tier 1. The default for a float model. A conversion, not a quantization: no calibration. Costs 0.04-0.06pp top-1. | Done. |
| **int8** | Tier 1. `compile --data-type int8 --calibration-file`. Per-channel default: -0.35..-0.64pp R50, -0.09..-0.25pp mnv2. Convs, max pool, residual add, classifier Gemm; with `--quantize-matmul`, MatMul and Gemm as ORT writes them for a transformer: SST-2 BERT -0.57pp, ViT-B/16 -0.20pp, ConvNeXt -0.15pp ([int8-matmul-plan.md](int8-matmul-plan.md)). | Done. `--quantize-matmul` is on by default for a model with more matmuls than a classifier. |
| **bf16** | Hardware-validated (dense and depthwise to C=512). No compiler path. | **Next.** Same speed class as fp16 without fp16's overflow (the C14 LayerNorm case). A conversion, so no calibration. Matters most for transformers and LLMs. |
| **int16** | Hardware-validated, with a usable int16 output. | Yes, as **mixed precision**: int8 for most of the model, int16 for the layers that lose the most. `--place` sections already scope a precision to a set of nodes. Needs per-layer sensitivity to pick the layers. |
| **tf32** | Hardware-validated (caps 1024/1792). | Maybe. It is the "don't quantize" option: near-f32 accuracy and some NPU speedup. A conversion, so cheap to offer once the fp32 result path is in the compiler. |
| **int4** | Hardware-validated. | **No, for now.** Both operands are int4, activations included. That is not weight-only int4, which is what LLM users mean by int4. List it as unsupported until a model shows it helps. |

### Calibration data

Calibration data comes from the user: a few hundred samples from the
training distribution, not from the evaluation set, one `.npy` per sample
(`tools/quantize_prepare.py` writes them). `--synthetic-calibration N`
stays, for bring-up only. Done (compile-issues.md issue 7): the
calibration directory carries a `calibration.json` manifest, the ranges
file records `calibration_source`, and `compile` and `audit` warn on any
build whose ranges came from random inputs.

## Tier 2: bring your own quantized ONNX

### Contract

- **Correct, always.** A BYO model compiles and gives the answer its own
  graph computes. Where the compiler can't claim an op at the precision it
  arrived in, the op is dequantized and runs at fp16 on the NPU or in f32 on
  the CPU. It is never refused for being quantized in an unexpected way.
- **Accuracy is the user's.** We don't own their calibration, so we gate
  only that our output matches their model's (`import_onnx.py`'s oracle
  comes from the rewritten model, which moves ORT's own output by 0.04-0.10
  on logits, from float vs fixed-point rounding in the rewrite).
- **Speed is best-effort.** Fast when the graph matches what our matchers
  claim, slower when it doesn't, and the report says which (below).

### What "best-effort" means today

| Source | Result |
|---|---|
| ORT `quantize_static`, QDQ, S8S8, per-tensor or per-channel | Fully int8. R50 ~16.5 ms, mnv2 ~8.3 ms. |
| ORT `quantize_static`, QOperator | Rewritten to QDQ on import (`tools/qoperator_expand.py`). Bit-identical NPU output to the QDQ build. |
| ORT QDQ transformer (BERT) | MatMuls at int8, GELU in FFN up's DPU pass (QDQ BERT 40.0 ms). The only int8 route for transformers today. |
| Other quantizers: NNCF, Brevitas, AIMET, TFLite conversions | **Untested.** Expect more fallback: they place Q/DQ differently from ORT, and our matchers are tuned to ORT's shapes. |
| Weight-only LLM formats (`MatMulNBits`, GPTQ, AWQ) | **Unsupported.** Proposed: dequantize to fp16 at import with a warning, rather than fail. |
| Types the NPU lacks (uint4 weights, fp8, per-group scales) | Same as above: dequantize, warn. |

The rule for a new BYO form: rewrite it to ORT's QDQ shape at import
(add a handler to `qoperator_expand.py`, as #132 did), not a new matcher.
Every matcher then serves both tiers.

## Seeing the precision each op ran at

The worst BYO outcome is not slowness, it is slowness nobody can see. The
accuracy gate found one: a per-channel QOperator model verified, compiled
and ran, with every conv at fp16, because torch-mlir dequantizes a
per-channel `QLinearConv`. The site counts looked normal.

**Done (2026-11-30, `rocket-compiler/src/precision.rs`).** The driver
works out which candidates the model asked to run at int8, from the ONNX
graph it already reads and the `rocket-quantize` pass's record, with no
plugin change:

- an integer ONNX op (`QLinearConv`, `QLinearMatMul`, `ConvInteger`,
  `MatMulInteger`, `QGemm`);
- a candidate whose activation is a `DequantizeLinear` result, through up to
  four value-preserving ops (`Pad`, `Reshape`, ...): a QDQ model, or a
  QOperator one the importer rewrote to QDQ;
- with `--quantize-ranges`, every node our quantizer quantized: the pass's
  per-node verdicts with int8 sections, else every named Conv (and the
  classifier Gemm with `--quantize-classifier`) it did not report float.

It runs at int8 when the planner's rung starts with `int8`. The audit prints
`Precision: N candidate(s) asked for int8; M run at int8, K do not`, one
line per downgrade with the planner's status and detail, and a line under
each downgraded candidate; `--report-json` adds `requested_precision`;
`--strict-precision` fails `compile` or `audit` on any downgrade. Matching
is by ONNX node name, or by file position for an import with none.

Measured on the accuracy gate's imports: ORT QDQ ResNet50 (per-tensor and
per-channel) 54/54 at int8, ORT QDQ MobileNetV2 53/53, our quantizer 53/53,
and the stale per-channel QOperator imports that silently ran at fp16 --
the case that motivated this -- 53/53 and 52/52 downgrades, failed by
`--strict-precision`. Without the flag a module is byte-identical to one
built before.

What it does not do yet: say *why* a downgrade happened beyond the
planner's own status (e.g. `per-channel QLinearConv dequantized at
import`); that would need the import or the matchers to record it. Our
quantizer's requests need an import with node names.

Same pattern as `--strict-offload`: correct and permissive by default,
strict on request.

## Tier 1.5: reuse a BYO model's scales

A user who quantized their own model has usually done the accuracy work:
chosen the calibration set, maybe fine-tuned with fake quantization (QAT).
Throwing that away to re-calibrate loses it. Compiling the model as given
loses our layout.

Proposed: `rocket-compiler calibrate --from-quantized model.qdq.onnx`
strips the Q/DQ pairs to recover the float graph, reads each Q's scale and
zero point as that tensor's range, and writes an ordinary ranges file for
the float import. `compile --quantize-ranges` then lays it out exactly as
tier 1 would.

It has limits, and should state them when it applies:

- Weights come back as the dequantized values, so a QAT model's learned
  weights survive. Its exact codes may not, if our per-channel scheme
  differs from theirs.
- Where their ranges don't fit our rules (asymmetric activations where we
  need symmetric, a range on a tensor that is not one of our taps), we
  re-derive the range and say which tensors we changed.
- If the gap between their model's output and ours is larger than rounding,
  the comparison against their model shows it before anyone ships.

That turns the two tiers into a range: our calibration (most supported),
their scales with our layout, their model as given (least supported).

## Work this proposes, in order

The one-command int8 compile that makes tier 1 short is broken into issues
in [compile-issues.md](compile-issues.md).

1. **`source_precision` in the report + `--strict-precision`.** Done
   (requested precision in the audit, `--strict-precision`).
2. **Synthetic-calibration warning and record.** Done (compile-issues.md
   issue 7).
3. **int8 MatMul taps in `calibrate`.** Brings transformers onto tier 1;
   today they reach int8 only through BYO.
4. **bf16 from the compiler.** A conversion like fp16, gated the same way.
5. **`calibrate --from-quantized`.**
6. **int16 mixed precision** through `--place` sections, with a per-layer
   sensitivity pass to choose the layers.
7. **BYO forms beyond ORT**, one quantizer at a time, each as an import
   rewrite to ORT's QDQ shape plus a row in the table above.

tf32 waits for a user who wants it. int4 waits for a model that benefits.
