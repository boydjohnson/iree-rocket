# Quantizing inside rocket-compiler: design note (2026-11-28)

Status: **proposal, nothing built.** This note covers moving the work
`tools/quantize_onnx_int8.py` does today into rocket-compiler. The
calibration run would use ONNX Runtime's C library, loaded at runtime; the
scale math and the choice of what to quantize would be a compiler pass. It
says what can move, what can't, where each piece goes, and how to prove the
result matches the numbers in
[accuracy-gate-imagenet.md](accuracy-gate-imagenet.md) before anything
switches over.

## Why bother

The script is 895 lines, plus 354 in `qoperator_expand.py`. About half of it
does no quantizing. It works around two pieces of code we don't own: the
QOperator form ORT emits, and the way torch-mlir lowers that form:

- `respell_per_channel_convs`: torch-mlir silently lowers a per-channel
  `QLinearConv` to an f32 conv, so each one is rewritten as DQ → Conv → Q.
- `per_tensor_qlinear_matmuls`: Rocket's int8 matmul takes scalar scales, so
  ORT's per-channel weights are undone.
- `expand_contrib_qlinear_ops`: the `com.microsoft` ops can't be imported.
- `asymmetric_pad_convs`: torch-mlir's `QLinearConv` lowering segfaults on
  them, so they are excluded.
- `unfoldable_activations`: ORT deletes a Relu/Clip it can't fold, so we
  have to find those first.

What makes it a real cost rather than just a lot of code is that the two
halves drift. The consumer half lives in the compiler: `rocket-fuse-qdq-conv`,
`rocket-fuse-int8-requant-epilogue`, `rocket-fuse-int8-max-pool`,
`rocket-fuse-int8-residual-add`. The producer half lives in Python, written
against ORT's behaviour. Every new int8 op so far has needed a matcher in
C++, a rewrite in Python and a workaround for some ORT quirk. If the producer
sits next to the consumers, it writes exactly the form they match, and the
placement report can explain why a tensor stayed float.

This isn't about speed. The quantized model is the same model either way.

## What upstream offers (checked 2026-11-28, our `iree-opt` at 3.14)

- **MLIR `quant` dialect**: registered as types only
  (`!quant.uniform<i8:f32, s:zp>`, per-axis, sub-channel). Upstream's three
  passes, `lower-quant-ops`, `normalize-quant-types` and
  `strip-func-quant-types`, are not registered in our build. Calibration
  statistics, scale propagation and the QuantizationDriver were removed from
  upstream around 2022–23. They now live in TensorFlow (`quantfork`,
  `tensorflow/compiler/mlir/quantization`), which is a useful reference and
  nothing we can link.
- **TOSA** consumes quantization and never decides it. The zero points and
  `tosa.rescale` multipliers arrive already filled in, normally from the
  TFLite flatbuffer. The TOSA passes we have are `tosa-to-linalg`,
  `tosa-to-arith`, `tosa-to-tensor` and IREE's `iree-tosa-*`, and none of
  them chooses a scale.
- **IREE global-opt** (`propagate-affine-quantization`,
  `convert-qdq-to-integer-math`, `quantized-conv-to-conv`) assumes the model
  is already quantized. We already use `quantized-conv-to-conv`.
- **ONNX Runtime** splits in two:
  - **The quantizer** (`quantize_static`, `compute_scale_zp`, the QDQ and
    QOperator emitters) is pure Python. The shared library has none of it.
  - **The calibrator's executor** is the C++ session, and
    `libonnxruntime.so` exposes it through one exported symbol,
    `OrtGetApiBase`. `MinMaxCalibrater.augment_graph` (`calibrate.py:425`)
    adds a `ReduceMin` and a `ReduceMax` output for each candidate tensor.
    It runs the result on the CPU execution provider with
    `ORT_DISABLE_ALL` (`calibrate.py:320`). `compute_data` then takes the
    minimum of the per-batch minima and the maximum of the maxima. All of
    that is reachable from the C API. TF's quantizer has the same shape
    with its `CustomAggregator` ops: tap the graph, run it, read the ranges
    back.

So the plan uses ORT to **run** the model and ports the rest.

## What moves and what stays

| step | today | proposed |
|---|---|---|
| pin batch to 1 | Python (`pin_batch`) | stays at import; `iree-import-onnx` needs it anyway |
| `quant_pre_process` | ORT, from Python | stays in Python for phases 0 and 1; whether it's needed afterwards is an open question (see risks) |
| decode and preprocess calibration images | Python (`load_images`, torchvision transforms) | **stays in Python**, cut down to writing `.npy` input tensors |
| run the model and collect min/max | ORT session, from Python | **ORT session through `libonnxruntime.so`**, from `rocket-compiler calibrate` |
| range → scale and zero point | ORT `compute_scale_zp` | C++ port, verbatim |
| which tensors get quantized; Relu/Clip fold; MaxPool shares its input's scale; unfoldable activations; skip/classifier options | ORT plus Python | `rocket-quantize` pass |
| weight and bias codes | ORT | `rocket-quantize` pass |
| per-channel respell, contrib expansion, per-tensor matmul weights | Python | **gone**: we emit QDQ directly |
| asymmetric-pad exclusion | Python | probably gone (see risks) |
| bring-your-own models (`qoperator_expand.py`) | import | stays: stock ORT models still come in this way |

So one piece of Python survives: reading images and applying the model's
preprocessing. It's tensor I/O, not quantization, and nothing in the
compiler should know about JPEG decoding or torchvision weight enums.

## Design

### The quantize pass: input-conversion preprocessing, at ONNX-op level

The pass runs from `extendInputConversionPreprocessingPassPipeline`
(`RocketTarget.cpp`), the same hook that runs
`rocket-expand-onnx-conv-integer`. There the IR is still
`torch.operator "onnx.*"`, before torch-mlir's onnx→torch conversion. The pass
emits exactly the `torch.operator "onnx.QuantizeLinear"` /
`"onnx.DequantizeLinear"` ops an imported QDQ model already has. Quoted from
`survey/quant-byo-2026-11-27/imp/resnet50.ort_qdq_pc.mlir`:

```mlir
%470 = torch.operator "onnx.QuantizeLinear"(%arg0, %1, %0)
    : (!torch.vtensor<[1,3,224,224],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>)
    -> !torch.vtensor<[1,3,224,224],si8>
%471 = torch.operator "onnx.DequantizeLinear"(%4, %3, %2) {torch.onnx.axis = 0 : si64}
    : (!torch.vtensor<[64,3,7,7],si8>, !torch.vtensor<[64],f32>, !torch.vtensor<[64],si8>)
    -> !torch.vtensor<[64,3,7,7],f32>
```

Why here:

1. **Nothing downstream changes.** torch-mlir, the QDQ fusion passes, the
   matchers and the planner all see what they see today when given a
   Python-quantized model.
2. **Equivalence is testable.** The phases below compare against importing
   the Python output, op for op.
3. **The baseline stays like-for-like.** The pass changes the model, not the
   offload, so `--no-offload` must see the same quantized model.
   Running it in the input hook rather than the transform spec keeps it
   outside what `spec::neutralize` rewrites, by construction.
4. **There is precedent.** `RocketExpandOnnxConvIntegerPass.cpp` (396 lines)
   already rewrites ONNX ops at this level.

Rejected:

- **Linalg level**: we would have to hand-build torch-mlir's lowering of
  Q/DQ, and there would be nothing to compare against.
- **`quant` dialect types**: nothing in our pipeline consumes them.
  torch-mlir lowers ONNX Q/DQ to its own quantized ops, so `quant` types
  would need a converter at both edges and would buy nothing until we take a
  non-ONNX frontend.

This makes the path ONNX-only. Everything we compile is ONNX today.

### One tap list, defined on the MLIR

Both halves call one shared function, `collectQuantTaps(module, options)`,
which returns the ordered list of tensors that need a range: Conv inputs and
outputs, Relu/Clip outputs that will be folded, and the operands of residual
Adds and the classifier when those options are on. Because the calibration
step and the quantize pass both call it, they can't disagree about what a
tap index means.

**Keying.** The importer does attach `Location.name(node.name)` to every op
(`onnx_importer.py:390`). But `iree-import-onnx` prints with plain
`m.get_asm()`, so names never reach the `.mlir` file. Our survey files have
no `loc(` at all. Taps are therefore keyed by program order. The importer
emits nodes in ONNX graph order, so the k-th `onnx.Conv` in the IR is the k-th
Conv node in the ONNX graph. That one fact connects the two sides:

- a tap (op kind, ordinal, operand) on the MLIR side, and
- an ONNX tensor name (`node.input[i]` or `node.output[0]` of the k-th node of
  that type) on the ORT side.

**Checking the mapping.** `calibrate` checks each mapped pair: same op type,
and the tensor's ONNX shape (from `value_info`, initializers or graph
inputs) equal to the MLIR operand's type. A mismatch is an error, never a
skipped tap. The ranges file stores, for each tap, its index, the ONNX
tensor name and a fingerprint: the op name and result type of every tapped
op, hashed. `rocket-quantize` rebuilds the tap list, checks the fingerprint
and refuses to run if it doesn't match. A ranges file from a different
import of the model must never quietly mis-assign scales.

### Calibration run: `libonnxruntime.so` through its C API

```bash
rocket-compiler calibrate --input model.mlir --onnx model.onnx --calibration-inputs dir/ --output ranges.json
```

1. Parse `model.mlir` and run the `rocket-quantize-taps` pass on it, which
   writes the `collectQuantTaps` list as JSON and changes nothing. Then map
   every tap to an ONNX tensor name as above.
2. Copy `model.onnx`, adding a `ReduceMin` and a `ReduceMax` (keepdims 0) per
   tapped tensor as extra graph outputs. This is ORT's `augment_graph`.
   Reducing inside ORT, rather than exporting whole activations and reducing
   in Rust, keeps the output copies to two scalars per tap. min and max are
   exact, so the two would give the same answer either way.
3. Create a session the way ORT's calibrator does: CPU execution provider,
   `SetSessionGraphOptimizationLevel(ORT_DISABLE_ALL)`. Run every `.npy`
   in `dir/` through it, and merge the minimum of the minima and the maximum
   of the maxima (`MinMaxCalibrater`, moving average off).
4. Write `ranges.json`: the fingerprint, and the per-tap `{index, tensor,
   min, max}`, plus the ORT version string and the number of inputs, so a
   ranges file says how it was made.

Then:

```bash
rocket-compiler ... --quantize-ranges=ranges.json [--quantize-residual-skip] [--quantize-classifier] [--quantize-exclude=<name>]
```

These are passed to the plugin as `RocketOptions` flags. The input hook
adds the pass only when `--quantize-ranges` is set, so a float model is
untouched unless asked.

**Loading ORT.** rocket-compiler already loads libIREECompiler at runtime
with `libloading`, using bindgen over vendored headers. ORT works the same
way:

- Vendor `onnxruntime_c_api.h` and bindgen it.
- `dlopen` the library, look up `OrtGetApiBase`, and call
  `GetApi(ORT_API_VERSION)`.
- The C API is backward compatible: a header at version N runs against any
  library at N or later. Pin the vendored header to the oldest version we
  intend to support. The board-conversion venv has 1.23.2, `optimum-onnx`
  has 1.28.0.
- Find the library with `--onnxruntime-lib`, else `$ORT_DYLIB_PATH`, else the
  system path. The pip wheel's `onnxruntime/capi/libonnxruntime.so.1.28.0`
  exports the C API and works as is.

Only `calibrate` loads it. Compiling never needs ORT, and the board never
needs it at all.

**Inputs** are `.npy` files, read by rocket-compiler itself. The format is
a ~10-line header plus raw data; read the header properly, not as raw bytes
like `iree-run-module --input=@x.npy`, whose shift trap this avoids. The
Python preprocessing script writes them, and `load_images` already
produces exactly these arrays.

**Fallback, not planned.** If an ORT-free path is ever wanted, the same tap
list can be applied to the MLIR as `onnx.ReduceMin`/`onnx.ReduceMax` results
and compiled for host `llvm-cpu` with the stock pipeline. That gives close
ranges, not bit-identical ones, because conv accumulation order differs
from ORT's. Don't build it unless a user can't install ORT.

### Scale math, ported verbatim from ORT 1.28 `quant_utils.py`

Bit-identical output depends on reproducing ORT's arithmetic, dtypes
included:

- The range is first widened to include 0: `rmin = min(rmin, 0)`,
  `rmax = max(rmax, 0)`.
- **Activations**: uint8, asymmetric, q range [0, 255].
  `zp = round(qmin - rmin/scale)`, using numpy's round-half-to-even.
- **Weights**: int8, symmetric, q range **[-127, 127]**
  (`ONNX_INT_TYPE_SYMMETRIC_RANGE`), per output channel on axis 0, zp 0.
- `scale = (rmax - rmin) / (qmax - qmin)` in **float64**, stored as f32.
  A scale below f32 `tiny` becomes 1.0 with zp 0.
- **Bias**: int32, `scale = x_scale * w_scale[c]`, zp 0
  (`quantize_bias_static_impl`), written as the int32 `DequantizeLinear`
  that `respell_per_channel_convs` writes today.
- **Relu fold**: the conv's Q takes the Relu output's range and the Relu is
  dropped. Its zero point is 0, so uint8 saturation does the clamp.
  **Clip(0, 6)** works the same way. Keep the script's
  `unfoldable_activations` rule: bounds that aren't constants, or a range
  that excludes 0, stay float.
- **MaxPool** shares its input's quantization (`share_maxpool_quantization`).

The tie rule here is the *compiler's* rounding of weights and scales, which
must match ORT. It is unrelated to the hardware's ties-away-from-zero at run
time.

### Report

The placement report gets one line per tap: quantized with which scale, or
left float and why ("range excludes 0", "clamp bound not constant",
"`--quantize-exclude`").

## Phases and gates

Because calibration runs on ORT's own kernels, each phase can be gated
bit-exactly against the Python pipeline. Both sides use the same
**prepared** ONNX (after `quant_pre_process`), the same ORT build and the
same machine.

**Phase 0: placement only, ranges from Python.** Patch the Python script to
dump ORT's `TensorsData`, mapped to tap indices by ordinal, as
`ranges.json`. Run `rocket-quantize` on the import of the prepared ONNX.
Gates:

- One lit test per rule: Relu fold, Clip fold, unfoldable, MaxPool share,
  per-channel weight, bias, skip, classifier, fingerprint mismatch.
- For mnv2 and ResNet50, the same dispatch site counts as the
  Python-quantized model (dispatch site counter), and **bit-identical
  outputs** on the board, for each variant in the accuracy table:
  `ours_pc`, `ours_cls_pc`, `ours_skip_cls_pc`.

Phase 0 isolates placement from calibration. If it isn't bit-exact, the bug
is in the port, not in the statistics.

**Phase 1: `rocket-compiler calibrate`.** Run it on the same `.npy` inputs
the Python calibrator saw (write them out from `load_images` once). Gates:

- `ranges.json` is **bit-identical** to the phase 0 dump, every tap. If it
  isn't, diff the two augmented graphs and session options first.
- Then the whole chain matches end to end: compiled module and board outputs
  bit-identical to the Python-quantized model's.
- The ImageNet accuracy gate is then a confirmation, not the test: top-1
  within the 95% interval of the Python numbers (ResNet50 80.92, mnv2 71.89
  on the NPU).

**Phase 2: switch the default.** The docs point at `calibrate` plus
`--quantize-ranges`. `quantize_onnx_int8.py` stays, frozen, as the
reference phases 0 and 1 compare against. Delete its workarounds only once
nothing calls them.

## Risks and open questions

- **ONNX protobuf in Rust.** `calibrate` has to read node order, tensor
  names and shapes, and write the augmented graph. Two options:
  - **prost-generated types from a vendored `onnx.proto`.** prost drops
    fields it doesn't know about on re-encode, and needs `protoc` at build
    time. Generated code can be checked in to avoid that dependency.
  - **A small raw protobuf reader plus an append-only writer.** Copy the
    `ModelProto` bytes as they are. Rewrite only the `graph` field (7) by
    appending encoded `NodeProto` (field 1) and output `ValueInfoProto`
    (field 12) entries, then re-encode its length. Every field we don't
    touch survives byte-for-byte, and nothing goes into Cargo.

  The second is less code than it sounds, and loses nothing. Pick it unless
  reading turns out to need more of the schema than node, value_info and
  initializer names and shapes.
- **External data.** Models over 2 GB (ViT-L scale) keep their weights in
  side files. Write the augmented model next to the original so relative
  paths still resolve. Alternatively, create the session from bytes and point
  ORT at the folder with the
  `session.model_external_initializers_file_folder_path` config entry.
- **Bit-exactness is per build and per machine.** ORT's CPU kernels pick
  their code by CPU feature (AVX2 vs AVX-512), and possibly by thread count.
  Record the ORT version and the machine in `ranges.json`. Phase 1 checks
  whether the intra-op thread count changes any range; if it does, pin it to
  1 for calibration.
- **Packaging.** Pop/Ubuntu 24.04 has no libonnxruntime package. It's an
  optional runtime dependency, found by flag or environment variable, and
  never a Depends of the `.deb`. `calibrate` fails with a message naming
  the pip wheel's copy when it can't find a library.
- **`quant_pre_process`** (symbolic shape inference in Python with sympy,
  plus ORT's basic graph optimizations, which the C API could reproduce
  with `SetOptimizedModelFilePath`) stays in Python for phases 0 and 1, so
  the graphs line up. Later question: are the importer's own shape
  inference and our exporter's constant folding (it already folds
  BatchNorm) enough without it? Answer it with the accuracy gate, not by
  assumption.
- **Asymmetric pads**: the segfault was in torch-mlir's *QLinearConv*
  pattern. DQ → Conv → Q imports as a float `onnx.Conv`, so it may not apply
  any more. Test it on a model with asymmetric pads before dropping the
  exclusion.
- **Large weights**: the pass reads f32 weight data (`dense_resource`
  literals) and writes i8 data. Measure compile time and memory on ViT-L
  scale before calling it done.
- **The fingerprint is only as stable as the importer's op order.** An
  importer bump that reorders constants is harmless, because taps index ops,
  not values. One that reorders ops would trip the check, which is the
  point.
- **The tap list duplicates ORT's "quantization candidates" policy.** Port
  the policy, not ORT's `QDQQuantizer` class hierarchy. We only need the ops
  Rocket can run.
- **Scope**: ONNX only, and uint8 activations only, matching today's script
  and the accuracy-gated numbers. Signed activations (what stock ORT QDQ
  emits) already work through the BYO path. Switching our producer to them
  is a separate decision.

## Rough size

- **The `rocket-quantize` pass**: mostly pattern matching over a few ONNX
  ops plus the scale math. It should land between
  `RocketExpandOnnxConvIntegerPass.cpp` (396 lines) and
  `RocketFuseQdqConvPass.cpp` (1549).
- **`collectQuantTaps`**, shared, plus a `rocket-quantize-taps` pass that
  only writes the tap list as JSON (a pass option names the file). `calibrate`
  runs it through `ireeCompilerInvocationRunPassPipeline`, the way main.rs
  already runs plugin passes, and reads the file back, so no new FFI is
  needed.
- **The `calibrate` subcommand**: ORT bindings over the vendored C header,
  the protobuf reader and appender, `.npy` input and the range merge.
- **Two `RocketOptions` flags and lit tests.**

Phase 0 is the bulk of the C++ and can be checked entirely against the
existing Python before any calibration code is written. Phase 1 is mostly
Rust and has a bit-exact target from the first run.
