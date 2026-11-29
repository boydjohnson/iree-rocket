# Quantizing inside rocket-compiler: design note (2026-11-28)

Status: **Phase 0 done (2026-11-29, [results](#phase-0-results-2026-11-29));
Phase 1 done (2026-11-29, [results](#phase-1-results-2026-11-29)); Phase 2
done (2026-11-29, [results](#phase-2-results-2026-11-29)).** This note covers moving the work
`tools/quantize_onnx_int8.py` does today into rocket-compiler. The
calibration run would use ONNX Runtime's C library, loaded at runtime; the
scale math and the choice of what to quantize would be a compiler pass. It
says what can move, what can't, where each piece goes, and how to prove the
result matches the numbers in
[accuracy-gate-imagenet.md](accuracy-gate-imagenet.md) before anything
switches over.

## Why bother

The script is 1087 lines (895 when this was written), plus 354 in
`qoperator_expand.py`. About half of it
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
| asymmetric-pad exclusion | Python | **gone** for QDQ convs; per-tensor ones are written as QDQ (Phase 0 follow-up) |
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

### Phase 0 results (2026-11-29)

Bit-exact on every gate. The compiler's quantization of the prepared ONNX
matches the Python-quantized model op for op, places identically, and gives
bit-identical board outputs, NPU and `--no-offload`, for all four accuracy
variants.

**What landed:**

- **`RocketQuantizePass.cpp`.** One planner and two passes over it:
  - `rocket-quantize-taps{output= residual-skip= classifier= exclude=}`
    writes the tap list as JSON and changes nothing.
  - `rocket-quantize{ranges= ...}` reads `ranges.json` back, checks the
    fingerprint, and rewrites the model.
  - `collectQuantTaps(module, options)` (`RocketPasses.h`) is the shared
    entry point.
  - The planner walks the ops in program order the way ORT's
    `ONNXQuantizer.quantize_model` walks nodes. It decides everything
    without a range: what is quantized, which activation folds, what is
    shared, and what stays float and why. So the tap list and the rewrite
    cannot disagree.
- **Taps.** A tap is `(op, ordinal, slot)`. The slot is `input<i>`,
  `result0`, or `product` for a classifier Gemm. One tap per range the
  scale math actually reads:
  - the input of a tensor's first quantized reader;
  - a quantized op's result, or the folded Relu/Clip's result in its place;
  - the pool output, still read for the bias quirk below.

  That gives 63, 65, 70 and 73 taps on the four variants, where ORT
  calibrates 98 to 124 tensors.
- **The fingerprint** is FNV-1a 64 over the options, each tap's key, the
  tapped value's type and the tapped op's result types. The options are in
  it on purpose: a file made without `--quantize-classifier` is refused with
  it.
- **`tools/quantize_onnx_int8.py`.** New flags:
  - `--keep-prepared` saves the `quant_pre_process` output; `--prepare-only`
    stops after it.
  - `--calibration-cache` passes through to ORT 1.28's
    `calibration_cache_path`, the raw `TensorsData` as JSON.
  - `--quantize-taps T --ranges-output R` maps each tap to its ONNX tensor
    by ordinal, checks the node name (when the import kept it) and the
    shape, and writes ORT's float32 min/max per tap. Any tap it can't map
    is an error.

  With these flags the script still writes byte-identical `.onnx` files:
  all four variants' md5s equal the accuracy-gate files'. So the reference
  here is the model the accuracy table measured.
- **rocket-compiler flags:** `--quantize-ranges`,
  `--quantize-residual-skip`, `--quantize-classifier` and
  `--quantize-exclude` (`Op:ordinal` or an ONNX node name). They become
  `RocketOptions` flags `--iree-rocket-quantize-*`. The input hook adds the
  pass only when a ranges file is given, and an option without one is
  refused.
  - The build record's `ranges` slot holds the file's sha256. The flag is
    recorded as `<path>`.
  - The audit gets a `Quantization` section and the JSON report a
    `"quantization"` array: one line per tap with its scale and zero point
    (and "shares its input's scale" for a pool), and one per candidate left
    float with its reason.
  - The `rocket.quantize_decisions` module attribute that carries the
    report is removed before codegen. No module carries it.

**Recipe** (what the gate ran; `opt` is `iree-opt` from a build with this
plugin):

```sh
quantize_onnx_int8.py --input m.f32.onnx --output m.py.onnx --calibration-npy calib.npy \
  --keep-prepared m.prepared.onnx --prepare-only
import_onnx.py m.prepared.onnx --out-dir . --skip-oracle
opt --pass-pipeline='builtin.module(rocket-quantize-taps{output=m.taps.json classifier=true})' \
  m.prepared.mlir -o /dev/null
quantize_onnx_int8.py --input m.f32.onnx --output m.py.onnx --calibration-npy calib.npy \
  --quantize-classifier --keep-prepared m.prepared.onnx \
  --quantize-taps m.taps.json --ranges-output m.ranges.json
rocket-compiler compile --input m.prepared.mlir --quantize-ranges m.ranges.json \
  --quantize-classifier --output m.vmfb
```

**Gates.** `main` @ `c573017` plus this change, scratch `libIREECompiler`
(relinked, patch 0003), ORT 1.28.0, calibration on the accuracy gate's 500
`calib.npy` images. The board was `orangepi` at 600 MHz, running one
`iree-run-module` for both arms, on 8 ImageNet validation images spread over
the eval set.

| model | variant | taps | Q/DQ vs Python import | dispatch sites NPU / CPU (Python = ours) | `--no-offload` sites | board NPU bit-identical | board `--no-offload` bit-identical |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | `ours_pc` | 63 | identical | 54 / 23 | 64 | 8 / 8 | 8 / 8 |
| MobileNetV2 | `ours_cls_pc` | 65 | identical | 53 / 22 | 64 | 8 / 8 | 8 / 8 |
| ResNet50 | `ours_pc` | 70 | identical | 56 / 27 | 64 | 8 / 8 | 8 / 8 |
| ResNet50 | `ours_skip_cls_pc` | 73 | identical | 71 / 4 | 57 | 8 / 8 | 8 / 8 |

- **"Q/DQ vs Python import."** The comparator hash-conses every value over
  (op, attributes, result type, operands), and hashes constants by element
  type, shape and bytes, so a splat and a resource of zeros are equal. The
  returned values are hash-equal, so the two graphs are the same modulo CSE.
  A one-ulp change to one range shows up as 104 differing ops.
- **Dispatch sites.** Every NPU arm matches entry point for entry point. The
  two ResNet50 `--no-offload` arms match once the dispatch ordinal is
  dropped: each downsample block's two independent branches come out in
  the other order. All 16 eval outputs have the right top-1.
- **Float builds are unchanged.** Compiled without `--quantize-ranges`, the
  MobileNetV2 f32 NPU and CPU arms, the ResNet50 f32 NPU arm and the Python
  QDQ ResNet50 NPU arm are byte-identical to `main`'s driver and library.
  Two things differ: the record's library hash, and the zip CRC32 of
  `module.fb`, which covers that hash.
- **Tests.** One lit test per rule (`rocket_quantize_*.mlir`). Their
  expected weight, bias and scale bytes were computed with ORT 1.28's own
  `quantize_data` / `compute_scale_zp`, not read off the pass. Lit 78/78,
  `cargo test -p rocket-compiler` 112/112, `cargo fmt --check` clean.

**Compile cost** (ResNet50, the largest model gated; 4 compiles at once, so
the times are rough):

| | wall, NPU arm | peak RSS, NPU arm | wall, `--no-offload` | peak RSS, `--no-offload` |
|---|---|---|---|---|
| Python-quantized import | 6.3-6.8 s | 547-588 MB | 8.1-9.1 s | 512-551 MB |
| prepared import + `--quantize-ranges` | 6.4-7.4 s | 787-807 MB | 8.4-9.6 s | 762-771 MB |

- **The extra ~230 MB and the 0.1-0.6 s are the float input, not the
  pass.** The prepared
  `.mlir` is 200 MB of hex against the quantized one's 52 MB, and its f32
  blobs stay in the context after the pass erases their constants.
- **The pass alone** on the largest conv model at hand, wide_resnet50_2
  (69M parameters, 551 MB of `.mlir`, placeholder ranges): 1.45 s and
  0.99 GB, against 1.72 s and 1.07 GB to parse and print it with no pass.
  The output is a quarter the size.
- **ViT-L scale** stays the open risk. The pass reads each weight once and
  writes int8 resource blobs, so its own cost is linear and small. The
  memory is the float model's, which compiling the float model pays anyway.
  But Phase 0 quantizes only Conv and the classifier Gemm, so a ViT's
  matmuls are not touched. Measure it again once a matmul rule exists.

**What turned out differently from the plan:**

1. **ORT raises weight scales for the int32 bias.**
   `_adjust_weight_scale_for_int32_bias` raises a channel's weight scale
   when the int32 bias would overflow, and requantizes that channel. The
   plan doesn't mention it. It fires on 18 MobileNetV2 channels and 3
   ResNet50 channels, and without the port neither model is bit-exact. Its
   arithmetic is float32 until the division by the float64 qrange, as numpy
   does it.
2. **The bias next to a shared MaxPool.** ORT quantizes the bias of the conv
   reading a MaxPool output against that output's own calibrated scale.
   Then `share_maxpool_quantization` rewrites the scale initializer the
   Q/DQ read, and the respell dequantizes the bias with the shared scale.
   The pass reproduces this, which is why the pool output stays a tap; lit
   tests it with ranges that differ. On ResNet50 it is inert: max pooling a
   ReLU output keeps both extremes, so the two ranges are equal. It is
   kept for fidelity. Phase 2 can drop it once the Python reference is
   retired.
3. **The classifier needs a tensor the unsplit graph doesn't have.**
   `split_gemms_for_quantization` turns the Gemm into MatMul + Add, and
   the `QLinearMatMul` requantizes the pre-bias product with that tensor's
   range. The tap is `Gemm:k:product`; Python maps it to the
   `<gemm output>_matmul` tensor its split creates.
   - Phase 1 `calibrate` has to split the Gemm the same way in its augmented
     graph, or tap a MatMul it adds.
   - The pass also emits one op that isn't Q/DQ: `onnx.QLinearMatMul`,
     with a per-tensor weight on transpose(B). That is what the Python
     model carries and what Rocket's int8 1x1 path claims.
   - A QDQ Gemm with an int32 bias would be a different model (one rounding
     instead of two).
4. **The fold rule is stated on the plan, not on ORT's two code paths.** An
   activation folds exactly when its producer took the activation's range.
   ORT would also delete a Relu whose input was merely quantized for an
   earlier convolution, without clamping it. That doesn't occur in the
   gated models.
   - A conv output that is also a graph output counts as a second consumer
     here. The script counts only node inputs.
5. **Not ported in Phase 0**, all three since closed (see the follow-up
   below):
   - Per-tensor conv weights: the `ours`, `ours_cls` and `ours_skip_cls`
     variants. Phase 0 is per-channel only, the tool's default.
   - The asymmetric-pad exclusion. Neither model has asymmetric pads, so
     the risk below was untested.
   - Shape sets: the pass refused a module with more than one ONNX body.
6. **The tap list depends on the options.** That means one ranges file per
   option set. Phase 1 could calibrate the union of taps once and write
   each file from it.
7. **The taps pass runs through `iree-opt` for now.** There is no
   `rocket-compiler` subcommand for it in Phase 0. `calibrate` will run it
   through `ireeCompilerInvocationRunPassPipeline` as planned.

### Phase 0 follow-up: per-tensor, asymmetric pads, shape sets (2026-11-29)

The three gaps item 5 lists, closed so Phase 2 leaves no model behind. Same
setup as the Phase 0 gates: `main` @ `8c0534d` plus this change, scratch
`libIREECompiler` (relinked, patch 0003), ORT 1.28.0, the accuracy gate's
500 `calib.npy` images, `orangepi` at 600 MHz on 7.3.6, one
`iree-run-module` for both arms, the same 8 ImageNet images.

**Per-tensor weights: `rocket-quantize{per-tensor=true}`.**

- rocket-compiler `--quantize-per-tensor`, plugin flag
  `--iree-rocket-quantize-per-tensor`; the script's `--no-per-channel`.
- Each conv becomes the `onnx.QLinearConv` ORT's QOperator quantizer writes
  (`QLinearConv.quantize`) and the script leaves unrespelled: codes in,
  codes out, one symmetric int8 weight scale, an int32 bias at
  `x_scale * w_scale` with no scale operand.
- ORT's int32-bias weight-scale raise has a per-tensor branch, ported too.
  It raises the one scale against the bias's absmax and requantizes the
  whole weight. Unlike the per-channel branch it is float64 from the start
  (`np.minimum(bias.min(), np.array(0, dtype=np.float64))`), so the two
  can round to different float32 scales. The lit test's bias was picked
  where they do. The raise fires on none of the four gated per-tensor
  variants (against 18 and 3 channels per-channel), so only lit covers it.
- **It changes no tap and is not in the fingerprint.** The Python run
  writes byte-identical `ranges.json` for `--no-per-channel` and
  `--per-channel` on all four option sets, so one ranges file serves both
  modes. Existing per-channel files and Phase 1's gate are untouched. The
  taps pass accepts `per-tensor=true` and ignores it.
- The classifier is unchanged: its QLinearMatMul was per-tensor already.

| model | variant | taps | Python `.onnx` md5 = accuracy gate's | Q/DQ vs Python import | dispatch sites NPU / CPU (Python = ours) | `--no-offload` sites | board NPU bit-identical | board `--no-offload` bit-identical |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | `ours` | 63 | yes | identical | 54 / 24 | 64 | 8 / 8 | 8 / 8 |
| MobileNetV2 | `ours_cls` | 65 | yes | identical | 53 / 23 | 64 | 8 / 8 | 8 / 8 |
| ResNet50 | `ours` | 70 | yes | identical | 56 / 27 | 64 | 8 / 8 | 8 / 8 |
| ResNet50 | `ours_skip_cls` | 73 | yes | identical | 71 / 4 | 57 | 8 / 8 | 8 / 8 |

- The NPU arms match entry point for entry point. The ResNet50
  `--no-offload` arms match once the dispatch ordinal is dropped, as in
  Phase 0.
- Negative control: the per-channel output of the same ranges compared
  against the per-tensor import differs in 248/528 ops, and still matches
  `ours_pc`.
- The board run used the lib before the asymmetric-pad and shape-set
  commits. Those touch neither model (0 asymmetric-pad convs), and all
  eight Q/DQ comparisons, per-tensor and Phase 0's per-channel, are still
  hash-equal on the final lib.

**Asymmetric pads: the rule is dropped for QDQ convs; per-tensor ones are
written as QDQ.** Test model: 64x64 input; a stride-2 3x3 conv and a
stride-2 depthwise 3x3 with `pads = [0, 0, 1, 1]` (TF SAME); a 4x4 conv with
`[1, 1, 2, 2]`; one symmetric 3x3; a 1x1 head. Random weights, 64 random
calibration inputs, 4 eval inputs. The script was run with and without
`--quantize-asymmetric-pads`.

- **The QLinearConv crash is still there on IREE 3.14.** The per-tensor
  `--quantize-asymmetric-pads` import segfaults in
  `convert-torch-onnx-to-torch`, at `AtenPadOp::create` under the ONNX conv
  pattern: the null pad value the script's docstring describes. It
  crashes the same way from the Python import and from the pass's
  QLinearConv.
- **The QDQ form compiles and is correct.** Both asymmetric 3x3 convs run on
  the NPU at int8; the 4x4 stays on the CPU at int8. Against ORT on the
  same quantized model, in units of the output scale:

  | build | NPU max \|diff\| | `--no-offload` max \|diff\| |
  |---|---|---|
  | per-channel, asymmetric convs excluded (the script's default; control) | 2 LSB | 1 LSB |
  | per-channel, quantized (`--quantize-asymmetric-pads`) | 2 LSB | 1 LSB |
  | per-tensor, excluded (control) | 2 LSB | 1 LSB |
  | per-tensor, quantized, written as QDQ (the pass) | 1 LSB | **0**: bit-exact, 4/4 |

  A wrong pad would put whole border rows tens of LSB off.
- **Per-channel**: the pass's output is hash-equal to the script's
  `--per-channel --quantize-asymmetric-pads` import, and its board outputs
  are bit-identical on both arms. The pass never had the rule, so nothing
  changed. Its reference for such a model is the script *with*
  `--quantize-asymmetric-pads`.
- **Per-tensor**: a conv with asymmetric `pads` is written as DQ(x), DQ(w),
  DQ(b) → Conv → Q, with the per-tensor codes and scalar scales (bias scale
  `x_scale * w_scale`, QLinearConv's meaning). Every other conv stays a
  QLinearConv.
  - ORT runs the script's QLinearConv model and its QDQ respelling
    bit-identically (4/4).
  - The pass's output is hash-equal to that respelling's import, and the
    two builds are bit-identical on the board, both arms.
  - The `--no-offload` arm is bit-exact against ORT on the QLinearConv
    model itself.
  - The pass's stderr line counts these convs. The report is unchanged.
- **Not covered.** Detection reads `pads`, exactly as the script's
  `asymmetric_pad_convs` does. An `auto_pad = SAME_*` conv whose total pad
  is odd is asymmetric too, and neither checks it. Untested.
- **For Phase 2**: the script still excludes these convs by default, so on
  a model with asymmetric pads its default output and the pass's differ
  (none of the gated models have them). The pass's behaviour is the one to
  keep. Flipping the frozen script's default is optional.

**Shape sets: every body quantized from the same ranges.**

- `rocket-quantize` plans each function that holds ONNX ops. The ranges
  file's fingerprint must match one body: the shape calibration ran at,
  which needn't be the first. Every other body must have the same taps
  (op, ordinal, slot and element type; only the extents differ). All are
  rewritten from those ranges. Bodies that disagree are refused, naming
  both.
- **Weights stay stored once.** Each body's conv *N* quantizes the same
  float weight with the same scales. The int8 blobs are cached by name and
  bytes across bodies, so both name one `dense_resource`, as the float
  bodies share one block. Within a body every blob name is distinct, so
  nothing there merges.
- `rocket-quantize-taps` refuses a set: a tap list belongs to one shape.
  List the taps of that shape's own import. `import_onnx.py --dim` keeps
  each one as `<stem>.shapes/<tag>/<stem>.mlir`, and the 224x224 one has
  Phase 0's fingerprint, so its ranges file applies as is.
- One report, from the matched body: the scales are the same in every
  body.
- **Gate**: MobileNetV2 with H/W made symbolic in the prepared ONNX,
  imported as `--dim height=224,160 --dim width=224,192`, quantized with
  the `ours_pc` ranges.
  - Each body was compared against a standalone build of its own
    single-shape import, quantized from the same ranges (the 160x192 file
    with its fingerprint swapped).
  - Bit-identical on the board for all 8 images, at both shapes, per-channel
    and per-tensor, NPU and `--no-offload`: 64/64.
  - The NPU vmfb is 42 KB over a standalone build, not the 3.5 MB of a
    second copy of the weights.

**Tests.** `rocket_quantize_per_tensor_weight.mlir`,
`rocket_quantize_asymmetric_pads.mlir` (both modes),
`rocket_quantize_shape_set.mlir` (the taps refusal included) and
`rocket_quantize_shape_set_mismatch.mlir`.
- Expected bytes are ORT 1.28's own `quantize_static(QOperator,
  per_channel=False)` on the same tiny models, ranges pinned with
  `TensorQuantOverrides`.
- Lit 82/82, `cargo test -p rocket-compiler` 112/112, `cargo fmt --check`
  clean.

**Recipe, per-tensor.** As Phase 0's, with `--no-per-channel` on the script
and `--quantize-per-tensor` on the compile. The per-channel ranges file
works as is.

**Phase 1: `rocket-compiler calibrate`.** Run it on the same `.npy` inputs
the Python calibrator saw (write them out from `load_images` once). Gates:

- `ranges.json` is **bit-identical** to the phase 0 dump, every tap. If it
  isn't, diff the two augmented graphs and session options first.
- Then the whole chain matches end to end: compiled module and board outputs
  bit-identical to the Python-quantized model's.
- The ImageNet accuracy gate is then a confirmation, not the test: top-1
  within the 95% interval of the Python numbers (ResNet50 80.92, mnv2 71.89
  on the NPU).

### Phase 1 results (2026-11-29)

Bit-exact on every gate. With ORT's default thread count, `calibrate`
writes the same ranges as Phase 0's Python dump, tap for tap and byte for
byte, on all four variants. The modules built from them are identical to
the ones built from the Python ranges, except for the ranges file's hash in
the build record, and they give bit-identical board outputs, NPU and
`--no-offload`. The thread count turned out to change the ranges, so the
default pins it to 1 (difference 1 below).

**What landed** (`rocket-compiler/src/calibrate/`, about 2,600 lines with
tests):

- **`rocket-compiler calibrate --input m.mlir --onnx m.onnx
  --calibration-inputs dir/ --output ranges.json`**, plus
  `--quantize-residual-skip`, `--quantize-classifier` and
  `--quantize-exclude` as in `compile`.
  - `--also-output OPTIONS=PATH` (repeatable; OPTIONS is `none` or a comma
    list of `residual-skip`, `classifier`, `exclude:NODE`) writes another
    option set's file from the same run. The model runs once over the union
    of the sets' tensors. That is Phase 0 note 6.
  - `--onnxruntime-lib`, `--intra-op-threads` (default 1, see below) and
    `--save-augmented PATH`.
- **Taps** (`mod.rs`). The `rocket-quantize-taps` pass runs through
  `ireeCompilerInvocationRunPassPipeline` on one parse of the import, once
  per option set. It writes to a temporary file, which is read back with
  `serde_json`; that crate was already in `Cargo.lock` through
  `iree-rocket-hal`.
  - Each tap maps to its ONNX tensor by op ordinal, the way the script's
    `tap_tensor_name` maps it.
  - Checks: the ordinal exists, the node name matches where the import kept
    it, the tensor has the tap's shape (from the graph inputs, outputs or
    `value_info`, in ORT's precedence, or from an initializer) and is a
    float activation, not an initializer. A tap with no recorded shape is an
    error too. Any mismatch fails the run, so no tap is ever skipped.
  - A `Gemm:k:product` tap is checked against the plain-classifier form
    `split_gemms_for_quantization` splits, and is named as the script names
    it: `<out>_matmul`.
- **The augmented graph** (`onnx.rs`): the raw protobuf reader plus
  append-only writer the risks section recommends. Nothing new went into
  `Cargo.toml`'s protobuf side.
  - The model bytes are copied as they are. The `graph` field is re-emitted
    as the original graph bytes followed by the new nodes, initializers and
    outputs, under a new length.
  - Reading needed only nodes (op type, name, domain, inputs, outputs, int
    and float attributes), initializers (dims, type, `raw_data`,
    `float_data`, `external_data`) and value infos.
  - A unit test checks that every byte outside the additions survives,
    including unknown fields.
- **ORT** (`ort.rs`). `vendor/onnxruntime/` holds `onnxruntime_c_api.h` and
  `onnxruntime_ep_c_api.h` from 1.23.2 (API 23), unmodified, out of the
  `Microsoft.ML.OnnxRuntime` NuGet package, with their sha256s. bindgen
  binds only the types.
  - `libloading` opens the library from `--onnxruntime-lib`, then
    `$ORT_DYLIB_PATH`, then the loader's search for `libonnxruntime.so(.1)`.
    It looks up `OrtGetApiBase` and calls `GetApi(23)`.
  - The session is created from memory with `ORT_DISABLE_ALL` and the
    default CPU provider. The external-initializer folder config entry is
    set when an initializer is external.
  - Without a library the error names the pip wheel's
    `onnxruntime/capi/libonnxruntime.so.<version>`. The release binary's
    `NEEDED` is libc, libgcc_s and ld-linux only, so neither compiling nor
    the `.deb` depends on ORT.
- **Inputs and merge** (`npy.rs`, `ranges.rs`).
  - `.npy` files are read in name order with their header parsed: versions 1
    to 3, little-endian numeric dtypes, C order. Fortran order, big-endian
    data and a wrong data length are refused.
  - A file holds one sample, or a stack along a leading batch dimension when
    the model's batch is 1. So `calib.npy` itself works too.
  - The merge is `np.nanmin`/`np.nanmax` across inputs; on a `0.0`/`-0.0`
    tie the earlier value stays, as with numpy's `minimum`.
  - `ranges.json` is written in Phase 0's layout with Python's float `repr`.
    After `inputs` it adds `onnxruntime` (the version string), `machine`
    (arch, CPU model, CPU count, the SIMD flags ORT dispatches on) and
    `intra_op_threads`. `rocket-quantize` ignores all three.

**Recipe** (`lib` is a `libIREECompiler.so` with the plugin; the prepared
model and its import as in Phase 0's recipe):

```sh
python -c "import numpy as np; a = np.load('calib.npy'); \
  [np.save(f'calib/calib_{i:03d}.npy', a[i:i+1]) for i in range(len(a))]"
rocket-compiler calibrate --iree-compiler-lib lib --onnxruntime-lib libonnxruntime.so.1.28.0 \
  --input m.prepared.mlir --onnx m.prepared.onnx --calibration-inputs calib \
  --output m.ours_pc.ranges.json --also-output classifier,residual-skip=m.ours_skip_cls_pc.ranges.json
rocket-compiler compile --input m.prepared.mlir --quantize-ranges m.ours_skip_cls_pc.ranges.json \
  --quantize-residual-skip --quantize-classifier --output m.vmfb
```

**Gates.** `main` @ `8c0534d` plus this change, a scratch `libIREECompiler`
relinked from it (patch 0003), and Phase 0's prepared ONNX, imports and
Python ranges files. Calibration ran on the accuracy gate's 500 `calib.npy`
images as 500 `.npy` files, with the ORT 1.28.0 build from the optimum-onnx
venv that Phase 0 used, on the same machine: laplace, a 16-core Ultra 7
255H. The board was `orangepi` at 600 MHz, on a runtime built from this
branch, running one `iree-run-module` on Phase 0's 8 ImageNet images.

| model | variant | taps | ranges vs Python (`--intra-op-threads 0`) | module vs Python-ranges module, NPU / `--no-offload` | board NPU bit-identical | board `--no-offload` bit-identical |
|---|---|---|---|---|---|---|
| MobileNetV2 | `ours_pc` | 63 | identical, tap section byte for byte | identical / identical | 8 / 8 | 8 / 8 |
| MobileNetV2 | `ours_cls_pc` | 65 | identical | identical / identical | 8 / 8 | 8 / 8 |
| ResNet50 | `ours_pc` | 70 | identical | identical / identical | 8 / 8 | 8 / 8 |
| ResNet50 | `ours_skip_cls_pc` | 73 | identical | identical / identical | 8 / 8 | 8 / 8 |

- **Ranges.** Each variant's `fingerprint`, `options`, `inputs` and every
  tap's `index`, `tensor`, `min` and `max` are equal, and the `"taps"`
  sections are byte-identical text. One run per model covers both of its
  option sets: 65 tensors for MobileNetV2, 73 for ResNet50.
- **"Identical" modules.** After the Python file's sha256 is swapped for
  the `calibrate` file's in the Python-ranges module, the 8 bytes still
  different are both CRC32 fields of `module.fb`, its local header and its
  central-directory entry, and each holds its own module's CRC. The record
  has to differ: the two files differ in their `source` and provenance
  lines. The same comparator reports the 1-thread modules as different (94
  bytes on MobileNetV2 `ours_pc` NPU).
- **Board.** 64 / 64 outputs are bit-identical to the Python-ranges
  modules'. The default 1-thread ranges give different outputs, as they
  should: max |Δ logit| 0.13 on MobileNetV2 and 0.52 on ResNet50, with the
  same top-1 on all 64.
- **Accuracy** (10000 ImageNet validation images, NPU arm, on this branch's
  runtime, against the accuracy table's own NPU logits for the
  Python-quantized model):

  | model | variant | ranges | top-1 | vs the Python model (pp, 95%) | logits bit-identical |
  |---|---|---|---|---|---|
  | ResNet50 | `ours_skip_cls_pc` | `--intra-op-threads 0` | **80.92** | +0.00 ± 0.00 | 10000 / 10000 |
  | ResNet50 | `ours_skip_cls_pc` | default (1 thread) | 80.86 | -0.06 ± 0.19 (-49/+43) | 0 / 10000 |
  | MobileNetV2 | `ours_cls_pc` | `--intra-op-threads 0` | **71.89** | +0.00 ± 0.00 | 10000 / 10000 |
  | MobileNetV2 | `ours_cls_pc` | default (1 thread) | 71.79 | -0.10 ± 0.15 (-36/+26) | 817 / 10000 |

  The `--intra-op-threads 0` modules reproduce the table's logits bit for
  bit on every image. Those logits came from the Python model's import, an
  older compiler and an older runtime. The 1-thread ranges are within the
  interval on both models, with 98.5-98.8% top-1 agreement.
- **Older ORT.** The board-conversion venv's onnxruntime 1.23.2, the oldest
  supported, loaded through `$ORT_DYLIB_PATH`, gives byte-identical ranges
  to 1.28.0 at both thread settings, on all four variants. So the
  vendored API-23 header serves both, and the two builds' CPU kernels agree
  on this machine.
- **Tests.** Rust unit tests cover the `.npy` reader (header, versions 1 and
  2, scalars, refusals), the protobuf reader and appender (round trip, the
  untouched bytes and unknown fields preserved), the merge (NaN, signed-zero
  ties), Python's float `repr` (cross-checked against CPython on 200,000
  random f32 bit patterns once, outside the suite), the tap mapping and its
  errors, the Gemm product's transposed weight, and the library lookup
  order. `cargo test -p rocket-compiler` 129/129, lit 78/78, `cargo fmt
  --check` clean.

**With the Phase 0 follow-up.** `--quantize-per-tensor` changes no tap and
isn't in the fingerprint, so one `calibrate` file serves both weight modes
and `calibrate` has no such flag. For a shape set, calibrate the
single-shape import of one of its shapes (`<stem>.shapes/<tag>/<stem>.mlir`,
with that shape's ONNX). `rocket-quantize-taps` refuses the set itself, and
the file then quantizes every body.

**Cost:** MobileNetV2 6-8 s and 210 MB; ResNet50 30-48 s and 600 MB, for
500 inputs and both option sets, the IREE parse included.

**What turned out differently from the plan:**

1. **The intra-op thread count changes the ranges.** On MobileNetV2, 1, 2,
   4 and 8 threads give four different sets of ranges, differing from the
   16-thread default in 38-43 of 63 taps, by up to 9 ulp (median 2). 15, 16
   and 17 threads give the default's. ResNet50 differs in 68 of 70 at one
   thread. ORT's conv kernels evidently split their reductions by thread
   count.
   - So the default is `--intra-op-threads 1`, as the risks section said,
     which gives one answer per ORT build and CPU instruction set whatever
     the core count.
   - The Python script calibrates with ORT's default, one thread per
     physical core, so its ranges belong to the core count of the machine
     that ran it. The bit-identity gate therefore ran with
     `--intra-op-threads 0`, which reproduces the script on the same
     machine.
   - The 1-thread ranges are a different calibration of the same model, at
     the same accuracy (above).
2. **ORT's `augment_graph` writes `keepdims=1` plus a `Reshape` to `[-1]`**,
   not `keepdims=0` as this note said. `calibrate` writes the same form,
   with the nodes appended rather than inserted before each tensor's first
   reader; ORT orders the nodes itself. min and max are exact, so the form
   cannot change a value.
3. **The classifier product comes from a MatMul beside the Gemm, not a
   split.** The augmented graph keeps the Gemm and adds `MatMul(A, B')`.
   B' is a new initializer holding the weight transposed once, which is
   what the script's split stores. Because it is a constant, ORT prepacks
   it as it does in the split graph; a `Transpose` node in front would not
   be a constant. Only the product is tapped, so the Gemm's own output
   never matters.
4. **Python's float `repr` breaks ties to even.** When an f32 widened to
   f64 lies exactly halfway between two shortest round-trip strings, Rust's
   `{:e}` takes the upper one and David Gay's `dtoa` the even one:
   -87.881378173828125 prints as `-87.88137817382812` in Python and
   `-87.88137817382813` from Rust. One MobileNetV2 tap hit this. The value
   was right either way; byte-identical text needed the port.
5. **Not done.**
   - A model with external data. The code sets ORT's
     `session.model_external_initializers_file_folder_path` and reads an
     external classifier weight itself, but no model over 2 GB was run.
   - Multi-input models (`calibrate` refuses them), non-f32 taps, and
     calibrating on the board (aarch64): neither was attempted.
   - The doc's other names for inputs. `.npy` only, as planned.

**Sections (2026-11-29).** `--place` rules choose what `--quantize-ranges`
quantizes: only the `int8` rules' nodes, or the whole model minus the
`fp16`/`f32` rules' nodes. The scope reaches both passes as
`rocket.quantize_sections` and is in the fingerprint, so `calibrate` takes
the same `--place` rules. A node outside it is planned like a
`--quantize-exclude` one. See device-placement-design.md,
[Phase 3, int8 sections](device-placement-design.md#phase-3-int8-sections-results-2026-11-29).

**Phase 2: switch the default.** The docs point at `calibrate` plus
`--quantize-ranges`. `quantize_onnx_int8.py` stays, frozen, as the
reference phases 0 and 1 compare against. Delete its workarounds only once
nothing calls them.

### Phase 2 results (2026-11-29)

`rocket-compiler calibrate` plus `compile --quantize-ranges` is now the
documented way to quantize, with one copy-pasteable recipe
([onnx-to-numbers.md step 9](onnx-to-numbers.md#9-int8-quantize-inside-the-compiler)).
Run verbatim from a clean shell, the recipe rebuilds Phase 1's gate module
byte for byte. On the board, the new default's accuracy is within the 95%
interval of the published numbers. `quantize_onnx_int8.py` is frozen, and
none of its workarounds could be deleted: every one is still on the path of
a reference something gates against.

**What landed:**

- **`tools/quantize_prepare.py`**, the one Python step that stays. It pins
  the batch and runs `quant_pre_process`, the same two calls the script makes
  (`pin_batch` is copied, so the frozen script stays self-contained). Its
  output is byte-identical to the script's `--keep-prepared`. It writes the
  calibration inputs as one `.npy` per sample from three sources: images
  through `--torchvision-weights` (`imagenet_preprocess.py`, shared with the
  accuracy gate), an already-preprocessed array (`--calibration-npy`), or
  `--synthetic-calibration`. `--print-onnxruntime-lib` names the
  `libonnxruntime.so` in that Python's onnxruntime wheel.
- **Docs.** The recipe and the known limits are in
  [onnx-to-numbers.md step 9](onnx-to-numbers.md#9-int8-quantize-inside-the-compiler).
  There are pointers to it in the README, `developer-tools.md`,
  `pip/README.md`, the `.deb`'s description, the BYO record and the
  accuracy gate, and `calibrate`'s and `--quantize-ranges`' help text names
  it. The BYO path (`qoperator_expand.py` at import) is unchanged and still
  documented.
- **The pip wheel** gains `rocket-quantize-prepare`. When `$ORT_DYLIB_PATH`
  is unset, its `rocket-compiler` launcher sets it to the wheel environment's
  onnxruntime (found with `importlib.util.find_spec`, without importing it),
  so `calibrate` needs no flag. `pip/tests/smoke.sh` has an int8 stage:
  prepare, import, `calibrate`, then `compile --quantize-ranges
  --strict-offload`. It passed on a wheel built from the latest nightly
  tarball (a2997af, which predates `calibrate`) with this branch's
  `rocket-compiler` swapped in. That run took onnxruntime 1.32.0 from the
  index, newer than any version Phase 1 ran.
- **The accuracy gate** has `rc_*` variants (`tools/accuracy_gate/`): the
  prepared model, `calibrate` at its default, and `compile
  --quantize-ranges`, scored against the matching `ours_*` variant's NPU
  arm. They have no ORT arm, since no quantized `.onnx` exists.
- **The script is frozen**: its docstring (and so its `--help`) opens with
  "FROZEN REFERENCE", `--help` ends with the replacement, and each run says
  so on stderr. Its output is unchanged: `ours_cls_pc` for MobileNetV2 has
  the accuracy gate file's md5.

**Gate: the recipe, verbatim.** The recipe was run under `env -i` on
MobileNetV2 `ours_cls_pc` (`--quantize-classifier`), with the accuracy
gate's `calib.npy` passed as `--calibration-npy`. Every intermediate matches:

| step | output | equal to |
|---|---|---|
| `quantize_prepare.py` | `mobilenet_v2.prepared.onnx` | Phase 0's prepared ONNX (the script's `--keep-prepared`), md5 |
| `import_onnx.py` | `mobilenet_v2.prepared.mlir` | Phase 0's import, md5, with or without the oracle |
| `calibrate` (1 thread) | `mobilenet_v2.ranges.json` | Phase 1's default-thread ranges file, md5 |
| `compile --quantize-ranges` | `mobilenet_v2.int8.vmfb` | Phase 1's `ours_cls_pc` 1-thread NPU module, **byte for byte** |

- The module is identical only with Phase 1's compiler held fixed: its
  scratch `libIREECompiler` and the transform spec at `8c0534d`, both of
  which the build record hashes. The run added only what a source build
  needs and the nightly tarball does not: `IREE_COMPILER_LIB` and the
  embedded linker path, which Phase 1's compile also passed.
- With `main`'s spec (`5f109e2`, #173, the fp16 max pool) the module
  differs only in the spec's hash and the two zip CRC32s over it. #173
  doesn't touch this model.
- ResNet50 through the accuracy gate's `rc_*` path: its ranges file is
  byte-identical to Phase 1's 1-thread file as well.

**Gate: accuracy with the new default.** On 10000 ImageNet validation
images, NPU arm, orangepi at 600 MHz, cpu4-7. The runtime was Phase 1's
board build, whose sources are unchanged since. The compiler was a scratch
`libIREECompiler` relinked from `main` @ `5c295e7` (lit 82/82 on it).
"Python model" is the accuracy table's `ours_*` NPU arm, the published
number.

| model | variant | weights | top-1, new path | top-1, Python model | new vs Python (pp, 95%; lost/gained) | top-1 agreement | vs fp32 ORT (pp, 95%) |
|---|---|---|---|---|---|---|---|
| ResNet50 | `rc_skip_cls_pc` (recommended) | per-channel | **80.86** | 80.92 | -0.06 ± 0.19 (-49/+43) | 98.54% | -0.41 ± 0.34 |
| ResNet50 | `rc_skip_cls` | per-tensor | 79.28 | 79.27 | +0.01 ± 0.12 (-18/+19) | 99.48% | -1.99 ± 0.48 |
| MobileNetV2 | `rc_cls_pc` (recommended) | per-channel | **71.79** | 71.89 | -0.10 ± 0.15 (-36/+26) | 98.79% | -0.24 ± 0.32 |
| MobileNetV2 | `rc_cls` | per-tensor | 66.77 | 66.87 | -0.10 ± 0.10 (-19/+9) | 99.46% | -5.26 ± 0.65 |

- Every interval contains zero. MobileNetV2 per-tensor is the closest call:
  -0.10 with a half-width of 0.1035, so its interval just reaches it.
- **The two per-channel rows reproduce Phase 1's 1-thread logits bit for
  bit on all 10000 images.** That is the same measurement on a module from
  this recipe, `main`'s compiler and `main`'s spec. So Phase 1's accuracy
  result carries over to the documented path unchanged. The per-tensor rows
  are new.
- Against the Python model, 0, 0, 817 and 4387 of 10000 images have
  bit-identical logits (the order of the table), and max |Δ logit| is 0.82,
  0.36, 0.33 and 0.20. That is a few-ulp change in most ranges, propagated.
- The per-image medians were 19.8, 18.8, 9.8 and 8.9 ms. They come from the
  same runner as the accuracy table's, but with a newer compiler and
  runtime, and are no timing claim.
- Board thermals: 53.6 °C peak (NPU arms only; no `--no-offload` arm was
  run).

**The thread-count consequence.** The new default calibrates on one
onnxruntime thread, and the script calibrated on one per physical core (16
on laplace). So the ranges behind the published `ours_*` rows and the ones
the documented path writes differ by a few ulp in most taps (Phase 1,
difference 1). The rows above are that difference measured end to end.
`--intra-op-threads 0` on the same machine still reproduces the published
logits bit for bit (Phase 1). The table keeps the Python rows as the
reference and adds the new path's rows beside them.

**The script: who still calls it, and what stayed.** No function in
`quantize_onnx_int8.py` is dead. Each one is reached from its own `main()`,
and that path is the reference for:

| caller | uses | why it stays |
|---|---|---|
| `tools/accuracy_gate/accuracy_gate.py` `quantize` | runs the script for every `ours_*` variant; imports `pin_batch`, `ArrayCalibrationReader` for `ort_qdq*` | the published accuracy rows are its output |
| Phase 0 gate (this note's recipe) | `--keep-prepared`, `--prepare-only`, `--calibration-cache`, `--quantize-taps`, `--ranges-output` | the bit-exact comparison of the pass against ORT's quantizer |
| Phase 1 gate | the Python ranges, compared with `calibrate --intra-op-threads 0` | the bit-exact comparison of the calibration |
| `qoperator_expand.py` | nothing: the script imports *it* (`expand_contrib_qlinear_ops`) | the BYO import path, which stays |
| survey harness, CI, nightly | nothing | (see below) |

The workarounds the "Why bother" list names (`respell_per_channel_convs`,
`per_tensor_qlinear_matmuls`, `expand_contrib_qlinear_ops`,
`asymmetric_pad_convs`, `unfoldable_activations`), and the rest of its
rewrites, all shape the reference model those gates compare against.
Removing any one changes the reference. On the compiler side, the pass's
fidelity quirk for the bias next to a shared MaxPool (Phase 0 difference 2)
stays for the same reason. The reference is frozen, not retired, and the
quirk is inert on ResNet50. The script's default of excluding asymmetric-pad
convs is also left as it is (Phase 0 follow-up, "For Phase 2"): changing it
would move the reference, and the pass's behaviour is already the
documented one.

**Survey harness, CI, nightly: nothing to switch.** `tools/model_survey.py`
exports, imports and compiles float models, and its only int8 models are
ones a user brings. The workflows (`ci.yml`, `nightly.yml`,
`iree-build.yml`) never run the script; the wheel's smoke test now runs
the new path. The board set's int8 modules were built by hand in September
with the script and synthetic calibration. No harness rebuilds them, so
their numbers stay as recorded.

**Tests.** `cargo test -p rocket-compiler` 130/130, lit 82/82 (relinked
`main` lib), `cargo fmt --check` clean, `pip/tests/smoke.sh` ok as above.

**Still open after Phase 2**, stated in the docs rather than fixed:

- Single-input models only, and f32 taps only.
- No external-data (>2 GB) model has been run.
- Conv, max pool, residual add and the classifier Gemm only. There is no
  MatMul rule, so transformers keep their matmuls float. Their int8 route is
  a model onnxruntime already quantized (BYO).
- `calibrate` has run only on x86_64.
- `quant_pre_process` still runs in Python (the risks section's open
  question).
- ~~`rocket-compiler/src/numerics.rs` still tells a user to quantize an
  `int8` placement rule's section "with tools/quantize_onnx_int8.py".~~
  Closed by #179: `--place ... int8` on a float section now quantizes it
  through `rocket-quantize`, and `numerics.rs` no longer names the script.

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
  *Phase 1: the second, `calibrate/onnx.rs`. Reading also needed two Gemm
  attributes and the classifier weight's data, nothing more.*
- **External data.** Models over 2 GB (ViT-L scale) keep their weights in
  side files. Write the augmented model next to the original so relative
  paths still resolve. Alternatively, create the session from bytes and point
  ORT at the folder with the
  `session.model_external_initializers_file_folder_path` config entry.
  *Phase 1 takes the second route, but no external-data model has been run
  yet.*
- **Bit-exactness is per build and per machine.** ORT's CPU kernels pick
  their code by CPU feature (AVX2 vs AVX-512), and possibly by thread count.
  Record the ORT version and the machine in `ranges.json`. Phase 1 checks
  whether the intra-op thread count changes any range; if it does, pin it to
  1 for calibration.
  *Phase 1: it does (up to 9 ulp on MobileNetV2), so `calibrate` pins it to
  1 by default. See [Phase 1 results](#phase-1-results-2026-11-29),
  difference 1. 1.23.2 and 1.28.0 gave the same ranges on laplace.*
- **Packaging.** Pop/Ubuntu 24.04 has no libonnxruntime package. It's an
  optional runtime dependency, found by flag or environment variable, and
  never a Depends of the `.deb`. `calibrate` fails with a message naming
  the pip wheel's copy when it can't find a library.
  *Phase 1: so it is; the release binary links no ORT library.*
- **`quant_pre_process`** (symbolic shape inference in Python with sympy,
  plus ORT's basic graph optimizations, which the C API could reproduce
  with `SetOptimizedModelFilePath`) stays in Python for phases 0 and 1, so
  the graphs line up. Later question: are the importer's own shape
  inference and our exporter's constant folding (it already folds
  BatchNorm) enough without it? Answer it with the accuracy gate, not by
  assumption.
- **Asymmetric pads**: resolved (Phase 0 follow-up). The QLinearConv
  segfault is still there on IREE 3.14. The QDQ form compiles and is
  correct on the board, so per-tensor convs with asymmetric pads are
  written as QDQ.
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
