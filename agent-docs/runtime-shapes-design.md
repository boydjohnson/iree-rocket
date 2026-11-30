# Runtime shapes: survey and design (2026-11-28)

Status: **Phases 0, 1, 2, 3 and 4 done**, plus the QDQ matmul on a symbolic M
and the runtime hardening D1/D2.
- [Phase 0](#phase-0-results-2026-11-28): symbolic-H/W ResNet50 and
  MobileNetV2 compile with the shipped spec and match `--no-offload` on the
  board at three resolutions; static builds are byte-identical.
- [Phase 1](#phase-1-results-2026-11-28): `--dim NAME=LO:HI` at import reaches
  admission. BERT with a symbolic sequence length offloads all 72 matmuls (0
  before) and runs at static speed; static builds are byte-identical.
- [Phase 2](#phase-2-results-2026-11-28): the layout contract, packed weights,
  the depthwise pad fold and the pool matchers work on symbolic extents.
  - MobileNetV2 ranged 128:256 compiles to the static build's exact site
    and edge counts, and runs at its speed.
  - ResNet50 symbolic goes from 80.8 to 39.4 ms (static 28.8).
- [Phase 2, the stem](#phase-2-the-stem-2026-11-28): the space-to-depth stem
  rewrite works on symbolic extents. ResNet50 ranged 128:256 compiles to the
  static build's NPU site and edge counts and runs in 30.2 ms against static's
  28.8.
- [Phase 3](#phase-3-results-2026-11-28): the QDQ int8 path works on symbolic
  extents, so stock ONNX Runtime per-channel QDQ MobileNetV2 and ResNet50
  stay int8 end to end. At 224 the symbolic NPU builds are **bit-exact**
  against the static int8 modules.
- [Phase 4](#phase-4-results-2026-11-28): shape sets, with `--place` and
  `--strict` per body.
- [D1 and D2](#d-runtime), the runtime hardening (2026-11-29). An
  element-wise extent past 8192 is refused with `INVALID_ARGUMENT`, and so is
  a dispatch whose filter differs from the one its packed weights were packed
  for, which the compiler now records (`packed_filter`).

What closed, by phase (every row is taken from the phase's own results
section; the survey below it is the 2026-11-28 starting point):

| survey item | closed by | evidence in this file |
|---|---|---|
| A: compile errors on `?` (W1, W2, requant-epilogue empties); F: audit printing and `deferred` accounting | [Phase 0](#phase-0-results-2026-11-28) | symbolic ResNet50 CPU sites 71 -> 6 (static: 6); static builds byte-identical |
| B conv and matmul admission, E: admission against a bound | [Phase 1](#phase-1-results-2026-11-28) | BERT `sequence_length=1:512`: 0 -> 72 matmuls on the NPU |
| B pooling and element-wise `dim_bounds`; C layout contract, compaction, packed weights; depthwise pad fold; space-to-depth stem | [Phase 2](#phase-2-results-2026-11-28), [the stem](#phase-2-the-stem-2026-11-28) | ResNet50 symbolic 80.8 -> 39.4 -> 30.2 ms (static 28.8) |
| B QDQ conv rewrite, signed residual add and max pool, global average pool divisor, QDQ Gemm / MatMul | [Phase 3](#phase-3-results-2026-11-28), [the QDQ matmul](#phase-3-the-qdq-matmul-2026-11-28) | symbolic NPU int8 builds bit-exact against the static int8 modules at 224 |
| D: runtime hardening (EW envelope, packed filter) | [D1 and D2](#d-runtime), 2026-11-29 | `INVALID_ARGUMENT` on an out-of-envelope extent or a mismatched packed filter |
| Shape sets (design section 5) | [Phase 4](#phase-4-results-2026-11-28) | each specialization bit-exact against its standalone build |

Still open: symbolic batch (DS2, out of scope; see *Phases and gates*). The
rest of table B (grouped to block-diagonal, patchify, `rocket-unbatch-matmul`,
defer-softmax) is not claimed closed by a phase section above.

This updates
[DYNAMIC_SHAPES.md](../DYNAMIC_SHAPES.md) (2026-09). That file read the
code; this one ran symbolic models through the compiler and on the board.
It also covers everything built since September: the layout contract, lazy
compaction, packed weights, the QDQ int8 path and epilogue fusion. It sits
under the ONNX-in plan in
[device-placement-design.md](device-placement-design.md) (#135).

The goal, as two steps today (`--dim` belongs to `tools/import_onnx.py`;
`rocket-compiler compile` takes `--input` MLIR and `--output`, and does not
read ONNX):

```bash
tools/import_onnx.py model.onnx --out-dir out --dim batch=1 \
    --dim height=128:512 --dim width=128:512    # writes out/model.mlir
rocket-compiler compile --input out/model.mlir --npu --cpu --output model.vmfb
iree-run-module --module=model.vmfb --input=1x3x320x256xf32=@x.bin ...
```

Here the ONNX `dim_param` names survive into the compiler. Each one is pinned
to a value, bounded by a range, or given a set of values. Every NPU decision
that used to need a static extent is made against the bound instead, and the
runtime fills in the real extents per invocation.

## Headline (measured 2026-11-28, `main` @ `7c9169a`, board `orangepi` @ 600 MHz)

*Historical: the Headline through section F (down to "Design") was written
before Phase 0. The compile walls it reports (claim 2: W1 and W2; claim 3:
the W2 workaround) were fixed in [Phase 0](#phase-0-results-2026-11-28), and
the open items in B, C, E and F were closed by
[Phase 1](#phase-1-results-2026-11-28) (E, admission),
[Phase 2](#phase-2-results-2026-11-28) (C, layout and packed weights, and
the pooling and element-wise bounds in B) and
[Phase 3](#phase-3-results-2026-11-28) (the QDQ and int8 rows of B). See
the "What closed, by phase" table at the top. Read this region for the
reasoning and the baseline numbers, not as a to-do list. Source line numbers
quoted in it are from 2026-11-28 and have drifted.*

1. **Symbolic H/W already runs on the NPU, correctly, from one vmfb.** It
   needed one upstream fix and one of our passes switched off. ResNet50 fp16
   and MobileNetV2 fp16 were compiled once each with
   `pixel_values: [1, 3, height, width]` and run at 224x224, 160x192 and
   256x320:

   | model | resolution | max abs logit diff, NPU vs `--no-offload` | top-1 / top-5 |
   |---|---|---|---|
   | ResNet50 | 224x224 | 0.0156 | same / 5 of 5 |
   | ResNet50 | 160x192 | 0.0156 | same / 5 of 5 |
   | ResNet50 | 256x320 | 0.0078 | same / 5 of 5 |
   | MobileNetV2 | 224x224 | 0.0132 | same / 5 of 5 |
   | MobileNetV2 | 160x192 | 0.0156 | same / 5 of 5 |
   | MobileNetV2 | 256x320 | 0.0078 | same / 5 of 5 |

   The NPU took 230 interrupts during one ResNet50 256x320 inference and 0
   during the CPU arm, so the work really ran there. All 53 ResNet50 convs and
   all 52 MobileNetV2 convs reached Rocket dispatch sites. The audit marks
   them `deferred` ("the runtime plans this at dispatch").

2. **With today's pipeline, every symbolic import fails to compile.** That
   covers symbolic H/W and symbolic batch alike. Two walls, in order:
   - **W1, upstream MLIR.** `PushDownUnPackThroughPadOp`
     (`third_party/llvm-project/mlir/lib/Dialect/Linalg/Transforms/DataLayoutPropagation.cpp:1362`)
     builds the unpack destination from `padOp.getResultType().getShape()`,
     so a `?` dim gets a `tensor.empty` with no size operand. The spec reaches
     it through `iree-preprocessing-convert-conv-to-channels-last`'s
     propagation patterns, on any padded conv or pool. Plain `iree-compile`
     never runs that pass, so it compiles the same files fine. The fix below
     was relinked into a scratch `libIREECompiler.so` and clears it:

     ```cpp
     ReifiedRankedShapedTypeDims reified;
     if (failed(reifyResultShapes(rewriter, padOp, reified)))
       return failure();
     Value outputUnPack = tensor::EmptyOp::create(
         rewriter, loc, reified[0], padOp.getResultType().getElementType());
     ```

     It belongs upstream and, until it lands, in `iree-build/patches/`.
     That is the directory `apply-iree-patches.sh` (#136) already applies.
   - **W2, ours.** `rocket-fuse-conv-relu6` fails with "operand #0 does not
     dominate this use". `FuseConvResidualRelu`'s NCHW path builds a
     `tensor.empty` from `getDimSize` (`RocketFuseConvRelu6Pass.cpp:1038-1044`).
     It also creates ops before its `:1048` shape check returns `failure()`.
     The board runs above were compiled with this pass swapped for
     `canonicalize`. No other spec pass failed on these three models.

3. **Switching that pass off is not free, and the static-only passes are where
   the speed is.** Removing `rocket-fuse-conv-relu6` alone turns static
   ResNet50 from 6 CPU dispatch sites and 66 packed NPU edges into 71 CPU sites
   and 0 packed edges. The bias, ReLU and residual epilogues all go back to
   the CPU, and so does chaining. In a symbolic model the layout contract is
   off anyway (see C below). So the symbolic build runs the *September* NPU
   path: correct, and missing most of P2. No clean timing was taken, because
   another job started on the board during the attempt.

4. **Symbolic batch puts every conv on the CPU.** This is DS2, now measured.
   MobileNetV2 with `[batch, 3, 224, 224]` compiles past W1/W2 to 1 Rocket
   dispatch site (the classifier matmul) and 55 CPU sites.

5. **Not bit-identical to the static build.** ResNet50 symbolic at 224 vs
   static at 224, same compiler and spec: max abs diff 0.0156 (one f16 ulp at
   these logit magnitudes). That's a hypothesis: CPU codegen for the
   dynamically shaped glue picks a different reduction order. Any gate that
   compares a symbolic build against a static one has to be tolerance-based.
   This is the first case in the repo where the same model and input don't
   give the same bits.

To reproduce:

1. On the ONNX graph input, delete `graph.value_info`, set or clear
   `dim_param`s, and re-run `onnx.shape_inference.infer_shapes`.
   MobileNetV2 is `~/projects/iree-compile-x86_64/mobilenetv2.onnx` with
   H/W turned into `dim_param`s; ResNet50 is
   `~/projects/iree-host-tools/resnet50-b1.fp16.onnx` with
   `num_channels=3`.
2. `iree-import-onnx --opset-version 20`.
3. `rocket-compiler compile --iree-compiler-lib <relinked lib>`. The
   relink swaps only the `DataLayoutPropagation.cpp.o` member of
   `libMLIRLinalgTransforms.a` and relinks an existing scratch compiler
   build, which takes 15 s.

Run on the board with `--device=rocket --device=local-task`, in that order.
The reverse order segfaults every Rocket module, static ones included.

## What is already dynamic-ready

- **Every executable kind resolves its shape per dispatch** from push
  constants: conv (dense, depthwise, int8, requant, per-channel, grouped,
  residual epilogue), pooling, the three element-wise kinds, and matmul
  including row-major output (`rocket-hal-driver/src/executable.rs:337`,
  `:565`, `:739-783`, `:833`, `:948`, `:1094`, `:1221`). The decoder accepts
  `runtime_dimensions` on all of them except the deprecated
  `FullyConnectedDef`.
- **The driver never assumes a binding has a compile-time size.** It checks
  `needed <= binding.length` at record time and writes a prefix at execute
  time, so IREE's upper-bound allocations are fine.
- **Every runtime cache is keyed safely.** The weight-cache key has no
  spatial extent, and packed weights depend only on kernel, channels and
  element size (`rocket-core/src/weights.rs:993`). Constant sync is keyed on
  the buffer generation. Multicore fan-out, multi-task jobs and the
  row-major choice are all decided per dispatch. There is no plan memo, so
  nothing keyed on a shape can go stale.
- **Indirect command buffers are off** (`rocket-compiler/src/main.rs:296`),
  so each recording bakes in the current constants.
- **The spec's conv matchers** use `dims_equal [-1]` on image and channel
  dims, and every `@call_rocket_*` helper is written over `?`.

## What needs work

### A. Compile errors on `?` (invalid IR). All three fixed in Phase 0.

| site | what breaks | fix |
|---|---|---|
| W1, upstream `PushDownUnPackThroughPadOp` | static `tensor.empty` | patch above; upstream it |
| W2, `FuseConvResidualRelu` (`RocketFuseConvRelu6Pass.cpp:1038-1048`) | static inverse-transpose empty; ops created before bail | `getMixedSizes`; check before creating |
| `RocketFuseInt8RequantEpiloguePass.cpp:567,630,670,689` | `EmptyOp(accType.getShape())` on `?` H/W (read, not run) | `getMixedSizes` |

The int8 rows were not run: no symbolic int8 model was compiled for this
note.

### B. Silent or misleading declines (correct, lose the NPU or a speed-up)

| area | needs static | what a bound would buy |
|---|---|---|
| batch (every conv matcher, `Conv2DDef`, helpers) | N == 1 | nothing: needs a wire field or a per-N loop (DS2) |
| conv admission, Cin/Cout/kernel (`RocketPlanQuery.cpp:63-69`) | channels | admits with `hi` (E below) |
| **matmul admission: M is treated as a channel** (`RocketPlanQuery.cpp:140-147`) | M | a symbolic sequence length offloads; today it is declined as "dynamic channel counts" |
| f32 EW add/sub/mul `dim_bounds` (spec `:7052-7058`, seq <= 197) | all dims | `util.assume.int` already reaches `dim_bounds` via `tensor.dim` |
| pooling / int8 pool `dim_bounds` (`:7241`, `:7294`) | H, W, C | same |
| QDQ conv rewrite (`RocketFuseQdqConvPass.cpp:1053`, `:1198`) | whole acc shape | **the whole int8 path**: requant, per-channel, dead-channel fold |
| QDQ Gemm as a 1x1 conv (`:1366`, `:1436`), QLinear Gemm (`RocketTransposeQuantizedConvPass.cpp:237`) | M | M as a runtime row count |
| int8 signed residual add, QDQ max-pool (`RocketFuseInt8QdqPass.cpp:473`, `:630`) | all | `getMixedSizes` |
| global avgpool integer dispatch (`:764-776`) | H x W folded into the requant ratio | needs a runtime divisor: a real design change |
| depthwise pad fold, demote, promote-unclaimed (`RocketFoldConvPadPass.cpp:307`, `RocketDemoteConvInputsPass.cpp:332`, `RocketPromoteUnclaimedConvInputsPass.cpp:94`) | transpose chain | speed only; promote-unclaimed leaves an f16 CPU conv where the baseline has f32 |
| grouped to block-diagonal, patchify, space-to-depth stem | all | the ResNeXt, ViT and int8-stem paths |
| `rocket-unbatch-matmul` (`RocketUnbatchMatmulPass.cpp:119`) | batch, M, K, N | only batch must be static |
| defer-softmax (`RocketDeferSoftmaxNormalizationPass.cpp:308`) | N > D test | an upper bound |

### C. Layout contract, compaction, packed weights: correct but off

- `rocket-assign-layout` reads dims only from `arith.constant` push constants
  (`RocketDispatchQuery.h:92-118`). Every edge touching a `?` site is
  therefore dense with reader count 0, which means no chaining and no lazy
  compaction. `--strict-layout` will fail every symbolic model. Measured:
  0 NPU edges in every symbolic build.
- To turn it back on, the pass has to prove producer/consumer geometry
  equality symbolically (the same SSA dim, or `ValueBoundsConstraintSet::areEqual`)
  and prove divisibility. The pool cube needs pixel count % 4, which
  `util.assume.int`'s `udiv` can carry. The driver answers a declared-packed
  mismatch with `INTERNAL`, so the compiler may declare only what it proves.
- `rocket-pack-weights` needs constant W/H/M (`RocketPackWeightsPass.cpp:101-128`).
  Packing doesn't depend on them, so placeholder extents should do
  (hypothesis for matmul M).

### D. Runtime

1. **Done 2026-11-29: the EW envelope.** The resolver checked only for
   nonzero dims, and `Bits::new(width-1)` asserts on the 13-bit DPU cube
   fields (`elementwise.rs`, `builders.rs`). When this was written that
   assert aborted the process. Since #138, `dispatch` runs under
   `status::catch`, so it had become an `INTERNAL` from a panic in the
   middle of recording, after the foreign bindings were staged. Now:
   - `iree_rocket_hal::rocket::elementwise::validate_ew_geometry` states the
     envelope: each of width, height and channels is 1..=8192 (`EW_MAX_EXTENT`;
     the channel fields hold the count padded to 16, and 8192 is a multiple of
     16). The add, unary and LUT builders assert through it, with a message
     that names the bound.
   - `resolve_elementwise_geometry_with`, which every EW kind (unary, binary,
     LUT) resolves through, returns that refusal, and the record path maps it
     to `INVALID_ARGUMENT` before any work. A static template past 8192 is
     refused at decode.
   - The conv residual epilogue's EW task covers the whole output cube.
     `Conv2dExecutable::resolve_shape` (and `validate_template` for a static
     one) checks the output against the same envelope. This one was really
     exposed: a 1x1 conv at output width 8193 plans (the conv tiles the row),
     but its epilogue's EW task cannot.
   - Gates: `rocket-hal-driver` unit tests
     `elementwise_runtime_extent_past_envelope_is_refused` (unary, binary,
     channels: 8192 resolves, 8193 refused),
     `elementwise_static_extent_past_envelope_is_refused_at_decode`,
     `residual_epilogue_past_envelope_is_refused`, and
     `elementwise_builder_still_asserts_past_envelope`.
2. **Done 2026-11-29: packed weights are checked against the filter they
   were packed for.** The item's first premise was wrong: "refuse packed
   weights with runtime Cin/Cout/kernel" would refuse every packed model.
   - Every conv executable comes from `#rocket_dynamic_target`, which lists
     all six dims, Cin, Cout and the kernel included, in
     `runtime_dimensions`. `rocket-pack-weights` packs a dispatch only when
     its push constants are constants. A first cut that refused the
     combination at decode failed ResNet50 fp16 at `hal.executable.create`.
   - What closes it is recording the geometry:
     - **Schema.** A `PackedFilter { input_channels, output_channels,
       weights_height, weights_width }` struct, appended as the optional
       `Conv2DDef.packed_filter` and `MatmulDef.packed_filter` (a matmul's
       is `[K, N, 1, 1]`). See `rocket-schema/docs/compatibility.md`.
     - **Compiler.** `rocket-pack-weights` used to give an executable one
       `_packed` clone for every packed dispatch. It now makes one clone per
       (executable, groups, packed filter), and each records `packed_filter
       = array<i32: Cin, Cout, KH, KW>` in its target config. RocketTarget
       serializes it, and refuses it without `weights_packed` or, on a
       matmul, with a kernel other than 1x1. The first clone keeps the plain
       `_packed` / `_packed_g<G>` name; later filter shapes of the same
       executable get the symbol table's `_<n>` suffix.
     - **Runtime.** `Conv2dExecutable::check_packed_filter` and the matmul
       twin compare the resolved Cin/Cout/kernel (K/N) with the recorded
       filter in `resolve_shape`, and in `validate_template` for a static
       template. A mismatch is `INVALID_ARGUMENT`, with both filters on
       stderr. The field without `weights_packed` is refused at decode.
   - The record path also requires the binding to be *exactly* this
     dispatch's packed stream (`packed_weights_match`, `command_buffer.rs`).
     Before, it only had to be at least that long. This is the only check an
     executable built before `packed_filter` gets.
   - Cost, from ResNet50 fp16 compiled with and without this change:
     - Rocket executables 8 -> 26, because there are 21 distinct packed
       filters.
     - `.vmfb` +16.8 KB (0.03%).
     - Placement summary identical.
     - ResNeXt50 goes from 8 to 27 executables (+17.7 KB), BERT from 1 to 3
       (+1.8 KB).
   - Gates:
     - unit tests `packed_filter_mismatch_is_refused`,
       `packed_filter_without_packed_weights_is_refused_at_decode`,
       `static_template_must_match_its_packed_filter`,
       `packed_matmul_filter_mismatch_is_refused`,
       `decodes_the_packed_filter` and
       `packed_binding_must_be_exactly_this_dispatchs_stream`;
     - lit `rocket_pack_weights.mlir`: a second filter shape gets its own
       clone, and each clone carries its filter;
     - every packed executable in the three rebuilt models carries the field
       (decoded with `flatc --json`).
3. **Out-of-envelope is still a hard `INVALID_ARGUMENT` with no CPU
   fallback.** That is fine if the compile-time range is checked against the
   envelope (E below); then this is a backstop only.
4. **The caches degrade under many shapes, but stay bounded.** The weight
   cache refuses new entries once over budget and has no LRU. The scratch
   pool and `BufferCache` match exact size classes.

### E. Admission against a bound: small and local

`match.admitted` reads only operand types into
`rocket_plan_admission_desc_t`. `admit_conv` checks only ceilings plus the
int8 `Cout >= 16` floor, and `admit_matmul` checks only ceilings. So:
record `[lo, hi]` per axis in `RocketPlanQuery.cpp` instead of `kDynamic`,
from `ValueBoundsConstraintSet::computeConstantBound` on `{operand, dim}`.
Pass `hi` in the existing fields and check `lo` against the floors. The FFI
and ABI need no change. A dim with no bound declines with a message that
says so.

### F. Audit

- The shape line prints `kDynamic` raw:
  `-9223372036854775808x-9223372036854775808 Cin 3 Cout 64`.
- `deferred` is decided before the batch, form and stride checks. A `?`-batch
  conv therefore shows as deferred, not refused.
- Deferred candidates are excluded from `accepted()`. One that does offload
  is counted as `rocket_dispatch_sites_beyond_candidates` (52 of them on
  ResNet50) and attributed to pooling and EW. `--strict-offload` fails on
  every deferred candidate.

## Design

### 1. Names and ranges in, at import

ONNX gives each symbolic dim a name and no range. `iree-import-onnx` drops
the name, so every `?` is independent. Both inputs of a BERT then carry
unrelated `sequence_length` dims, and the compiler can't prove that the
`attention_mask` add matches the `input_ids` path.

Carry them the way torch already does. After import, rewrite the entry
function to open with one `torch.symbolic_int "height" {min_val, max_val}`
per `dim_param`, plus a `torch.bind_symbolic_shape` per argument. IREE's
`BindSymbolicShapes` already turns those into `util.assume.int` and
`flow.tensor.tie_shape`, and `createTorchToIREEPipeline` runs it for
`--iree-input-type=onnx` too (`plugins/input/Torch/PluginRegistration.cpp:122`,
`InputConversion/Passes.cpp:39`). Same name gives the same symbol, so
equality comes free. This is upstream machinery used as designed. **Unverified:**
whether `torch-onnx-to-torch` keeps the bind ops intact up to that pass. That
is the first probe.

The rewrite lives in the import step (route (a) of #135). It moves into
rocket-compiler with the name-preserving import.

### 2. The CLI

```text
--dim NAME=V          pin (today's behaviour, via import_onnx.py --dim)
--dim NAME=LO:HI      symbolic, bounded; every NPU decision uses HI, floors use LO
--dim NAME=V1,V2,...  a shape set: one static specialization per value (section 5)
```

As landed (Phase 4), the lists of a shape set are **zipped**, not
multiplied: `--dim height=224,160 --dim width=224,192` is two shapes. A name
given one value applies to every shape, and an element may be a range, which
makes that specialization a symbolic body.

- **Every `dim_param` must be named on the command line.** An unnamed one is
  an error, as in `import_onnx.py` today. A symbolic dim nobody bounded
  can't be admitted, and the user should learn that at compile time, not
  from an audit.
- `NAME=?` is the explicit "unbounded". It is allowed, and its ops go to the
  CPU with a message naming the dim.
- The ranges join the build record from the determinism contract (#135).
  The vmfb's bytes depend on them.

### 3. Compile-time admission, runtime planning

- **One helper, `rocket::extentBound(Value, dim) -> {lo, hi, static}`.** It
  goes through `ValueBoundsConstraintSet`, and every pass in B uses it
  instead of `hasStaticShape`. A pass that only needs a ceiling
  (admission, defer-softmax, the `dim_bounds` matchers) takes `hi`. A pass
  that rebuilds IR (the fusions, the QDQ rewrites) switches to
  `getMixedSizes` and needs no bound at all.
- **The envelope is checked at compile time against `hi`.** That is DS3's
  third option. The runtime `validate_conv_shape` stays as a backstop, and
  the audit says which bound admitted each op.
- **The planner still runs at dispatch.** Tile counts, CBUF splits and
  columns depend on the real H/W. The audit can additionally plan the `lo`
  and `hi` corners and print their job counts, so "how many jobs" doesn't
  become unanswerable.
- **Layout and compaction work over symbols.** Two dims are equal if the
  constraint set proves it, and alignment is proven from `util.assume.int`
  divisibility. Where neither is proven, the edge stays dense, as today.

### 4. Runtime

D1 (the EW envelope) and D2 (the packed-weights refusal) are small, needed
regardless, and come first. Both done 2026-11-29; see [D](#d-runtime). Nothing else changes: the runtime contract has
been dynamic since the wire format was written.

### 5. Shape sets: static specializations

The goal is "a range *or* a set of shapes". For a short list of shapes the
better build is **one static specialization per shape behind a dispatch on
the input dims**. That means one public function that compares
`hal.buffer_view.dim`s and calls `@main_graph$224x224` or
`@main_graph$320x256`. Each specialization keeps every static-only
optimization in B and C, and its bits equal the static build's (headline 5).
An optional `--dim NAME=LO:HI` alongside sends any other shape to a generic
symbolic body. What decides whether this is affordable is whether the weights
are shared: both bodies have to reference the same `util.global`s / resources,
or the vmfb doubles per shape. That is a measurement, not an assumption.

**Measured 2026-11-28; see "Phase 4 gate" below.**

- The weights are stored once without being shared by hand, and a second
  ResNet50 shape costs +16 KB.
- The dispatch must sit at the ABI level, around out-of-line bodies. An
  `scf.if` inside the model function defeats IREE's constant hoisting.

**Landed 2026-11-28; see "Phase 4 results".**

## Phase 0 results (2026-11-28)

What changed:

- **W1** is carried as
  `iree-build/patches/third_party/llvm-project/0001-linalg-push-unpack-through-pad-dynamic-dims.patch`.
  `apply-iree-patches.sh` now applies `patches/third_party/<repo>/*.patch`
  inside that nested submodule, since `git apply` run in iree-src can't reach
  into one. `configure-compiler-host.sh` runs it, so CI, the nightly and the
  `.deb` all carry the fix. It is still unfixed on llvm-project `main`, so
  it should also be sent upstream.
- **W2 had two bugs, not one.**
  - Torch spells the expand's `output_shape` as `tensor.dim` of the conv
    result, and `soleConsumer` counted those as consumers. So on a symbolic
    model no ReLU, ReLU6 or residual fusion ever matched, and only
    `FuseConvBias` fired.
  - `FuseConvBias` builds in front of the conv but sized its empties with
    `tensor.dim` of the conv's own result: the dominance error. Static
    shapes never create those dims, which is why it never showed.

  Fixes:
  - shape queries on a linalg or expand result don't count as consumers;
  - `tensor::DimOp`'s canonicalizations plus a dim-of-expand pattern
    re-point them, so the replaced conv dies instead of running twice;
  - every epilogue sizes from the conv's init;
  - the residual patterns decide the skip's relayout from types before
    building anything;
  - the linear residual pattern needs only a static `Cout`.
- **Requant epilogue:** its empties and the i8 transpose are sized from the
  init.
- **Audit:**
  - shapes print `?`;
  - `rocket-plan-candidates` runs the form, batch, precision and admission
    checks on a symbolic candidate before calling it `deferred`. A symbolic
    batch, a symbolic channel count or an out-of-envelope class is recorded
    `cpu` with its reason, untagged, so placement is unchanged;
  - `deferred` counts as accepted in the reconciliation and in
    `--strict-offload`.

Gates, against a scratch compiler built from this tree. The baseline is the
same build relinked with HEAD's four plugin files and the unpatched MLIR file:

- **Lit:** 63/63 pass. On the baseline, exactly the four changed test files
  fail: the W1 pad test, the fusion cases, symbolic requant, plan decisions.
- **Static builds are byte-identical:** ResNet50 and MobileNetV2, NPU and
  `--no-offload` arms, same sha256.
- **Symbolic compiles with the shipped spec.** The baseline fails W1 on all
  three symbolic imports.

  | build | Rocket sites | CPU sites | packed NPU edges | candidates |
  |---|---|---|---|---|
  | ResNet50 static | 55 | 6 | 66 | 53 planned + matmul |
  | ResNet50 `[1,3,h,w]` | 53 | **6** | 0 | 52 deferred, stem `cpu` (unvalidated 7x7 s2), matmul |
  | MobileNetV2 static | 54 | 26 | 36 | 52 planned + matmul |
  | MobileNetV2 `[1,3,h,w]` | 53 | 40 | 0 | 52 deferred + matmul |
  | MobileNetV2 `[n,3,224,224]` | 1 | 55 | 0 | 52 `cpu [form]`: "symbolic batch", matmul |

  ResNet50's CPU sites are back to static's 6; before the fix it was 71.
  The two missing Rocket sites are static-only rewrites:
  - `rocket-space-to-depth-stem` puts the 7x7 stem on the NPU as a 4x4 conv;
  - one max pool's `dim_bounds` needs static extents.

  MobileNetV2's 14 extra CPU sites are the static-only depthwise pad fold and
  demote path from table B.
- **Board, runtime built from this tree:** one vmfb per model, NPU vs
  `--no-offload` (seeded random input).

  | model | 224x224 | 160x192 | 256x320 | NPU IRQs per inference |
  |---|---|---|---|---|
  | ResNet50 | 0.0156 | 0.0078 | 0.0078 | 144 / 108 / 242 |
  | MobileNetV2 | 0.0088 | 0.0103 | 0.0078 | 86 / 75 / 113 |

  Each cell is the max abs logit diff. Top-1 and top-5 are the same in every
  cell. Symbolic at 224 against static at 224: 0.0156 (ResNet50), 0.0078
  (MobileNetV2), same top-1.

**Speed: correct, not yet fast.** One clean run at 224, idle board,
`performance` governor, NPU IRQs on cpu6, 11 repetitions, median:

| model | static | symbolic | ratio |
|---|---|---|---|
| ResNet50 | 28.7 ms | 80.8 ms | 2.8x |
| MobileNetV2 | 26.1 ms | 35.3 ms | 1.35x |

`ROCKET_PROFILE` on ResNet50 (5 inferences) says the hardware isn't the
difference: NPU time is 136 ms symbolic against 125 ms static. Host time
is 405 ms against 77 ms:

| phase | symbolic | static |
|---|---|---|
| `pack.input` | 102 ms | 7 ms |
| `compact` | 100 ms (265 calls) | 7 ms (20 calls) |
| `record` | 61 ms | 24 ms |
| `pack.weights` | 65 ms (cold, first run only) | not run (packed at compile time) |
| `outside` (CPU dispatches, incl. the stem) | 62 ms | 30 ms |

Static reports "255 dense output writes skipped, every reader chained".
Symbolic chains nothing. Each of those rows is a Phase 2 item (section C)
or the static-only stem rewrite. Phase 2's gate (packed edges and CPU sites
equal to static) is therefore also the performance gate.

## Phase 1 results (2026-11-28)

What landed:

- **Import.**
  - `tools/import_onnx.py --dim NAME=LO:HI` keeps a `dim_param` symbolic.
    After `iree-import-onnx`, it opens the entry function with
    `torch.symbolic_int "NAME" {min_val = LO, max_val = HI}` and one
    `torch.bind_symbolic_shape` per argument. Inputs that share a name share
    the symbol.
  - `NAME=?` is symbolic with no bound. `--sample NAME=V` picks the oracle's
    extent (default HI).
  - Output dims that an exporter named itself are cleared and re-inferred.
  - `--opset-version` passes through to the importer (opset 11 ResNet50's
    MaxPool needs 20).
  - `tools/export_onnx.py --dynamic-axis INPUT:DIM=NAME` exports a symbolic
    axis, written to a `.dyn` stem.
- **The first probe answered the open question in section 1:** the bind ops
  survive `torch-onnx-to-torch`. IREE's BindSymbolicShapes turns them into
  `util.assume.int` + `flow.tensor.tie_shape`. It keeps only the maximum;
  upstream discards torch's `min_val` and writes `umin = 1`.
- **Bounds reach admission** (`RocketValueBounds.cpp`).
  `rocketExtentRange` runs `ValueBoundsConstraintSet` with
  `allowIntegerType`, because torch computes extents in i64. Three external
  models upstream lacks:
  - `flow.tensor.tie_shape`: its result's dims are its dim operands;
  - `arith.index_cast` / `index_castui`;
  - `tensor.reshape` over `tensor.from_elements`. This is the lowering of an
    ONNX `Reshape` with a computed target, and BERT's attention output
    projection sits behind one in every layer.
- **Admission takes ranges.** `RocketCandidate` carries Cin/Cout (or K/N)
  and the matmul's M as ranges. `rocketAdmit`, shared by `match.admitted`
  and the plan record, asks rocket-core at both corners. The envelope is a
  box of per-axis ceilings and floors, so the corners decide it.
  - A symbolic axis with no upper bound declines with a message naming
    `--dim NAME=LO:HI`.
  - 2^53 - 1, BindSymbolicShapes' "no maximum", counts as no bound.
  - The record prints a bounded axis as `?[1..512]`.
- **Audit:** a CPU dispatch with symbolic extents (`matmul_Dx768x768_f32`) is
  now recognized as a contraction. The `D` in its name used to hide it.

Gates (scratch compiler from this tree; the baseline is the same build
relinked with HEAD's plugin sources):

- **Lit:** 63/63, including:
  - a bounded symbolic Cin admitted, and one past the ceiling refused;
  - a bounded M admitted, directly and through a computed reshape;
  - M past 4096 refused;
  - an unbounded dim and the 2^53 sentinel declined with the message.
- **Static builds byte-identical:** ResNet50, MobileNetV2 and BERT pinned to
  128, NPU and `--no-offload` arms.
- **Pinned import unchanged:** `import_onnx.py` on MobileNetV2 writes the same
  pinned ONNX and oracle as HEAD's.
- **BERT-base, exported with `sequence_length` symbolic:**

  | import | Rocket sites | matmuls on the NPU | contraction CPU sites |
  |---|---|---|---|
  | `sequence_length=128` (pinned) | 72 | 72 | 24 (attention) |
  | `sequence_length=1:512`, baseline compiler | 0 | 0 | -- |
  | `sequence_length=1:512` | **72** | **72**, all `deferred` | 24 (attention) |
  | `sequence_length=?` | 0 | 0, "no upper bound" | -- |

- **Board,** one ranged vmfb, NPU vs `--no-offload` at three lengths:

  | sequence | max abs diff | NPU IRQs | median latency |
  |---|---|---|---|
  | 64 | 0.0055 | 84 | 60.6 ms |
  | 128 | 0.0024 | 108 | 102 ms |
  | 384 | 0.0049 | 324 | 371 ms |

  - Against the ORT oracle at 128: 0.0024 (the static NPU build: 0.0026).
  - The static NPU build at 128: 100 ms. The f32 `--no-offload` arm at 128:
    1,227 ms.
  - BERT pays nothing for being symbolic, unlike ResNet50 (Phase 0). Its
    matmuls never chained in the static build either (0 packed edges), so
    there was nothing to lose.

Not done in Phase 1, and why:

- **The pooling and element-wise matchers still read IREE's
  `transform.iree.match.dim_bounds`.** That runs the same analysis without
  `allowIntegerType`, so the i64 extent arithmetic stops it and a ranged
  model's pools stay on the CPU. ResNet50's one max pool is the measured
  case. The fix is a `transform.rocket.match.dim_bounds` with the same
  syntax over `rocketExtentRange`, with its `no_offload` twin in
  `spec::neutralize` (DS5's rule). It is the first item of Phase 2.
- **LO is not used.** Upstream drops it. The only admission floor it could
  matter for is the int8 requant rungs' `Cout >= 16`, and channel counts are
  static in every model here. Emitting our own `util.assume.int` would
  carry it if that ever changes.
- **Divisibility is free to add.** A bind map of `(1, 3, s0 * 32, s1 * 32)`
  makes BindSymbolicShapes emit `udiv = 32`, which is what Phase 2's layout
  proofs (pool cube pixel count % 4) need. No CLI spells it yet.

## Phase 2 results (2026-11-28)

What landed:

- **The layout contract on symbolic extents** (`rocket-assign-layout`).
  - A dispatch whose width, height or row count is a computed push constant
    is described at a 1x1 placeholder (`spatialDimension`,
    RocketDispatchQuery.h). The conv planner is skipped for it.
  - `chain_identity` needs the pixel count only to compare it, and an edge
    joins one buffer through metadata reshapes, so equal pixel widths
    (static) imply equal pixel counts.
  - Comparing both sides at the placeholder therefore decides every edge
    except the PPU's four-rounded surface stride against an exact one. Those
    mixed edges stay dense, with a reason that says so.
  - The driver re-checks each declared edge's real geometry per dispatch and
    fails `INTERNAL` on a mismatch.
- **Packed weights at a placeholder** (`rocket-pack-weights`). The stream
  depends only on kernel, channels, element width and zero point.
  `the_packed_stream_is_independent_of_the_spatial_extent` (rocket-core
  weights.rs) pins that across extents from 1x1 to 224x224 and M from 1 to
  4096. The memo key no longer carries the extent.
- **Shape queries are not consumers** (`RocketShapeQueries.h`, the Phase 0
  W2 lesson made shared).
  - `rocket-fold-conv-pad`'s single-use checks skip `tensor.dim` users.
  - Its pattern set retires them with upstream's reify-based dim resolution,
    so a sunk depthwise pad's old chain dies.
  - The depthwise sink, the demote-through-transpose branch and the NCHW
    max-pool pad mark all size their tensors with values.
- **`transform.rocket.match.dim_bounds`** (RocketTransformOps.td).
  - Same syntax and the same answer on a static extent as IREE's, but asked
    through `rocketExtentRange`, so it sees i64 extent arithmetic and the
    plugin's models.
  - All 82 pooling and element-wise bounds in the spec use it.
  - `spec::neutralize` defeats both spellings, and the spec test asserts no
    IREE `dim_bounds` is left.
- **LO now reaches the compiler.**
  - BindSymbolicShapes replaces a symbol's minimum with 1. A global average
    pool's `window umin = 2` then cannot be proven from a `[128, 256]` input.
  - So `import_onnx.py` writes a dim with LO > 1 as `s + (LO - 1)` over
    `s` in `[1, HI - LO + 1]`. The pass evaluates expression bounds, so
    `util.assume.int` comes out `<umin = LO, umax = HI>`.
  - The cost is that two inputs sharing such a name are no longer tied to
    one SSA extent. LO = 1 keeps the plain, shared form.

Gates:

- **Lit:** 63/63. New cases:
  - assign-layout: a symbolic conv -> conv chain is packed, and a symbolic
    pool -> conv edge is dense with the stride reason;
  - pack-weights: a symbolic width is packed, a symbolic channel count is
    not;
  - an end-to-end bounded symbolic stem pool. Against the baseline it
    changes from `pool + CPU pad` to the `pad1` dispatch with no CPU pad.
- **Static builds byte-identical:** ResNet50, MobileNetV2, BERT@128 and the
  int8 MobileNetV2 and ResNet50 board-set models, NPU and `--no-offload`
  arms, compiled with the spec at the same path.
- **Determinism:** on the Phase 2 tree before #142, the NPU vmfb embedded
  the transform spec's path, so the same spec at two paths gave different
  bytes. #142 (no file locations in the output) closes it. Merged with
  #142, MobileNetV2 compiled with the spec at two different paths is
  byte-identical, and no path string is left in the vmfb.
- **Compile:**

  | build | Rocket sites | CPU sites | packed NPU edges |
  |---|---|---|---|
  | ResNet50 static | 55 | 6 | 66 |
  | ResNet50 `[1,3,h,w]`, Phase 0 | 53 | 6 | 0 |
  | ResNet50 `[1,3,h,w]`, now | 53 | 6 | **66** |
  | MobileNetV2 static | 54 | 26 | 36 |
  | MobileNetV2 `[1,3,h,w]`, Phase 0 | 53 | 40 | 0 |
  | MobileNetV2 `[1,3,h,w]`, unbounded, now | 53 | 27 | 36 |
  | MobileNetV2 `height,width=128:256`, now | **54** | **26** | **36** |

  ResNet50's two missing sites:
  - **The stem.** `rocket-space-to-depth-stem` still needed static extents;
    see [the stem](#phase-2-the-stem-2026-11-28).
  - **The global average pool.** Its window is the final feature map
    (H/32 x W/32), and the matcher bounds the window at 8. Unbounded, that
    can't be proven; with 128:512 the window reaches 16, so it is correctly
    declined.
  - *Corrected:* this list first blamed the 3x3 max pool behind the stem.
    The static build's one pool dispatch is `rocket_pooling_avg`; the max
    pool runs on the CPU in both builds.
- **Board** (runtime from this tree, NPU vs `--no-offload`):
  - **Accuracy:** ResNet50 and MobileNetV2 symbolic at 224, 160x192 and
    256x320 match within 0.008-0.016 with the same top-1 and top-5, as in
    Phase 0. MobileNetV2 128:256 matches within 0.0098 at 224, 160x192 and
    256x256. BERT 1:512 is unchanged (<= 0.0055).
  - **Out of range:** MobileNetV2 128:256 at 256x320 fails `INVALID_ARGUMENT`
    at the pool dispatch, which is the runtime backstop. The `--no-offload`
    build of the same module ran it. A violated `util.assume.int` is a broken
    promise to the compiler, not a checked guard.
  - **Latency at 224** (median of 11, idle board):

    | model | static | symbolic, Phase 0 | symbolic, now |
    |---|---|---|---|
    | ResNet50 | 28.8 ms | 80.8 ms | **39.4 ms** |
    | MobileNetV2 (128:256) | 25.7-29.1 ms | 35.3 ms | **26.0 ms** |

  - **Profile:** `ROCKET_PROFILE` on symbolic ResNet50 now reports "255 dense
    output writes skipped, every reader chained". Per 5 inferences:
    `pack.input` 3.5 ms (Phase 0: 102), `compact` 1.8 ms (100), `record`
    24.7 ms (61), and no `pack.weights`. What is left is `outside`: 57 ms
    against static's 30, almost all of it the 7x7 stem conv on the CPU.

### Phase 2, the stem (2026-11-28)

`rocket-space-to-depth-stem` folds the 7x7 stride-2 stem into a 4x4
stride-1 convolution over the image folded 2x2 into channels. It needed no
divisibility proof after all:
- The 8x8-padded kernel reaches `need = 2 * out + 6` input rows. That is
  even for every `out`, so the fold always divides it.
- A floor-mode convolution whose output is `out` rows reads at least
  `need - 1` of them.
- So the symbolic form pads one zero row and column at the high end, slices
  to exactly `need`, and folds into `out + 3` rows, with every size a value.
- Only H and W may be symbolic. The filter, batch and channels stay static.
  The static form is unchanged.

Gates:

- **Lit:** a symbolic stem rewritten (pad, slice, fold into `1x?x?x12`, 4x4
  conv), and a symbolic channel count declined. 63/63.
- **Static builds unchanged:** ResNet50, MobileNetV2 and int8 ResNet50, NPU
  and `--no-offload`, are identical to the baseline apart from the build
  record's `libIREECompiler.so` hash and the ZIP CRC-32 that covers it.
  Since #142 the record names the compiler library, so two different
  libraries can never give equal bytes. The comparison swaps the hash and
  allows only those CRC fields to differ.
- **Compile:**

  | ResNet50 | Rocket sites | CPU sites | packed NPU edges |
  |---|---|---|---|
  | static | 55 | 6 | 66 |
  | `[1,3,h,w]` unbounded | 54 (stem now on the NPU) | 8 | 66 |
  | `height,width=128:256` | **55** | 7 | **66** |

  The one extra CPU site is a `slow_memcpy`: the pad-by-one-then-slice is
  materialized as a copy of the padded image, about 0.3 ms per inference.
  The static form folds its pad into the transpose instead.
- **Board:** the oracle is the baseline compiler's `--no-offload` build of the
  same ranged model, which keeps the original 7x7 conv. The rewrite also runs
  in this tree's `--no-offload` build, so comparing against that would not
  test it.
  - NPU against the oracle at 224, 160x192, 225x223 (odd extents, the pad
    path) and 256x256: max abs diff 0.0078-0.0156, with the same top-1 and
    top-5.
  - The rewritten CPU stem against the 7x7 one: <= 0.0078, which is f16
    accumulation order.
  - Latency at 224, median of 11: **30.2 ms** against static's 28.8.
  - `ROCKET_PROFILE` per 5 inferences, symbolic against static: `outside`
    30.7 against 29.1 ms, `record` 25.1 against 24.5, `pack.input` 6.9
    against 7.1, `compact` 8.3 against 8.3. Every reader chains in both.

## Phase 3 results (2026-11-28)

What landed:

- **The QDQ conv rewrite (`rocket-fuse-qdq-conv`), dense and depthwise.**
  - Its single-reader checks skip shape queries, and the pass retires them
    (RocketShapeQueries.h).
  - Every tensor it builds is sized with values: the rebuilt layout chain's
    transposes, the encoding shift, the i32 accumulator, the requantization
    tail and its transpose.
  - Height and width may be symbolic; batch and channels may not.
- **The int8 residual add and max pool (`RocketFuseInt8QdqPass`):** the same
  treatment. The max pool's window stays required static; it is a 3x3
  constant.
- **The integer global average pool, with a runtime divisor.**
  - With symbolic extents, torch divides the sum by
    `sitofp(H * W)`, computed in i64 from the extents the window is built
    from.
  - The rewrite matches that product against the window's extents (through
    an `index_cast` either way) or the image's, and carries `k` into the
    requantization as a scalar.
  - There it computes `k * zx` in i32 and `r = sx / (k * sy)` in f64,
    rounded once to f32: the static form's operations in its order, so the
    codes equal the static module's.
  - A 1x1 output at unit stride and dilation is what proves the window
    covers the image.
  - Doing the f64 math inside the dispatch keeps it off IREE's host VM.

Gates (models: stock ORT `quantize_static` per-channel QDQ, H/W made
symbolic again; baseline = the same build with HEAD's two QDQ passes):

- **Lit:** 63/63. New cases: a symbolic QDQ conv rewritten to the integer
  convolution and requantization; a symbolic global average pool rewritten
  with the runtime divisor; a divisor that is not the window's size
  declined.
- **Static builds unchanged:** ResNet50 and MobileNetV2 fp16, the board-set
  int8 pair and the static QDQ pair, NPU and `--no-offload`, are identical to
  the baseline apart from the build record's library hash and its CRC.
- **Compile:**

  | int8 build | Rocket sites | CPU sites | packed NPU edges |
  |---|---|---|---|
  | MobileNetV2 QDQ static 224 | 53 | 13 | 40 |
  | MobileNetV2 QDQ `128:256`, before | 54 | 125 | 0 (every conv fell back to fp16) |
  | MobileNetV2 QDQ `128:256`, now | **53** | **13** | **40** |
  | ResNet50 QDQ static 224 | 71 | 3 | 85 |
  | ResNet50 QDQ `128:256`, now | 67 | 8 | 72 |
  | ResNet50 QDQ `128:224`, now | **71** | **3** | 82 |

  - At 128:256, ResNet50's first stage reaches 64x64. That is past the
    validated envelopes of the int8 add-ReLU matcher (H, W <= 56) and the
    int8 stride-2 pool (<= 114), so three adds and one conv correctly stay
    on the CPU.
  - At 128:224 the CPU dispatch set is the static one exactly. The three
    dense edges are around the PPU max pool, whose four-rounded stride can't
    be proven symbolically (the Phase 2 rule).
- **Board** (`orangepi`, 600 MHz, runtime from this tree):
  - **The gate: at 224 the symbolic NPU module is bit-exact against the static
    NPU module**, for MobileNetV2 (128:256) and ResNet50 (128:224).
  - **Other sizes:** the symbolic NPU output against its own `--no-offload`
    build has the same top-1 at 224, 160x192 and 256x256 (MobileNetV2) and at
    224, 160x192 and 201x199 (ResNet50). The gap is 0.06-0.11 and 0.13-0.18
    logits. That is the int8 path against the CPU-only arm's float QDQ
    graph, not a symbolic-shape effect: at 224 the symbolic output is
    bit-identical to static.
  - **Latency at 224** (median of 11):

    | int8 model | static | symbolic |
    |---|---|---|
    | MobileNetV2 | 8.61 ms | 8.66 ms |
    | ResNet50 | 16.6 ms | 18.2 ms |

    ResNet50's +1.6 ms is plausibly the three dense max-pool edges
    (repack and compaction). Not profiled.

Not done in Phase 3: the QDQ Gemm-as-1x1-conv rewrite still needed a static
row count. It was done next; see the following section.

### Phase 3, the QDQ matmul (2026-11-28)

Model: BERT-base, the symbolic-length export from Phase 1, through ORT
`quantize_static` (QDQ, S8S8, per-channel, MatMul and Gemm only, calibrated
at 128). It was imported pinned at 128 and ranged `sequence_length=1:512`.

What was wrong:

- **Static QDQ BERT never reached the int8 path either.** All 72 projections
  ran as fp16 matmuls between CPU dequantizations and quantizations.
- **`FuseQdqMatmul` knew one form**, the ONNX `Gemm` `transB = 1` classifier
  of ResNet50 and MobileNetV2: an `[N, K]` weight behind a `[1, 0]`
  transpose, a rank-2 static result.
- **BERT arrives in another form.** Each projection is ONNX `MatMul`: a
  `[K, N]` weight with its per-channel scales on dimension 1, broadcast to a
  unit batch. The spec's batch-matmul fold has already turned it into a
  rank-2 `linalg.matmul` between `collapse_shape` / `expand_shape`, and the
  bias is added after the output's own Q/DQ.
- **Symbolic models add a cast on 12 of the 72.** The attention output's K
  is computed through `tensor.reshape`, so it arrives as `?`, with a
  `tensor.cast` back to 768 in front of the matmul.

What landed (`RocketFuseQdqConvPass.cpp`):

- **The `[K, N]` weight form**, read with no transpose. `isPerChannel` and
  `matchWeightDequant` take the channel axis.
  - A `[K, N]` weight with a channel that needs the dead-channel fold is
    declined, since that fold reads a filter channel-major. No stock model
    has one since the BS shift lanes.
  - A `[K, N]` weight whose scales index K is still declined; the existing
    test pins that.
- **The unit batch read through.** The result's `expand_shape`, the
  operands' and init's `collapse_shape`, and the weight's broadcast to the
  batch.
- **A symbolic M.**
  - The image `[1, 1, M, K]`, the i32 accumulator and the result are sized
    from the codes.
  - The matmul and the bias add count only data uses
    (`rocket_shape::hasOneDataUse`), as the conv rewrite does.
- **A computed K.** A `tensor.cast` on the activation is replayed on the
  codes.

Gates:

- **Lit:** 63/63. New cases: the BERT form at a symbolic M, rewritten with
  no transpose and sized from the codes; and the computed-K cast.
- **Static builds unchanged.** Identical to the baseline apart from the build
  record's library hash and its CRC: ResNet50 and MobileNetV2, fp16 and
  static QDQ (whose classifier is the Gemm form), plus the fp16 BERT, NPU and
  `--no-offload`.
- **Compile.** 72/72 projections become int8 1x1 convolutions, static and
  `1:512`.
  - The 48 768x768 projections are claimed by the requantized matcher.
  - The 24 FFN projections (768 -> 3072 and 3072 -> 768) were past the 1x1
    requantized ceiling of 2048 (`admission.rs`). They took the accumulator
    path, with a CPU requantization, until the ceiling went to 3072 (below).
  - The candidate report prints `int8_accumulator` for every QDQ conv, the
    planner's pre-match view. ResNet50 QDQ shows the same. The claimed
    executable is the truth.
- **Board** (`orangepi`, 600 MHz; median of 12 on the NPU, 4 on the CPU).
  The last column was re-measured on `main` at 903ff40, with patch 0003
  (next section) in the compiler library. The modules were re-imported with
  `main`'s `tools/import_onnx.py`; the board runtime was unchanged, since
  #149 and #150 touch no runtime code.

  | QDQ BERT | old library | this change | + patch 0003 (main) |
  |---|---|---|---|
  | static 128, NPU | 377 ms | **107 ms** | **107 ms** |
  | static 128, `--no-offload` | 733 ms | 677 ms | 688 ms |
  | symbolic, NPU, at 64 | 336 ms | 69.3 ms | **62.8 ms** |
  | symbolic, NPU, at 128 | 434 ms | 160 ms | **107 ms** |
  | symbolic, NPU, at 384 | SIGSEGV | SIGSEGV | 450 ms |
  | symbolic, `--no-offload`, at 64 | | | 385 ms |
  | symbolic, `--no-offload`, at 128 | wrong | wrong | 698 ms |

  - The `--no-offload` arm changes too, since the rewrite runs in both
    specs: its projections become integer convolutions on the CPU. Against
    that arm, NPU static goes from 1.9x to 6.4x. Symbolic NPU is 6.5x its
    own `--no-offload` arm at 128 and 6.1x at 64.
  - **The symbolic-vs-static gap is gone.** It was +57 ms with the old
    library and +53 ms after this change; with patch 0003 symbolic equals
    static at 128 (107 ms both) and is 6.5 ms faster than before at 64. The
    gap was the NPU arm's over-dispatch from the Stream ordinal bug: 48
    dispatches (attention times V and the Q/K/V quantize-transposes) sized
    their workgroup count from L instead of H = 12. That cause is inferred
    from the A/B, since 0003 is the only change that touches these modules,
    and static NPU did not move. It was not profiled.
  - Static `--no-offload` at 688 ms is board drift, not the build. In one
    session the #148 module ran at 689 ms and the main one at 688 ms. A
    first run of the main module had read 720 ms.
  - No static 384 module was built, so 450 ms has no static comparison.
- **Accuracy, not bit-exactness, is this model's gate.**
  - The static and symbolic NPU modules are not bit-identical at 128, and
    never were: max|d| 0.24 with the old library, 0.32 now, nearly every
    element.
  - A QDQ transformer requantizes after every LayerNorm and softmax, so a
    last-ulp f32 difference between two CPU codegens flips a code, and the
    flip propagates. The static `--no-offload` arm moves by 0.35 from this
    change alone, for the same reason.
  - Measured instead against ONNX Runtime on the same tokens. Every NPU
    build, static or symbolic, sits at ORT's own QDQ error. Cosine against
    ORT-QDQ at 128: static NPU 0.9895, symbolic NPU 0.9896, static CPU
    0.9899. Cosine against f32: about 0.98 for all of them, and 0.981 for
    ORT-QDQ itself.
  - **On main with patch 0003, every arm runs at every length and sits at
    ORT-QDQ's level.** That includes the symbolic `--no-offload` arm at 128
    and 384, and the NPU arm at 384. The table below is cosine against
    ORT-QDQ, with max|d| in brackets, on the board's `ids_*.bin` tokens:

    | QDQ BERT | 64 | 128 | 384 |
    |---|---|---|---|
    | ORT-QDQ vs ORT f32 | 0.9854 (0.54) | 0.9810 (0.77) | 0.9740 (0.88) |
    | static, NPU | | 0.9895 (0.50) | |
    | static, `--no-offload` | | 0.9899 (0.41) | |
    | symbolic, NPU | 0.9775 (0.72) | 0.9896 (0.42) | 0.9771 (1.32) |
    | symbolic, `--no-offload` | 0.9807 (1.16) | 0.9898 (0.59) | 0.9830 (0.62) |

    - Against f32, every build scores 0.966-0.981, beside ORT-QDQ's own
      0.974-0.985.
    - 64 and 384 sit lower against ORT-QDQ than 128 does. The calibration
      ran at 128, and ORT-QDQ's own error against f32 grows at 384.
    - Static and symbolic still differ at 128 by the same max|d| as before,
      0.32 on both arms, for the requantization reason above.

**The FFN projections on the requantized path: the 1x1 ceiling 2048 -> 3072
(2026-11-28).** `admission.rs`'s requantized int8 dense 1x1 entry was the
only thing keeping the 24 FFN projections off this path.
`find_structural_limits` refuses nothing below `Cin` 16384 (a CBUF grant),
so the ceiling was policy, and it was measured and raised on both axes.

- **Hardware differentials** (`iree-rocket-hal/tests/conv2d_oracle_hw.rs`),
  25 cases, **bit-exact** (max|diff| 0, not merely within the int8
  tolerance of 1) one shape per process under `ROCKET_PROBE_ONLY`, and
  again as three back-to-back sweeps. The `ok` line now names any nonzero
  max|diff| that still passed, so "within tolerance" can no longer read as
  "exact".
  - `int8_requant_cin3072_matches_oracle`: 7x7 `Cin` 2560 and 3072 ->
    512, and 14x14 `Cin` 3072 -> 512 at stride 2 (4 tiles; the admission
    entry covers both strides). `Counting` and `SelectorsAffine`.
  - `int8_requant_cout3072_matches_oracle`: 7x7 `Cin` 512 -> 2560 and
    3072, and 14x14 `Cin` 1024 -> 3072 at stride 2.
  - `int8_requant_bert_ffn_matches_oracle`: the exact BERT shapes, an
    `M x 1` line at `M` 128 and 384, 768 -> 3072 and 3072 -> 768. `Cin`
    3072 plans into 3 column tiles at 128 and 9 at 384, so the wide-line
    slab rule (C10) is exercised. Three patterns, because on a height-one
    line `SelectorsAffine` cannot see a pixel shift: `OneHotNeutral80`, the
    read map, runs too, with its own control at 768 -> 768 first.
- **Compiled e2e:** `requant_int8_1x1_bert_ffn_up` and `_down` in
  `tools/e2e_conv_regression.py` (`[1, 1, 128, K]` images, random codes):
  max|error| 1, 0 mismatches, the same as the `requant_int8_1x1_cin2048`
  control. The 1s are rounding ties: the CPU reference rounds half to even,
  the NPU away from zero.
- **Lit:** 65/65 on the rebased tree. The boundary case moved from `Cin`
  2064 to 3088.
- **Compile:** all 72 projections are claimed by the requantized matcher,
  static and `1:512` (72 `flow.dispatch @rocket_dynamic_int8_requant_executable`
  in the post-spec IR, 0 accumulator dispatches; 48 and 24 before).
- **Unchanged models:** ResNet50 and MobileNetV2, fp16 and static QDQ, NPU
  and `--no-offload`, are identical to `main`'s build apart from the build
  record's library hash and its CRC. Their widest requantized 1x1 is 2048.
- **Board** (`orangepi`, 600 MHz, median of 12, 6 at 384; two interleaved
  A/B rounds, the board idle before each run). The baseline is `main` at
  903ff40 with patch 0003, the modules above:

  | QDQ BERT, NPU | main | ceiling 3072 |
  |---|---|---|
  | static, 128 | 107 ms | **89.7-89.8 ms** |
  | symbolic, at 128 | 107 ms | **88.5-89.0 ms** |
  | symbolic, at 384 | 453-458 ms | **397 ms** |

  Against the 688 ms static `--no-offload` arm, static NPU is now 7.7x
  (was 6.4x).
- **Accuracy** (cosine against ORT-QDQ on the same tokens, max|d| in
  brackets): static 128 0.9879 (0.64), symbolic 128 0.9879 (0.59),
  symbolic 384 0.9789 (0.68), against `main`'s 0.9895 (0.50), 0.9896 (0.42)
  and 0.9771 (1.32). Against f32 nothing moved: 0.9792 and 0.9789 at 128
  against 0.9795 and 0.9792, and 0.9702 at 384 against 0.9655. The FFN
  outputs are now requantized by the DPU, which rounds ties away from zero,
  instead of by the CPU's f32 `roundeven`, so codes differ at ties and the
  difference propagates as described above.

Found here, both pre-existing (they reproduced with the old library): the
symbolic QDQ BERT was wrong on the CPU at lengths >= 128, and its NPU module
segfaulted at 384. Both were one IREE bug, fixed by patch 0003; see the next
section. Both are confirmed fixed on main, and the symbolic slowdown at 128
went with them (the table above). Nothing found here is still open.

**Where the 89.8 ms goes** is in [qdq-bert-profile.md](qdq-bert-profile.md),
which profiles it and ranks the next levers:
- CPU dispatches are 44 ms;
- driver pack/compact and other host work is 21 ms;
- the NPU is 21.6 ms.

### Two bugs in the symbolic QDQ BERT (2026-11-28)

Both were found while bringing the QDQ BERT projections onto the int8 path
(the section above), and both reproduced with the compiler library from
before it:

- The `--no-offload` build of the ranged import (`--dim
  sequence_length=1:512`) was wrong at lengths >= 128. Cosine against f32
  was 0.98 at 64, 0.67 at 128 and 0.12 at 384, while the f32 symbolic BERT
  was exact.
- The NPU build segfaulted at 384.

Model: BERT-base, the symbolic-length export, through ORT `quantize_static`
(QDQ, per-channel, S8S8, MatMul and Gemm only, calibrated on random ids at
128).

**One cause, in IREE: `--iree-stream-fold-uniform-operands` remaps workload
ordinals wrongly.** It is not the import, not the `--dim` encoding (LO = 1
here, so no offset), not codegen and not the plugin. It is fixed by
`iree-build/patches/0003-stream-fold-uniform-operands-workload-ordinals.patch`.

- `deduplicateWorkloads` (`Stream/Transforms/FoldUniformOperands.cpp`)
  drops a workload that is the same SSA value at every dispatch site. It
  renumbers the live workloads densely, but it leaves `newOrdinals[dead]`
  at its zero initializer. So a `workload.ordinal` that names a duplicate
  of any workload *but the first* becomes ordinal 0.
- It also leaves the export's `workgroup_count_from_slice` with its old,
  duplicated operand list. The new dense ordinals no longer index that list;
  upstream's own test checks for the duplicated list. This is the half
  reported in iree-org/iree discussion 24813 (August 2026). It is still on
  upstream `main`.
- **Who hits it:** a dispatch whose operands carry the same dynamic extents
  twice. In this model that is attention times V, `batch_matmul` of
  P `[H, L, L]` with V `[H, L, 64]`.
  - H = 12 heads is dynamic, because ONNX reshapes to `[1, L, -1, 64]`.
  - Flow captures the workload once per operand, as `[H, L, H, L]` on the
    CPU arm and `[L, H, H, L]` on the NPU arm. After the pass, one operand's
    extent reads the other's ordinal.
  - The workgroup count is then computed from the wrong extent. The kernel
    body still uses the right one.
  - The f32 BERT fuses differently and never captures a duplicated extent.
- **Bug 1, CPU: under-dispatch.**
  - P's row extent L is tagged with H's ordinal, so the count is sized for
    12 rows per head.
  - At 128 (two 64-row tiles per head) that launches 12 of the 24
    workgroups the kernel delinearizes over. Heads 0-5 are computed, and
    heads 6-11 keep whatever the buffer held, here the V codes that
    occupied it before.
  - At 64 one tile per head is enough, which is why 64 looked fine.
  - The 64-row tile is inferred; the 6-of-12 heads split was measured.
- **Bug 2, NPU: over-dispatch.**
  - The NPU spec's int8 V path reorders the captured extents, so there it
    is P's *batch* extent H that is tagged with L's ordinal.
  - At 384 the matmul launches workgroups for 384 batches and reads 32x past
    the end of P.
  - gdb plus a SIGSEGV hook on the board put both faulting PCs (4 worker
    threads) inside `main_graph$async_dispatch_16_batch_matmul_DxDx64xD_f32`,
    layer 0's attention times V. The PC was mapped through the stripped
    ELF's export table, and the fault was a load into the guard page past
    a 156 MB anonymous host buffer.
  - At 64 and 128 the over-read stays in mapped memory. The extra
    workgroups also store past their output there, so those lengths were
    right by luck, not by construction.
- **The Q/K/V quantize-transposes are mis-tagged the same way** (48
  dispatches differ in the NPU module: 12 each of the transposes `DxDx64`
  and `DxD`, attention times V, and a harmless `D` quantize).

How it was found, for the next one:

1. Slice the ONNX graph to layer 0 (`onnx.utils.Extractor` after
   `infer_shapes`, graph renamed `main_graph`) and import it ranged and
   static. The single-output slice reproduces: 0.896 at 128, against
   0.99937 static.
   - Adding intermediate outputs hides the bug, because it changes the
     fusion and the captured workloads.
2. Use `--iree-flow-trace-dispatch-tensors` on the ranged and static builds
   at 128 and diff each dispatch's outputs.
   - Everything up to and including the softmax codes is bit-identical.
   - The fused attention-times-V output is wrong on heads 6-11 exactly,
     even recomputed in numpy from the dispatch's own traced inputs.
3. The dispatch alone (`batch_matmul` plus fused quantize, `util.assume`
   bounds) is correct, so the kernel is not the problem. Its dumped source
   shows `workload.ordinal %L, 0` where the Flow dump has ordinal 3 of
   `[H, L, H, L]`. The Stream dump shows the workload deduplicated to
   `[H, L]`.

**Minimal repro:** the lit case the patch adds to
`Stream/Transforms/test/fold_uniform_operands.mlir`. An export with workload
`[L, H, H, L]` and ordinals 0-3, dispatched as `[%l, %h, %h, %l]`:

- Before the fix, the pass writes ordinals `0, 1, 0, 0` and leaves the slice
  as `(%arg0, %arg1, %arg1, %arg0)`.
- After it, the ordinals are `0, 1, 1, 0` and the slice is `(%arg0, %arg1)`.

The existing upstream case only duplicated workload 0, where the zero
default happens to be right.

Gates for the fix (relinked libIREECompiler with only this object changed;
x86 runs use stock `iree-compile` flags and no spec, board runs the stock
NPU and `--no-offload` arms):

- **Lit:** `fold_uniform_operands.mlir` passes with the patch. The new case
  fails without it, on the ordinal line and on the slice.
- **Layer-0 slice, x86:** 0.99949, 0.99937 and 0.99967 against ORT-QDQ at
  64, 128 and 384. Before the fix: 0.99949, 0.896 and 0.832. 128 now equals
  the static build.
- **Whole model, cosine against f32, on the same tokens.** ORT-QDQ's own
  error is the floor; calibrated at 128, it degrades at 384.

  | QDQ BERT, symbolic | 64 | 128 | 384 |
  |---|---|---|---|
  | ORT-QDQ itself | 0.987 | 0.986 | 0.961 |
  | x86 CPU, fixed | 0.986 | 0.988 | 0.953 |
  | board `--no-offload`, before (the finding session's tokens) | 0.98 | 0.67 | 0.12 |
  | board `--no-offload`, fixed | 0.986 | 0.984 | 0.956 |
  | board NPU, before | ok | ok | **SIGSEGV** |
  | board NPU, fixed | 0.988 | 0.986 | 0.948 |

  - Against ORT-QDQ every fixed build sits at 0.979-0.985.
  - The x86 static-128 build scores the same as the symbolic one to four
    digits.
  - The fixed NPU module is deterministic at 384.
  - The unfixed one still segfaults there with the same tokens (rc 139).

Not done:

- Upstreaming the patch. It belongs in iree-org/iree with the lit case, as
  the fix for discussion 24813.
- An end-to-end repro below BERT. A one-dispatch `batch_matmul` with both
  operands tied to the same two extents does not hit it: Flow sees one SSA
  value and deduplicates before Stream. The duplicate only appears when two
  computations of one extent are CSE'd after outlining.

## Phase 4 gate: what a shape set costs (2026-11-28)

The question from section 5: what does one module holding two static
ResNet50 specializations cost? The specializations are 224x224 and 160x192.
They are compared against one static build and against the symbolic-H/W
build.

**Answer: +16 KB, and the weights are stored once.** Each specialization
runs at its standalone static latency, bit-exact. Shape sets are affordable.
For int8 they also buy 12-14% over the best symbolic build.

Setup:

- `main` @ `4bbc35b`. The compiler is libIREECompiler relinked from this
  tree's plugin, plus patch 0003. The board `iree-run-module` and
  `iree-benchmark-module` are built from this tree.
- Every arm comes from one symbolic ONNX file per precision, pinned with
  `tools/import_onnx.py --dim`. That way the specializations and the
  symbolic build share initializer names and bytes.
  - fp16: `r50_hw.onnx`, the Phase 0-2 export, imported at
    `--opset-version 20`. At the model's own opset 11 the MaxPool does not
    legalize.
  - int8: `r50q_hw.onnx`, the Phase 3 stock ORT `quantize_static` QDQ
    export: 182 DequantizeLinear, 108 of them per-channel.
- The symbolic arm uses `--dim height=LO:HI --dim width=LO:HI` at
  `128:256` (Phase 2's range). For int8 there is also `128:224`, Phase 3's
  range, the only one at which int8 ResNet50's CPU dispatch set is the static
  one.

### How the module was built: one script, no compiler change

`tools/shape_set_splice.py` was the whole hand-built part, about 100 lines
of text splicing. It came in with PR #157 and was removed when Phase 4 landed
(see "Phase 4 results"); git history has it.

1. Import once per shape.
2. Lower each import with
   `iree-compile --compile-to=input --iree-input-type=onnx --mlir-print-debuginfo`.
3. Rename each body `@main_graph$async` to `@main_<H>x<W>$async`. It already
   has `#util.inline.never`.
4. Emit either one ABI stub per shape (`--entry-per-shape`) or section 5's
   single public `@main_graph` (`--dispatch`). That one compares
   `hal.buffer_view.dim` [2] and [3] in an `scf.if` and calls one body.
5. Hand the result to `rocket-compiler compile --input` unchanged.

Facts about the result:

- **The weights are not shared by hand.** At this level each body keeps
  inline `arith.constant dense<"0x...">` weights, so the spliced `.mlir` holds
  two copies: fp16 204.7 MB against 102.3 MB, int8 103.8 against 51.9.
- Rebuilds are byte-identical.
- A single-shape input-level build equals the torch-level build in every
  section size.

**The obvious first attempt is a trap. Don't dispatch at the torch level.**
I tried splicing the two torch functions into one module, which shares one
`dense_resource` block, and dispatching with `scf.if` over
`torch_c.from_builtin_tensor` and `func.call`:

- torch-mlir inlines both bodies into the `scf.if` arms. `noinline` does not
  survive its pipeline, and `no_inline` gets the callee dropped ("does not
  reference a valid function").
- Inside the arms, IREE's const-expr analysis widens each weight's user to
  the enclosing `scf.if`, which is not constant (`ConstExpr.cpp`,
  `tryExpandToUseOrUseParent`). So no weight transpose is hoisted.
  - rocket-pack-weights reports "0 packed, 108 with non-constant weights".
  - The CPU-pinned dispatches go from 12 to 124 (fp16) and from 6 to 224
    (int8). Every weight is transposed on the CPU at every call.
  - int8 grows from 25.8 to 37.2 MB.

The same `scf.if` at the ABI level, around calls to bodies that stay out of
line, has none of this.

### Size

Every `.vmfb` is also a zip, so `unzip -l` gives the split:

- `_const*.bin`: constants;
- the Rocket `.fb` files: NPU executables;
- `module_linked_embedded_elf_arm_64.so`: CPU executables;
- `module.fb`: VM bytecode and metadata.

Bytes:

| fp16 ResNet50 | total | constants | NPU exe | CPU exe | VM |
|---|---|---|---|---|---|
| static 224 | 51,114,637 | 51,072,896 | 1,904 (8) | 7,696 | 29,436 |
| static 160x192 | 51,114,637 | 51,072,896 | 1,904 (8) | 7,696 | 29,436 |
| **224 + 160x192, entry per shape** | 51,130,477 | 51,072,896 | 1,904 (8) | 11,824 | 41,148 |
| **224 + 160x192, one dispatching `@main_graph`** | 51,130,349 | 51,072,896 | 1,904 (8) | 11,824 | 41,020 |
| symbolic 128:256 | 51,117,453 | 51,072,896 | 1,904 (8) | 9,040 | 30,908 |
| torch-level `scf.if` (the trap) | 51,149,682 | 51,060,992 | 1,904 (8, none packed) | 31,880 | 52,092 |

| QDQ int8 per-channel ResNet50 | total | constants | NPU exe | CPU exe | VM |
|---|---|---|---|---|---|
| static 224 | 25,800,466 | 25,764,224 | 1,504 (6) | 5,680 | 26,748 |
| static 160x192 | 25,800,546 | 25,764,224 | 1,504 (6) | 5,696 | 26,812 |
| **224 + 160x192, entry per shape** | 25,816,370 | 25,764,224 | 1,504 (6) | 7,704 | 40,636 |
| **224 + 160x192, one dispatching `@main_graph`** | 25,816,306 | 25,764,224 | 1,504 (6) | 7,704 | 40,572 |
| symbolic 128:224 | 25,801,666 | 25,764,224 | 1,504 (6) | 6,184 | 27,452 |
| symbolic 128:256 | 25,808,149 | 25,764,224 | 1,272 (5) | 10,976 | 29,628 |
| torch-level `scf.if` (the trap) | 37,172,748 | 37,048,320 | 1,504 (6, none packed) | 50,592 | 69,884 |

The second specialization costs:

| | fp16 | int8 |
|---|---|---|
| total | +15,712 B (+0.03%) | +15,840 B (+0.06%) |
| of which VM bytecode | +11.6 KB | +13.8 KB |
| of which CPU code | +4.1 KB | +2.0 KB |

Against the symbolic build it costs 13 KB (fp16) and 8-15 KB (int8).

Why it is that small:

- The NPU executables are shape-independent: the shapes are push constants
  (Phase 2), so both bodies call the same 8 or 6 executables.
- The CPU executables are the stem's and the head's few shape-specialized
  kernels.
- Everything that grows per shape is bytecode: about 12-14 KB per ResNet50
  body.

### Weight sharing: stored once, without asking

- **fp16:** the constants blob is byte-identical (md5) in static 224, static
  160x192 and both two-shape modules. The symbolic build's blob has the
  same size and different bytes.
- **int8:** the two static builds' blobs are byte-identical. The two-shape
  blob has the same size and different bytes: the same constants, packed in
  another order.
- **rocket-pack-weights** packs 108 dispatches in the two-shape module into
  the same output as 54 in the single build: fp16 51,011,584 -> 51,019,776
  B, int8 25,502,912 -> 25,543,680 B. That is what
  `the_packed_stream_is_independent_of_the_spatial_extent` predicts. IREE
  then folds the identical packed constants by value.
- I did not trace which IREE pass does the folding. It works whether the
  input names one `dense_resource` from both bodies (torch-level splice) or
  carries two inline copies (input-level splice).

### Correctness and latency (board `orangepi`, 600 MHz, performance governor, NPU IRQs on cpu6)

How it ran:

- `--device=rocket --device=local-task --task_topology_cpu_ids=4,5,6,7`.
- Another session was benchmarking the same board. The script waited for it
  to go idle before each case, and flagged any case that another
  `iree-*-module` overlapped. One int8 row was flagged and dropped.

Outputs:

- Every specialization is **bit-exact** against its standalone static build:
  fp16 and int8, at 224 and 160x192, through both the per-shape entry and
  the dispatcher.
- The symbolic builds are bit-exact too, at both sizes, including int8
  128:224 at 160x192.
- An unlisted shape, 200x200, sent to the dispatcher fails cleanly. It
  reaches the fallback body's ABI assert: `INVALID_ARGUMENT; tensor shape
  dimension 2 mismatch; expected 160 but have 200`.

Latency, ms. fp16 is the median of 10 in one pass. int8 is the median of the
per-pass medians: 5 passes of 10 or 20 for the static builds and the
dispatcher, 3 for entry per shape, 4 for 128:224 and 2-3 for 128:256.

| fp16 | 224 | 160x192 |
|---|---|---|
| static, own module | 28.8 | 21.1 |
| shape set, entry per shape | 29.2 | 21.3 |
| shape set, dispatching `@main_graph` | 28.9 | 20.5 |
| symbolic 128:256 | 29.7 | 22.0 |

| QDQ int8 per-channel | 224 | 160x192 |
|---|---|---|
| static, own module | 17.3 (16.9-18.5) | 12.6 (12.5-12.9) |
| shape set, entry per shape | 17.0 (17.0-17.1) | 13.0 (12.7-13.6) |
| shape set, dispatching `@main_graph` | 17.5 (16.8-18.7) | 12.9 (12.6-14.6) |
| symbolic 128:224 | 20.1 (18.6-20.6) | 14.4 (13.8-15.2) |
| symbolic 128:256 | 23.4 (23.2-23.6) | 16.9 (16.3-17.5) |

What the tables say:

- The shape set runs at static speed within noise; int8's per-run stddev on
  this board is about 1 ms.
- **fp16:** symbolic costs only 3-4%. That is Phase 2's result.
- **int8:** the shape set saves about 2.8 ms (14%) at 224 and 1.8 ms (12%)
  at 160x192 against the best symbolic range.
  - Phase 3 measured 16.6 against 18.2 ms. The symbolic build's three dense
    max-pool edges are the plausible cause there (not profiled).
  - At 128:256, three int8 adds and one conv leave the NPU (Phase 3) and it
    costs 35%.

### Compile cost

`rocket-compiler compile`, host, wall time and peak RSS:

- fp16: one shape 4.3 s and 694 MiB, two shapes 5.7 s and 788 MiB.
- int8: one shape 4.2 s and 493 MiB, two shapes 5.8 s and 546 MiB.

The per-shape import and input-level lowering come on top of that; I did
not time them.

### Recommendation

**Shape sets are affordable; build Phase 4.** One more shape costs about
0.03-0.06% of the module, about 1.5 s of compile, and nothing at run time.
Static speed is worth having for int8 (12-14% against the best range) and
marginal for fp16 (3%).

**The smallest design that shares the weights is the one measured here, and
it needs no new compiler pass.**

1. The CLI takes a set, e.g. `--dim height=224,160 --dim width=224,192` or
   `--shapes 224x224,160x192`, and imports once per shape with
   `tools/import_onnx.py`'s pinning.
2. Lower each import to input level.
3. Splice as `tools/shape_set_splice.py --dispatch` did: one
   `@main_<shape>$async` per shape, `#util.inline.never`, under one public
   ABI stub that switches on `hal.buffer_view.dim`.
   - With an optional `--dim NAME=LO:HI`, the generic symbolic body becomes
     the `else` arm instead of the last static shape.
4. Compile once.

What the design must keep:

- **Do not share globals by hand.** Leave each body's weights inline: IREE
  folds identical constants, and the packer's output is extent-independent.
- **Dispatch only at the ABI level, around out-of-line bodies.** Never
  inside the model function (the trap above).

Two things to settle when building it:

- **A shape outside the set.** The fallback's ABI assert gives
  `INVALID_ARGUMENT`. The real feature should make the miss explicit, either
  with its own `util.status.check_ok` arm naming the set or with the
  symbolic `else`, rather than leaning on whichever shape happens to be last.
- **The audit and report.** They already see 108 candidates as 2 x 54 and
  sum hardware jobs (fp16 132 + 94 = 226, int8 72 + 60 = 132). They should
  say per shape which body each candidate belongs to.

## Phase 4 results (2026-11-28)

Shape sets landed as the gate's design, with one change: the splice moved
up to the torch level, and the dispatcher went into `rocket-compiler`.

### What landed

- **`tools/import_onnx.py --dim NAME=V1,V2,...`** builds the set.
  - **Shapes:** set-valued names are zipped position by position, and a name
    with one value applies to every shape.
  - **Imports:** each shape is the script run once on its own, into
    `<stem>.shapes/<tag>/`. So a specialization *is* the single-shape import:
    the 224x224 body is byte-identical to a plain `--dim height=224 --dim
    width=224` import.
  - **The splice:** the bodies are spliced into one `<stem>.mlir`:
    - one `func.func @main_graph$<tag>` per shape;
    - the `#loc` aliases prefixed per body;
    - one `dense_resource` block, refused if two imports' blocks differ;
    - a `rocket.shape_set` module attribute giving, per body, the
      `[arg, dim, lo, hi]` extents that select it.
  - **Ranges:** an element can be `LO:HI` or `?`. `--dim height=224,128:224`
    is a static 224x224 body plus the symbolic body for everything else in
    the range.
- **`rocket-compiler compile` and `audit`** (`rocket-compiler/src/shapeset.rs`)
  read the attribute and run the module to the `abi` phase. There IREE has
  given each torch function its own stubs, `@F` and `@F$async`
  (`#util.inline.never`). Then the driver:
  - **Builds `@main_graph$async`.** It reads each selecting extent once
    (`hal.buffer_view.dim`), tests the bodies in order and calls the first
    match with the caller's fences. Otherwise it fails with
    `util.status.check_ok`: `INVALID_ARGUMENT; main_graph: the input's shape
    matches no specialization in this module's shape set: height=224
    width=224 (@main_graph$224x224), ...`.
  - **Builds `@main_graph`.** This is IREE's own sync stub for the first
    body, re-pointed at the dispatcher, so the ABI is exactly the
    single-shape one.
  - **Parses both** in a scratch module that declares the bodies, because
    parsing verifies `util.call`'s callee, and moves them in.
  - **Cleans up.** It erases the bodies' stubs, makes the `$async` bodies
    private, and takes the attribute off.
  - **Records the set** in the build record as `shape_set`, in dispatch
    order (`main_graph$224x224(0.2=224,0.3=224) main_graph$160x192(...)`).
    The key appears only on a shape-set build, so every other module's bytes
    are unchanged.
- **Refusals**, at compile time:
  - fewer than two bodies;
  - a body named like the entry point;
  - an empty range;
  - **a body an earlier one shadows** (first match wins, so a range listed
    before a static shape inside it would make that shape dead code);
  - bodies whose calling conventions differ.
- **`--place` and `--strict`** were refused here at first. They work on a
  set since the follow-up below.

### Gates (`main` @ `3178396` + this change, same lib and board setup as the gate)

- **Unchanged without a set:**
  - a single-shape `import_onnx.py` writes a byte-identical `.mlir`;
  - `rocket-compiler` compiles a byte-identical `.vmfb` for it;
  - rebuilding the shape-set module is byte-identical;
  - unit tests 93/93, including the dispatcher text, ranges, several
    results, the miss arm and shadowing.
- **Size**, against the gate's hand-built dispatcher:

  | build | total | constants | NPU exe | CPU exe | VM |
  |---|---|---|---|---|---|
  | fp16 224 + 160x192 | 51,131,069 | 51,072,896 (md5 = static 224's) | 1,904 (8, 7 packed) | 12,040 | 41,532 |
  | int8 224 + 160x192 | 25,816,914 | 25,764,224 | 1,504 (6, 4 packed) | 7,800 | 41,084 |
  | int8 224 + `128:224` | 25,818,114 | 25,764,224 | 1,504 (6, 4 packed) | 8,352 | 41,724 |

  That is +720 B (fp16) and +608 B (int8) over the gate's modules: the miss
  message and the record entry. Against one static build it is still
  +16.4 KB and +16.4 KB.
- **The `--no-offload` arm and the audit** work on a shape set.
  - The audit reports 108 candidates, 142 Rocket sites and 132 hardware jobs
    (72 + 60), and names each CPU site by its body
    (`main_graph$160x192$async_dispatch_1_reduction_2048x30_i8xi32`).
  - It did not yet say which body each *candidate* belongs to: both bodies
    carry the same ONNX locations. It does since the follow-up below.
- **Board, correctness:**
  - `main_graph` on the fp16 and int8 sets is bit-exact against the
    standalone static build at 224x224 and at 160x192.
  - On the `224 + 128:224` module:
    - 224 is bit-exact against the static build;
    - 160x192 and 201x199 are bit-exact against the standalone `128:224`
      symbolic build;
    - 256x256 gets the miss error.
- **Board, latency** (ms, median of 20, two interleaved passes, waiting for an
  idle board):

  | | static, own module | shape set |
  |---|---|---|
  | fp16 224 | 29.1, 28.7 | 28.8, 28.7 |
  | fp16 160x192 | 20.6, 21.0 | 20.8, 20.7 |
  | int8 224 | 18.3, 17.6 | 17.3, 18.4 |
  | int8 160x192 | 12.9, 12.7 | 14.4, 12.9 |

  With a range body, int8 224 is 16.9 ms (static: 17.8 in the same pass).
  160x192 through the generic body is 13.8 ms (standalone `128:224`: 15.0;
  both are the same body, so that gap is the board's int8 noise of about
  1 ms).

### Use

```bash
tools/import_onnx.py model.onnx --out-dir r50 --dim height=224,160 --dim width=224,192
rocket-compiler compile --input r50/model.mlir --output r50.vmfb
iree-run-module --module=r50.vmfb --device=rocket --device=local-task --task_topology_cpu_ids=4,5,6,7 \
  --function=main_graph --input=1x3x160x192xf32=@r50/model.shapes/160x192/model.pixel_values.bin
```

### `--place` and `--strict` on a set (2026-11-28)

A set's module holds every ONNX node once per body, all under the same
names. Placement used to walk every `torch.operator` in the module, so it
was refused for a set. Now it reads one graph per body and applies one
resolution to all of them.

- **One graph per body** (`placement::read_graphs`).
  - Each body's graph is read from its own `func.func @main_graph$<tag>`.
  - The bodies must agree node for node: the same names, op types, edges and
    inputs (`same_nodes`). Only the types may differ.
  - Rules resolve against the first body. Since node `i` is the same node in
    every body, one resolution serves them all.
  - `rocket.sections` is keyed by node name, so it reaches every body with no
    change. Measured: `cpu nodes: /fc/*` moves `/fc/Gemm` off the NPU in
    both bodies. The set goes from 142 Rocket + 6 CPU sites to 140 + 8; one
    static build goes from 71 + 3 to 70 + 4.
- **Each body is judged on its own** (`sections::outcomes`).
  - Each `flow.dispatch` records its enclosing function at the pin. The
    export's name is not enough: IREE folds identical executables, so a
    body can call an executable named after another body.
  - Each body's outcome uses its own dispatches, plus any outside every
    body (an initializer's), and its own graph. So boundary bytes follow
    that body's types: 610,304 B at 224 against 376,832 B at 160x192.
  - `check` and `--strict` run once per body and prefix each finding with
    the body, e.g. `--strict: in @main_graph$160x192: 1 node(s) fell back
    ...`. A planner refusal is looked up only in that body's decisions.
- **The audit, per body.**
  - Each candidate already carried the `util.func` it was recorded on at
    preprocessing (`main_graph$224x224$async`). With more than one function,
    the decision list is grouped under one header line per function with
    that function's counts: `@main_graph$160x192$async: 54 candidate(s), 47
    direct, 6 tiled, 1 cpu, ...`. The overall total stays.
  - `--strict-offload` findings name the function.
  - The node table prints `runs on X` once when every body agrees, and
    `runs on npu in @a, cpu in @b` when they do not.
  - In `--report-json`, a set's `ran_on` is an object from body to device,
    and each boundary carries its `body`.
- **Gates** (`main` @ `9e83b3b`, a main-exact lib, QDQ int8 ResNet50 at 224
  + 160x192):
  - **No change without a set.** A static build is byte-identical to `main`'s
    `rocket-compiler`: plain, with `--place 'cpu nodes: /fc/*'`, and with
    `--strict` plus rules. Its `audit --place` stdout and JSON are identical
    too. The shape set without flags is byte-identical as well.
  - **The set compiles** with `--place 'cpu nodes: /fc/*'`. It also compiles
    with `--strict` plus four `cpu nodes:` rules that place 11 nodes: the
    classifier and the Q/DQ glue at the input and the head. Before those rules, `--strict` names the
    same 9 nodes in each body that it names on the static build, then
    `fc.bias_DequantizeLinear` once the FC moves.
  - **Board** (`orangepi`): each body of both placed sets is bit-exact
    against the standalone static build with the same rules, at 224x224 and
    at 160x192.
  - Unit tests 101/101. They cover a two-body graph whose second body's
    dispatches call the first body's executable, per-body boundary bytes,
    per-body `check` and `--strict` messages, `same_nodes`, the per-body
    node table and JSON, and the grouped audit.

### Not done

- **Per-body rules.** A rule applies to every body. A selector that picks
  one body (`nodes@160x192: ...`) has not been needed, and the resolution
  is built so a body can never disagree with the others about which node
  is which. Still not built (2026-11-29): no model has asked for it, and a
  per-body rule would be the first way for two bodies to place one ONNX node
  differently, which the audit and `--strict` would then have to report per
  body.
- **Import time scales with the set:** one full import per shape, plus one
  oracle each unless `--skip-oracle` is given. Compile time adds about 1.5 s
  per shape (the gate). The imports run one after another; running them in
  parallel would trade wall time for peak memory (each holds the model and,
  with an oracle, an ONNX Runtime session), so it is left as is.
- **A multi-input model** is no longer untested: BERT, with `input_ids` and
  `attention_mask` both on `sequence_length`, ran in the survey below.

Done 2026-11-29:

- **Layout edges per body.** With more than one function, the audit's
  `Layout` section now prints a total and then each body's edges under a
  `@main_graph$<tag>$async` header with its own counts, the way placement
  candidates were already grouped. A dense edge in a `--strict-layout`
  failure names its body (`... @ /layer1/Conv in @main_graph$160x192$async`).
  A single-shape module prints exactly what it did before.
- **Shadowing at import time.** `import_onnx.py` (and so
  `model_survey.py`, which plans with the same function) refuses a shape
  that an earlier range already holds before any import runs. Containment
  is per `--dim` name, which is the per-input-dim test `rocket-compiler`
  still makes (`shapeset.rs`, `covers`), since every input dim a name sits
  on takes that name's value.

### The model survey with shape sets (2026-11-28, `main` @ `9e83b3b`)

`tools/model_survey.py` takes a shape set (`--dynamic-axis` for the export,
a set-valued `--dim` for the import). Each arm is then one module holding
every shape, and correctness and timing are per shape, each against its own
f32 oracle. Six models ran this way:

- five CNNs at 224x224 + 160x192;
- BERT-base (f32 import) at sequence length 128 + 384.

ViT-B/L and BLIP are left out: their position embeddings fix the input
size. (For torchvision's ViT that is literal: `_process_input` asserts the
image size. BLIP's Hugging Face model can interpolate its table, and since
2026-11-29 a symbolic BLIP export does; see "BLIP at a symbolic resolution"
below.)

The setup:

- The static survey ran on the same lib and runtime the same evening.
- Board: `orangepi`, 600 MHz, performance governor, NPU IRQs on cpu6.
- The survey waited for an idle board (no other `iree-*-module`) before
  every run.
- 0 NPU timeouts.
- Artifacts are in `survey/2026-11-28-shape-set/`.

**Correctness.** Every arm at every shape has the oracle's argmax.

- Each body is **bit-exact** against its own single-shape import compiled
  on its own, at both shapes for all six models.
- For resnet50, mobilenet_v2, resnext50 and BERT (at 128 and at 384), the
  shape set is also bit-exact against the *static-export* build of the
  static survey.

**Latency, the shape set against each body compiled alone.** ms, `cpus=4,5,6,7`,
two interleaved passes, median of 10 each:

| model | shape | body alone | shape set | set minus body, bytes |
|---|---|---|---|---|
| resnet50 | 224x224 | 42.7, 42.1 | 42.2, 42.5 | +32.9 KB |
| resnet50 | 160x192 | 29.8, 29.0 | 32.2, 28.9 | +33.1 KB |
| mobilenet_v2 | 224x224 | 9.2, 10.1 | 9.7, 9.8 | +13.9 KB |
| mobilenet_v2 | 160x192 | 7.3, 7.5 | 7.7, 7.3 | +13.9 KB |
| resnext50_32x4d | 224x224 | 46.4, 46.3 | 47.4, 47.6 | +32.9 KB |
| resnext50_32x4d | 160x192 | 32.4, 32.3 | 33.2, 34.1 | +33.1 KB |
| convnext_tiny | 224x224 | 229, 233 | 234.5, 232 | +136 KB |
| convnext_tiny | 160x192 | 145.5, 150 | 151.5, 150.5 | +133 KB |
| wide_resnet50_2 | 224x224 | 92.1, 93.8 | 92.5, 92.2 | +32.9 KB |
| wide_resnet50_2 | 160x192 | 61.8, 58.2 | 57.5, 58.4 | +33.1 KB |
| bert_base | 128 | 99.9, 99.0 | 98.8, 98.4 | +1.24 MB |
| bert_base | 384 | 393.5, 398.5 | 387.5, 398 | +0.84 MB |

What the table says:

- **Latency:** the shape set runs at each body's speed within the board's
  noise.
  - resnext50 is the one model where the set was slower in both passes,
    by 2-4%. Unexplained, and inside what this board has shown as noise
    before.
- **Size:** a second shape costs 14-33 KB for the ResNet family and
  MobileNetV2.
  - convnext_tiny costs 133 KB: it has 153 CPU dispatches per body, so the
    CPU code doubles.
  - BERT costs 0.84-1.24 MB. Its sizes differ per shape alone (265.0 MB
    at 128 against 265.4 MB at 384), so some constants are per-shape and
    are not shared. A position-embedding slice of 384x768 f32 is 1.18 MB.
    Not traced further.

**The survey's own table** (NPU arm against the `--no-offload` arm, both
shape-set modules, ms at `cpus=4,5,6,7`):

| model | shape | NPU | CPU | NPU vs CPU | static export, same build, NPU / ratio |
|---|---|---|---|---|---|
| resnet50 | 224x224 | 45.4 (42.2-42.5 re-measured) | 837 | 18.4x | 42.4 / 19.7x |
| resnet50 | 160x192 | 29.0 | 530 | 18.3x | - |
| mobilenet_v2 | 224x224 | 9.7 | 41.7 | 4.3x | 9.7 / 4.37x |
| mobilenet_v2 | 160x192 | 7.0 | 24.9 | 3.6x | - |
| resnext50_32x4d | 224x224 | 45.8 | 461 | 10.1x | 49.8 / 9.16x |
| resnext50_32x4d | 160x192 | 31.9 | 291 | 9.1x | - |
| convnext_tiny | 224x224 | 219 (81.3 after the fold below) | 243 | 1.11x (2.93x) | 88.5 / 2.79x |
| convnext_tiny | 160x192 | 140 (54.0 after the fold) | 139 | 0.99x (2.61x) | - |
| wide_resnet50_2 | 224x224 | 92.5 | 3367 | 36.4x | 84.7 / 23.4x |
| wide_resnet50_2 | 160x192 | 58.9 (8-core column; see below) | 2040 | 34.6x | - |
| bert_base | 128 | 98.4 | 1317 | 13.4x | 98.9 / 12.7x |
| bert_base | 384 | 395 | 4924 | 12.5x | 401 / 12.4x |

Notes on that table:

- wide_resnet50_2 at 160x192 on `4,5,6,7` read 93.2 ms with samples from
  71 to 167 ms. It ran right after that model's CPU arm, whose 8-core
  samples swung from 3345 to 5298 ms, which looks thermal. The 8-core
  column taken next (58.9 ms) and the paired re-measure above (58 ms)
  agree.

**The two models whose set differs from the static survey differ because of
the export, not the shape set.** Their bodies are bit-exact against
themselves compiled alone; it is the `--dynamic-axis` export that is a
different graph.

- **convnext_tiny, a real gap.**
  - The static export's Linear layers are `Reshape` + `Gemm`. With
    symbolic H/W, ONNX Runtime's constant folding cannot form those, so the
    dynamic export keeps 36 rank-4 `MatMul` + `Add`.
  - After the pin those are static, but nothing offloads a rank-4 MatMul.
    They run as CPU `matmul_like`: 24 NPU sites per body against 60, and
    219 ms against 88.5.
  - Two fixes would close it: re-run ORT's BASIC folding on the pinned
    model (the import's shapes are static by then), or raise a rank-4
    MatMul with static leading dims to a 2D matmul in the spec.
  - **Closed 2026-11-29 by `rocket-fold-broadcast-batch-matmul`**, the
    second fix in a form that does not need static leading dims.
    - torch-mlir lowers the rank-4 MatMul as a `linalg.batch_matmul` over
      batch H, with the weight broadcast H times. Every batch element
      multiplies by the same matrix, so the pass folds the batch into the
      rows of one `[H*W,C] x [C,N]` matmul. It does the same for a
      symbolic H or W.
    - The set now places like the static export: 59 candidates per body
      (was 23), 120 NPU sites, and no contraction on the CPU (was 72).
    - Board, same session (`cpus=4,5,6,7`): 81.3 ms at 224x224 and
      54.0 ms at 160x192, against 238 and 141 ms on the CPU arm (2.93x and
      2.61x). The static export measured 83.7 ms alongside.
    - Argmax and top-5 match the f32 oracle at both shapes. The outputs
      are not bit-exact against the static export, because the graphs
      differ (the dynamic export runs the second MLP matmul through f32
      casts).
    - The set is 57.42 MB, 120 KB above the static build.
- **wide_resnet50_2, its static export is the odd one out.**
  - The dynamic export carries 107 `InsertedPrecisionFreeCast` nodes (f16
    initializers cast to f32), which ONNX Runtime's folding step in
    `export_onnx.py` inserts.
  - Every fp16 export in the survey carries the same 107, static ones
    included (mobilenet_v2's dates from 2026-09-10).
  - The static wide_resnet50_2 export (2026-09-09) predates that step and
    has none.
  - On wide_resnet50_2 the casts cost 9% on the NPU (92.5 against 84.7 ms)
    and 1.7x on the CPU arm (3367 against 1980 ms), which inflates the
    dynamic export's ratio to 36x. On the other models both sides carry
    them, so it cancels.
  - Whether the casts cost the NPU arm of every fp16 model is a question of
    its own. Re-exporting wide_resnet50_2 statically today would show it
    (not done).
- **BERT's dynamic export** keeps its runtime `Shape`/`Gather`/`Concat`
  arithmetic: 12 more CPU dispatches per body. Its output is still bit-exact
  against the static export at both lengths, at the same latency.

## ResNet50's symbolic-vs-static gap, profiled (2026-11-29, `main` @ `f9f28ec`)

Phases 2 and 3 left ResNet50 slower with symbolic H/W than static: int8
18.2 against 16.6 ms, fp16 30.2 against 28.8. This finds the int8 cause,
fixes it, and accounts for the fp16 remainder.

How it ran:

- Both models were imported from the same symbolic ONNX
  (`r50q_hw.onnx`, the per-channel QDQ export, and `r50_hw.onnx`, fp16), at
  `--dim height=224 --dim width=224` and at a range: `128:224` for int8,
  `128:256` for fp16.
- The compiler lib was relinked from `main`.
- Board `orangepi`, 600 MHz, performance governor, NPU IRQs on cpu6,
  `--task_topology_cpu_ids=4,5,6,7`. Three interleaved passes, median of 15
  each, idle-checked.

**int8: the three edges around the 3x3 max pool are the whole gap.**

- The two builds differ in exactly three layout edges: stem conv -> max pool,
  and max pool -> `layer1.0.conv1` and `layer1.0.downsample`. Static packs
  all three. Symbolic leaves them dense: the PPU rounds its surface stride
  up to four pixels, and at the 1x1 placeholder `rocket-assign-layout`
  can't prove that `round4(H*W) == H*W`.
- The refusal is correct. At 201x199 the pool's output is 51x50 = 2550
  pixels, which the PPU strides at 2552.
- The experiment compared symbolic edges at a 2x2 placeholder instead,
  which assumes every pixel count is a multiple of 4. All three edges then
  pack (85/85, like static).

| ms | pass 1 | pass 2 | pass 3 |
|---|---|---|---|
| int8 static | 16.9 | 18.7 | 18.6 |
| int8 `128:224` | 19.6 | 20.0 | 19.6 |
| int8 `128:224`, 2x2 placeholder | 16.8 | 18.8 | 16.6 |
| fp16 static | 27.9 | 28.0 | 28.2 |
| fp16 `128:256` | 28.8 | 28.7 | 29.1 |

- Static int8 is bimodal (16.6-16.9 or 18.6-18.8) on this board; the
  symbolic build never reaches the low mode.
- Correctness of the experiment build:
  - bit-exact against static at 224 and against the shipped symbolic build
    at 160x192;
  - at 201x199 the driver refuses with `INTERNAL: conv input was declared
    packed but the producer's cube does not match: producer surfaces 2552
    pixels apart, consumer packs at 2550`.

  So the 2x2 placeholder is a measurement, not a fix.
- `ROCKET_PROFILE`, per inference, symbolic against static:
  - `pack.input` 0.63 against 0.004 ms, and `compact` 0.39 against 0.09;
    the pool's own repack is 0.47 ms of that `pack.input`;
  - in that one run `record` (2.4 against 1.3 ms) and `outside` (2.7
    against 1.3) also doubled, with 62% of host time on cpu6, the NPU IRQ
    core;
  - the experiment build matches static on every phase.

**The fix: an edge checked at dispatch (2026-11-29).** The driver already
had nearly everything:

- `chainable_cube` compares the real geometries at dispatch.
- A consumer that repacks calls `note_dense_read`, which makes the producer
  keep its compaction, so lazy compaction stays sound.

What it lacked was permission to fall back: a declared edge whose geometries
disagreed was `INTERNAL`. That stays right for a static model, where it can
only mean a compiler bug. The change:

- **The layout word** gains `checked_inputs`, one bit per input in bits
  8-15, on top of the packed bit. `DispatchLayout::input` decodes three
  cases: `Dense`, `Packed`, and `PackedIfMatching`. Only bindings 0-7 can
  be declared now; the conv's four is the most any kind has.
- **`rocket-assign-layout`** compares a symbolic edge again at a 2x2
  placeholder when the 1x1 comparison refuses it. A 2x2 placeholder stands
  for any pixel count that is a multiple of four. If the edge holds there,
  the PPU stride was the only refusal, and the edge is declared packed with
  its checked bit set. The record's verdict is `packed`, and its reason
  says "packed if the pixel count is a multiple of four, checked at
  dispatch".
- **The driver** repacks on a checked edge whose geometries disagree.
  Every other mismatch is still `INTERNAL`.

Gates:

- Unit tests: rocket-core 66, rocket-plan-ffi 21, rocket-hal-driver 69,
  rocket-compiler 104. Lit 68/68, where `rocket_assign_layout.mlir`'s
  symbolic pool case now expects word 257 and the pool's reader count.
- **Byte gate**, base lib (`main` @ `85b4986`) against the new one, NPU arm,
  same spec path. Six builds are identical apart from the record's library
  hash: int8 static and `128:256` ResNet50, fp16 static and `128:256`
  ResNet50, and int8 static and `128:256` MobileNetV2. Only int8 `128:224`
  ResNet50 changes, now with 85/85 packed edges like static. At `128:256`
  the max pool's input is past the int8 s2 pool envelope, so it is on the
  CPU and has no such edge.
- **Board correctness.** Every output is bit-exact against the base build
  of the same model:
  - the symbolic build at 224 (= static), 160x192 and 201x199;
  - fp16 static and int8 MobileNetV2 under the new runtime.
- **What happens at 201x199.** Under `ROCKET_LAYOUT=debug`:
  - The stem -> pool edge chains (101x100 = 10100 pixels).
  - The two pool -> conv edges repack ("producer surfaces 2552 pixels
    apart, consumer packs at 2550"). At 224 nothing repacks.
- **Old runtimes.** A new `.vmfb` on an older runtime still fails `INTERNAL`
  at a size whose pixel count isn't a multiple of four. The old runtime
  reads only the packed bit.

`ROCKET_PROFILE`, per inference, base -> new symbolic build:

| size | `pack.input` ms | `compact` ms | compactions skipped |
|---|---|---|---|
| 224 | 0.60 -> 0.003 | 0.38 -> 0.09 | 67 -> 69 (static: 0.003, 0.09, 69) |
| 160x192 | 0.42 -> 0.003 | 0.23 -> 0.05 | 67 -> 69 |
| 201x199 | 0.50 -> 0.16 | 0.33 -> 0.14 | 67 -> 68 |

Latency at 224, three interleaved passes, median of 15 each:

| ms | pass 1 | pass 2 | pass 3 |
|---|---|---|---|
| static, base | 19.3 | 17.0 | 18.6 |
| symbolic, base | 19.6 | 19.6 | 19.9 |
| symbolic, new | 17.6 | 17.0 | 18.8 |
| static, new | 18.7 | 18.6 | 18.8 |

- At 224 the symbolic build is now within static's spread, where it used to
  sit at the top of it. That is the int8 gap closed.
- At 160x192 and 201x199 the wall difference is inside the board's int8
  noise of about 1.5 ms. Base 13.3-14.4 against new 12.8-15.0 at 160x192;
  15.9-17.5 against 15.8-17.1 at 201x199. The phase counts above are the
  measurable change.

Asking the user for divisibility (`--dim height=128:224/8`, which
BindSymbolicShapes can carry as `udiv`) would prove these edges at compile
time instead, but only for inputs that honour it. It isn't needed now.

**fp16: about 0.8 ms, all of it on the CPU.** `perf` with
`tools/bench/perf_wall_by_dispatch.py`, wall ms per inference, symbolic
against static:

- the CPU 3x3 max pool compiled for dynamic sizes, 1.32 against 0.97;
- the stem's pad-then-slice memcpy (Phase 2's one extra CPU site), 0.38
  against 0.16;
- host time, 3.68 against 3.36.

Every NPU edge packs in both builds. Static fp16 runs that max pool on the
CPU too, so putting it on the NPU is a lever for both builds, not for this
gap.

### The fp16 gap closed (2026-11-29, `main` @ `8c0534d`)

Two changes, after which the symbolic fp16 build runs the same four CPU
dispatches as static.

**1. The f16 max pool on the NPU.** The pool was on the CPU in both builds
for a typing reason only.
- Every max-pool matcher asked for f32. The fp16 ONNX exports import as f16,
  so their pad-1 3x3/s2 stem pool declined on the element type. This is the
  gap `f16` average pooling had until its `_f16` twins.
- `rocket-fold-conv-pad` already marked an f16 -inf pad, and the PPU
  executable (`#rocket_pooling_max_pad1_target_s2`) is fp16 already.
- New in the spec: `@match_pooling_nhwc_max_s2_pad1_f16`, its cast-and-call,
  and `@call_rocket_pooling_max_nhwc_s2_pad1_f16`. The shim has no narrowing
  or widening, only the init's `maximumf`, which `rocket-fold-neutral-init`
  drops for the -inf fill.
- The pool's three edges then pack. In the symbolic build they are the
  checked kind from #170.

**2. The symbolic stem without its copy.** `rocket-space-to-depth-stem`
padded one row and column and then sliced to `2 * out + 6`. IREE
materialized that as a `slow_memcpy` of the padded image.
- A floor-mode stem's input extent `H` is `2 * out + 5` or `2 * out + 6`. So
  the slice never crops, and one zero pad of `H mod 2` does the same job.
- The pad is spelled `2 * ((H + 1) floordiv 2) - H`, the ops ValueBounds
  models, so the folded convolution keeps its admission bound.
- IREE then fuses the pad into the fold's transpose, as it does for static.

Gates:

- Lit 78/78. New: `@stem_pool_f16` in `rocket_fp16_max_pool_pad.mlir`.
  `@symbolic_stem` now expects one pad and no slice.
- **Byte gate**, `main` @ `8c0534d` against this change. Seven builds are
  identical apart from the record's library and spec hashes:
  - int8 static, `128:224` and `128:256` ResNet50;
  - int8 static and `128:256` MobileNetV2;
  - the survey's fp16 MobileNetV2 and torchvision ResNet50, whose pool
    already arrives f32.
- **Three builds change:**

  | build | NPU / CPU sites | packed edges |
  |---|---|---|
  | fp16 ResNet50 static | 55/6 -> 56/4 | 66/67 -> 69/70 |
  | fp16 ResNet50 `128:256` | 55/7 -> 56/4 | 66/66 -> 69/69 |
  | survey fp16 wide_resnet50_2 | 55/9 -> 56/7 | 57/58 -> 60/61 |

- **Board correctness.** Every output is bit-exact against `main` (a max
  pool selects, it doesn't round):
  - ResNet50 static at 224;
  - ResNet50 symbolic at 224, 160x192, 201x199 and 225x223, where the odd
    sizes take the stem's pad and the checked pool edges' repack;
  - wide_resnet50_2 at 224.

Latency, `orangepi` at 600 MHz, `--task_topology_cpu_ids=4,5,6,7`, median of
15 per pass, interleaved:

| ms | `main` | this change |
|---|---|---|
| ResNet50 fp16 static, 224 (7 passes) | 27.9-28.7 | 26.5-26.8 (one 28.9) |
| ResNet50 fp16 `128:256`, 224 (7 passes) | 28.7-29.0 | 26.4-27.5 (two at 29.5-29.9) |
| the same, pool change only | | 26.7-27.0 (one 30.7) |
| ResNet50 fp16 `128:256`, 160x192 (3+3) | 20.9-21.6 | 18.8-19.6 (one 20.9) |
| ResNet50 fp16 `128:256`, 201x199 (3) | 25.9-26.0 | 23.9-24.3 |
| wide_resnet50_2 fp16 static, 224 (3) | 82.9-83.1 | 80.4-81.2 |

- **Symbolic now equals static.** At 224 the symbolic build sits within
  static's spread, both about 1.2 ms faster than before. The 0.9 ms gap was
  the CPU pool compiled for dynamic sizes and the copy.
- **The stem change is too small for wall time to see.** `perf`, wall ms per
  inference, at 224:
  - static has the transpose 0.10 + s2d transpose 0.07;
  - pool change only adds `slow_memcpy` 0.05 to the same two;
  - both changes leave the same two dispatches as static, at 0.09 + 0.07.
- The board runs used a runtime and lib built before #169, #171 and #172.
  None of them touches pooling, the stem or the layout word. The byte gate
  above is at `8c0534d`.

## BLIP at a symbolic resolution (2026-11-29, `main` @ `5c295e7`)

BLIP's vision tower adds a learned table of `1 + 24 * 24` positions, one per
patch at 384x384. By default transformers slices the table to the token
count, which runs a smaller image with the wrong positions and fails on a
larger one. With `interpolate_pos_encoding` it resizes the table bicubically
to the actual patch grid; while tracing it always takes that path, so the
graph carries one cubic `Resize`, an exact identity at 384.

What it took, three changes:

1. **`tools/export_onnx.py`.** A `pixel_values` dynamic axis turns on
   `interpolate_pos_encoding` in the BLIP wrapper. A static export is the
   same graph as before.
   - In ONNX Runtime, the symbolic f32 export agrees with the static f32
     export to 2e-5 at 384.
   - The fp16 exports differ by up to 0.19 in a logit (logit sd 2.0, same
     argmax). That is `Gemm` against `MatMul` + `Add` accumulation order:
     ORT's folding forms `Gemm` only at static shapes, as it did for
     convnext.
2. **`tools/import_onnx.py`, symbolic imports only.** ONNX's shape inference
   gives up on BLIP's text cross-attention keys and types them
   `[?,?,64,?]`, batch and heads included, because their reshape target is
   computed from the image token count. torch-mlir then lowers the 4-D
   `MatMul` into invalid IR: `expand_shape` from `?x16x?` to `1x12x16x?`.
   - After ONNX's pass, a ranged import now also runs ONNX Runtime's
     symbolic shape inference, which types them
     `[1, 12, 64, floor(height/16)*floor(width/16) + 1]`.
   - The ResNet50 int8 and fp16 and MobileNetV2 int8 ranged imports are
     byte-identical to before.
   - The symbolic BERT import gains static batch dims (`[1,?,768]` for
     `[?,?,768]`). Compiled, it is bit-exact against the old import on the
     board at 128, 384 and 512 tokens, at the same speed (96-97 against
     97-98 ms at 128).
3. **`RocketValueBounds.cpp`, an interval fallback.** Every vision matmul has
   `M = floor(h/16) * floor(w/16) + 1`, and the linear ValueBounds analysis
   bounds each factor but not their product, so all 72 went to the CPU as
   "no upper bound".
   - When the exact analysis fails, `rocketExtentRange` now evaluates the
     extent as an interval:
     - through `tensor.empty`, destination-style inits, `tensor.dim`,
       casts, ties and reshapes, to the index value that sizes it;
     - then over `affine.apply` and the arith integer ops, with the exact
       analysis at every leaf.
   - BLIP's 72 vision matmuls are admitted at `M` in `[197..785]` and
     deferred.
   - Lit: `@bounded_token_count_matmul_is_admitted`, and
     `@half_bounded_token_count_matmul_is_cpu` for the unbounded case.
   - Byte gate against `main`'s lib: ten CNN builds (static and ranged int8
     and fp16 ResNet50, MobileNetV2, the survey's fp16 exports) and the
     symbolic BERT are identical apart from the record's library hash.

Compiled `--dim height=224:448 --dim width=224:448`, fp16:

| | NPU sites | CPU sites | candidates |
|---|---|---|---|
| static 384 | 170 | 493 | 97 direct, 73 tiled, 1 cpu (LM head) |
| symbolic, before the fallback | 97 | 468 | 97 direct, 74 cpu |
| symbolic | 169 | 468 | 97 direct, 72 deferred, 2 cpu (LM head, patch conv) |

**Board, correctness** (`orangepi`, against the f32 symbolic export in ONNX
Runtime on the same fp16 inputs):

| size | max abs diff | cosine | argmax | top-5 |
|---|---|---|---|---|
| static build, 384 | 0.030 | 0.999997 | 1.000 | 0.988 |
| symbolic, 384 | 0.036 | 0.999995 | 1.000 | 1.000 |
| symbolic, 320x320 | 0.029 | 0.999996 | 1.000 | 0.988 |
| symbolic, 448x448 | 0.028 | 0.999994 | 1.000 | 1.000 |
| symbolic, 256x384 | 0.029 | 0.999994 | 0.938 | 1.000 |
| symbolic, 304x288 | 0.034 | 0.999993 | 1.000 | 1.000 |
| symbolic, 300x300 (not a multiple of 16) | 0.030 | 0.999994 | 0.938 | 1.000 |

The two 0.938 argmax rows are one of 16 tokens swapping between near-tied
logits, with top-5 unchanged.

**Board, latency** (ms, median of 5 per pass, three interleaved passes,
`--task_topology_cpu_ids=4,5,6,7`):

| static 384 | symbolic 384 | symbolic 256x384 | symbolic 448x448 |
|---|---|---|---|
| 739-750 | 933-941 | 601-604 | 1515-1521 |

**Where the symbolic build's extra ~190 ms at 384 goes.** `ROCKET_PROFILE`:
the NPU time and every driver phase are equal, and `outside` (IREE's CPU
dispatches) is +165 ms per inference. `perf`, wall ms per inference, by CPU
dispatch:

| | static | symbolic |
|---|---|---|
| patch embedding, 16x16 stride 16 | on the NPU (`rocket-patchify-conv`) | 80.2 (CPU conv) |
| vision softmax and its normalization | ~52 (reductions, deferred normalization) | ~104 (`softmax_12xDxD` 59 + `elementwise_broadcast_D` 45) |
| attention `batch_matmul`s, MLP GELU, LM head | equal | equal |

So two compile-time rewrites are still static-only:
- `rocket-patchify-conv`, which turns the patch embedding into a matmul;
- the softmax rewrites, `rocket-defer-softmax-normalization` and whatever
  splits the softmax into the reductions static gets.

They are the next levers, about 80 ms and 50 ms.

### Both levers, symbolic (2026-11-29)

- **`rocket-patchify-conv-to-matmul` at symbolic extents.**
  - The rewrite is reshapes and one transpose, so every spatial size became
    a value taken from the init. The crop to `OH*16 x OW*16` is an
    unconditional slice, and the matmul has `OH*OW` rows, which
    `rocketExtentRange` bounds as a product.
  - Batch, channels, features and the filter must still be static.
  - The patch embedding is on the NPU again: 170 NPU sites, the same as
    static.
  - The slice is a `slow_memcpy` of the 0.9 MB image.
- **`rocket-defer-softmax-normalization` at symbolic extents.**
  - The payoff gate (keys N longer than the head dim D) uses N's lower bound
    from `rocketExtentRange`, and declines when N could be D or shorter, or
    has no bound.
  - New tensors take mixed sizes. The divisor check lets a dynamic dim match
    a dynamic dim.
  - The single-use checks skip shape queries, and the pass retires them
    (`RocketShapeQueries.h`).
  - The vision softmax becomes the same reductions static gets.
- Found here, and fixed in this change because #180 merged without it: a
  use-after-free in the interval fallback. Ranging over `collapse.getReassociationIndices()[dim]` reads a
  destroyed temporary. The patch embedding's collapse was the first path to
  reach it, and it crashed the compiler.

Gates:

- Lit 82/82. New: `@symbolic_patch_embedding` and
  `@symbolic_channels_decline`; `@symbolic_keys`,
  `@symbolic_short_keys_declined` and `@unbounded_keys_declined`.
- Byte gate against the #180 lib: twelve builds identical apart from the
  library hash. They are the ten CNN builds, the symbolic BERT (whose keys
  are `[1..512]`, so the softmax gate declines) and the *static* BLIP.
- Board: bit-for-bit the same error as before against the f32 export at
  all six sizes. For example 384: max|d| 0.029, cos 0.999997; 300x300:
  0.030, 0.999994.

| ms, median of 5, 3 passes | static 384 | symbolic 384 | symbolic 256x384 | symbolic 448x448 |
|---|---|---|---|---|
| #180 | 736-741 | 920-938 | 601-604 | 1515-1521 |
| this change | | 803-811 | 508-518 | 1461-1475 |

**What is left at 384, about 65 ms (9%).** `perf`: the softmax reductions
now match static to within 0.5 ms each. The remainder is mostly the QKV
head split.

- IREE emits each `Gather` of a constant index over the
  `[N, 3, 12, 64]` reshape as a flat gather loop. Its index math divides by
  N.
- Static's N is the constant 577, so the divides compile to multiplies.
  Symbolic's is a run-time divide per element.
- That is `elementwise_broadcast_D_f16`, 46.8 ms against static's 12.5.
- Rewriting a constant-index `Gather` into a `Slice` at import would remove
  the divides, from static models too, but it changes every model with such
  a gather. Not done here.
- Done in ISSUES.md P15 (2026-11-29). `slice_constant_gathers` in
  `tools/import_onnx.py` makes the 36 gathers transposes, bit-identically.
  Symbolic 384 goes from 791-799 to 737-748 ms, against static's 723-724.

## Phases and gates

**Phase 0: compiles at all. Done 2026-11-28; see above.**
- W1 into `iree-build/patches/`, sent upstream with a lit test.
- W2 and the requant-epilogue `getMixedSizes` fixes.
- The audit's `?` printing and deferred accounting (F).
- Gates:
  - lit tests that a `1x?x?xC` conv through channels-last, ReLU, residual
    and requant fusion verifies;
  - ResNet50 and MobileNetV2 symbolic-H/W fp16 compile with the *stock*
    spec, and on the board match `--no-offload` within today's tolerance at
    three resolutions, with the same top-1. This note's runs, without the
    pass swapped out.

**Phase 1: names and ranges. Done 2026-11-28 (above), except the
pooling/element-wise `dim_bounds`, moved to Phase 2.**
- The import rewrite, `--dim LO:HI`, `extentBound`, admission against `hi`
  (E), and the EW `dim_bounds` reached through assumes.
- Gates:
  - a lit test that a `?`-channel conv with an assumed range is admitted,
    and one without a range is declined *with a message*;
  - BERT with a symbolic `sequence_length` gets the same matmul site count
    as the static 128 build (M is no longer a "channel").

**Phase 2: bring back what's off (C). Done 2026-11-28 (above), with the
stem.**
- `transform.rocket.match.dim_bounds` over `rocketExtentRange` for the
  pooling and element-wise matchers, with its `neutralize` twin.
- Symbolic layout equality, divisibility from assumes, and pack-weights
  placeholders.
- The static-only rewrites that Phase 0's site counts point at: the
  space-to-depth stem, the depthwise pad fold and demote path, and pooling
  `dim_bounds` reached through assumes.
- Gate: symbolic ResNet50's packed NPU edges and CPU site count equal the
  static build's: 66 and 6 at `7c9169a`.

**Phase 3: int8. Done 2026-11-28 (above).**
- The QDQ conv rewrite and its epilogue family on `getMixedSizes`.
- The global avgpool's runtime divisor.
- Gate: symbolic mnv2 int8, exact against the static int8 module at 224.

**Phase 4: shape sets (section 5). Done 2026-11-28; see the gate and the
results above.**
- The gate: two ResNet50 specializations cost +16 KB (0.03-0.06%), with the
  weights stored once. Each runs at its standalone static latency,
  bit-exact. int8 gains 12-14% over the best symbolic range.
- The feature: a set-valued `import_onnx.py --dim`, and the dispatching
  entry point that `rocket-compiler` installs after the `abi` phase, with an
  explicit miss arm and an optional symbolic body.
- Gates met: each specialization bit-exact against its standalone build on
  the board, at its latency; static single-shape builds byte-identical to
  before.
- `--place` and `--strict` on a set, and the audit's candidates per body:
  done 2026-11-28 (above).

**Out of scope: symbolic batch (DS2).** It is a wire-format and
`conv::Shape` change, `N == 1` still covers every model here, and a batch is
served today by calling the N=1 module N times.

## Decisions to make

1. **What an unnamed `dim_param` means**: an error (recommended, and today's
   behaviour), or symbolic and unbounded.
2. **What happens to an op whose bound exceeds the envelope at `hi` but fits
   at `lo`**: decline to the CPU (recommended: deterministic, compile-time),
   or offload and let out-of-envelope invocations fail at dispatch.
3. **Shape sets vs ranges first.** Recommended: ranges (Phases 0-2) first,
   because Phase 0 is mostly done and it exercises the passes the shape set
   would skip. Then sets once the module-size measurement says they're
   affordable. **Resolved 2026-11-28.** Ranges landed (Phases 0-3), and the
   measurement says sets are affordable: +16 KB per extra ResNet50 shape,
   with the weights stored once. Build them, as the ABI-level dispatch in
   "Phase 4 gate".
4. **W1**: carry it as a patch only, or upstream it. Recommended: both; the
   patch directory exists for exactly this.
