# Op coverage roadmap

Which MLIR operations this stack could execute on the NPU but does not, what it
would cost to reach each one, and the order that keeps the work honest. Written
2026-09-05 against the `linalg`, `math` and `arith` dialect definitions vendored
under
[`iree-build/iree-src/third_party/llvm-project/mlir/include/mlir/Dialect/`](iree-build/iree-src/third_party/llvm-project/mlir/include/mlir/Dialect/):
46 `math` ops, 55 `arith` ops, and `linalg`'s 23 named element-wise ops
alongside its convolution, pooling, contraction and structured sets. (That
was IREE 3.12's LLVM. Since the 3.14 bump the element-wise set is the
`ElementwiseKind` cases of the single `linalg.elementwise` op, and only `copy`
survives as a named op; see correction 2 under Phase 1.)

Read alongside its two neighbours. [LIMITS.md](LIMITS.md) says what the stack is
*measured* to do and which layer enforces each bound; [ISSUES.md](ISSUES.md)
carries the open defects. This file is the third question -- what is *not*
reached yet -- and it defers to both: a phase here that contradicts a measurement
there is wrong, and two of them below are gated on open issues by name.

Nothing here is a throughput proposal, with one marked exception. The
distinction matters more in this document than anywhere else in the repo,
because most of the work below buys **coverage**, and P8 once measured that
coverage buys **negative** throughput -- a verdict retired
2026-11-25 (next section; ISSUES.md P8 is marked superseded), though the
element-wise flag still rests on its own measurement. See the next section
before reading the phases. The exception is
[Attention](#attention-and-which-flashattention-ideas-transfer) near the end,
which is a throughput proposal and says so: it exists because
[SOFTMAX.md](SOFTMAX.md) §10 measured where attention's time actually goes,
and a proposal that starts from a measurement is a different thing from one
that starts from a hope.

---

## The warning that orders everything below

[ISSUES.md P8](ISSUES.md) measured it on MobileNetV2: 17 offloaded convolutions
cost **+112 net dispatches**, because nothing fuses across a Rocket dispatch
boundary. The CPU-only build fuses conv + bias + dequant + activation into 136
`matmul_like` kernels; the NPU build has none of them, and every epilogue
becomes its own dispatch. That is what the 5079 ms of `outside` is.

P8's own ranked lever list puts *"standalone elementwise/transpose matchers"* at
**#3, explicitly "not before (1)"** -- and (1), layout propagation, was built and
**refuted**, worth 0%. Its closing sentence used to be the one to hold onto:

> ~~at the current per-dispatch cost, **more offload sites make the model
> slower**.~~

**That sentence is retired, 2026-11-25.** It was measured on MobileNetV2 when
the offloaded arm was 73.1 ms against a `--no-offload` arm of 54.5 at four
workers. The offloaded arm is now **10.0 ms** and the same f32 `--no-offload`
arm is **30.9**, so the verdict is **3.1x the other way** rather than 1.34x
against -- and the build that does it offloads **54** sites where the losing
one offloaded 37 to 44. More sites, and the NPU arm 7.3x faster, so site
count is not the variable. The 2026-11-24 ten-model survey has every model
beating its own `--no-offload` arm by 2.6x to 35x. ISSUES.md P7 carries the
table, why the f32 baseline is the fair one, and what is still open about it.

**What this does not change is the conclusion below, and it matters that the
conclusion has its own evidence.** Coverage matchers still land behind a
flag, because the one that was built and measured loses on its own terms:
ViT with `--elementwise` is **2.0x slower at eight cores** (re-measured
2026-11-27; it was 1.17x on 2026-09-06), and no matcher cut point rescues it -- even ViT's widest element-wise op is net-negative, so
it is not a bounds problem. ~~The lever that would change that answer is layout
propagation, which is P2 and refuted, not a wider matcher.~~ Corrected
2026-11-27: the lever named is P2's, and P2 is not refuted but **closed**
(ISSUES.md P2; #39, 2026-09-08, gave every dispatch kind, element-wise
included, the chain and lazy compaction). Re-measured after #39 on
2026-11-27, the flag costs more, not less: 2.0x slower on ViT-B/16 fp16,
because the default arm got faster while each element-wise dispatch still
pays a full NC1HWC2 pack and compact -- see Phase 1's ViT measurement. So
read the
ordering below as resting on that measurement rather than on a blanket rule
about dispatch counts, and judge a new op by the per-op bar the "Recommended
order" section states: *does this op do more work than its dispatch costs?*

With that, this roadmap separates two things the repo has previously conflated:

- **Coverage work** (Phases 1 and 2) makes an op *expressible and correct*. It
  is worth doing -- an op that cannot be compiled at all cannot later be fused --
  but its matchers must land behind a flag, not in the default
  `transform.foreach_match` list.
- **Throughput work** (Phase 3) *removes* a dispatch boundary rather than adding
  one, and is the only phase here with a positive performance story.

A phase that ships element-wise coverage matchers switched on by default would
regress ViT by 2.0x on the measurement above (2026-11-27). That is the failure mode this
ordering exists to prevent -- and it is now a statement about element-wise
ops specifically, not about offload sites in general.

---

## Three gaps, not one

### Gap 1 -- the HAL has hardware-validated capability the wire format cannot express

`iree-rocket-hal` already builds, and has board-tested on `planck`, a set of
operations that no compiled `.vmfb` can reach:

| Capability | Builder | Hardware test |
|---|---|---|
| 9 LUT curves: sigmoid, tanh, exp, square, erf, sqrt, rsqrt, log, reciprocal | [`activation.rs`](iree-rocket-hal/src/rocket/activation.rs) `build_lut_regcmd` | `lut_zero_join_hw` (all 256 int8 codes, every kind), `lut_hw`, `lut_exp_hw`, `lut_erf_hw`, `lut_sqrt_hw`, `lut_rsqrt_hw`, `lut_log_hw`, `lut_reciprocal_hw`, `ew_square_hw` |
| EW binary add / subtract / **multiply** / max / min, standalone or chained | [`elementwise.rs`](iree-rocket-hal/src/rocket/elementwise.rs) `build_add_regcmd`, `EwBinaryOp` | `ew_binary_hw` (all five, bit-exact), `conv_with_add_hw` |
| EW unary abs / neg / floor / ceil, and add-with-scalar | `elementwise.rs` `build_unary_regcmd` | `ew_unary_hw`, `ew_round_hw` |
| conv → LUT as two tasks in one job | `activation.rs` `build_conv_then_lut_regcmd` | `conv_then_lut_hw` |
| conv → EW add as two tasks in one job | `elementwise.rs` `build_conv_then_add_regcmd` | `conv_with_add_hw` |

~~[`rocket_executable_def.fbs`](rocket-schema/schema/rocket_executable_def.fbs)
has four `KernelDef` union members -- `Conv2DDef`, `FullyConnectedDef`
(deprecated, never emitted by any compiler), `PoolingDef`, `MatmulDef`. **None
of the element-wise or LUT work above is expressible.**~~

**Closed 2026-09-06 by Phase 1.** Three union members were appended --
`ElementwiseUnaryDef` (5), `ElementwiseLutDef` (6) and
`ElementwiseBinaryDef` (7) -- with decode and dispatch arms in
`rocket-hal-driver` and serializer arms in `RocketTarget.cpp`. The two-tensor
form is reachable from a compiled model behind `--elementwise`; the other two
are expressible but no measured model contains an op that would use them (see
Phase 1's op census). ~~Chained conv->LUT and conv->EW as one job remain
unexpressible: the wire format has no way to say "two tasks, one job".~~
Conv->EW add has been expressible since 2026-09-08 (#38) as
`Conv2DDef.epilogue_add`; conv->LUT still has no wire form.

### Gap 2 -- matchers

Every `@match_*` in
[`rocket_conv2d_transform_spec.mlir`](rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir)
is a convolution except `@match_rocket_matmul` and
`@match_pooling_nchw_sum_avg`.

### Gap 3 -- one capability is fully plumbed and blocked *only* by a matcher

Min and max pooling exist at every other layer: `PoolingMethod::{MAX,MIN}` in
the wire schema, the decode arm in
[`executable_cache.rs:287`](rocket-hal-driver/src/executable_cache.rs), and
`PoolingMethod::{Max,Min}` in [`pooling.rs`](iree-rocket-hal/src/rocket/pooling.rs)
with the per-precision pad-fill identities already worked out
(`pad_fill_value`: max/fp16 is `0xFC00`, min and int8-max took the
"no fill" path -- since measured inert, 2026-11-24). The compiler simply never asked for them.

**Both were closed on 2026-09-05** -- six matchers and six shims, no change
below the compiler at all, which is the evidence that this diagnosis was
right. All three PPU reductions are now reachable from a compiled model.

## The plumbing ledger, 2026-09-06

The three gaps above were written before Phase 0, 1 and 3 landed. This is the
full inventory as of today, checked layer by layer against
[`rocket_executable_def.fbs`](rocket-schema/schema/rocket_executable_def.fbs),
the decode arms in
[`executable_cache.rs`](rocket-hal-driver/src/executable_cache.rs), the
serializer in
[`RocketTarget.cpp`](rocket-compiler-plugin/target/Rocket/RocketTarget.cpp) and
the `foreach_match` lists in
[`rocket_conv2d_transform_spec.mlir`](rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir).
It splits two ways, and the split matters because the fix is different: the
first list needs a schema change (and so a compatibility entry), the second
needs only a matcher and a shim.

The reverse direction is clean. Nothing the compiler emits today exceeds what
the driver decodes or the HAL plans, which is what lets a shape outside a
matcher fall back to the CPU silently rather than panic.

### Implemented in the HAL, not expressible by the schema

| Capability | Where it lives | What the wire has instead |
|---|---|---|
| Five of the eight conv datatypes: bf16, int16, fp16 with fp32 accumulator, tf32, int4 -- all board-validated | `Precision` in [`conv.rs`](iree-rocket-hal/src/rocket/conv.rs); ladders in `conv2d_oracle_hw` | `Precision` has `INT8`, `FP16`, `INT8_ACCUMULATOR`. The driver's precision decode errors on anything else; the only place it names the other five is the profiler's label table |
| conv → LUT ~~and conv → EW add~~ as two tasks in one job | `build_conv_then_lut_regcmd`, `build_conv_then_add_regcmd`; `conv_then_lut_hw`, `conv_with_add_hw` | ~~No way to say "two tasks, one job". Every LUT or EW op is its own dispatch with its own NC1HWC2 round trip~~ **The add landed 2026-09-08 (#38)**: `Conv2DDef.epilogue_add` / `epilogue_activation` run it as an EW task after the conv's tiles (see Phase 3). Conv → LUT still has no wire form |
| ~~int8 two-tensor element-wise, with output zero point, conversion offset and two scale ratios~~ | `EwAddShape` with `EwPrecision::Int8` in [`elementwise.rs`](iree-rocket-hal/src/rocket/elementwise.rs) | ~~`ElementwiseBinaryDef` is fp16 only, deliberately: the ratio semantics are inferred from register shape, not confirmed by a capture, and MUL has no int8 recipe at all (`docs/compatibility.md`)~~ **Landed 2026-11-24 (#66)** for the add: `ElementwiseBinaryDef.precision` and `relu` were appended, and `#rocket_elementwise_add_int8_relu_target` runs ResNet50's residual adds with an int8 skip (lossy, opt-in). MUL still has no int8 recipe |
| Per-output-channel weight zero points | `pack_hwcf_to_rocket_weights_affine_i8` takes one zero point per `Cout` | One scalar `weights_zero_point`; the driver broadcasts it across every channel |
| Explicit CBUF plans and bank overrides for kernels above 3x3 | `ConvPlan` with an override; fp16 measured to 11x11 and int8 to 7x7 (LIMITS.md) | `weights_width`/`height` can name any extent, but automatic planning covers 1x1 and 3x3 only and no wire field can ask for an override |

Two absences are deliberate and are not gaps: the pooling pad-fill value,
which the driver derives from method and precision so a producer cannot
corrupt a max pool's border, and `FullyConnectedDef`, deprecated and never
emitted.

### Expressible and decoded, but not lowered by `rocket-compiler`

Everything here is on the wire, has a decode arm in the driver and a
serializer arm in the plugin, and has a HAL path with a hardware test. The
compiler simply never asks for it -- the same diagnosis Gap 3 made for min and
max pooling, which closed with six matchers and no change below the compiler.

| Capability | Plumbed through | What the spec does today |
|---|---|---|
| ~~Fused activation on a conv (`RELU`, `RELUX`)~~ | schema `Activation`; serializer parses `relu`/`relux`; driver `decode_activation`; HAL `Activation::{Relu, Clamped}`; `conv_activation_fused_hw`, `conv_fp16_bias_activation_hw` | **Done 2026-09-07 for fp16 ReLU6**, 17 of MobileNetV2's 18 fusable sites, 146 -> 133 ms at four cores. **Done 2026-09-08 for fp16 ReLU and for the bias alone**, on the f16-import chain too: ResNet50 230 -> 162 ms at four cores, 130 -> 22 CPU dispatch sites, and 32 of its 53 NPU results now feed another NPU dispatch directly (ISSUES.md P2). ~~Still open: ReLU6 on an f16 import, the stride-2 stem, and the int8 form~~ -- since landed: ReLU6 on an f16 import 2026-09-10 (#49), int8 ReLU folded into the quantizer 2026-11-23 (#64), the stride-2 stem's pad and ReLU6 2026-11-24 (#80). See below |
| ~~Conv padding~~ | schema `pad_top`/`pad_left`; driver decode; serializer; `rocket-fold-conv-pad`; `#rocket_dynamic_pad1_target` and its stride-2 twin | **Done 2026-09-07, symmetric pad 1.** ResNet50 fp16 folds all 16 of its pad sites into the CNA: `slow_memcpy` executables 7 -> 0, CPU dispatch sites 186 -> 170, 230 -> 223 ms at four cores and 203.5 -> 195.5 at eight, output identical to the materialized-pad arm. MobileNetV2 is unchanged, and that is the point of the sizing note below -- it was the wrong model to measure this on. Asymmetric padding remains impossible: it is a hardware limit, not a wire one. **Depthwise, 2026-11-24:** `#rocket_dynamic_depthwise_pad1_relu6_target` (+ `_s2`) and the fold pass moving the pad below the NCHW transpose fold all 17 of MobileNetV2's depthwise pads -- 30.8 -> 13.5 ms, 2.3x faster than `--no-offload`, bit-identical (ISSUES.md Resolved). **Dense ReLU6, same day:** `#rocket_dynamic_pad1_relu6_target` (+ `_s2`) folds the stem's pad and clamp -- 13.4 -> 12.2 ms |
| Unary EW: abs, neg, floor, ceil, add-with-scalar (fp16) | `ElementwiseUnaryDef` (tag 5), driver, serializer, `ew_unary_hw` | No matcher. No measured model contains one of these ops |
| The nine LUT curves (int8) | `ElementwiseLutDef` (tag 6), driver, serializer, `lut_zero_join_hw` | No matcher. The LUT path is int8 by construction and the models' `sqrt`/`erf` are f32 |
| EW `MAX` and `MIN` | `EwBinaryOp`, driver, serializer, `ew_binary_hw` (bit-exact) | Only `add`/`sub`/`mul` have matchers, and those sit behind `--elementwise` |
| Dense conv at stride 3 and 4 | `Conv2DDef.stride`; HAL `Shape::with_stride` | Executables *and* matchers are written in the spec but are not in the `foreach_match` list. Depthwise NHWC fp16 has no strided matcher at all, though NCHW does |
| ~~Kernels other than 1x1 and 3x3~~ | `weights_width`/`height`; HAL fp16 to 11x11 with the `Cin` cliffs in LIMITS.md | ~~No matcher claims one~~ **Partly landed 2026-11-23/24**: int8 7x7 stride-2 stem (#61), fp16 4x4 for the space-to-depth stem (#73) and the 7x7 depthwise convs (#76) are in `foreach_match`. Other sizes still have no matcher |
| int8 matmul and ~~int8 pooling~~ | `MatmulDef.precision`, `PoolingDef.precision`; driver maps `INT8` for both; `fc::Shape` takes any `Precision`, `PoolingPrecision::Int8` | ~~Every matmul and pooling target is fp16.~~ Every matmul target is fp16. The serializer refuses only `int8_accumulator` for matmul. int8 max pooling landed 2026-11-24 (#67, `#rocket_pooling_max_int8_target_s2`) |
| Pooling padding and unequal per-axis stride | four pad fields, `stride_x`/`stride_y`; HAL pads 0..=7 | ~~Matchers bake zero padding~~ Max pooling pads 1 at stride 2 since 2026-11-24 (`#rocket_pooling_max_int8_pad1_target_s2`, #69; fp16 `#rocket_pooling_max_pad1_target_s2`, #73); other pads and unequal strides are still baked out, so those model-level pooling pads run on the CPU. Strides are equal, 1 or 2 |
| Runtime input zero point | `Conv2DQuantParam::INPUT_ZERO_POINT` | The requant targets push only `output_scale` and `output_zero_point` |

The two rows at the top of that table were called the cheapest throughput
lever left here -- "one string on a target and one field on the shim, no
schema change, no hardware unknown". Measuring them split the pair apart.

**Activation was worth more than that and cost more than that.** The 18 ReLU6
sites that follow an offloaded convolution are each a *standalone* dispatch --
IREE cannot fuse across a Rocket dispatch boundary, which is P8's central
measurement -- and together they move 43.8 MB of f32 per inference to do three
instructions per element. (The 17 that follow a CPU depthwise convolution are
fused completely, which is what the contrast looks like.) But it was not one
string: the hardware order is accumulate -> BS bias -> BN activation ->
OUT_CVT, so a clamp in BN sees the biased value only if the bias is on the BS
plane, and every fp16 convolution here was handing the NPU a *zero* bias and
adding the real one back on the CPU. So the work was a hardware validation
(`conv_fp16_bias_activation_hw`, the first nonzero fp16 bias ever driven), a
canonicalisation pass, a target, a shim that carries the bias, and a DAG
matcher. Landed 2026-09-07: 17 of 18 sites, 146 -> 133 ms at four cores
(1.10x) and 122.5 -> 116.5 at eight (1.05x), max|diff| against a CPU arm
0.0184 where the unfused arm is 0.0173, same argmax and top-5.

**Padding was sized on the wrong model, and is now done.** On MobileNetV2 it is
worth almost nothing -- 17 of the 18 pads feed convolutions that are not offloaded at all,
and the one that does is asymmetric. But **ResNet50 fp16 has 16 pad dispatch
sites feeding offloaded convolutions, all symmetric**, about 12 MB of
full-tensor copy per inference; CLIP, BLIP, ViT and Qwen3 have no pads at
all. So the lever is real and it lives on a different model than the one this
roadmap and ISSUES.md P7 were both measuring.

**And asymmetric padding is a hardware limit, not a wire-format one.** This
document implied a schema change would reach it. It would not: `CNA_PAD_CON0`
has exactly `pad_top` and `pad_left`, and the hardware applies each to *both*
sides -- `Shape::output_width` is `(w + 2 * pad_left - kw) / stride + 1`,
matched against all 150 strided programs in the vendor corpus. There is no
trailing-pad register to add a field for. `low[0] high[1]`, which is what
ONNX emits for `auto_pad = SAME_UPPER` at stride 2, has to stay
materialized. Adding `pad_right`/`pad_bottom` to `Conv2DDef` would be a wire
state the runtime could not execute -- the same reason `PoolingMethod` has no
`SUM`.

---

## The channel ceilings, raised 2026-09-06

A third kind of blocker, alongside the two the ledger lists: an op the whole
stack supports at a *shape* the measurement has not reached. Every dense
channel ceiling in [`conv.rs`](rocket-core/src/conv.rs) (then in the HAL) moved from
1792 (fp16 family), 1344/1792 (int8, int4) and 1024/1792 (tf32) to a uniform
**3584** on `Cin` and `Cout`, with the k=1 matchers and the matmul matcher
following. (Since 2026-09-09, #46, the dense ceiling is **4096** --
`MAX_INPUT_CHANNELS` in `rocket-core/src/conv.rs`; the 3584 figures below
are the record of this raise.) [LIMITS.md](LIMITS.md#convolution-channel-limits) carries the sweep;
the short version is that at k=1 the binding quantity is not CBUF feature
residency, so every rung reaches the same ceiling, and 4096 measured clean
everywhere while 8192 did at fp16.

This is what a transformer needs. Both models in this repo were blocked on
*channels*, not on geometry or on any missing op:

| Model | Sites before | Sites after | What the caps had blocked |
|---|---|---|---|
| ViT-B/16 | 12 of 272 | **48 of 333** | QKV (`N` 2304), MLP up (`N` 3072), MLP down (`K` 3072) -- every matmul in all twelve encoder layers is now offloaded |
| Qwen3-0.6B, prefill seq 128 | 56 of 1130 | **196 of 1494** | `q_proj` (`N` 2048), `o_proj` (`K` 2048), gate/up (`N` 3072), down (`K` 3072) -- every matmul but the `lm_head`, which is `N` 151936 and always will be |

**ViT-B/16 end to end on `planck`** (7 repetitions, medians, every arm built by
`rocket-compiler` so the baseline is like-for-like, same input, validated on a
second random input too):

| arm | per inference | vs `--no-offload` |
|---|---|---|
| `--no-offload` CPU | 4283 ms | -- |
| 12 matmul sites (old caps) | 3922 ms | 1.09x faster |
| **48 matmul sites (3584 caps)** | **873 ms** | **4.9x faster** |

Correctness against the CPU arm: `max|err|` **0.0041** on logits of magnitude
6.8 (standard deviation 0.93), top-5 identical; 0.0031 and identical top-5 on
a second input. The 12-site arm was 0.0014, so the extra error is the f16 round
trip on 36 more sites.

That 4.9x is the largest margin any configuration in this repo has had, and it
does not contradict [P8](ISSUES.md)'s per-dispatch law -- it is what P8
predicts once the offloaded op is *arithmetic-dense enough to pay for its
repack*. ViT's encoder matmuls are ~33 GFLOP; the twelve out-projections the
old caps admitted were a twelfth of that, which is why 12 sites bought 9% and
48 sites buy 390%. The element-wise experiment above is the same law with the
sign flipped: an `Add` moves as many bytes and does one flop per element.

**Qwen3-0.6B on the same day** (`taskset -c 4-7`, 3 repetitions, medians,
prefill of 128 tokens), which is the second model and the second architecture:

| arm | per prefill | vs `--no-offload` |
|---|---|---|
| `--no-offload` CPU | 49308 ms | -- |
| **196 matmul sites (3584 caps)** | **30272 ms** | **1.63x faster** |

(The 56-site arm was 48.3 s against 51.1 s on 2026-09-06 *before* the raise,
1.06x -- a different run of the same protocol, not part of the back-to-back
pair above.)

`max|err|` **0.049** against the CPU arm on logits of magnitude 21 (standard
deviation 2.5), top-10 token ids identical -- and the 56-site arm was 0.043, so
tripling the offloaded sites cost almost no accuracy. The margin is smaller
than ViT's because a 0.6B decoder spends much more of its wall clock outside
the matmuls (`ROCKET_PROFILE` put `outside` at 97.7% for the 56-site build) and
because the `lm_head` alone is 151936 output channels of CPU work that no
ceiling will reach.

Read the numbers with [planck's measurement caveats](ISSUES.md) -- one input,
one core allocation, A76 clusters at `performance`.

---

## What the hardware can and cannot reach

Three menus, one per dialect. "Have" means a hardware-validated HAL builder
exists; the op is still unreachable from `iree-compile` until Phase 1.

### `math` -- roughly 22 of 46 reachable

The LUT block is a 513-entry interpolated fp16 table, so *any* unary fp16
function with a bounded domain and a bounded range is one table plus one
hardware oracle test.

| Class | Ops | Cost |
|---|---|---|
| Have (LUT) | `erf` `exp` `log` `sqrt` `rsqrt` `tanh` | Wire format only |
| Have (EW ALU) | `absf` `ceil` `floor`, and `round`/`roundeven` composed as `floor(x + 0.5)` | Wire format only |
| New LUT, low risk -- monotone, bounded on a restricted domain, same self-derivation as `square`/`erf` | `exp2` `log2` `log10` `log1p` `expm1` `erfc` `cbrt` `atan` `asin` `acos` `atanh` | One table + one hw test each |
| New LUT, harder -- needs range reduction, or has no output ceiling to bound the table against | `sin` `cos` `tan` `sinh` `cosh` `asinh` `acosh` | Domain design first |
| Composable | `clampf` (the existing RELUX activation, or EW max → min), `trunc` (sign-aware, needs a select), `sincos` (two tables, two results) | Case by case |
| Unblocked 2026-09-06 by `mulf` -- now composable rather than blocked | `powf` (`exp(b*log(a))`, two LUTs and a MUL) `fpowi` `ipowi` `fma` `atan2` | Composition + one hw test each |
| No hardware path -- integer, bit-manipulation, or predicate-returning | `absi` `copysign` `ctlz` `cttz` `ctpop` `isfinite` `isinf` `isnan` `isnormal` | Refuse; document |

### `arith` -- roughly 11 of 55 reachable

The honest framing: `arith` ops are not tensor ops. They arrive inside
`linalg.generic` / `linalg.map` / `linalg.elementwise` bodies. Supporting
`arith` means matching those bodies, which is a `linalg` matcher problem.

| Class | Ops | Notes |
|---|---|---|
| EW ALU, hardware-confirmed opcodes | `addf` (algo 2), `subf` (4), `negf` (6) | `2` and `4` confirmed both precisions by the 47-model conv+add sweep; `5`/`6`/`7`/`8` confirmed by `ew_unary_hw`'s CPU-oracle tests |
| EW ALU, hardware-confirmed 2026-09-06 | `maximumf`/`maxnumf` (algo 0), `minimumf`/`minnumf` (1), `mulf` (the MUL sub-unit, not the ALU) | `tests/ew_binary_hw.rs`, fp16, bit-exact over non-uniform operands |
| EW ALU, TRM-documented but **untested in this repo** | `divf` (algo 3) | Needs a hardware oracle test before anything depends on it, same bar the other opcodes cleared |
| Already handled elsewhere | `constant` → `RecordedOp::Fill`; `extf`/`truncf` → the packer's job, fold into an adjacent dispatch rather than offload | No new work |
| No hardware path | ~35 integer and predicate ops: `andi` `ori` `xori` `shli` `shrsi` `shrui` `divsi` `divui` `remsi` `remui` `cmpi` `cmpf` `select` `extui` `extsi` `sitofp` `fptosi` `index_cast` `bitcast` … | Refuse; document |

### `linalg` -- 19 of 23 element-wise ops reachable

(Named ops when this was written. On 3.14 the same list is the
`ElementwiseKind` cases of `linalg.elementwise`, so read each name below as
`linalg.elementwise <name>`.)

This is the striking result of the survey: **`linalg`'s named unary and binary
element-wise set is very nearly a one-to-one match for the HAL's existing
menu.**

- **Reachable**: `copy` `exp` `log` `abs` `ceil` `floor` `negf` `reciprocal`
  `round` `sqrt` `rsqrt` `square` `tanh` `erf` `add` `sub` `div` `max` `min`
  `mul` (unblocked 2026-09-06, see below)
- **Blocked**: `select` (needs a predicate), `div_unsigned` (integer).
  `powf` is no longer blocked, but it is a composition (`exp(b*log(a))`),
  not a single hardware op

Matchers must cover `linalg.elementwise` (the unified `ElementwiseKind` op) and
`linalg.map` alongside the named ops, because upstream canonicalization moves
freely between all three forms -- the spec already fights this for contractions,
where `linalg-specialize-generic-ops` has to be re-run after
`fold_unit_extent_dims_via_reshapes`.

Beyond element-wise, `linalg` also offers three things reachable with no HAL
work at all -- see Phase 0.

### ~~`arith.mulf` is the single biggest blocker~~ -- RESOLVED 2026-09-06

**`mulf` works. It was one register field, and the recorded failure was a
red herring.**

The claim this section used to make was that `arith.mulf` is blocked by a
known, unresolved hardware failure recorded in
[`ew_square_hw.rs`](iree-rocket-hal/tests/ew_square_hw.rs): a prior
`build_square_regcmd` used DPU MUL mode with ERDMA self-aliased to the
primary input address and produced all-zero output for every input. That
note also said the failing configuration was specifically the *self-aliased*
one and that a genuine two-tensor MUL through ERDMA's ordinary path had
never been tried.

It has now been tried, and it works. `EwBinaryOp::Mul` in
[`elementwise.rs`](iree-rocket-hal/src/rocket/elementwise.rs) selects the EW
core's MUL sub-unit instead of its ALU -- `ew_op_type=1`, `ew_alu_algo`
cleared, `ew_op_cvt_bypass=1`, everything else byte-identical to the
already-shipping add -- and
[`ew_binary_hw.rs`](iree-rocket-hal/tests/ew_binary_hw.rs) measures it on
`planck` as **bit-exact against a host oracle**, over operands that are
distinct at every element, across four cube shapes (4x4x16, 3x3x16 -- below
the builder's own `EW_SURF_STRIDE` floor of 12 -- 7x5x24, and 14x14x64, an
8-surface cube of 12544 elements). No tolerance: `==`.

The same round confirmed four other things worth recording, because each one
was carrying an "untested"/"unconfirmed" label somewhere in this repo:

| Claim | Status before | Status now |
|---|---|---|
| `EwBinaryOp::Mul` (`ew_op_type=1`) | Believed hardware-dead | Bit-exact, 4 geometries |
| `Max`/`Min` (`ew_alu_algo` 0/1) | TRM-documented, untested | Bit-exact |
| `build_add_regcmd` standalone, no producing conv | "Would reuse ... directly", never run | Bit-exact, all five ops |
| `build_add_regcmd`/`build_conv_then_add_regcmd` on silicon at all | "NOT YET RUN ON REAL HARDWARE" | Both files green on `planck` |

**Two lessons about the evidence, both worth more than the result.**

*The recorded failure never applied.* `build_square_regcmd` aliased ERDMA to
the input, so the MUL's two operands were the same buffer -- there was never
a second tensor. That is one configuration of one op; it says nothing about
MUL as such, and this section read it as a hardware limit for months.

*The independent reference stack is wrong here, and following it would have
cost the whole investigation.* `../rocket-userspace` states plainly, in
`rocket_activation.c`, `API.md` and `tests/ew_mul_rocket.c`, that this NPU's
EW unit reads its second operand *only* combined with a conv/CACC main feed
(ERDMA `EW_BASE` + MRDMA `SRC_BASE` + `COMB_USE(5)`), and that "a pure
flying-MRDMA-main + ERDMA-operand pair reads the operand as 0". Its whole
element-wise runtime is built around that belief: every binary op goes
through an **identity matmul** to manufacture a conv main feed. On the
register program in this repo that is simply not so -- `COMB_USE` is 0 here,
`SURF_NOTCH`/`EW_SURF_NOTCH` are 0, the main feed is a plain flying MRDMA
read from memory, and the operand is fetched correctly for every position of
an 8-surface cube. Taking the reference at its word would have meant
building an identity-matmul path and never testing the one-field change that
actually works. The standing advice to diff against that
emitter still holds; this is the counter-example that says diff, do not
obey.

**What this unblocks, and what it does not.** `linalg.mul`, `powf` (as
`exp(b*log(a))`, two existing LUTs and a MUL), `fma`, `atan2` and softmax
scaling are all now expressible. None of that is free throughput: an
element-wise MUL is exactly the kind of op P8's law puts on the wrong side
of the dispatch-tax line, so its matcher belongs behind a flag like the rest
of Phase 1/2, and the fusion story (Phase 3) is still where the performance
is.

**What is still open.** int8 MUL is a loud refusal in the builder, not a
measurement -- the EW/OUT `_CVT` scale semantics for a multiply are not in
any capture this repo has. `divf` (`ew_alu_algo=3`) remains the one
TRM-documented binary opcode with no hardware evidence.

---

## Phases

### Phase 0 -- free coverage: compiler only -- COMPLETE 2026-09-05

No schema, driver or HAL change. Every item was already plumbed end to end and
blocked solely by the compiler.

All three items landed and are board-validated. The diagnosis held: not one
line below the compiler changed for any of them. The one correction is item
3, which needed a new pass rather than only spec edits.

1. ~~**Max pooling.**~~ **Landed 2026-09-05.** Four matchers
   (`linalg.pooling_nhwc_max` and `pooling_nchw_max`, strides 1 and 2), two
   executables, four shims. Nothing below the compiler changed: the schema,
   `executable_cache.rs`'s decode arm and `pooling.rs` already carried
   `PoolingMethod::Max`. Padding stays baked at zero, which is what makes the
   method safe -- `pad_fill_value` has a measured identity for max only at
   fp16, and an unpadded pool never reads the field.
   **Board-validated 2026-09-05** by `tools/e2e_pooling_regression.py`: all
   six compiled max cases are **bit-exact** against the CPU (max|error| 0),
   both layouts, both strides, the 8x8 kernel ceiling, a width that forces
   `PoolingPlan` to tile, and two pools sharing a command buffer.
   ~~**Min pooling.**~~ **Landed 2026-09-05** too, and board-validated the
   same way: two matchers (NHWC only -- linalg has no `pooling_nchw_min`),
   two executables, two shims, all three compiled cases bit-exact plus a
   min-then-max command buffer. `pad_fill_value` has no measured identity for
   min at any precision, which makes it unpadded-only -- and every matched
   executable already is, with `padded` derived from the executable's own
   baked fields so tiling cannot reintroduce it.
2. ~~**NHWC average pool.**~~ **Landed 2026-09-05.** One matcher, one shim,
   no new executable -- it shares `@rocket_pooling_executable` with the NCHW
   form, since the executable takes NC1HWC2 cubes and knows nothing about the
   layout its caller started from. Board-validated at max|error| 0.0053, in
   line with the NCHW shim's 0.0057 on the same shape.
   This leaves **one asymmetry** in the pooling matchers: max and min carry
   strides 1 and 2, the average only stride 1. `avg 2x2s2` is measured
   against the oracle in `pooling_oracle_hw.rs`, so that is a missing
   executable rather than a missing measurement, and it is the cheapest
   pooling work left.
3. ~~**`linalg.matvec` / `vecmat` / `dot`.**~~ **Landed 2026-09-05**, but not
   the way this item proposed. Rather than three matchers and three shims,
   one new pass -- `rocket-expand-gemv-to-matmul` -- raises `matvec` and
   `vecmat` into `linalg.matmul` with a unit extent, and everything
   downstream claims them unchanged: the f16 demotion, `@match_rocket_matmul`
   (whose admission envelope already starts at 1), `@call_rocket_matmul`
   and `#rocket_matmul_target`. It is the batch-matmul unit-dim fold the spec
   already performs, run backwards.

   That is the one place Phase 0's "compiler only, no C++" framing was wrong:
   the item is still compiler-only, but it needed a pass rather than spec
   edits, because nothing upstream raises rank.

   `linalg.dot` is deliberately excluded: it reduces two vectors to a scalar,
   so a dispatch plus a weight pack plus an output compaction would produce
   one number a CPU computes in a few hundred multiply-adds -- the same
   reasoning that keeps a 1x1 stride-1 pool off the NPU.

   Board-validated on `planck`: matvec max|error| 5.2e-04, vecmat 8.2e-04 at
   K = 768, both consistent with f16 demotion of that contraction and nothing
   else.

Each needs a boundary lit test on the existing pattern -- one accepted shape and
its immediately-adjacent rejected neighbour, as in
[`rocket_pooling_match_boundaries.mlir`](rocket-compiler-plugin/test/rocket_pooling_match_boundaries.mlir).

> **Hard constraint on every new matcher, in every phase.**
> [`rocket-compiler/src/spec.rs`](rocket-compiler/src/spec.rs)'s `neutralize`
> refuses to build a `--no-offload` spec if any matcher named in a
> `foreach_match` list carries neither `transform.rocket.match.admitted` nor
> `transform.iree.match.dim_bounds`. A matcher with neither silently breaks
> the baseline arm -- which, per the NHWC-baseline correction, is the only
> valid comparison this repo has. This is deliberate: the check exists
> because the spec grows matchers over time and nothing else would notice.
> A convolution or matmul matcher takes the admission line (and so gets the
> shared planner's ceilings for free); anything else needs a bound.

**Buys**: real op coverage, no new hardware risk. **Costs**: per P8, possibly
throughput. Gate behind a flag and measure both arms.

### Phase 1 -- a wire format for what the HAL already validated -- LANDED 2026-09-06

All four layers are in and the two-tensor path is board-validated end to end.
What follows is the original plan; the corrections it needed are marked
inline.

**Landed:**

| Kernel | Wire tag | Driver | Serializer | Matcher |
|---|---|---|---|---|
| `ElementwiseUnaryDef` (abs/neg/floor/ceil/add_scalar, fp16) | 5 | yes | yes | none -- no model uses these ops |
| `ElementwiseLutDef` (9 curves, int8) | 6 | yes | yes | none -- the crate's LUT path is int8 and ViT's 61 `sqrt` are f32 |
| `ElementwiseBinaryDef` (add/sub/mul/max/min, fp16) | 7 | yes | yes | `linalg.elementwise` add/mul/sub rank 3 (the named `linalg.add`/`mul`/`sub` before 3.14), behind `--elementwise` |

**Two things the plan got wrong, both found by checking rather than
assuming.**

1. *"`iree-rocket-hal` -- no new work."* `build_lut_regcmd`'s
   `DPU_DST_SURF_STRIDE`/`DPU_SURFACE_ADD` were `width * height *
   task_channels`; those registers count 16-byte feature atoms, so the
   channel factor made the stride 16x too large and every cube past one
   surface came back with only its first surface written. Every LUT test in
   the crate used `channels <= 16`, which is the one channel count that
   cannot see it. Fixed, and gated by `lut_multi_surface_hw.rs`;
   `build_unary_regcmd` had the same blind spot (`channels: 1`, uniform
   fill) but not the bug, now gated by `ew_unary_multi_surface_hw.rs`.
2. *"matchers for the `linalg` named element-wise ops, plus
   `linalg.elementwise` and `linalg.map`."* An ONNX `Add` arrives as a
   `linalg.generic` with an `arith.addf` body, and
   `linalg-specialize-generic-ops` -- which `@__transform_main` runs twice
   before the match loop -- turns it into the named `linalg.add`. So the
   named op is right, but for a reason the plan did not state, and a matcher
   written against `linalg.elementwise` or against the generic form matches
   nothing silently. Established with a torch-onnx probe compiled through
   this spec.

   **Reversed by the IREE 3.14 bump.** 3.14's LLVM removed the named
   element-wise ops (`LinalgNamedStructuredOps.yaml` keeps only `copy`), so
   `linalg-specialize-generic-ops` now produces `linalg.elementwise <add>`.
   The matchers were rewritten to `transform.rocket.match.elementwise`,
   which checks the kind and the maps (see the comment above
   `@match_elementwise_add_f32` in the spec). The lesson that survives is the
   method: re-run the probe through the spec after any toolchain bump rather
   than trusting the dialect or this paragraph.

**A third correction, to the ordering rather than the content.** The plan put
`ElementwiseBinaryDef` last. An op census says it is the only one of the three
with a target in a compiled model:

  ViT              Add 123  Mul 74  Sqrt 61  Div 49  Sub 25  Pow 25
  MobileNetV2 fp16 Conv 52  Clip 35  Add 10
  MobileNetV2 int8 QLinearConv 47  Clip 35  Add 10

`abs`/`neg`/`floor`/`ceil` appear in none of them. The unary and LUT wire
formats are in and tested, but nothing compiles to them yet, and the honest
next step for the LUT half is an fp16 LUT in the HAL (see Phase 2).

**Measured on ViT, 2026-09-06.** Both correctness and throughput, on
`planck`, governor `performance` on both A76 clusters, NPU IRQs on cpu6,
`iree-benchmark-module --benchmark_repetitions=7`, every arm built by
`rocket-compiler` so the baseline is like-for-like ([ISSUES.md M4](ISSUES.md)).

Correct: against the `--no-offload` arm the 184-site build is `max|err|`
**0.0060** on logits with a standard deviation of 0.90, same predicted class.
The 12-site matmul arm is 0.0015, so the extra error is the f16 round trip on
172 more sites and nothing else.

Slower, and by how much depends on the core allocation, which is why it is a
column:

| cpus | `--no-offload` | 12 matmul sites | 184 sites (`--elementwise`) |
|---|---|---|---|
| 0-7 | 3973 ms | **3709 ms** (1.07x faster) | 4655 ms (**1.17x slower**) |
| 4-7 | 8598 ms | 7933 ms (1.08x faster) | 8857 ms (1.03x slower) |
| 4,5 | 8778 ms | 7999 ms (1.10x faster) | 8848 ms (1.01x slower) |

**`ROCKET_PROFILE` says why, and it is not the NPU.** At the full machine the
NPU is **4.2%** of wall (206 ms of 4901). The +1209 ms the element-wise sites
add splits almost evenly between two host costs:

- **+554 ms inside the driver**, dominated by the NC1HWC2 round trip:
  `compact` 243 ms, `pack.input` 147 ms (356 calls for 184 dispatches -- a
  two-tensor op packs both operands), `record` 129 ms.
- **+535 ms in `outside`**, which is the `truncf`/`extf` CPU dispatches the
  shims add. ViT's CPU dispatch sites go 260 -> 553.

Per site, `ew Add 1x197x3072` costs 9.07 ms of which the hardware is 2.18 ms;
the other 6.9 ms is host layout work. That is
[ISSUES.md P2](ISSUES.md)'s per-dispatch repack, paid at every link because
nothing propagates a packed layout between dispatches. **No cut point in the
shape distribution rescues it** -- even the widest op ViT has is net-negative
-- so this is not a bounds-tuning problem. Since 2026-09-08 a *convolution*
that reads another dispatch's output skips its half of that round trip
(ISSUES.md P2 step 2); ~~the element-wise dispatch kind records
no output cube yet and still pays both halves, so this measurement stands
until it does~~. **It does, since the same day**: #39 ("Finish P2: chain and
lazy compaction for every dispatch kind") gave the element-wise kind its
output cube (`elementwise_output_cube`,
`rocket-hal-driver/src/command_buffer.rs`). So this section's own
retirement condition was met on 2026-09-08, two days after the measurement,
and the 1.17x above is **pre-P2**.

**Re-measured 2026-11-27 at `main` 454fa4e: 2.0x slower.** The model is the
survey's torchvision ViT-B/16 fp16 export (`tools/model_survey.py --arm npu
--arm cpu --arm npu-ew`), not the September HuggingFace f32 import, so the
absolute times are not comparable with the table above; the ratio is the
point. orangepi on Armbian 7.3.6 with the three `kernel-patches/7.3/`, NPU at
600 MHz, governor `performance`, NPU IRQs on cpu6, medians of 7 with the
first discarded, 0 NPU timeouts. (A run earlier the same day at 1442ae0, before
#116 changed the int8 QDQ fusion, gave 187/171 and 363/348 ms: the same
ratios. The vmfbs differ only in embedded source paths, and #116's pass has
nothing to match in an fp16 model.)

| arm | NPU / CPU sites | 4xA76 | 8 cores |
|---|---|---|---|
| `--no-offload` | 0 / 178 | 1600 ms | 1244 ms |
| default | 50 / 175 | **191 ms** | **173 ms** |
| `--elementwise` | 162 / 224 | 359 ms (**1.88x slower**) | 354 ms (**2.05x slower**) |

All three arms agree with the f32 ONNX Runtime oracle on the class and the
top 5; the `--elementwise` arm's max|err| (0.003655) is the default arm's to
six places, so the 112 extra sites cost no accuracy. They cost time, and
`ROCKET_PROFILE=1` (5 iterations each, cpus 4-7) says where, per inference:

| | default | `--elementwise` | delta |
|---|---|---|---|
| `compact` | 7.2 ms | 114.5 ms | **+107** |
| `pack.input` | 7.2 (50 calls) | 50.0 (224 calls) | **+43** |
| `wait.npu` | 85.2 | 105.8 | +21 |
| `record` | 10.4 | 27.7 | +17 |
| `outside` (CPU dispatches) | 95.0 | 107.5 | +13 |

The 112 element-wise dispatches spend 195 ms per inference, of which the
hardware is 22 ms: **about 1.5 ms of host work around 0.19 ms of NPU time**
each.
Three things in the profile say why chaining did not save it. Every
element-wise output is compacted back to IREE's dense layout (`compact` runs
once per dispatch, and the arm's compaction averages 679 MB/s against 4.6
GB/s in the default arm). `pack.input` runs 174 more times per inference for
the 224 element-wise operands, so at most 50 of them arrive already
packed. And the shims add 49 CPU dispatch sites (175 -> 224), which sit
between the element-wise ops and break the chain. Meanwhile the matmuls
around them read and write row-major (`rm in+out`, compaction 3-13 ms per 60
calls), so the default arm no longer pays the round trip the element-wise
kind still does, and the gap is twice as wide as in September.

**Conclusion: `--elementwise` stays off by default**, now on a post-#39
measurement. The lever is the element-wise dispatch's own layout -- reading
and writing row-major as the matmuls do, or folding the op into the
producing matmul's epilogue -- not a wider matcher, and not more chaining of
the kind #39 already gave it.

One incidental finding from the September measurement (the HuggingFace
import): 25 of the matched sites are `1x197x1` -- a single
channel padded to a 16-channel atom. They cost only 7.9 ms in total, but a
channel floor would skip them for free. The survey's torchvision export above
has none: its 112 element-wise sites are all `1x197x768` or `1x197x3072`.

---

### Phase 1 -- the original plan

**[`rocket-schema`](rocket-schema/schema/rocket_executable_def.fbs)**

- New enums `EwOp` (`Add` `Sub` `Div` `Max` `Min` `Abs` `Neg` `Floor` `Ceil`
  `AddScalar`) and `LutFn` (`Sigmoid` `Tanh` `Exp` `Square` `Erf` `Sqrt` `Rsqrt`
  `Log` `Reciprocal`). Wire values must stay independent of the `ew_alu_algo`
  register encoding, exactly as `Precision` and `PoolingMethod` already are.
  There is a concrete reason beyond convention: the conv+add sweep found real
  `rknn-toolkit2` compiles route int8 subtraction as `algo = 2` (Add) with a
  *negated scale* rather than `algo = 4`, so the register opcode is genuinely
  not a function of the logical operation alone.
- New tables `ElementwiseUnaryDef`, `ElementwiseBinaryDef`, `LutDef`: width,
  height, channels, precision, `runtime_dimensions` on the established
  contract, and for `AddScalar` the raw `f32::to_bits` operand.
- Append to the `KernelDef` union **only at the end**. Union tags are wire ABI,
  which is exactly why the deprecated `FullyConnectedDef` still holds its slot.

**[`rocket-hal-driver`](rocket-hal-driver/)**

- `UkernelShape::{ElementwiseUnary, ElementwiseBinary, Lut}` variants in
  [`executable.rs:510`](rocket-hal-driver/src/executable.rs) -- the enum's own
  doc comment already anticipates this ("Extend this enum … as more of
  iree-rocket-hal's `build_*_regcmd`/`Plan` types gain HAL-level wiring").
- Decode arms in
  [`executable_cache.rs`](rocket-hal-driver/src/executable_cache.rs) beside the
  existing four.
- Dispatch arms in
  [`command_buffer.rs`](rocket-hal-driver/src/command_buffer.rs) beside
  `UkernelShape::Conv2d` (1352), `Matmul` (1733), `Pooling` (2022).
- **The real work is `InputPacking` / `OutputCompaction`, not the plumbing.**
  These ops are NC1HWC2 in and out with identical geometry -- no reduction --
  so they pay the same host-side round trip a convolution does. Note
  `output_compaction` is currently `None` for pooling, with the atomic-slot
  mismatch flagged in its own doc comment as an unfixed follow-up risk; verify
  what pooling actually does before assuming either answer.
- [`profile.rs`](rocket-hal-driver/src/profile.rs): the phase set already
  covers these (they pack, submit, wait and compact like anything else), but
  the op labels need extending so a mixed model's per-op table stays readable.

**[`iree-rocket-hal`](iree-rocket-hal/)** -- ~~no new work~~. This was wrong;
see correction 1 above. `build_lut_regcmd` had a real surface-stride bug that
only a multi-surface cube could see, and both unary builders needed a
multi-surface gate before anything could rely on them.

**[`rocket-compiler-plugin`](rocket-compiler-plugin/)** -- matchers for the
element-wise ops, behind a flag. See correction 2: on 3.12 the named
`linalg.add`/`mul`/`sub` arrived (only because `linalg-specialize-generic-ops`
runs first); since 3.14 it is `linalg.elementwise` with the kind, matched by
`transform.rocket.match.elementwise`.

There was no "Phase 0 flag" to put them behind -- Phase 0 introduced none --
so `--elementwise` is it. The entries ship commented out in the spec with a
`//@ROCKET_ELEMENTWISE@` marker that `spec::enable_elementwise` uncomments,
which keeps the conservative list in force for anything that reads the spec
without going through `rocket-compiler`.

> **Precision.** EW unary is fp16-only by design and must stay that way.
> `EwUnaryShape`'s doc comment states the standard: there is no capture
> confirming an int8 zero-point/scale recipe for this task shape, and this crate
> does not ship an int8 branch with zero hardware evidence behind it.

> **~~Gated on ISSUES.md C5~~ -- cleared 2026-09-06.** C5 asked for *"a dense
> sweep near 0 for every signed-output kind, and drive the tails at least once,
> **before relying on the LUT path in a compiled model**."* That is
> [`lut_zero_join_hw.rs`](iree-rocket-hal/tests/lut_zero_join_hw.rs), board-run
> on `planck`: neither QUIRK 2 (the `+128` mux spike at `x~0`) nor QUIRK 4 (a
> `q = 0` entry decoding to `~4.0`) reaches this crate's int8-output LUT path.
> All 256 int8 codes now gate every kind, 9 of 10 at ≤ 1 LSB. Phase 1 may rely
> on the LUT path. See ISSUES.md **Resolved**, and note the one real defect the
> sweep found: `LutTable::log` is accurate only on `[1/e, e)`, not the
> `[0.02, e)` its doc comment used to claim -- below `x = 0.375` it returns a
> silent `-1.0` clamp.

### Phase 2 -- new LUT tables

Purely additive to `iree-rocket-hal`. Follow the `LutTable::square()` /
`LutTable::erf()` methodology exactly: self-derived table, an explicitly
documented domain restriction, one `*_hw.rs` oracle test run on `planck`.

- **Tier 1**: `exp2` `log2` `log10` `log1p` `expm1` `erfc` `cbrt` `atan`
- **Tier 2**, domain design first: `asin` `acos` `atanh`, then the trig and
  inverse-hyperbolic set

C5 used to gate this even harder than Phase 1, on the grounds that adding nine
tables generated the same way would propagate the same `q = 0` decode question
ninefold. It is cleared (2026-09-06): `q = 0` entries decode as 0 on this
hardware, including the 513-entry all-zero placeholder tables
`SQRT_LE`/`RSQRT_LE`/`LOG_LE`, so a self-derived table's zeros are safe.

What C5 leaves behind for this phase is a *domain* discipline, not a decode
one. The defect it actually found was `LutTable::log`'s documented domain being
an order of magnitude too wide, silently returning a `-1.0` clamp below
`x = 0.375`. Every table here is Q15 and holds `|f(x)| <= 1.0`; state each new
kind's accurate window as the range where that actually holds, and add the kind
to [`lut_zero_join_hw.rs`](iree-rocket-hal/tests/lut_zero_join_hw.rs)'s
full-code sweep, which drives all 256 input codes in a single NPU job and would
have caught it.

Board protocol applies -- accumulator results are order-dependent and the NPU
can go sick until reboot, so measure one shape per process.

### Phase 3 -- fusion, which is where the throughput actually is

This is P8's lever **#2**, and the only phase in this document that makes a
model faster. **Confirmed 2026-09-06, with a number: 1.80x faster than the
CPU arm on a full machine and level with it at two cores, from 1.5x slower.** See the requantized-path note
at the end of this section.

- ~~`build_conv_then_lut_regcmd` and `build_conv_then_add_regcmd` are built,
  board-tested, and unreachable.~~ **The add is reachable since 2026-09-08**:
  `Conv2DDef.epilogue_add` / `epilogue_activation`, the optional epilogue
  field this item asked for, run the residual add and its ReLU in the EW
  core after the convolution's own tiles, and ResNet50's sixteen residual
  blocks compile to it (ISSUES.md P2, step 3). The LUT epilogue still has no
  wire form.
- Compiler side: a DAG matcher over `conv → elementwise` and `conv → lut` via
  `transform.iree.match.cast_compatible_dag_from_root`. Read the recorded
  DAG-matcher traps first -- there are three silent ways that op declines to
  match, and the debugging route is `iree-opt` on the isolated pattern.
- This recovers part of the `matmul_like` fusion the offload destroyed: 136
  fused kernels in the CPU-only build against 0 in the NPU build.

The requantized int8 path is the existence proof that this works -- it already
fuses requantization into the conv dispatch, which is why it returns `i8` with
no CPU epilogue at all.

**Started 2026-09-06, and the first move was to put that existence proof in the
tree.** It was not there: the whole path -- `Conv2DQuantParam` and
`runtime_quantization` on the wire, the driver's `RuntimeConv2dQuantParam`,
`#rocket_dynamic_int8_requant_target`, both requantized matchers, the lit test
and the e2e fixtures -- had been sitting unmerged on
`feature/more-mobilenetv2-convs` since 2026-09-03 while `main` moved twelve
commits past it. Both this file and ISSUES.md P8 were ranking work against
code no checkout contained. It is now on `main` and board-validated: the full
`tools/e2e_conv_regression.py --board planck` gate is green, including
`requant_int8_1x1_cin512` and `requant_int8_3x3_cin256` at max|error| 1 with
0 mismatches, which is the documented tie-rounding difference and not a defect.

**What is left is one compiler pass, and its shape is now known.** Measured on
`mobilenetv2.static-int8.onnx` (47 `onnx.QLinearConv`): after the spec's
`iree-global-opt-quantized-conv-to-conv`, all 34 dense convolutions still go
to the *accumulator* executable, because the requantized matcher's canonical
form is one convolution plus **one** elementwise generic and what the model
actually produces is a chain of five:

1. add the per-channel `i32` bias,
2. reduce the (constant) filter to `sum_k(w)` and subtract `x_zp * sum_k(w)`,
3. transpose NHWC -> NCHW,
4. `sitofp` and multiply by `x_scale * w_scale`,
5. divide by `y_scale`, round, offset by `y_zp`, clamp and narrow to 8 bits.

Steps 1 and 2 fold to a single constant per-channel bias, because the filter is
constant. Steps 4 and 5 collapse into the canonical generic. That is the pass.

**Built 2026-09-06 as `rocket-fuse-int8-requant-epilogue`, and a real model
reaches the requantized path for the first time: 15 of MobileNetV2's dense
convolutions.** It is as accurate as the accumulator build it replaces
(max|diff| 0.334 against a CPU arm, against the accumulator build's 0.396,
same top-5). The bounds were then raised on measurement the same day -- `Cin` 512 -> 816
and `Cout` 768 -> 1792 -- taking it to **29 of 34**, still at baseline
accuracy (max|diff| 0.336, argmax and top-5 unchanged).

**And it is faster, which is the first time anything in this document has
been.** Measured on `planck` over six interleaved passes: **1.54x faster than
a like-for-like CPU build on a full machine** (173.5 ms against 267.0),
1.40x faster on four A76s, and 23-30% faster than the accumulator build it
replaces at every core allocation. **Extending the same treatment to the 13
depthwise convolutions took it to 1.80x faster (148.5 ms) and to parity at
two cores**, the allocation that had punished the offload in every earlier
measurement. The accumulator build was 1.5x *slower*
than the same CPU arm. `ROCKET_PROFILE` puts the largest single term in
compaction, more than halved, which is the mechanism doing exactly what it
was supposed to: `i8` output instead of `i32` is a quarter of the bytes to
compact. ISSUES.md carries the table and the protocol. `Cin` stops at 816
rather than the 1792 every isolated instrument supports because the model
says so: see ISSUES.md's "Cin 1344 is exact in every isolated test and wrong
inside the model".

~~The model also found a hardware limit no fixture had: **`Cout = 24` is
wrong on the requantized path.**~~ It was not a hardware limit and not a
width: that convolution and the `Cin` 1344 one are the model's only two
NPU -> NPU edges, and the driver packed the second dispatch's input before
the first had written it (ISSUES.md **C13**, fixed 2026-09-08). Both
requantized matchers now carry `umin = 16` and the 1x1 `Cin` bound is 1344;
the model is max|diff| 0.35 against the CPU arm with both admitted.

Two questions that looked like blockers and are not: the activations are ONNX
`ui8`, but `quantized-conv-to-conv` has already folded the unsigned-to-signed
shift into the zero point (30 of the 34 carry `x_zp = -128`), so the bytes the
NPU sees are already right; and the model's `Clip` (ReLU6) happens in `f32`
after requantization, so it stays a CPU pass and does not have to be part of
the fused form. The one real difference left to reconcile is that the model
narrows with `arith.fptoui` where the canonical form pins `arith.fptosi`.

### Phase 4 -- write the refusals down

Extend LIMITS.md's *"Datatypes: two different menus"* section with an op menu on
the same pattern: what the HAL supports, what the wire format supports, what the
matchers claim. Record the ~44 no-path ops explicitly. The point is that the
next pass over this question does not re-derive the same dead ends -- the same
service the existing "two menus" section performs for precisions.

---

## Recommended order

**~~Phase 0~~ → ~~`mulf` investigation~~ → ~~Phase 3~~ → ~~C5~~ → ~~Phase 1~~ → Phase 2.**

Phase 0, the `mulf` investigation, Phase 3, C5 and Phase 1 are done and
board-validated; only Phase 2 stands.

**Phase 0 produced the first counter-example to the warning above, and it is
worth reading before Phases 1 and 2.** P8's law -- cost is flat per offloaded
dispatch, so more sites make a model slower -- was measured on MobileNetV2,
where the added sites are small convolutions whose pack-and-compact overhead
rivals their arithmetic. VGG's five max pools are the opposite: large windows
over large images, each saving far more CPU work than the ~7 ms dispatch tax
costs. Offloading them is worth 212 ms of 1018, about 42 ms per site.

So the law is not "more sites are worse". It is "a site is worth offloading
when the op does more work than the dispatch tax", and MobileNetV2's
convolutions happen to sit on the wrong side of that line while VGG's pools
sit firmly on the right one. Phases 1 and 2 should be judged per op against
that bar rather than blocked by a blanket rule -- an element-wise op is
back on the wrong side, which is what P8 lever #3 was really saying.

| Step | Why here |
|---|---|
| ~~Phase 0~~ | Done 2026-09-05, and **measured**. MobileNetV2 and ViT are unaffected (dispatch-site counts identical). VGG's five `onnx.MaxPool` sites now offload and it is **1.26x faster** for it -- 1018 ms to 806 ms median, five interleaved passes. See below: this is the first counter-example to P8's law |
| ~~`mulf`~~ | Done 2026-09-06. It was bounded, and it was one register field: `EwBinaryOp::Mul` is bit-exact on `planck`, as are `Max` and `Min`. It changes the scope of Phases 1 and 2 by *removing* their only hardware unknown -- what is left there is matcher and wire-format work, not RE |
| ~~Phase 3~~ | Done 2026-09-06 (#26), and it delivered the throughput story it was ranked for: MobileNetV2-static-int8 is **1.80x faster** than a like-for-like CPU build on a full machine and level with it at two cores, from 1.5x slower. The one prediction here that was wrong is "needs no new schema breadth" -- carrying per-convolution calibration to a shared executable took a new `Conv2DQuantParam` enum and a `runtime_quantization` vector on `Conv2DDef` |
| ~~C5~~ | Done 2026-09-06. It blocked both remaining phases by its own stated action item; `lut_zero_join_hw.rs` discharges it and both LUT quirks are shown not to reach this stack. It cost the phases nothing -- no table or register changed. Its one real finding was a wrong domain in `LutTable::log`'s doc comment, which is a standard Phase 2 should hold itself to |
| ~~Phase 1~~ | Done 2026-09-06. All four layers, three kernel kinds, and element-wise add/mul/sub (the named `linalg.add`/`mul`/`sub` then, `linalg.elementwise` kinds since 3.14) reachable from a compiled model behind `--elementwise`. It cost two HAL fixes the plan said would not be needed and one wrong assumption about the op form -- see the phase for both. ViT goes 12 -> 184 offloaded sites with the flag; the throughput question is open and is why the flag exists |
| Phase 2 | Breadth: new curves, the most additive and least urgent work here |

Phases 1 and 2 land their matchers **behind a flag**, with the `--no-offload`
arm measured alongside on every model. P8's *MobileNetV2* measurement has
been displaced -- that model is now 10.0 ms offloaded against 30.9 ms
`--no-offload` at four workers, 3.1x the other way (ISSUES.md P7,
2026-11-25) -- but the flag does not depend on it. What holds the flag shut
is the direct measurement of the thing behind it: ViT with `--elementwise`
is 2.0x slower at eight cores on ViT-B/16 fp16, re-measured after #39's
element-wise chain on 2026-11-27 (Phase 1).

Phase 3 moved that reference point and did not remove it. The int8 dispatch
tax is much lower than it was -- the model beats the CPU now -- but what
Phase 3 removed was `i32` activation traffic and unfused epilogues, which is
not a cost a standalone element-wise matcher has in the first place. An
element-wise op still does less work than its own dispatch costs, so the flag
stands and the per-op bar above is still how to judge one.

## Attention, and which FlashAttention ideas transfer

The one section here that *is* a throughput proposal, which the header
forbids everywhere else. It earns the exception by starting from a
measurement rather than from a hope: SOFTMAX.md §10 timed the assembled
softmax at 0.46 to 0.51 ms against a CPU's 0.11, and found the entire cost
to be **35 to 39 microseconds a task** across 13 tasks, with a bare
submit-and-wait on an empty job costing 37 to 59. The arithmetic is free;
the IRQs are everything. So the question "how do we make attention fast
here" has a single well-posed form -- *how do we use fewer tasks* -- and
that is narrow enough to reason about.

FlashAttention is the obvious place to look, and most of it does not
transfer. On a GPU the enemy is HBM traffic and the fix is tiling to keep
the score matrix in SRAM. This device has no on-chip staging between tasks
at all: every task boundary is a DRAM boundary, and the driver's NPU→NPU
chain removes the *repack*, not the round trip (ISSUES P2). So "never
materialise S" buys nothing, and the online-softmax recurrence that exists
to enable it buys nothing either, except in lever 4 below.

What does transfer is FlashAttention's *other* property, the single kernel
launch -- for a completely different reason. Fewer launches there means
less intermediate traffic; fewer tasks here means fewer completion IRQs,
which §10 measured as the whole cost. The instinct to take is therefore
**fuse and batch, not tile**, which inverts the original.

Four levers, ranked by expected payoff. Only the premises are measured; the
task counts below are projections and are marked as such.

**1. Batch the heads onto the channel axis -- TRIED. It works, and it is
still not enough** (SOFTMAX.md §10.3 and **§13**). Batching took the op's
cost from 7.7 to 1.07 microseconds a row, 28x the rows for 1.5x the tasks,
with correctness unchanged the whole way (1.11% to 1.15% total variation)
-- so the operand planes index correctly at 28x the width any probe had
driven. The ceiling is 1792, the *sum tree's* depthwise channel limit
rather than the plane's.

**But the 1.7x that first reported was against a single CPU core, and the
threaded comparison inverts it** (§13). Four A76s scale a row-parallel
softmax at **4.03x to 4.05x**, so at 1792 rows the op is **2.25x to 2.42x
slower** than the CPU it is replacing, and it loses to even two threads at
every row count.
No shape under the 1792 ceiling closes that. Lever 4 cannot either: it
would need 2.42x and rocket-hal-driver/MULTICORE.md §12 measured 1.22x to
1.34x. ~~Lever 2 plus lever 4 together reach roughly parity~~ -- corrected
2026-11-27 with SOFTMAX.md §13.1: that projection deleted the sum tree and
billed nothing for the `P^T` pack lever 2 needs (9.1 heads x 0.048 ms at
1792 rows, about twice that in situ). Billed, lever 2 alone is 1.6x to 2.1x
slower than four threads and levers 2 and 4 together 1.2x to 1.7x slower,
and even parity would not have been worth the accuracy cost and the two
host boundaries. The rest of this bullet is the original
reasoning, which still holds -- the *mechanism* was right and the baseline
was wrong.

This is the inversion, and the largest factor available. Cost is per
task and arithmetic is free, so each task should be as *large* as the
planner allows rather than as small as a cache. SOFTMAX.md §1.1 puts
queries on the channel axis, so a ViT layer's twelve heads is `12 x 197 = 2364` channels -- inside the 13-bit
`DPU_DATA_CUBE_CHANNEL` and `PPU` extent fields, and inside the 3584-to-4096
ceilings this file's own section records. A layer's softmax would be ~13
tasks rather than twelve times that. It needs no new mechanism: only
`rocket_core::softmax`'s `rows` refusal, which stood at 64 because 64 was
the widest per-channel operand plane any probe had driven, validated
upward.

**2. Let the two matmuls absorb the softmax's epilogue -- TRIED. The
mechanism is free; the gate is the coefficient packer** (SOFTMAX.md §11).
Of the four claims below, the one that matters is hardware-confirmed, one
contradicts it, and the lever as a whole turns out to be gated by host
packing rather than by anything on the device.

* the `1/sqrt(d)` scale folds into the QK^T matmul's output converter.
  Untested, and worth no softmax task -- it removes a CPU scale. At a head
  width that is a power of four it should be a pure shift.
* **the denominator comes free from an all-ones column appended to `V^T`
  (SOFTMAX.md §1.1). Confirmed on hardware**: worst error 2.44e-3 over 64
  real ViT-B/16 queries -- five times tighter than the op's own 1.12% --
  for **no extra job and no extra tile**. It deletes the sum tree, which
  the per-stage census puts at **11 of 19 tasks at 1792 rows**, about 0.11
  ms a head, and the 1792-row ceiling with it. Lever 1's batching survives:
  the max tree and `exp` stay row-parallel, and only the sum moves.
* ~~the normalising multiply folds into the PV matmul's BN plane~~ --
  **this contradicts the item above**. If the PV matmul *produces* the
  denominator, that same matmul's BN plane cannot already carry its
  reciprocal. The two are alternatives, and at 11 tasks against 1 the
  all-ones column wins; drop this one.
* if the probabilities stay Q15 with an `int16` PV matmul, both bridge
  tasks disappear and the `2^-15` folds into that matmul's requant scale.
  Untested, worth 2 tasks of 19, and SOFTMAX.md §4.2's datapath rule is
  what decides it.

**The gate, now measured.** Every claim needs `P^T` down the *weight* path,
and `pack_hwcf_to_rocket_weights` runs at **214 MB/s** on the board -- 139x
slower than `memcpy` of the same bytes. `P^T` costs 0.363 ms a head against
the 0.11 ms of sum tree it replaces (**3.2x the saving**), or 69 ms of pure
host permutation per ViT-B/16 inference, none of it cacheable because these
coefficients are activations. On those numbers lever 2 loses.

**But that is the packer, not the design.** The same byte order written as
strided runs -- checked byte-identical against the real packer at eight
shapes, still safe Rust -- runs at **1,602 MB/s**, 7.5x faster, which puts
`P^T` at 0.42x the sum tree and turns the loss into a win by better than
two to one. So:

> the mechanism is confirmed and free, the lever is viable, and it is gated
> entirely on a packer that is 7.5x off its own achievable speed.

**That gate is worth more than this lever is**, and ISSUES C15 had already
found it: "288 fresh packs per inference, ~0.16 ms each, ~45 ms", for
exactly the reason that attention's right-hand operands are activations and
can never hit the weight cache. C15's attention arm cost 95 ms more than
its default; at 7.5x, packing's ~45 ms of that becomes ~6 ms, recovering
**39 ms, or 41% of the loss**. That does not flip C15 by itself -- `record`
(+41.7), `wait.npu` (+33.0) and `compact` (+35.6) are the rest, and C15's
conclusion that the *shape* has to improve still stands -- but it is the
largest single nameable piece and the only one a local fix reaches.
`weight_cache.rs` records the same packer at 99 ms of a 321 ms MobileNetV2
run, and §6.3 hoisted constants to compile time for -37 ms cold on
MobileNetV2 and 1290 -> 551 ms on Wide ResNet50; both of those *avoid* the
packer rather than fix it, and neither is available to activations. The
ordering is the packer first, then lever 2 on top of it.

**The packer landed, 2026-11-24 (#92),** which closes that gate.
`rocket_core::weights` packs every symmetric 1- and 2-byte filter as
strided runs -- generalised past the 1x1 fp16 prototype to int8 and the
whole 2-byte family at every kernel size -- measured at **5.4x to 10.7x**
by shape on the board, both arms in one process. `P^T` `[197, 197]` fp16 is
0.374-0.409 ms -> **0.048 ms** (8.47x), so the 69 ms an inference above
becomes about 8, and `P^T` lands at 0.42x the sum tree it replaces rather
than 3.2x. The end-to-end model answer is an honest zero -- a hoisted
`.vmfb` never reaches the runtime packer -- so what the speed buys is the
three cases the hoist cannot reach, of which attention is one. C15's ~45 ms
becomes about 6.

One cost of this lever that SOFTMAX.md §1.2 did not price: the transposed
form makes the PV weight operand `P^T` (`N x M`) where the untransposed one
is `V` (`N x d_v`) -- at ViT-B/16, **3.08x the coefficients**, 0.363 ms a
head against 0.115. The transpose it avoids and the plane tricks it enables
are real, but they are bought.

Original projection, for the record: about 5 tasks a head where the softmax
alone is 13. Post-lever-1 the honest form is 8 of 19 tasks per 9-head
batch, which is what §11.1 measures.

**3. ~~Replace the max reduction with a calibrated bound.~~ TRIED, and
CLOSED NEGATIVE** (SOFTMAX.md §12). Softmax is shift-invariant, so the
subtrahend need only be a true *upper bound*. Deleting the max tree is
worth 4 device tasks at every row count and the first host boundary -- a
quarter of the op by §10's breakdown. It does not work, and the catch this
bullet used to state turns out to be the wrong one.

**The slack a real bound needs is two orders of magnitude past what the op
can absorb.** Measured on 144 real ViT-B/16 heads over three images, the
row-max spread *within a single head* is a median of 4.9 real units -- 99
int8 codes, against an accurate `exp` domain 100 codes wide -- and 44% to
50% of heads exceed that domain on their own. A bound calibrated across the
three images forces a median of **78 codes** of slack on the typical row
and **495** on the worst. Measured against the op, a quarter of one real
unit (5 codes) already takes total variation from 1.12% to 4.11%, and 20
codes takes it to 37% with 3 of 64 rows underflowing to nothing. The budget
is one or two codes. The per-row maximum is doing real work.

The mechanism is the **Q15 output encoding**, not the domain: a count is an
integer in `[0, 32767]`, so slack moves the row's peak down from that
ceiling and compresses the representable dynamic range with it, after which
the sum tree loses the tail and the denominator comes back up to 11.4x too
small -- which is why the measured total variation passes 100% and the
output stops being a distribution at all.

**And the risk this bullet used to warn about is the safe direction.** The
old text read: "`exp`'s `LO` half is a placeholder returning a constant
1.0, so a logit above the bound is silently wrong by an unbounded amount."
Driven directly, that is false. At a bound 40 codes *below* the true
maximum, where the peak's unclamped Q15 would be 242125 -- nearly 4x
`i16`'s range, so a wrap would give the row's dominant key a negative
probability -- the count comes back saturated at 32767, not one weight in
12608 is zeroed, no row dies, and total variation is 26%. That is a
saturating softmax: bounded, monotone in the overshoot, still a
distribution. So **too tight is graceful and too loose is catastrophic**,
and a calibrated bound can only ever err loose. Useful for the shipped op
too, which keeps its exact max tree: were that tree ever to return a
maximum that is too small, the op degrades rather than explodes.

**4. Split the keys across cores -- the one place the online recurrence
earns its keep.** FlashDecoding's split over the KV axis maps onto M2's
job fan-out (rocket-hal-driver/MULTICORE.md §12), and combining partial `(m, d, O)` triples
is exactly the online-softmax merge. It is also the *only* way to get more
than one core onto a single attention head, because mainline `rocket` has
no cross-fd BO sharing, so the merge has to be host-side -- on width-1
vectors, which §10 measured at about 6 microseconds. Note M1 measured 0%
overlap from submitting more dispatches, because IREE chains one per
command buffer on one timeline; this needs the fan-out path, not naive
submission.

### What does not transfer

Avoiding the score matrix's materialisation, for the reason above. Online
rescaling as a memory device, except in lever 4. Backward-pass
recomputation, which is a training concern. And FA3's asynchrony and warp
specialisation: there is one pipeline per core, and the driver chains one
dispatch at a time.

### The obstacle FlashAttention does not address

The two matmuls want opposite layouts. `S^T = K Q^T` needs keys on width,
and the PV contraction needs keys on channels, because this hardware's
contraction axis is always the input-channel axis. Feeding `P^T` as the
second matmul's *weights* avoids a transpose -- SOFTMAX.md §1.1 -- but
means runtime coefficient packing of `N x M` values a head, where packing
is otherwise a cold-start cost (COMPILER_ROADMAP.md §6.3). A GPU has no
weight-versus-activation asymmetry and so no equivalent problem.

**Measured, and it is the real gate** -- lever 2 above and SOFTMAX.md §11.
0.363 ms a head for `P^T` at 197x197 fp16, 214 MB/s, 69 ms an inference for
ViT-B/16, none of it cacheable. The asymmetry is real and it costs what it
looks like it costs. What the measurement also found is that 214 MB/s is
139x off `memcpy` and 7.5x off the same byte order written as strided runs,
so the gate is the packer's implementation rather than the asymmetry
itself.

### The baseline to beat

Sobering, and it belongs here rather than in a footnote. ISSUES C15
measured unbatched attention offload at 1.16x (ViT-B) to 1.41x (BERT-384)
*slower*, with the CPU barely spending anything on attention. ISSUES P10
puts the f32 CPU softmax at 24% of the A76 cycles on BLIP fp16 -- a real
cost, and the one lever 1 and 2 would compete for -- while noting the CPU's
attention matmuls already run at about 43% of f32 peak, which is not a
number an offload beats easily. P10 also has 1.39x still to collect from a
wider vector tile, so the CPU target moves before any of this lands.

Levers 1, 2 and 3 have all been tried, and the fair comparison has now
been run (SOFTMAX.md §13). Lever 1's mechanism was right -- 7.7 to 1.07
microseconds a row -- but against four threads rather than one the op is
**2.42x slower**, so a standalone softmax on this device is underwater at
every shape that fits. Lever 3 is closed negative, with its stated risk
falsified into the bargain. Lever 4 is arithmetically incapable of closing
a 2.42x gap at the 1.22x-1.34x its own path measured.

**What survives is lever 2, and only inside a fused block.** Its all-ones
denominator column is hardware-confirmed and free, and it pays exactly
where §13.2's last caveat bites: given a PV matmul already on the NPU the
epilogue costs nothing and there is no CPU softmax in the loop to beat.
The coefficient packer that gated it landed in #92 at 5.4-10.7x, taking
`P^T` to 0.048 ms a head, and C15 has now been re-measured on it: the
offloaded arm goes 302 -> 266 ms against a 205 ms default, so **36 of its
97 ms came back and it still loses by 61**. Offloading the whole attention
core buys no measurable CPU time at all -- `outside` moves by -0.02 ms an
inference taken as marginal cost. So lever 2's epilogue is free and its gate
is open, and the fused block it would sit inside is still not worth
assembling -- what blocks it is `record`, `compact` and `wait.npu` per
dispatch, which is COMPILER_ROADMAP §4's target and not a softmax problem.

---

## What this roadmap does not propose

- **Integer and predicate element-wise ops.** ~35 of `arith`, 9 of `math`. No
  EW ALU evidence exists for any of them, and inventing a recipe without a
  capture or an oracle is the one thing this repo's element-wise modules
  explicitly refuse to do.
- **1-D and 3-D convolutions**, `linalg.conv_1d*` and `conv_3d*`. The builder is
  2-D throughout; a 3-D convolution is not a shape this hardware has.
- ~~**`linalg.softmax`** as a single op.~~ Revisited and built:
  [SOFTMAX.md](SOFTMAX.md). The reductions do have a path -- the softmax axis
  maps to *width*, where both the pooling window and a strided depthwise
  convolution reduce -- and the assembled op is within 1.12% total variation
  of an exact softmax on real attention rows. It is also **4.4x slower than
  the CPU**, for P8's reason rather than a new one, so it ships off by
  default. The section below is what to do about that.
- **`linalg.pack` / `unpack`, `transpose`, `broadcast` as standalone
  dispatches.** Each would be one more Rocket dispatch with its own round
  trip, and P8's law puts it on the wrong side of the line. This bullet used
  to cite P8's lever (1) as having measured "layout propagation" at 0%; what
  was measured was `iree-global-opt-propagate-linalg-transpose` on the old
  `i32`-epilogue build, before the driver chain existed, and it says nothing
  about the compiler *owning* the packed layout. That is now
  [COMPILER_ROADMAP.md section 6](COMPILER_ROADMAP.md), and it is not a
  matcher: the layout is an encoding on the edge, the pack happens only at a
  CPU boundary, and the driver executes it as it does today.
