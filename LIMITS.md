# Tested limits

What this stack is *measured* to do. Started 2026-09-05; sections carry their
own dates, and the matcher table and model counts were re-checked against
the code on 2026-11-27. Every number here is
the extent of an actual measurement -- a vendor capture, a hardware sweep on
an RK3588, or both -- not the extent of what the register encodings could
express. The register fields are almost always wider: `CNA_WEIGHT_SIZE2.weight_kernels`
is 14 bits and could hold 16383 output channels, and the constant that governs
it sits at 4096 because that is where the evidence -- and the shape of a real
model -- stops. Raise a limit with a measurement, never ahead of one.

Read this alongside [ISSUES.md](ISSUES.md), which carries the open defects.
A limit here says "this was tested and works"; it does not say "everything
inside it is safe" -- see [Hazards inside the limits](#hazards-inside-the-limits).
A limit here also does not say the op is reachable at all: which *operations*
the compiler can claim, as opposed to which shapes of them, is
[ROADMAP.md](ROADMAP.md).

Nothing here is a performance statement. Throughput, the CPU baseline the
offload has to beat, and where the time actually goes are ISSUES.md P7/P8 and
[developer-tools.md](agent-docs/developer-tools.md)'s "The CPU-only
baseline"; a shape being inside every bound below
says only that it computes the right answer.

## Where a limit can bind

A shape has to clear several independent gates, and they do not agree with
each other. Whichever is tightest for a given shape is the one that decides.

| Layer | Where | What it bounds | What happens past it |
|---|---|---|---|
| Compiler matchers | [`rocket_conv2d_transform_spec.mlir`](rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir) -- op *form* only | Which op shapes the lowering can express: op name, operand types, kernel, stride, dilation, batch, and the shape of any fused epilogue | Silent, graceful CPU fallback |
| Compiler admission | [`rocket-core/src/admission.rs`](rocket-core/src/admission.rs), reached from each matcher's `transform.rocket.match.admitted` (2026-09-09) | Which *channel counts* have corpus or board backing, per precision / kernel / stride / depthwise | Silent, graceful CPU fallback |
| Compiler planning gate | `rocket-plan-candidates` + `transform.rocket.match.admitted` (2026-09-09) | Whether the planner below accepts the op's static extents | Silent, graceful CPU fallback |
| Wire format | [`rocket_executable_def.fbs`](rocket-schema/schema/rocket_executable_def.fbs) | Which precisions and ops a compiled `.vmfb` can even express | Serialization error at compile time |
| Planner | [`rocket-core/src/conv.rs`](rocket-core/src/conv.rs), [`pooling.rs`](iree-rocket-hal/src/rocket/pooling.rs) | Which shapes `ConvPlan`/`PoolingPlan` will program | Panic (loud) -- the matchers are set so this is unreachable from a compiled model |

The admission ceilings are deliberately *at or below* the HAL bounds. Where
they differ it is because the HAL constant governs one rule and something else
binds first: at a 3x3 kernel admission stops `Cin` at 1152 even though
`MAX_INT8_INPUT_CHANNELS` is 4096, because `ConvPlan` refuses `Cin >= 1216` at
k=3 outright (the coefficient working set exceeds the eleven grantable CBUF
banks). The channel ceilings are a k=1 measurement and only the k=1 rows follow
them up.

Until 2026-09-09 the channel ceilings were `transform.iree.match.dim_bounds`
lines in the spec, two or three on each of sixty-odd matchers, and the numbers
had drifted apart between matchers describing the same hardware path -- a
stride-2 1x1 convolution was admitted to `Cin` 3584 with a ReLU fused after it
and to 512 with nothing after it, because the two matchers had been written
eight weeks apart. Moving them to one table in `rocket-core` collapsed that
drift onto the largest value in each row, each of which was already live in a
shipping matcher for the same hardware path; the pooling and element-wise
matchers keep their `dim_bounds`, because neither has a planner in
`rocket-core` to ask.

## Convolution channel limits

These are the planner constants in `rocket-core/src/conv.rs` (re-exported by
the HAL as `iree_rocket_hal::rocket::conv`). Dense
convolution and matmul share them -- a matmul reaches this hardware as a
height-one 1x1 convolution, so these are the matmul limits under different
names -- while depthwise has its own, lower ceiling (below).

| Precision | Element | `Cin` max | `Cout` max | Constant |
|---|---|---|---|---|
| fp16 | 2 B | **4096** | **4096** | `MAX_INPUT_CHANNELS` / `MAX_OUTPUT_CHANNELS` |
| bf16 | 2 B | 4096 | 4096 | shares the fp16 constants |
| int16 | 2 B | 4096 | 4096 | shares the fp16 constants |
| fp16 + fp32 accumulator | 2 B in / 4 B out | 4096 | 4096 | shares the fp16 constants |
| int8 (requantized) | 1 B | **4096** | **4096** | `MAX_INT8_INPUT_CHANNELS` / `MAX_INT8_OUTPUT_CHANNELS` |
| int8 + int32 accumulator | 1 B in / 4 B out | 4096 | 4096 | shares the int8 constants |
| int4 | 0.5 B | **4096** | **4096** | `MAX_INT4_INPUT_CHANNELS` / `MAX_INT4_OUTPUT_CHANNELS` |
| tf32 | 4 B | **4096** | **4096** | `MAX_TF32_INPUT_CHANNELS` / `MAX_TF32_OUTPUT_CHANNELS` |
| any, depthwise | 1-2 B | **1792** | = `Cin` | `MAX_DEPTHWISE_CHANNELS` |

Matmul carries one limit of its own, on the row count `M`, because `M` is the
convolution *width* rather than a channel axis:

| Axis | Max | Constant | Why |
|---|---|---|---|
| matmul `M` | **4096** | `MAX_ADMITTED_MATMUL_M` (`rocket-core/src/admission.rs`) | Policy, held on value rather than evidence (ISSUES.md P11). `CNA_DATA_SIZE0.datain_width` is 11 bits, so a single *tile* stops at 2047 (`conv::MAX_DATAIN_WIDTH`) and `ConvPlan` column-tiles a wider `M`. A column-tiled output row stops near 10238 pixels on the 13-bit notch (`conv::MAX_OUTPUT_NOTCH`), and past that `fc::Plan` plans the transposed width-1 lowering. That lowering is exact in the HAL to 65536 and compiled at 16384, but SegFormer-b0's `M` 16384 matmuls were slower offloaded. |
| one job's output channels | **8192** | `conv::MAX_JOB_OUTPUT_CHANNELS` | Structural: `DPU_DATA_CUBE_CHANNEL` is 13 bits. Past one job's channels (4096, the measured ceiling; 8192 under the unbacked policy) dense fp16 and requantized int8 plan as output-channel slices, one job each (`conv::Shape::output_channel_slices`, P11). |
| matmul `N` | **262144** | `MAX_ADMITTED_MATMUL_N` = `conv::MAX_SPLIT_OUTPUT_CHANNELS` | Policy: the split's job count and whole-tensor byte counts. Every job is inside the 4096-channel class. Exact on orangepi 2026-11-29 in the HAL read map to 262144 and compiled at the LM heads' own `N` (BLIP 30524, SmolLM2 49152, Qwen3 151936). A convolution past 4096 channels plans but is refused by the conv executable, so only the matmul arm runs slices. |

**Every dense ceiling moved to 3584 on 2026-09-06**, from 1792 (fp16 family),
1344/1792 (int8, int4) and 1024/1792 (tf32). Until then the ceilings differed
per rung and the table above was a table of separate measurements; the ladders
now agree at every width, because at k=1 the binding quantity is not CBUF
feature residency. tf32 is the case that shows it: a 4-byte element charges
four times fp16's residency per channel and was expected to stop lowest, and
instead it reaches the same 3584 with roughly double the tile count (28 against
14 at `Cin` 3584) -- the residency turns into geometry rather than into a
refusal. `Cout` never charged residency at all, which is why it was already
equal across the rungs.

The raise was driven by transformer shapes: ViT-B/16 and Qwen3 both have
`K = N = 3072` MLPs and ViT's QKV projection is `N = 2304`, all of which the
old 1792 excluded. Measured on `planck` from a quiet board with
`dtype_boundary_probe`, one sweep per process, 0 mismatches and 0 device
timeouts at every point:

* `Cin` at k=1, 14x14 `Cout` 64: 1792 through 3584 in 256-channel steps, then
  3840, 4096, 4608, 5120, 6144 and **8192** at fp16, and 1792/2304/3072/3584/
  4096 at every other rung. Under `Selectors` (addressing) and `Counting`
  (every lane contributes).
* `Cout` at k=1, 7x7 `Cin` 448: 1792 through 4096 at every rung, CBUF split
  flat across the whole range.
* ragged counts on both axes: 1793, 2049, 2313, 3073, 3585, 4095.
* the `onehot` read map at `Cout == Cin` -- the instrument that says *where* a
  value was read from -- at 2313, 3072, 3584 and 3585, at every rung except
  int4, whose index encoding does not fit a nibble.
* the matmul geometry itself, `197x1`: `K` 3072 `N` 768, `K` 768 `N` 2304 and
  3072, and the read map at `K = N` 3072 and 3584.
* 56x56 multi-tile to `Cin` 3584 (224 tiles), and stride 2 at `Cin`
  1792..4096 and `Cout` 2304..3584.

**The dense ceilings moved again, 3584 -> 4096, on 2026-09-09**, and this is
the paragraph that used to predict it: "4096 measured clean everywhere and
8192 measured clean at fp16 k=1; the constants sit at 3584 on this repo's
usual principle -- a limit is what a real model needs and the corpus reaches.
A ViT-L/16 MLP at 4096 needs the constant moved, not another measurement."
That is exactly what happened, and no new channel corpus was taken. Four
points were re-confirmed on a quiet board first, because moving a constant on
the strength of a sentence is not the same as moving it on a measurement:
fp16 `Cin` 3584 and 4096 at 14x14 `Cout` 64, fp16 `Cout` 3584 and 4096 at 7x7
`Cin` 448, both again at int8 under `SelectorsAffine`, and fp16
`Cin` = `Cout` = 4096 at 14x14. 0 mismatches.

**The model the raise was made for now runs on it (2026-09-09).** ViT-L/16 at
fp16, whose MLP is exactly the 1024 -> 4096 projection the paragraph above
predicted, compiles with **97 of its 98 candidates on the NPU** -- the one left
behind is the 16x16 patch embedding, whose kernel no matcher claims -- and
matches an f32 ONNX Runtime oracle to `max|err|` 0.0033 on a distribution of
sd 1.02, argmax and top-5 identical, with the CPU arm of the same build at
0.0029. `tools/model_survey.py run --model vit_l_16` reproduces it. Two
practical notes from that run: `Cout` 4096 aborts on a board binary built
before the raise (`output channels must be 1..=3584`, thrown from the
statically linked driver inside `iree-benchmark-module`, while a freshly built
`iree-run-module` beside it ran the same module), and the survey harness now
warns when a staged binary is older than the driver source it links.

**`M` moved 2047 -> 4096 the same day, and that one did need new
measurement.** The old note read "no board measurement has been taken above
it, so the compiler stops here" -- so a transformer prefill longer than 2047
tokens was refused by policy while `ConvPlan` behind it planned the shape
without complaint (it plans `M` 65536 into 737 column tiles; nothing
structural was ever in the way). The ladder was run with the **`onehot` read
map**, which is the measurement, not a detail: on the height-one image the FC
lowering produces, `Selectors` and `Dense` cannot see a pixel shift at all,
because their `x*7` term vanishes modulo 7 at `y = 0`. fp16 at
`Cin` = `Cout` = 512 for `M` 2047 (control), 2048, 2304, 3072, 4096, 6144 and
8192, ragged 2049 and 4095, 16 to 61 column tiles; `M` 4096 again at
`Cin` = `Cout` 1024 and 2048 (63 and 128 tiles, narrower tiles per slab); and
`M` 4096 at int8, int8-accumulator, bf16, int16, tf32 and fp16-with-fp32-out.
0 mismatches throughout. 4096 rather than fp16's 8192 because the constant is
precision-independent and 4096 is the widest `M` measured at *every* rung.

Compiled end-to-end, on `planck`: `matmul_m_4096` and `matmul_k_n_4096` in
`tools/e2e_matmul_regression.py` and `dense_fp16_cout4096` in
`tools/e2e_conv_regression.py`, all bit-exact or inside tolerance against
their own CPU arm, with both full gates green and no case moved.

**`Counting` cannot be read at fp16 above `Cin` 2048**, and the failure looks
exactly like a channel-padding fault: its expected output is the channel count
itself, fp16 spaces integers by two above 2048, so `Cin` 2049 returns 2048 with
`max|diff| = 1` at every pixel. The ragged counts above were taken with the
fp32 output container (`fp16acc`) for this reason. Same trap as bf16's
nine-significant-bit ceiling.

**Depthwise did not follow the raise.** It constructs with
`out_channels == in_channels`, so `MAX_INPUT_CHANNELS` used to bind it, and
letting it keep riding that constant would have doubled the depthwise range on
dense evidence. `MAX_DEPTHWISE_CHANNELS` freezes it at the 1792 it already had;
the depthwise evidence itself stops earlier still (vendor corpus to 1344,
hardware exactness to 1536). Compiler admission sits below both: 1344 for
int8 and, since 2026-09-09, **1536** for fp16 -- raised from 512, which was
where the fp16 depthwise matchers had been written and never revisited, and
which left MobileNetV2's own C=576 and C=960 depthwise convolutions on the
CPU. The raise is gated end to end by `tools/e2e_conv_regression.py`'s
`depthwise_fp16_c576`/`_c960`/`_c1536`/`_c1536_s2`. The 4.6 ms it cost at
four workers when measured (2026-09-09) is history: since 2026-11-24 the
depthwise demote is on by default and the pads fold, and MobileNetV2 fp16 is
10.0 ms (ISSUES.md P7). Depthwise has its own
coefficient grouping and its own output writer, each of which has been wrong at
a shape the dense path was right at.

The sharing of the fp16 constants across the other 2-byte rungs is measured at
each width rather than argued from the element width alone:
`bf16_regression_matrix` (63/63), `int16_regression_matrix` (42/42) and
`fp16_accumulator_matrix` (57/57) each run `Cin` 512/1024/1344/1792/3584 at
k=1, `Cout` to 3584, ragged channel counts, 56x56 and 112x112 multi-tile, 5x5
and 7x7, and stride 2. int4 is `int4_regression_matrix_matches_oracle` (54/54)
and tf32 is `tf32_regression_matrix_matches_oracle` (53/53). All six live in
`iree-rocket-hal/tests/conv2d_oracle_hw.rs`.

Extra constraints on top of the table:

- **int4 `Cin` must be a whole 32-channel feature atom.** A partial int4 atom
  is unmeasured and the ARGB dense path cannot address a nibble, so
  `Shape::with_precision` refuses rather than guesses
  (`int4_refuses_a_partial_feature_atom`).
- **Depthwise fixes `Cout == Cin`** (channel multiplier one only) and is
  restricted to the 1- and 2-byte rungs with a narrowed result. tf32, int4 and
  the fp32-result writers are refused: the coefficient grouping is a 64-*byte*
  run, which is only a channel count once an element width is fixed, and the
  depthwise output writer has a 256-byte write atom no fp32-result measurement
  covers.
- **`Cin <= 4` takes the dense ARGB path** rather than NC1HWC2 surfaces, in
  both precisions. This is a channel-count boundary, not a byte-width one.
- **int8 accumulator output requires all three zero points to be zero.** The
  transform spec folds the activation zero point into a CPU-side correction
  before the dispatch for exactly this reason.

`ROCKET_ALLOW_UNBACKED_CHANNELS` in the environment turns the channel assertions
off. It is a probe hatch for extending the measurement, not a supported mode.

## Kernel, stride, spatial and padding limits

| Property | Tested limit | Notes |
|---|---|---|
| Kernel extent | 1..=11 per axis | Vendor reference data stops at 11 |
| Automatic CBUF planning | 1x1 and 3x3 only | Anything else needs an explicit `ConvPlan` or a bank override |
| Stride | 1 and 2 measured at 1x1 and 3x3; 2 at 7x7 on the dense path (`Cin` 1..=4, `Cout` to 128) | **Stride is 1 everywhere above 3x3 except the 7x7 stride-2 image stem** -- the capture sweep has no strided capture at any larger kernel; the stem is hardware-backed instead (`conv::stride_two_dense_stem`, gate `stem_7x7_stride2_matches_oracle`, 2026-11-23), and the planner refuses every other strided large kernel |
| Batch | 1 | The ABI fixes it; every matcher requires it |
| Dilation | 1 | No dilation support in the builder at all |
| Leading padding | 0..=15, and `pad < kernel extent` | The CNA's 4-bit pad fields. There are no *trailing* padding registers; the output extent implies bottom and right |
| Input rows per program | `CNA_CBUF_CON1.data_entries` <= 0x7fff, `feature_grains` <= 0x3ff | Usually the CBUF bank grant binds first; the planner tiles |
| Input row width per program | `(ceil(atoms/4) - 1) * in_cols <= 2047` for NC1HWC2 input (89 at fp16 `Cin` 768, 292 at 256, 37 at 1792, 18 at 3584; unbounded at one slab, `Cin` <= 32) | The CBUF's 11-bit entry-slab base, `MAX_ENTRY_SLAB_BASE`; measured exact at 2048 across fp16/bf16/int16/tf32/int8. `Shape::max_tile_input_width` bounds it and the planner splits columns. A row that does not fit its data grant is refused too (capacity 0), no longer forced through |

### Above 3x3, `Cin` is the cliff

Measured on `planck` 2026-09-04 with `dtype_boundary_probe`. These are **hangs**
(the watchdog kills the job), not wrong data, so they are contained by
`large_kernel_max_in_channels` refusing the shape up front:

| Kernel | fp16 / bf16 / int16 / fp16-acc / int8 / int8-acc | tf32 | int4 |
|---|---|---|---|
| 5x5 | no measured ceiling | no measured ceiling | no measured ceiling |
| 7x7 | `Cin` 208 | `Cin` 96 | `Cin` 224 |
| 9x9 | `Cin` 128 | refused (fp16-only) | refused (fp16-only) |
| 11x11 | `Cin` 64 | refused (fp16-only) | refused (fp16-only) |

At 5x5 nothing has failed at any width or precision; the CBUF planner's own
refusal is what bounds it. 5x5 and 7x7 are planned precision-neutrally, subject
to that `Cin` ceiling; 9x9 and 11x11 key on a channel *count* whose byte
footprint differs fourfold across the rungs, so `assert_large_kernel_plan_case`
admits fp16 only there.

**These are roughly 3x the ceilings this table carried before 2026-09-07, and
the difference is a planner fix.** The old numbers were where a starved
coefficient grant hung the NPU: the splits above 3x3 are read off the fp16
capture sweep and, unlike the 1x1/3x3 path, never consulted
`streamed_weight_bank_preference` — 7x7's hardcoded `(8, 4)` handed out four
coefficient banks regardless of what the stream asked for.
`unstarved_large_kernel_partition` raises the grant to the streamed preference,
and every hang below the ceilings above became exact. What remains is a real
boundary: at 7x7 `Cin` 224 **no** CBUF partition works (1/11 computes wrong
values, the other ten hang), where the old cliff at `Cin` 72 was exact at seven
partitions of eleven.

**int8 above 3x3 was refused outright until 2026-09-07, and that refusal was
wrong** — it rested on a probe that fed the int8 path a signed coefficient
pattern which is not the int8 ABI, and which fails identically at 1x1 and 3x3.
int8 is exact to `Cin` 320 at 5x5 and to the ordinary `Cin` 64 ceiling at 7x7,
in both output modes, gated by `int8_large_kernel_matrix_matches_oracle`.
ISSUES.md C9 carries the write-up and the retraction.

## Matmul

A matmul is lowered as a convolution of height one with `K` as `Cin` and `N` as
`Cout` (`fc::Shape`), so it inherits the convolution channel limits directly.
Validated on `planck` 2026-09-04, 23 points, **0 mismatches and 0 device
timeouts**, under both the `Selectors` and `Counting` oracle patterns:

| Dimension | Tested range | Bound by |
|---|---|---|
| `M` (conv width at height one) | 1..=4096, measured end to end at 4096 by `tools/e2e_matmul_regression.py`'s `matmul_m_4096` and `chained_m_4096_k32` (exact); 2047..8192 at fp16 and 4096 at every other rung in the HAL; the transposed `1 x M` lowering to 65536 at fp16 in the HAL (P11) | `MAX_ADMITTED_MATMUL_M`. `CNA_DATA_SIZE0.datain_width` is 11 bits, so one *tile* stops at 2047 and the planner column-tiles a wider `M`. The vendor FC sweep covers 1, 2, 7, 16, 32 (three CBUF splits) -- see below |
| `K` (conv `Cin`) | 1..=4096 | `MAX_INPUT_CHANNELS`; measured 512, 1024, 1344, 1792, 2048, and 2304..4096 in 2026-09-06's sweep, and end to end by `matmul_k_n_4096` |
| `N` (conv `Cout`) | 1..=4096 in one job; 4097..=262144 as output-channel slices of at most 4096 (P11) | `MAX_OUTPUT_CHANNELS` per job, measured 64, 512, 1001, 1792, 2048, and 2304..4096; `MAX_ADMITTED_MATMUL_N` across jobs, measured exact in the HAL `onehot` read map at 4097, 8192, 30524, 49152, 151936 and 262144 (fp16, `K` 64 to 1024, `M` 1, 16 and 128) and at int8 30524 and 9001, and end to end by `matmul_n_4097` and the three `matmul_lm_head_*` cases |

MobileNetV2's classifier, `M=1 K=1792 N=1001`, is exact under both patterns and
again with the fp32 accumulator kept. `K = 1792` is why `MAX_INPUT_CHANNELS` was
raised from 1344 on 2026-09-04: the geometry that carries it -- a 1x1 spatial
"image" -- is not one any convolution sweep had run.
`fc_matmul_ladder_matches_the_fc_lowering` keeps the regression's cases
identical to what `fc::Shape::as_conv_shape` actually builds, so the ladder
cannot drift into measuring its own geometry.

`K` and `N` reached **3584** on 2026-09-06 with the channel ceilings, measured
at this geometry as well as the convolution one: `197x1` with `K` 3072 `N` 768,
`K` 768 `N` 2304 and 3072, and the `onehot` read map at `K = N` 3072 and 3584.
End to end, `tools/e2e_matmul_regression.py` runs `matmul_k_n_ceilings`
(`M` 8, `K` = `N` = 3584) and `matmul_vit_mlp` (`197x768x3072`) through
compiled modules on the board, both bit-exact against the CPU arm.

**Above `M` 32 the row splits, and the split is measured.** A single input
row wider than `(K/32 - 1) * M <= 2047` CBUF entries reads its last 32
channels from the wrong place (ISSUES.md C10, resolved 2026-09-05); until that
day the `M <= 32` matcher bound was what kept it out of compiled models. The
planner now bounds the row (`Shape::max_tile_input_width`) and plans column
tiles past it, measured exact on `planck` with `dtype_boundary_probe` at `M`
90, 128 and 197 (`K` 768, two and three columns), 296 (`K` 256), 38 (`K`
1792), at bf16, int16, tf32 and both int8 paths, and under the `onehot` read
map at 197 and 296. The transposed `1 x M` geometry row-tiles instead and is
exact at the same points with fewer tiles (ISSUES.md D1).

**End to end, ViT-B/16 (2026-09-05).** With the matcher bound raised to the
register's 2047 and the spec collapsing ONNX's unit-batch `batch_matmul` to
`linalg.matmul`, `rocket-compiler` offloads the twelve `197x768x768` attention
out-projections (12 of 272 dispatch sites; QKV at N 2304 and the MLP at N/K
3072 exceeded the 1792 channel caps of that day -- the 2026-09-06 raise to 3584
admits all three, taking the model to **48 of 333** dispatch sites, every
matmul in all twelve encoder layers). Against the `--no-offload` build on
`planck`, same input: max|err| 0.0014 on logits of magnitude 6.8, top-5
identical, **3.87 s vs 4.06 s per inference** (`iree-benchmark-module`, 3
repetitions each) -- the first configuration in this repo faster than its
like-for-like CPU arm, by 5%. With the 3584 ceilings and all 48 sites the
same comparison is **873 ms vs 4283 ms** (7 repetitions, medians, arms measured
back to back), `max|err|` 0.0041 with identical top-5, and Qwen3-0.6B's prefill
goes 56 -> 196 sites for 30.3 s against 49.3 s. ROADMAP.md carries both
tables. Read with [[planck-measurement-environment]]'s caveats; it is one input
and one core allocation.

## Pooling

| Property | Tested limit |
|---|---|
| Extents (H, W, C) | 1..=8192, the PPU's 13-bit N-1 range |
| Kernel, directly programmed | 1..=8 per axis (`MAX_DIRECT_KERNEL`); a 16x16 window is rejected by the hardware |
| Kernel, matched from a model | 2..=8 for both methods. For the average the floor is forced -- its reciprocal is `fp16(65536/k)` and `k=1` needs 65536, past fp16's 65504 ceiling. For max `k=1` is programmable and excluded anyway: a 1x1 stride-1 max pool is an identity, and claiming it would spend a dispatch, a pack and a compaction to copy a tensor |
| Kernel or stride, register range | 1..=16 |
| Padding | 0..=7, the PPU's 3-bit range, and **below the kernel** on every axis: a window lying entirely in the padding hangs the job (`PoolingShape::validate` refuses it). Every matched executable bakes 0 except `#rocket_pooling_max_int8_pad1_target_s2`, which takes the -128 pad `rocket-fold-conv-pad` marks on an int8 max pool; other model-level padding arrives as a separate `tensor.pad` the CPU runs |
| Stride, matched from a model | avg 1; max and min 1 and 2 -- the executable bakes it, one per value. Stride 2 is measured against the oracle in `pooling_oracle_hw.rs`, for the average too (`avg 2x2s2`), so the average's stride-1 ceiling is a missing executable rather than a missing measurement -- the one remaining asymmetry in these matchers. Nothing above 2 is measured at any method |
| Method, matched from a model | avg, max and min -- all three the PPU has. The pad fill is measured inert for max and min at both precisions -- the PPU clamps the window to the image (`*_pad_fill_probe`, 2026-11-24) -- so a padded max or min is exact whatever `PoolingMethod::pad_fill_value` programs; only the average reads the field |
| Layouts, matched from a model | avg NHWC and NCHW; max NHWC and NCHW; **min NHWC only** -- linalg defines `pooling_nchw_max` but no `pooling_nchw_min`, so there is no NCHW min op to claim. `pooling_*_unsigned` is unclaimed at every method: it is the unsigned-integer reduction and this path is f32 in, fp16 on the hardware |

Pooling has a second, narrower limit: **direct tile width**, which is a hang
rather than wrong data past the boundary. Measured on `planck` 2026-09-04 with
`pooling_width_probe`, deterministic 3/3, and independent of image height and
of tiling:

| Kernel | Widest input that completes | First width that hangs |
|---|---|---|
| 3x3 | 34 | 35 |
| 4x4 | 34 | 36 |
| 5x5 | 20 | 24 |
| 8x8 | 20 | 24 |

Vertical stride is part of the rule, and `overlapping_window_width_limits` is
where it lives: 3x3 and 4x4 are narrowed **only at `stride_y == 1`**, which is
where all of their measured hangs are, because the vendor's own captured split
for a 256-wide 3x3 pool is two 127/129-column tiles at stride 2. 5x5 and wider
are narrowed whenever their windows overlap at all. A 2x2 window is unaffected
(40 wide at stride 1, and a 258-wide 2x2/s2 tiled case, are both exact).
`PoolingPlan` splits wider images into tiles the hardware is measured to run, so
a wide pool is slower than necessary and correct. This is a containment, not an
explanation -- the vendor corpus has direct 129-wide captures, so the hardware
can run widths this refuses.

## Datatypes: two different menus

The HAL crate and the compiled-model path do **not** support the same set.

`ConvPlan` (`iree-rocket-hal`, reachable from Rust and the hardware tests)
supports eight precisions: fp16, bf16, int16, fp16-with-fp32-accumulator, tf32,
int4, int8 (requantized), int8-with-int32-accumulator.

The executable wire format supports **three**: `INT8`, `FP16`,
`INT8_ACCUMULATOR`. Everything else is characterized at the HAL level and has no
path through `iree-compile` today. int16 in particular is explicitly waiting on
a full-iteration integer *output* writer before anything should depend on it.

### int8 requantisation rounds half away from zero

`DPU_OUT_CVT` computes `(accumulator * SCALE) >> SHIFT`, and on an exact half it
rounds **away from zero**: `0.5 -> 1`, `1.5 -> 2`, `-0.5 -> -1`, `-1.5 -> -2`.
Measured by `tests/conv_requant_tie_rule_hw.rs`, which sweeps every `i8`
accumulator through the datapath at two shifts and classifies all 192 exact
ties; round-half-up and round-half-to-even each miss exactly half of them, and
the 320 non-tie accumulators are exact, which is the probe's validity gate.

Two things that look like they answer this and do not. `DPU_OUT_CVT_SHIFT`'s
`cvt_round` field documents `0 = odd-in-even-not (round-half-to-even)`, and the
driver has always left it 0 -- but setting it changes no tie at all, so the
field does not select the rule here. And `../rockchip-npu-notes` measured
round-half-to-even on **RK3576**, scoping RK3588 as predicted rather than
probed; the prediction does not hold, so the two parts differ on this.

The consequence for a caller: a framework that requantizes with banker's
rounding (QNNPACK's *precise* mode, and anything matching it) will differ from
this hardware by one LSB on roughly `2^-(SHIFT+1)` of a surface. That is the
documented source of the `max|error| 1` in the requantized e2e fixtures, and it
is a difference rather than a defect.

## What a compiled model actually offloads

These are the enabled matcher families, by the shapes they admit. Everything
else falls back silently and correctly. The authority is the two
`transform.foreach_match` loops at the end of
`rocket_conv2d_transform_spec.mlir` (the epilogue-rooted loop first, then the
op-rooted one), and for any one model `rocket-compiler audit` names what each
op hit; if this section and those disagree, they are right.

Besides the plain rows in the table, the epilogue-rooted loop claims fused
forms of the same dense fp16 convolutions -- `+ bias`, `+ ReLU`, `+ ReLU6`,
`+ residual add` (with and without ReLU, and a wide-skip form), each with a
pad-1 and a stride-2 twin where the plain row has one -- plus the int8
requantized convolutions and the int8 residual `add + ReLU`. They inherit the
plain row's channel bounds.

The `conv + ReLU6` rows claim a convolution *and* the clamp that follows it,
and are the only rows that fuse anything: the clamp runs in the DPU's BN
stage, so the CPU dispatch it would otherwise cost disappears. Three bounds
on them that are not in the table:

- **The ceiling must be exactly 6.0.** `activation_cmp` is a static attribute
  on the executable target, and a transform matcher matches structure rather
  than constant values, so what pins the ceiling is that
  `rocket-fuse-conv-relu6` produces the canonical form for no other one.
- **The bias must be a per-channel broadcast.** It moves onto the BS plane,
  which is what puts it before the BN clamp; a convolution whose init is
  anything else is declined and keeps its separate clamp dispatch.
- **Strides.** Dense 1x1 and unpadded 3x3 `+ ReLU6` are stride 1 only. The
  padded dense 3x3 form and the depthwise NCHW forms (padded and unpadded)
  have stride-2 twins, which is what claims MobileNetV2's stem and its
  strided depthwise convolutions with their clamps.

The `conv + pad 1` rows claim a convolution *and* the `tensor.pad` in front of
it, so the CNA pads instead of IREE materializing a full-tensor copy. Bounds
that are not in the table:

- **The pad must be symmetric, and that is the hardware.** `CNA_PAD_CON0` has
  `pad_top` and `pad_left` and nothing else, and each applies to *both* sides:
  `Shape::output_width` is `(w + 2 * pad_left - kw) / stride + 1`, matched
  against all 150 strided programs in the vendor corpus. There is no
  trailing-pad register, so `low[0] high[1]` -- ONNX's `auto_pad = SAME_UPPER`
  at stride 2 -- stays materialized.
- **Exactly 1**, spatial axes only, zero fill. Pad 2 and 3 (5x5 and 7x7
  kernels) are not folded by these rows.
- **Combined with a fused ReLU6** for dense 3x3 and depthwise NCHW
  (`*_pad1_relu6`, stride 1 and 2): one target claims pad, convolution and
  clamp together.

Measured on ResNet50 fp16: all 16 pad sites folded, `slow_memcpy` executables
7 -> 0, 230 -> 223 ms at `taskset -c 4-7` and 203.5 -> 195.5 at `0-7`, with
output identical to the materialized-pad arm to five decimals. (Written 2026-09, when
MobileNetV2's depthwise convolutions stayed on the CPU and so did 17 of its
18 pads. Since 2026-11-24 the depthwise pads fold too, through the depthwise
`pad1` matchers; ISSUES.md P7 has the numbers.)

Measured on MobileNetV2 fp16: 17 of 18 fusable sites, 146 -> 133 ms at
`taskset -c 4-7` and 122.5 -> 116.5 at `0-7`, with max|diff| against a
`--no-offload` CPU arm of 0.0184 where the unfused offload arm is 0.0173 and
argmax and top-5 are unchanged. The residual difference is the bias being
narrowed to f16 for the Conv2D ABI's bias binding.

| Op | Layout | Types | Kernel | Stride | `Cin` | `Cout` |
|---|---|---|---|---|---|---|
| conv | NHWC HWCF | f16/f16/f32 | 1x1 | 1 | 1..=4096 | 1..=4096 |
| conv | NHWC HWCF | f16/f16/f32 | 3x3 | 1 | 1..=1152 | 1..=4096 |
| conv | NHWC HWCF | f16/f16/f32 | 1x1 | 2 | 1..=4096 | 1..=4096 |
| conv | NHWC HWCF | f16/f16/f32 | 3x3 | 2 | 1..=1152 | 1..=4096 |
| conv + ReLU6 | NHWC HWCF | f16/f16/f32 | 1x1 | 1 | 1..=4096 | 1..=4096 |
| conv + pad 1 | NHWC HWCF | f16/f16/f32 | 3x3 | 1, 2 | 1..=1152 | 1..=4096 |
| conv + ReLU6 | NHWC HWCF | f16/f16/f32 | 3x3 | 1 | 1..=1152 | 1..=4096 |
| conv | NHWC HWCF | i8/i8/i32 | 1x1 | 1 | 1..=4096 | 1..=4096 |
| conv | NHWC HWCF | i8/i8/i32 | 3x3 | 1 | 1..=1152 | 1..=512 |
| conv (stem) | NHWC HWCF | i8/i8/i32 | 7x7 | 2 | 1..=4 | 1..=128 |
| conv (stem, space-to-depth) | NHWC HWCF | f16/f16/f32 | 4x4 | 1 | 1..=16 | 1..=128 |
| depthwise | NHWC HWC | f16/f16/f32 | 1x1, 3x3 | 1 | 1..=1536 | = `Cin` |
| depthwise | NCHW CHW | f16/f16/f32 | 1x1, 3x3 | 1, 2, 3, 4 | 1..=1536 | = `Cin` |
| depthwise | NCHW CHW | f16/f16/f32 | 7x7 | 1 | 1..=768 | = `Cin` |
| depthwise | NHWC HWC | i8/i8/i32 | 1x1, 3x3 | 1, 2 | 1..=1344 | = `Cin` |
| matmul | -- | f16/f16/f32 | -- | -- | `M` 1..=4096, `K` 1..=4096 | `N` 1..=262144 (past 4096 as channel slices) |
| matvec | -- | f16/f16/f32 | -- | -- | `M` 1..=4096, `K` 1..=4096 | `N` = 1 |
| vecmat | -- | f16/f16/f32 | -- | -- | `M` = 1, `K` 1..=4096 | `N` 1..=262144 (past 4096 as channel slices) |
| avg pool | NCHW sum | f32 | 2x2..=8x8 | 1 | H/W/C 1..=8192 | -- |
| avg pool | NCHW sum | f16 | 2x2..=8x8 | 1 | H/W/C 1..=8192 | -- |
| avg pool | NHWC sum | f32 | 2x2..=8x8 | 1 | H/W/C 1..=8192 | -- |
| max pool | NHWC | f32 | 2x2..=8x8 | 1, 2 (2 also with pad 1) | H/W/C 1..=8192 | -- |
| max pool | NHWC | i8 | 2x2..=3x3 | 2 (also with pad 1) | H/W 1..=114, C 1..=64 | -- |
| max pool | NCHW | f32 | 2x2..=8x8 | 1, 2 | H/W/C 1..=8192 | -- |
| min pool | NHWC | f32 | 2x2..=8x8 | 1, 2 | H/W/C 1..=8192 | -- |

All of these additionally require batch 1 and dilation 1. The two-tensor
element-wise matchers (f32 `add`/`sub`/`mul`) are in the list too but
commented out behind `//@ROCKET_ELEMENTWISE@`; `rocket-compiler --elementwise`
enables them.

The conv and matmul channel columns are `rocket-core/src/admission.rs`
(`conv_ceilings`, `MAX_ADMITTED_MATMUL_M`), which every one of those matchers
consults through `transform.rocket.match.admitted`; if this table and that
function disagree, the function is right. The i8 rows are the accumulator
path. A convolution lowered to the requantized int8 path (`precision = int8`)
admits less: 1x1 at `Cin` 2048 / `Cout` 2048 (`Cin` raised from 1344 on
2026-11-24), 3x3 at 768 / 768, the 7x7 stride-2 stem at `Cin` 4 / `Cout`
16..=128, depthwise at 1344, with `Cout` a whole 16-channel atom. Requantized stride 2 has its own matchers
(1x1 and 3x3, 2026-11-23).

All three matmul rows have an end-to-end differential behind them:
`tools/e2e_matmul_regression.py`, eleven cases (eight when it was first
passed on `planck` 2026-09-05; `matmul_m_4096` and `matmul_k_n_4096` are among
the additions). All but one are compared **exactly** using ternary fixtures --
`{-1, 0, 1}` entries are exact in f16 and the sums stay inside its
integer-exact range -- which is what lets a contraction be gated bit for bit
rather than under a tolerance. The exception, `matmul_vit_dense`, is the ViT
shape with realistic magnitudes, at max|error| 0.0011.

`matvec` and `vecmat` have no matcher of their own: `rocket-expand-gemv-to-matmul`
raises them into `linalg.matmul` with a unit extent before the match loop, so
the matmul matcher, shim and executable claim them unchanged. `linalg.dot` is
deliberately not raised -- it reduces to a scalar, and a dispatch plus a weight
pack plus an output compaction to produce one number is not a trade worth
making.

A linear layer over an image-shaped activation -- ONNX `MatMul` of
`[1,H,W,C]` by `[C,N]`, ConvNeXt's MLP -- imports as a `linalg.batch_matmul`
over batch H whose right operand is the weight broadcast H times.
`rocket-fold-broadcast-batch-matmul` folds that batch into the rows of one
`[H*W,C] x [C,N]` `linalg.matmul`, which is exact because every batch element
multiplies by the same matrix. A symbolic H or W folds the same way. A static
export never shows the batched form, because onnxruntime fuses MatMul+Add
into Reshape/Gemm/Reshape when every extent is known. A dynamic-H/W export
keeps it, and before the fold ConvNeXt-Tiny's 36 MLP matmuls stayed on the
CPU. A static unit batch (a transformer's `[1,T,C] x [C,C]`) is left to the
spec's unit-batch fold. A right operand that differs per batch element
(attention) is not a broadcast and is left alone.

Stride-3 and stride-4 *dense* fp16 matchers exist in the spec but are **not** in
the `foreach_match` list. Depthwise NCHW carries strides 3 and 4; depthwise NHWC
fp16 has no strided matcher at all.

Every accepted bound in that table has an immediately-adjacent rejected shape
asserted in a lit test -- `rocket_int8_match_boundaries.mlir`,
`rocket_fp16_match_boundaries.mlir`, `rocket_matmul_match_boundaries.mlir`,
`rocket_pooling_match_boundaries.mlir`,
`rocket_pooling_max_match_boundaries.mlir`,
`rocket_pooling_min_match_boundaries.mlir` -- so widening a matcher cannot silently
route a known-bad shape to the NPU, and tightening one cannot silently lose the
largest measured-good shape.

**An offloaded max or min pool is exact only up to f16.** The shim demotes to
f16 before the hardware sees the tensor, so on arbitrary f32 activations the
pool returns `f16(x)` rather than `x`. On VGG that is worth **0.077 max|error|
on the logits** (top-1 unchanged), against 0 for the same model's int8
convolutions, which are bit-exact. The gate's `max_pool_nhwc_dense` case is
the isolated version of that cost, at 0.00024 on a 2x2 window.

The pooling rows additionally have an end-to-end differential behind them:
`tools/e2e_pooling_regression.py` compiles all three methods twice and
compares on the board -- seventeen cases today (fourteen when it first passed
on `planck` 2026-09-05).
Max and min are compared **exactly** and measure exact (max|error| 0 across
both layouts where they exist, both strides, the 8x8 ceiling, a tiled width,
and pools sharing a command buffer including a min-then-max transition),
because a max or min pool returns one of its inputs unchanged and the
fixtures are f16-exact. The average carries genuine f16 error, 0.0057 worst
case at 49 taps, because the PPU's average is a multiply by `fp16(65536/k)`
that the shim multiplies back out.

What that adds up to on a real model, on the IREE 3.14 toolchain
(`agent-docs/iree-3.14-bump.md`, 2026-11):

| Model | Rocket dispatch sites | What they are | CPU dispatch sites |
|---|---|---|---|
| survey `mobilenet_v2` fp16 | 54 | 35 dense conv, 17 depthwise, 1 avg pool, 1 matmul | 4 |
| board-set `mnv2.int8.mlir` | 54 | -- | 91 |

Every MobileNetV2 fp16 convolution is on the NPU, the 17 depthwise ones
included: the depthwise demote has been on by default since 2026-11-24
(ISSUES.md P7). The 2026-09-05 audit this table replaces had 37 sites and 145
CPU dispatches for fp16, with the depthwise convolutions kept on the CPU.

## End-to-end validation

Ten ONNX models run through the whole pipeline and agree with an ONNX Runtime
oracle (MobileNetV2, ResNet50, ResNeXt50, Wide ResNet50, ConvNeXt-T, ViT-B/16,
ViT-L/16, BLIP, BERT-base at 128 and 384 tokens). [README.md](README.md) has
the table, and `tools/model_survey.py`, described in
[onnx-to-numbers.md](agent-docs/onnx-to-numbers.md), reproduces it. The first
two, before the survey existed, were **MobileNetV2** (fp16, and int8 via ONNX
Runtime `quantize_dynamic` / `onnx.ConvInteger`) and **VGG** geometry (30x30,
`Cin` 512, `Cout` 512, 3x3).

The board gate is:

```bash
python3 tools/e2e_conv_regression.py --board "<board name>"
```

It compiles each case twice -- once for the host CPU, once for Rocket -- runs
the Rocket build on the RK3588 through `iree-run-module`, and compares. int8
cases are compared **exactly** (atol = rtol = 0), since the whole path is
integer arithmetic; fp16 cases use 1e-2. It has 46 cases today. The original
thirteen were: dense f16 3x3
`Cin`/`Cout` 512, dense `Cin`=3 ARGB, depthwise 40-channel (crossing the
driver's 32-channel weight-packing group boundary), five int8 dense variants up
to `Cout` 768, int8 depthwise at stride 1 and 2, and three two-dispatch cases
that share one command buffer the way a real model does. All of them gate; the
mixed int8-then-fp16-depthwise case was a `known_failure` until 2026-09-05 and
is now an ordinary one (ISSUES.md C8).

Build the arms with `rocket-compiler`, not a bare `iree-compile`: the
`rocket-pin-unclaimed-dispatches` pass has to run between the `flow` and
`stream` phases, and without it Stream's affinity analysis places the int8
epilogue on `@rocket_device` and serialization fails on an op that is not a
convolution. See
[developer-tools.md](agent-docs/developer-tools.md)'s "Placement pinning".

The MobileNetV2 fp16 stem carries a known **precision** cost rather than a
correctness one: Rocket's ABI is f16-in/f32-accumulate, so the f32 stem feeding
an int8 quantization step lands ~0.35-0.42 max|err| on the final logits against
a plain f32 build. Top-1 is stable except on near-ties. The isolated stem
convolution matches a CPU reference computing the same f16 arithmetic to f16
epsilon.

## Hazards inside the limits

Being inside every bound above is necessary, not sufficient. These are the
known ways a shape in range still misbehaves.

- ~~**An 11/1 CBUF split with a large coefficient footprint was measured to
  produce silently all-zero output.**~~ **Closed 2026-09-08, ISSUES.md C12.**
  `Cin`=256/`Cout`=256/3x3 at 26x26 through 48x48 was all-zero on an early
  planner that granted that shape a single coefficient bank. The planner has
  granted the streamed working set -- five banks here, a 7/5 split at every
  extent from 20 to 58 -- since `streamed_weight_bank_preference` landed, and
  the shape is exact on `planck` at every one of those extents, fp16 and
  int8, under `selectors` and `dense`. Forcing the old split back
  (`ROCKET_CBUF_SPLIT=11/1`, and 10/2) is a watchdog kill with the output
  unwritten, not a silent completion; 9/3 and 8/4 are exact. So the
  "all-zero output" was a pre-C3 harness reading a killed job as a result,
  and the fault was the grant, not the shape -- the same class as C9.
  `dense_k3_plan_never_starves_the_streamed_coefficient_working_set` pins the
  grant on the host, and a compiled model has no wire field that can force a
  split, so `ConvPlan::new` is the only path it can take.
- ~~**Two Rocket dispatches in one command buffer, the second reading the
  first's output, computed on a zero input.**~~ **Fixed 2026-09-08, ISSUES.md
  C13.** The driver packed every dispatch's operands before running any, so
  a chained pair -- which IREE emits whenever nothing on the CPU sits between
  two offloaded ops -- packed the transient before it was written. This is
  what the requantized path's `Cin` 816 and `Cout` 32 bounds were really
  measuring; they are 1344 and 16 now. `requant_int8_chain` in the compiled
  conv gate is the regression case.
- **`Cin > 4` and `Cin <= 4` take different feature paths**, and the dense
  ARGB path silently corrupts multi-row fetches at some alignments;
  `Shape::dense_feature_offset_safe` is the hardware-measured guard.
- **The NPU's state is order-dependent between dispatches, and a hung job can
  leave the device sick for the next one.** `e2e_conv_regression.py` waits for a
  quiet NPU before it starts and warns when it gives up, and `--only FUNCTION`
  exists so one case can get a clean verdict. A failure in the first case after
  a hang is not evidence about that case.
- **A watchdog-killed job used to read as a wrong answer.** It no longer does --
  any SUBMIT -> PREP_BO round trip over `DISPATCH_TIMEOUT_FLOOR` is labelled a
  hung job (ISSUES.md C3) -- but every timing number taken before 2026-09-03
  absorbed silent hangs and is invalid.

Two hazards that used to be listed here are fixed, and are recorded in
the **Resolved** section of [agent-docs/issues-resolved.md](agent-docs/issues-resolved.md) rather than repeated: the int8 offload hanging
after ~2 consecutive inferences in one process, and an int8 dispatch hanging a
following fp16 depthwise dispatch in the same command buffer. Both were the same
cause -- `brdma_data_use` left set on the int32-accumulator path -- fixed
2026-09-05 (C8).

## Changing a limit

1. Measure it on hardware -- a probe under `iree-rocket-hal/tests/*_hw.rs`, or
   `dtype_boundary_probe` / `accumulator_size_e_probe` / `pooling_width_probe`
   for a ladder. An "it did not time out" check is not enough: the worst
   failure mode in this stack is a job that completes successfully with
   all-zero output, so check exact expected values.
2. Raise the HAL constant and record the evidence in its doc comment -- date,
   board, probe, and the points measured. Every constant in `conv.rs` carries
   its own provenance; that is what makes a later raise reviewable.
3. Raise the admission ceiling -- `conv_ceilings` or `MAX_ADMITTED_MATMUL_M`
   in `rocket-core/src/admission.rs` for a convolution or matmul, the
   `dim_bounds` line in the transform spec for a pooling or element-wise
   matcher -- and move the paired accepted/rejected shapes in the
   corresponding `*_match_boundaries.mlir`.
4. Add the shape to `tools/e2e_conv_regression.py` if it is a shape a real
   model reaches.

Set the constant at what a real model needs and the corpus reaches, not at the
furthest point that happened to pass. The dense channel ceilings and matmul
`M` sit at 4096 where 8192 also measured clean at fp16 k=1, deliberately --
4096 is the widest extent measured at *every* rung, and it is what ViT-L's
1024 -> 4096 MLP needs. They moved from 3584 on 2026-09-09; see
[Convolution channel limits](#convolution-channel-limits).
