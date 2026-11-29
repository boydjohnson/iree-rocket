# BLIP attention: what is left on the CPU, and how to cut it

Written 2026-11-28 against `main` at `a571063`. The modules are built with the
nightly `rocket-compiler` (`7afc3cd`) and timed on orangepi: kernel 7.3.6 with
the patched `rocket.ko`, NPU at 600 MHz, governor `performance`, NPU IRQs on
cpu6. Read it alongside [SOFTMAX.md](../SOFTMAX.md) (the NPU softmax op, built
and measured), [ROADMAP.md](../ROADMAP.md) "Attention, and which FlashAttention
ideas transfer", and [ISSUES.md](../ISSUES.md) C15 (the attention offload) and
P10 (the CPU softmax tile).

> **Current state (2026-11-29).** Every "789 ms" below is the 2026-11-28
> baseline before D1 (the figures were not re-measured here).
> - Static BLIP after D1: **745 ms** (#130: "783 -> 745 ms"). On the
>   3.14 survey it is **779 ms** on 4xA76 (817 -> 779 ms;
>   [iree-3.14-bump.md](iree-3.14-bump.md), "10-model survey").
> - Symbolic BLIP at 384: **803-811 ms** against static 739-750 (#181;
>   [runtime-shapes-design.md](runtime-shapes-design.md), "Both levers,
>   symbolic"). The measurements below are historical; section 6 marks only D1 as landed.

Evidence tags: **[measured]** means taken for this note or quoted from a dated
measurement. **[projection]** means arithmetic on measured parts, not run.
**[hypothesis]** means an untested register or compiler behaviour.

## Bottom line

1. **On BLIP attention is the CPU's main cost, which it never was on
   ViT-B/16-224.** C15's verdict was that offloading attention buys nothing
   because the CPU spends only about 1.4% of its time there. That was a
   197-token model. BLIP's vision tower has 577 tokens, and the score tensor
   grows 8.6x. There, vision self-attention is about 70% of the CPU's
   dispatch cycles [measured 2026-11-24, `perf cycles:u`]: the softmax 24%,
   the QKᵀ and AV batch_matmuls 19.5% and 18.7%, and the head split/merge
   reshapes about 8%. That is roughly 350 ms of CPU-dispatch time on the
   11-24 build. The wall then was 789 ms (2026-11-28; 745 ms after D1,
   779 ms on the 3.14 survey, see "Current state").
2. **The cheapest real lever needs no NPU work: defer the normalisation.**
   `softmax(S)·V = (exp(S−m)·V) / rowsum(exp(S−m))`. Computing it this way
   deletes IREE's second `exp` pass and the per-element divide over the
   12×577×577 tensor. The divide moves to the 12×577×64 output, 9x fewer
   elements, where it fuses into the AV matmul's epilogue. Numerics on real
   BLIP activations are in the same band as today's module (§4). **Timed as
   a standalone kernel on the board: 26.3 → 22.8 ms per vision layer on
   four A76s (−13%), about −42 ms per inference (−5%); 19.5 → 17.8 ms on
   all eight cores, about −20 ms (§5 D1, measured).** It is now the
   `rocket-defer-softmax-normalization` pass, on by default, and the whole
   model measures the same: 783 → 745 ms. That is below the
   −55 ms projection. P10's vector tile is not stacked on it yet. IREE's own
   fused `iree_linalg_ext.attention` is not an alternative on this CPU: it
   ran 80x slower.
3. **`--batch-matmul` loses on BLIP mostly through three self-inflicted
   costs, not through attention itself.** Of its +881 ms (profiled), about
   265 ms is `compact` caused by N=577 not being a whole number of atoms. Another
   ~145 ms comes from 576 tiny text-side matmuls per inference that the CPU
   runs in under 10 ms. Most of the +123 ms `outside` comes from 864 per-head
   f16→f32 widen dispatches. All three are fixable (§5).
   Fixed, the arm lands at about 8% slower than the default [projection].
   Only a batched per-layer descriptor turns it into a gain, of about 5%.
4. **An NPU softmax stays dead on BLIP, for a new reason on top of
   SOFTMAX.md §13.** At 577 tokens the `Pᵀ` coefficient pack alone costs
   59–111 ms per inference. That already matches the CPU softmax after
   lever 2. The cheap row-max bounds are 1.5–9 nats loose at the median
   (§3), which closes SOFTMAX.md §12's lever 3 again on this model.

## 1. What the CPU runs today, per vision layer

From the import (`blip/blip.fp16.mlir`, one block around line 908) and the
audit's CPU dispatch list:

| step | ONNX | CPU dispatch (×12 layers) | share of A76 cycles (11-24) |
|---|---|---|---|
| QKV projection | Gemm 577×768×2304 | on NPU | – |
| head split | Reshape→Gather×3→Transpose | `elementwise_577x2304`, `broadcast_443136` ×3 | ~8% |
| QKᵀ | MatMul [12,577,64]×[12,64,577] f16 | `batch_matmul_12x577x577x64` | 19.5% |
| scale | Cast f32, Mul 0.125 | fused into softmax | – |
| softmax | ReduceMax, Sub, Exp, ReduceSum, Div, Cast f16 | `softmax_12x577x577xf32` | 24% |
| AV | MatMul [12,577,577]×[12,577,64] f16 | `batch_matmul_12x577x64x577` | 18.7% |
| head merge | Transpose→Reshape [577,768] | folded into the AV dispatch | – |
| output projection | Gemm 577×768×768 | on NPU | – |

That is 7 CPU dispatches per layer, 84 per inference. The text decoder has the
same structure at 16 queries (its self-attention is causally masked, and its
cross-attention reads the 577 image tokens). The whole 16-token side is about
0.3% of the cycles and about 2.7% for the cross-attention, so this note
leaves it alone.

Inside the softmax dispatch, P10 measured IREE's decomposition as three
passes over S: max 6%, an `exp` plus sum 45%, and an `exp` again plus a
per-element `fdiv` 48% of the dispatch's cycles. `exp` is computed twice, and
the divide touches all 4.0 M elements of each layer.

## 2. `--batch-matmul` on BLIP, profiled

`ROCKET_PROFILE=1`, `iree-benchmark-module`, 3 inferences, cpus 4-7. Numbers
are per inference [measured]. Profiled walls run about 1.17x over the plain
benchmark (920 vs 789 ms; 1801 vs 1522 ms).

| phase | default | `--batch-matmul` | delta |
|---|---|---|---|
| wall | 920 | 1801 | **+881** |
| compact | 37 | 324 | **+287** |
| record | 68 | 246 | +179 |
| `outside` (CPU dispatches) | 479 | 601 | +123 |
| wait.npu | 290 | 389 | +99 |
| pack.input | 35 | 128 | +93 |
| pack.weights | 0 | 75 | +75 |

By dispatch class in the batch-matmul arm (ms per inference):

| class (MxKxN) | sites | total | of which |
|---|---|---|---|
| vision QKᵀ 577x64x577 | 144 | 375 | **compact 265**, npu 36, record 32, pk.wt 29, pk.in 9 |
| vision AV 577x577x64 (rm out) | 144 | 197 | **pk.in 71**, record 55, npu 45, pk.wt 15 |
| cross QKᵀ + AV 16x64x577, 16x577x64 | 288 | 100 | record 42, pk.wt 30, npu 16 |
| text self 16x64x16, 16x16x64 | 288 | 45 | record 26, npu 12 |

Three findings:

- **N=577 is what makes QKᵀ expensive.** The row-major output needs
  `padded_out_channels == N` and N to be a whole number of atoms
  (`rocket-core/src/fc.rs:87-104`). 577 is neither, so the 577×577 scores come
  back as a cube and are compacted at 713 MB/s: 265 ms. The AV matmul's K=577
  likewise blocks the row-major input, so its input is packed: 71 ms.
- **The text side is pure tax.** The 576 sites at M=16 cost 145 ms of
  NPU-side work to save the CPU single-digit milliseconds.
- **The 864 widen dispatches are an artefact of how the unbatch pass
  stitches heads back together.** Each `@call_rocket_matmul` returns f16
  followed by an `extf` + init-add `linalg.generic`
  (`rocket_conv2d_transform_spec.mlir:1969-2002`). That widen only cancels
  against a `truncf` consumer, and here the consumer is a per-head
  `insert_slice` [hypothesis, from the spec and the dispatch names]. The
  result is 144 × `elementwise_332929_f16xf32` per inference (one per 577×577
  head), plus the AV and text equivalents, plus a 12×577×577 f32→f16 copy per
  layer to slice the probabilities back out. Net of the ~200 ms of
  batch_matmul work that left the CPU, these add about 320 ms to `outside`.

## 3. Measured: cheap row-max bounds do not work on BLIP either

`tools/attention_rowmax_bounds.py` captures Q and Kᵀ at every attention site
from the f32 export with ONNX Runtime, using the survey sample. It then
compares the true row max of `s = q·k/8` against two bounds that need no pass
over S: Cauchy–Schwarz `|q|·max|k|`, and a ball around the mean key,
`q·c + |q|·r`. The gap is how far the bound sits above the true max [measured,
one image]:

| vision layer | row max range | CS gap p50 / p99 / max | ball gap p50 / p99 / max |
|---|---|---|---|
| 0 | 0.8 – 9.5 | 1.5 / 4.9 / 5.4 | 1.3 / 5.8 / 6.4 |
| 3 | 1.6 – **31.0** | 2.7 / 21.5 / 27.4 | 4.4 / 13.1 / 16.0 |
| 4 | 1.7 – 14.4 | 4.3 / 14.8 / 16.5 | 6.5 / 11.9 / 13.2 |
| 11 | −1.2 – 9.3 | 8.6 / 14.0 / 16.5 | 3.2 / 7.7 / 11.1 |

Units are nats, i.e. real logit units. SOFTMAX.md §12's int8 domain is about 20
codes a nat, and its budget is one or two codes, so even the best median gap
(1.3 nats ≈ 26 codes) is an order of magnitude too loose. Two more facts rule
out any max-free shortcut, including one in plain fp16:

- **Row maxes reach 31.0**, and f16 `exp` overflows above 11.09.
- **Within a single head the row max spreads by up to 23.8 nats**, so no
  per-head constant shift works either.

This is SOFTMAX.md §12's ViT-B/16 result, reproduced at 577 tokens and on a
different model. The per-row maximum is doing real work.

## 4. Measured: numerics of the deferred normalisation

`tools/attention_rewrite_numerics.py` takes the same capture plus V. It
compares each candidate against an f64 reference `softmax(QKᵀ/8)·V` per site,
as max|err| / sd(reference) [measured, one image, 12 vision sites]:

| variant | worst vision layer | typical vision layer |
|---|---|---|
| **current**: S f16, softmax f32, P f16, PV accumulated in f32, O f16 | 2.70e-2 (L3) | 3–13e-3 |
| **deferred**: P̃ = exp(S−m) f16 unnormalised, numerator and rowsum f16, O = num/l | 2.70e-2 (L3) | 6–13e-3 |
| deferred, P̃ on a Q15 grid (an NPU `exp` with the exact max) | 2.68e-2 (L3) | 5–21e-3 |

The deferred form is in the same band as today's module: identical at the
worst layer, at most about 2x on the max elsewhere, and 1.1–1.5x on the mean.
The simulation is pessimistic on the CPU. It rounds the numerator and the sum
to f16, while the CPU batch_matmul already accumulates in f32, so the divide
can run in f32 before the final truncation. The cross-attention sites behave
the same way. The 12 masked text self-attention sites are skipped, because the
probe's reference is unmasked.

## 5. Design, ranked by payoff per unit of work

### D1. Deferred normalisation on the CPU (compiler rewrite, no NPU)

Rewrite `softmax → batch_matmul(P, V)` at the linalg level into:

1. `m = max_k S` (the existing first pass),
2. one generic that writes `P̃ = exp(S − m)` as f16 **and** reduces
   `l = Σ_k P̃` in f32 (one `exp`, one store),
3. `batch_matmul(P̃, V)` with the per-row `1/l` as a fused epilogue on the
   12×577×64 result.

What it removes: the second `exp` pass, the 4.0 M-element divide, and one
full read of S per layer. With P10's measured split, the softmax dispatch
drops from 6 + 45 + 48 to about 6 + 48 (the exp pass now also stores)
[projection]. That is about 117 → ~60 ms per inference, and about 45 ms with
P10's 16-wide tile, which is bit-identical. Dispatch count is unchanged; the
work in the attention core's non-matmul part roughly halves.

Where it lives: a pattern next to the unbatch pass in
`rocket-compiler-plugin`, matching IREE's `linalg.softmax` (or the
decomposed max/sub/exp/sum/div chain the ONNX importer produces, which is
what BLIP has) feeding a batch_matmul. It applies whether the matmuls run
on the CPU or the NPU, and it gives the NPU's AV matmul (D2/D3) its input
for free.

First falsifier: a standalone `[12,577,577]` softmax+AV kernel in both forms,
compiled with the nightly's IREE and timed on the board, before writing
the pass.

**Measured 2026-11-28 (falsifier passed, smaller than projected).** The
kernels come from `tools/attention_deferred_kernels.py`: one vision layer's
QKᵀ → softmax → AV, `[1,12,577,64]` f16 inputs, written in the export's own
op form, imported with `iree-import-onnx`, and compiled with the nightly
`rocket-compiler` (7afc3cd, IREE 3.14, nothing offloads). They ran on
orangepi, governor `performance`, with `iree-benchmark-module`, 12
repetitions × 20 iterations, 2–3 interleaved rounds. The rounds agree to
0.3 ms, and the stddev is ≤ 0.1 ms except in one round.

| form | CPU dispatches | cpu_ids 4-7 | cpu_ids 0-7 | max err / sd vs f64 |
|---|---|---|---|---|
| `cur`: softmax(S), then P·V (today) | 3 | 26.2–26.4 ms | 19.5–19.6 ms | 2.05e-2 |
| `def`: exp(S−m)·V / l | 5 | 22.8–23.1 | 18.4–18.7 | 1.96e-2 |
| `def2`: `def`, max on the f16 S, l summed over the f16 E | 4 | 22.7–22.8 | 17.7–17.8 | 1.96e-2 |
| `iree_linalg_ext.attention`, the same core as one op | 1 | **2121** | not run | 0.98e-2 |

All forms agree with an f64 reference and with each other (def vs cur max
|Δ| 2e-3). Inputs are synthetic, normal Q/K/V scaled so row maxes span
1.6–14. The real-activation numerics are §4's.

Per inference (12 vision layers), `def2` saves **about 42 ms on four A76s**
(5.3% of the 789 ms of the day; whole-model result 783 -> 745 ms, #130) and **about 20 ms on eight cores** (2.9% of 691 ms). The
gain shrinks on eight cores because the matmul halves do not speed up and
the A55s set the tail.

`perf cycles:u` on the A76s (cpu_ids 4-7), converted to wall ms per layer
(CPU ms / 4):

| | QKᵀ bmm | softmax part | AV bmm |
|---|---|---|---|
| `cur` | 7.9 | 9.7 (one `softmax` dispatch) | 7.6 |
| `def` | 7.9 | 6.4 (max 3.6, exp→f16 1.6, sum+divide 1.4) | 7.5 |
| `def2` | 7.9 | 6.0 (max+exp→f16 5.1, sum+divide 0.9) | 7.6 |

So D1 removes about 40% of the softmax's time, not the ~50% projected. The
two batch_matmuls are untouched and are now **two thirds of the layer**.
Each one is 0.51 GFLOP in ~7.8 ms, about 65 GFLOP/s on four A76s. That
is roughly 40% of their f32-accumulate FMA peak (~150 GFLOP/s), so CPU
codegen has headroom, but less than the softmax had. Taking the matmuls
off the CPU is D3's job.

IREE fused the forms differently from the plan in step 2 above. In `def`
the row sum recomputes `exp` from S in the AV epilogue dispatch, rather
than sharing the exp pass. In `def2` the max and the exp→f16 store fused
into one dispatch. Either way, the pass should emit the `def2` form,
because it is the fastest and it gives the f16 E the AV matmul needs.

`iree_linalg_ext.attention` (IREE's FlashAttention-style op) is
correct, and the most accurate of the four forms. Its llvm-cpu codegen
for f16 at 577 tokens takes 2.1 s per layer. Do not route attention to it
on this target.

**The pass: `rocket-defer-softmax-normalization`, 2026-11-28.**
`rocket-compiler-plugin/target/Rocket/RocketDeferSoftmaxNormalizationPass.cpp`,
lit test `test/rocket_defer_softmax_normalization.mlir`. It runs first in
the transform spec, on by default and in the `--no-offload` arm too. It
emits the `def` form, so the kernel compiled through the pass gets exactly
the `def` kernel's five dispatches.

- **Why first in the spec.** The pass reads the importer's chain of plain
  `linalg.generic` ops. `linalg-specialize-generic-ops` and the unit-extent
  fold further down turn the same chain into `linalg.elementwise <sub|exp|div>`
  and `linalg.reduce`, with the reshapes moved, and the pass does not read
  those forms.
- **What it matches.** The chain must start from `exp(x − rowmax(x))`, which
  bounds `E` by 1, so `f16(E)` cannot overflow. The probabilities must have
  no other user. The pass also requires keys > head channels, which is
  where the divide gets smaller, and a matmul accumulator that starts at
  zero.
- **f32 imports and the NaN guard.** The truncf in front of the matmul is
  optional, so an f32 import (BERT) matches too and E feeds the matmul
  unnarrowed. BERT's exporter also puts `where(isnan(p), 0, p)` between the
  divide and the matmul. That guard moves onto the output row as
  `l > 0 ? acc / l : 0`, and only when `l` is the zero-initialised row sum
  of `E`: then a probability is NaN exactly when its whole row is (a NaN row
  max, or a row whose every `E` underflowed to 0). The one difference is a
  `V` holding inf or NaN under such a row, which gave NaN before and gives
  0 now.
- **On BLIP.** It rewrites the 12 vision and 12 cross-attention softmaxes
  (both have 577 keys). It leaves the 16×16 text self-attention alone.
  CPU dispatch sites go 445 → 493, two more per rewritten site.

Whole BLIP fp16, orangepi, NPU 600 MHz, governor `performance`, IRQs on
cpu6. Compiled with a scratch libIREECompiler (the nightly's plugin plus
this pass, relinked) and the worktree spec; the old build is the 11-27
nightly survey vmfb. `iree-benchmark-module` medians, interleaved:

| arm | cpu_ids | before | after |
|---|---|---|---|
| npu (default) | 4-7 | 786, 793, 779, 787 ms | 746, 737, 747, 749 ms |
| npu (default) | 0-7 | 695, 848, 711, 739 | 680, 838, 696, 708 |
| npu-bmm (`--batch-matmul`) | 4-7 | 1639 | 1589 |
| cpu (`--no-offload`) | 4-7 | 4646, 4638 | 4533, 4665 |

So the default arm is **about −40 ms (−5%) on four A76s**, matching the
kernel's −42. On eight cores it is −10 to −31 ms, and one round drifted
+150 ms on both builds alike. The `--no-offload` arm is flat within its
noise; the board was at 75–78 °C. It runs the same rewritten softmax, so
the expected effect is −42 ms, but this measurement does not show it.

Correctness: argmax and top-5 equal the oracle on every arm. All 16 token
argmaxes equal the old build's, and max |Δ| to the old build is 0.028, the
size of the arms' existing disagreement with each other. The 0.29 against
the oracle is unchanged; it is the export/oracle pairing noted in the survey
memory, not this pass. All 59 plugin lit tests pass, and so do the 56
`rocket-compiler` tests.

**ViT and BERT, 2026-11-28.** A clean A/B: the same relinked compiler lib
for both builds, and the spec with or without the pass's three lines, in
base, pass, pass, base order. Same board settings. Medians on four A76s;
eight cores are within ±2 ms on every model.

| model | CPU sites | npu arm, 4-7: before | after |
|---|---|---|---|
| vit_b_16 fp16 | 175 → 199 | 189, 191 ms | 183, 185 ms (−3%) |
| vit_l_16 fp16 | 343 → 391 | 654, 647 | 633, 631 (−3%) |
| bert_base f32 (seq 128) | 125 → 137 | 102, 99.9 | 98.3, 99.4 (−2%) |
| bert_base_384 f32 | 125 → 137 | 404, 411 | 395, 403 (−2%) |

ViT's gain is what BLIP's per-layer saving predicts, scaled by N², heads
and layers (about −5 and −13 ms). BERT gets the f32 and NaN-guard forms
above; before them the pass declined on it. Every arm keeps argmax and
top-5 equal to the f32 oracle, and before/after outputs differ by at most
0.0039 (ViT).

BERT's `--no-offload` arm measured slower after: +80 to +110 ms in one
interleaved session, then +5 to +39 ms (0.4–3%) in three more rounds,
while the old build itself drifted 1186 → 1330 ms between sessions. A
`perf` profile places the extra cycles in the FFN matmuls
(128×3072×768: +5.6% samples), whose dispatch source is identical in both
builds. The rewritten softmax went from 0.29% to 0.19% of cycles. So the
effect is not in code the pass changed; buffer placement is the likely
cause, and it is not confirmed.

Not done: the `def2` refinements (max on the f16 scores, sum over the f16
E) worth another ~0.8 ms per layer on eight cores; and a CPU-profile
confirmation in BLIP itself.

### D2. Fix `--batch-matmul`'s three self-inflicted costs

- **(a) Leave short sequences on the CPU.** Add a lower bound on M (or on
  M·N) in the unbatch matcher, so text self- and cross-attention never split.
  −145 ms NPU-side, and about +8 ms back on the CPU [projection].
- **(b) Widen once, after reassembly.** Emit the per-head f16 results into
  one f16 tensor (insert_slice into an f16 init) and apply `extf` once, so it
  fuses into the softmax consumer. Read the probabilities per head from the
  f16 softmax output the same way. This removes the 864 widen dispatches and
  the 12 f32→f16 probability copies.
- **(c) Pad the key axis to a whole atom multiple: 577 → 592.** Zero-pad
  the K rows, slice S back to 577 columns inside the softmax dispatch, and
  zero-pad P and V to 592. QKᵀ becomes 577x64x592, which can use the
  row-major output (−265 ms compact). AV becomes 577x592x64, which can use the
  row-major input (pk.in 71 → ~32 ms at the copy rate the other rm-in
  matmuls show). Padded V rows are zero, so padded P entries contribute
  nothing whatever their value.

Together [projection]: QKᵀ and AV cost about 275 ms per inference NPU-side,
against about 196 ms of CPU batch_matmul removed. That puts the arm at
**~860 ms, about 8% slower than the 789 ms default of the day** (the default is 745 ms since D1), down from 1522. So D2
is necessary but not enough on its own.

### D3. One NPU dispatch per layer per matmul, heads as tasks

What is left after D2 is the per-head dispatch tax and single-core NPU time:
record 87 ms and npu 81 ms of the 275. Every head in a layer has the **same
shape**, so one dispatch can plan once and relocate per head. Its 12 tasks
can then go out as one multi-task job, fanned out over 3 cores. Today
`submit_groups` merges only one dispatch's tiles, and no batched descriptor
exists (`RocketUnbatchMatmulPass.cpp:19-27` rules one out because each
batch element has its own coefficients). The coefficients still differ per
head; the plan does not.

Projected [projection]: record 87 → ~7 ms, npu 81 → ~32 ms at the ~2.5x
three-core term MULTICORE measured. The vision attention core then costs
about 145 ms NPU-side against 196 on the CPU, putting the arm at **~745 ms,
about 5% faster than default**. The remaining `pack.weights` (43 ms, K and V
as per-head coefficients) is the next floor. Removing it means the QKV
projection writing K and V directly in coefficient layout, which is
unexplored.

This needs wire work (a batch count and per-batch operand strides on the
matmul def) and driver work. It is the largest item here, and its payoff is
the smallest certain one.

### D4. Head split and merge by addressing, not by dispatch

The four head-split dispatches per layer (~8% of cycles, ~40 ms) exist only to
make `[12,577,64]` tensors. If the attention matmuls are on the NPU:

- **Merge:** writing head `h`'s `[577,64]` output into columns `64h..64h+63`
  of a `[577,768]` destination is what column tiles already do with the DPU
  notch [measured mechanism, `row-major-matmul-output`]. The out-projection
  then reads it row-major with no CPU dispatch.
- **Split, Q side:** reading `[577,64]` at a 2304-element pitch needs the
  row-major input's `line_stride` decoupled from K. The HAL derives it
  from K today (`iree-rocket-hal/src/rocket/fc.rs:170,187`) [hypothesis:
  register-legal, unmeasured].
- **Split, K and V side:** these are coefficients, and the packer touches
  every element anyway, so it can read them strided at no extra cost.

D4 makes sense only on top of D3. With all of D1–D4, a vision layer's CPU
work is one softmax dispatch, down from 7.

### D5. NPU softmax or a fully fused block: do not pursue on BLIP

SOFTMAX.md §13 measured the standalone op at 2.25–2.42x slower than four
A76s. Its §13.2 caveat, that a fused block was never measured, does not
rescue BLIP:

- The reduction must run on width (SOFTMAX.md headline 1), so PV takes `Pᵀ`
  as runtime coefficients. Scaling the #92 packer's 0.048 ms per 197² head to
  577² gives **0.41–0.77 ms a head**, or **59–111 ms per inference for the
  pack alone**. That matches or exceeds the CPU softmax after D1 + P10
  (~45 ms) before any NPU task is counted.
- `exp` exists only on the int8-in, Q15-out path (the fp16 LUT's OUT_CVT
  cannot emit a fraction, SOFTMAX.md §3.1). It costs ~1.1% total variation
  where the CPU path costs nothing measurable.
- §3 above closes the only lever that would have removed the max tree.

### Fused `iree_linalg_ext.attention`: decomposed at preprocessing (Qwen3)

The kernel A/B in D1 found llvm-cpu's fused attention kernel 80x slower than
the decomposed chain. BLIP never reaches it, but Qwen3 does: torch-mlir
lowers ONNX `GroupQueryAttention` to `iree_linalg_ext.attention`, and a
2026-11-28 profile of Qwen3-0.6B's prefill (seq 128, NPU arm, four A76s) put
**92% of the CPU cycles in that one op**: 28 calls at ~375 ms each, for
~3.8 GFLOP in all. The spec now runs IREE's own
`iree-linalg-ext-convert-attention-to-online-attention` and
`iree-linalg-ext-decompose-attention` first in `@__transform_main`. That is
the same decomposition IREE's codegen applies inside the kernel, done
before dispatch formation instead, so each layer becomes two
`batch_matmul_16x128x128x128` contractions plus reductions. The online form
already divides on the [.., M, D] output, so D1's pass has nothing left to
do there.

| Qwen3-0.6B prefill 128 | cpus 4-7 | cpus 0-7 |
|---|---|---|
| npu, fused attention | 12.04 s | 10.26 s |
| npu, decomposed | **1.32 s** (9.2x) | 1.37 s |
| `--no-offload`, fused | 19.42 s | 16.99 s |
| `--no-offload`, decomposed | ~10.3 s (8.9–11.4) | 7.98 s |

- **Correctness.** Against ONNX Runtime on the same fp16 model, max|err| is
  0.047 decomposed against 0.059 fused, and argmax matches at 127/128
  positions. The one miss is an exact fp16 tie.
- **Profile after.** NPU hardware is now 23% of wall time.
- **Other models.** None of the ten survey models has a fused attention op.
  ViT-B and BLIP site counts are identical with the passes in the spec.

## 6. Order of work and expected result

| step | work | CPU dispatches per vision layer | projected wall (789 on 2026-11-28; 745 measured after D1) |
|---|---|---|---|
| D1 | **landed**: `rocket-defer-softmax-normalization` | 8 (one extra) | **~745 ms measured** (−40) |
| D2 (a,b,c) | unbatch pass + spec + padding | 5 | (flag arm) ~860 → stays off |
| D3 | wire + driver batched matmul | 5 | ~680 ms with D1 |
| D4 | strided Q input, notch merge | 1 | ~650 ms with D1–D3 |

Do D1 first. It is independent, has the best payoff per unit of work, and
its falsifier takes an hour. D2 is cheap but pays only as groundwork for D3;
run D2's padding (c) as a quick A/B on the flag arm first, because it carries
the biggest single number (−265 ms).

## 7. Not verified here

- D1 is now timed in the whole model as well as the kernel (§5): −40 ms on
  four A76s, the same as the kernel. P10's tile was not stacked on it, and
  its `--no-offload` effect was not resolved above thermal noise.
- The D3/D4 walls in §6 still assume D1's projected −70 ms. With the
  measured −42 they move up by about 30 ms.
- D2(b)'s mechanism is inferred from the spec and the dispatch names, not
  from reading the unbatched IR.
- All "projected wall" figures stack per-phase estimates measured under
  `ROCKET_PROFILE`, which inflates walls by ~1.17x; they are scaled back.
- The bounds and numerics runs use one image. SOFTMAX.md §12 used three on
  ViT-B/16.
- The 11-24 cycle shares predate the IREE 3.14 bump. The audit's site
  counts are unchanged, but the shares were not re-profiled on this build.
