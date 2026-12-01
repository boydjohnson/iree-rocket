# QDQ BERT-base at 128: where the 90 ms went, and the levers measured since

> **Final state (2026-11-30): 40.0 ms, and a fair CPU baseline of 1.70x.**
> Levers 3a, 2, 3 and 1 are done (89.8 -> ~55.5 ms; each lever's section
> says what it was gated against), and "Projection placement, measured"
> keeps all 72 projections on the NPU. Lever 6 (the cached bias block and
> plan, "Lever 6, measured") took 55.5 to 53.4 ms, bit-identical. Lever 4
> (the softmax as a code max and an exp table, "Lever 4, measured") took
> 53.6 to 50.9 ms, bit-identical. It speeds the fair CPU arm too, from 71.6
> to 67.9 ms. Lever 5 (the Q/K/V bias and head-split scale folded into the
> NPU requantization, "Lever 5, measured") took 50.9 to 48.9 ms. It is not
> bit-identical: it drops one rounding, so the output moves closer to f32
> and slightly away from ORT's QDQ. The int8 head-split transposes now move
> i64 words: 48.9 -> 48.0 ms, bit-identical ("The head-split transposes,
> measured"). Lever 2b puts GELU into FFN up's own DPU pass through the
> DPU's LUT, so FFN up and FFN down are consecutive NPU dispatches: 48.0 ->
> 40.0 ms, symbolic 384 239 -> 190 ms, one rounding fewer like lever 5
> ("Lever 2b, measured", at the end). Lever 7 is a measured non-lever: the
> fused LayerNorm IREE builds is slower than the pair. Nothing on the lever
> list is open. Everything above "Lever 3a, measured"
> is the 2026-11-28 profile at 89.8 ms and is **historical**: its 89.8 ms and
> **7.5x** figures are against a CPU arm without IREE's int8 ukernel. The fair
> NPU-against-CPU figure is 55.4 ms against 70.1 ms (`--no-offload
> --int8-data-tiling all`), 1.27x; see "Projection placement, measured".

Written 2026-11-28 against `main` at `4bbc35b` (#154, the requantized 1x1
ceiling raised to 3072). The first half is a profile and a ranked lever list
and changes nothing; the sections from "Lever 3a" on record the levers that
were then built, which do change the compiler and the driver (patches 0003 and
0005, the per-channel GELU table, row-major int8 output).

Read it alongside:
- [runtime-shapes-design.md](runtime-shapes-design.md), "Phase 3, the QDQ
  matmul", for how the 72 projections reached the NPU;
- [blip-attention-cpu-ops.md](blip-attention-cpu-ops.md) for the fp16
  attention analysis on BLIP;
- [ISSUES.md](../ISSUES.md) C15 (attention offload) and P8 (per-dispatch
  cost).

Evidence tags:
- **[measured]** means taken for this note on the board.
- **[projection]** means arithmetic on measured parts, not run.
- **[hypothesis]** means an untested compiler or hardware behaviour.

## Setup

**Model.** BERT-base through ORT `quantize_static`: QDQ, S8S8, per-channel,
MatMul and Gemm only. It is imported pinned at sequence length 128
(`bq_static.mlir`, from the Phase 3 session).

**Compiler.** The main-exact `libIREECompiler.so` of the #154 session, with
patch 0003. The worktree's `rocket-compiler` and its shipped spec. The
default module is byte-identical to the 89.8 ms vmfb from #154, except for
the `rocket.build.input` hash (a different copy of the same input path).

**Board.** orangepi, kernel 7.3.6 with the patched `rocket.ko` (sha256
5d07d3cf...). NPU at 600 MHz, governor `performance`, NPU IRQs 85-87 on cpu6,
`--device=rocket --device=local-task --task_topology_cpu_ids=4,5,6,7`.
Board temperature stayed between 38 and 54 C.

Another session shared the board. Every timed run waited for an idle board
first (`ps -eo comm`, see "How it was measured").

**Arms** [measured], `iree-benchmark-module` medians of 10-12 repetitions,
interleaved:

| arm | ms | note |
|---|---|---|
| NPU, as shipped | 89.5-90.6 | reproduces #154's 89.8 |
| NPU, profiling build (non-embedded ELF + debug symbols) | 90.0-90.8 | +0.5 ms |
| NPU, `--llvmcpu-target-cpu cortex-a76` | 87.3-88.3 | bit-identical output |
| NPU, `ROCKET_NPU_CORES=3` | 99.2-99.8 | bit-identical output, **slower** |
| `--no-offload` | 676 | 3 repetitions, cos 0.9878 vs the NPU arm |
| `--no-offload`, `cortex-a76` | 650 | 3 repetitions |

**The NPU build is 7.5x faster than its `--no-offload` arm** (676 / 90.1).
Against an a76-tuned CPU arm it is 7.2x. *Superseded: that CPU arm had no
int8 ukernel, so it was not like-for-like. With `--int8-data-tiling all` the
CPU arm is 70.1 ms and the fair ratio is 1.27x (see "Projection placement,
measured").*

## Where the wall time goes

Two instruments are used, and they agree.

- **`ROCKET_PROFILE=1`** times the driver's phases. Its `outside` is
  everything between two `queue_execute` calls.
- **`perf record -F 20000 -e cycles:u`** on the profiling build is post-
  processed by `tools/bench/perf_wall_by_dispatch.py`. That script turns
  CPU samples into wall time per dispatch family, using 50 us timestamp
  bins.

The profiled wall is 94.0 ms per inference (31 inferences under
`ROCKET_PROFILE`, 19 under `perf`).

| where | ms / inference | share | source |
|---|---|---|---|
| CPU dispatches (IREE llvm-cpu) | **44.2** | 47% | perf bins |
| NPU hardware (`wait.npu`) | **21.6** | 23% | ROCKET_PROFILE |
| Driver host work | **21.1** | 22% | ROCKET_PROFILE (perf "host" bins: 21.3) |
| Idle gaps: no user thread running, no NPU job | ~7 | 8% | perf idle bins (28.6) minus `wait.npu` |

The three lines are three views of one run. They reconcile as follows:
- `outside` 51.3 + `record` 2.8 + `execute` 39.9 = 94.0 ms.
- `execute` = `wait.npu` 21.6 + driver phases 17.9 + `execute.other` 0.4.
- `outside` = CPU dispatches 44.2 + the runtime and wake-up time between
  them.

**So 70% of the inference is host CPU (~65 ms) and 23% is the NPU.** The CPU
dispatches alone are twice the NPU's hardware time.

### Driver host phases [measured]

Per inference, at 72 NPU dispatches in 48 submissions:

| phase | ms | per call | what |
|---|---|---|---|
| `compact` | 7.62 | 0.106 | DPU atomic slots -> dense output, 1393 MB/s |
| `pack.input` | 6.83 | 0.095 | dense NHWC -> NC1HWC2, 1554 MB/s |
| `record` | 2.80 | 0.039 | ConvPlan + regcmd, every dispatch, every inference |
| `pack.bias` | 2.00 | 0.028 | constant bias -> BS block, **rebuilt every call** |
| `submit` + `sync.inputs` + `regcmd` | 1.46 | | |
| `execute.other` | 0.44 | | |

The `perf` host samples show the mechanism behind `pack.input` and
`compact`:
- Inside the benchmark window, host cycles are 19.2 CPU-ms per inference.
- **7.9 CPU-ms of those are libc `memcpy`'s 16-32-byte path**: 7.3 at
  offsets `0xa3300`-`0xa3420` in libc.so.6 (disassembled), plus 0.56 in
  `memcpy@plt`.
- `pack_nhwc_to_nc1hwc2_padded` and `compact_atomic_output` themselves
  account for another 1.95 and 1.59.
- `pack_int8_bias_to_bs_per_channel` and `write_bs_buffer_with_shifts`
  account for 1.3.

Both functions `copy_from_slice` one C2 atom per pixel per channel group, and
an int8 atom is 16 bytes. Each atom is therefore one out-of-line `memcpy`
call. On a `1 x 128 x 768` line that is 6144 calls per tensor.

Thread spawn (`run_after_wait`), malloc/free and the VM together are under
1 CPU-ms. In the ResNet50 int8 profile, libc's 11% was the allocator and
thread spawn. Here it is the copy.

### NPU hardware per op [measured]

| op (x per inference) | per call | NPU | host | NPU rate |
|---|---|---|---|---|
| `1x128x768 -> 768` 1x1 (x48: Q, K, V, attention out) | 0.356 ms | 0.152 | 0.204 | 497 GMAC/s |
| `1x128x768 -> 3072` (x12, FFN up) | 0.887 ms | 0.431 | 0.456 | 701 GMAC/s |
| `1x128x3072 -> 768` (x12, FFN down, 3 column tiles) | 1.210 ms | 0.761 | 0.449 | 397 GMAC/s |

Per inference that is 7.3 + 5.2 + 9.1 = 21.6 ms of NPU time for 10.9 GMAC.
FFN down, the 3-column-tile conv, runs at 57% of FFN up's rate.
- On the 768-wide projections the host spends more than the NPU.
- FFN up's host cost is mostly `compact` (0.267 ms of a 128x3072 output).
- FFN down's is `pack.input` (0.252 ms of a 128x3072 input).

## The CPU dispatches by op kind [measured]

185 CPU dispatches per inference: 15 per layer plus 5 for the embeddings and
mask. Wall time is from the 50 us bins. CPU-ms is A76 cycles at 2.4 GHz,
summed over the four workers.

| op kind | dispatches | wall ms | CPU-ms | cycles / element |
|---|---|---|---|---|
| attention `Q·Kᵀ`, int8 `12x128x128x64` + requant | 12 | 9.00 | 29.9 | ~2.2 MAC/cycle |
| attention `P·V`, int8 `12x128x64x128` + requant | 12 | 9.35 | 30.9 | ~2.1 MAC/cycle |
| GELU: dequant + FFN-up bias + erf GELU + quant | 12 | **12.47** | 40.5 | ~20 |
| softmax: dequant + scale + mask add + softmax + quant | 12 | 5.83 | 19.4 | ~20 |
| LayerNorm, 2 dispatches each (see below) | 50 | 3.53 | 8.4 | |
| Q/K/V head split: dequant + bias + requant + transpose | 36 | 3.54 | 10.7 | |
| zero-point row/column sums for QK and PV | 48 | 0.22 | 0.9 | |
| embeddings + mask (the embedding LayerNorm is in the LayerNorm row) | 3 | 0.23 | 0.5 | |
| **total** | **185** | **44.2** | **141** | |

The LayerNorm pair is as follows:
- The first dispatch dequantizes the NPU output and the int8 residual, adds
  both and the projection bias, and subtracts the mean.
- The second computes the variance, rsqrt, gamma and beta, and quantizes.

The A55 cluster ran 0.11 G cycles against 11.9 G on the A76s, so it is
negligible.

**There is no standalone Q/DQ glue.** IREE fused every quantize, dequantize,
bias add and residual add into a neighbouring dispatch. The Q/DQ cost lives
inside these rows. It is not a separate line to delete.

**The attention matmuls are slow because of codegen, not size.**
- They lower to a `linalg.generic` with `extsi` operands on the `generic`
  target, whose `cpu_features` are `+reserve-x18` only. That gives no `sdot`.
- `--llvmcpu-target-cpu cortex-a76` adds `+dotprod`, but the generic still
  vectorizes as widen-multiply-add: 30 -> 28.4 CPU-ms.
- `--iree-opt-data-tiling=true --iree-llvmcpu-enable-ukernels=all` produces
  no mmt4d or encoding dispatches in this module.

A standalone named `linalg.batch_matmul` of the `Q·Kᵀ` shape, timed on the
board at 4 workers [measured]:

| codegen | ms |
|---|---|
| `generic` | 0.996 |
| `cortex-a76` | 0.965 |
| `cortex-a76` + data tiling + ukernels | **0.257** |

`+i8mm` does not run: the A76 has no i8mm.

### Submissions and boundaries per layer [measured]

The NPU runs 6 convolutions per layer in **4 submissions**, 48 per
inference:
- Q, K and V together;
- the attention output projection;
- FFN up;
- FFN down.

Every submission is bracketed by CPU work, so a layer crosses the NPU/CPU
boundary **8 times**, 96 per inference. Between the submissions the CPU runs:

- after QKV: the head splits, zero-point sums, `Q·Kᵀ`, softmax and `P·V`.
  That is 2.3 ms of CPU-dispatch wall per layer.
- after the output projection: LayerNorm 1, 0.15 ms.
- after FFN up: GELU, 1.04 ms.
- after FFN down: LayerNorm 2, 0.15 ms.

The ~7 ms of idle gaps is about 70 us per crossing: semaphore hand-offs and
wake-ups.

## The questions

**How much of the 89.8 ms is CPU?**
- About 44 ms is IREE CPU dispatches.
- Another 21 ms is driver host work, mostly packing and compaction.
- The NPU hardware is 21.6 ms.

Four op kinds are 80% of the CPU-dispatch wall: the two attention matmuls
(18.4 ms), GELU (12.5) and softmax (5.8). LayerNorm and the head splits add
3.5 ms each.

**Could int8 attention on the NPU pay off now? No** [projection].
- On this model the smallest projection already costs 0.36 ms per dispatch,
  0.20 ms of it host.
- Unbatched, the heads are 288 matmuls per inference. At even 0.15-0.2 ms
  each that is 43-58 ms, against 18.4 ms on the CPU today.
- The softmax between `Q·Kᵀ` and `P·V` stays on the CPU, which adds 2
  crossings per layer (24 submissions).
- Kᵀ and V are activations, so their coefficient packs can never hit the
  weight cache.

A per-layer batched descriptor (24 dispatches) does not exist. At best it
ties today's CPU, and it loses to lever 1 below at about 5 ms.

C15's verdict holds here for a different reason. On ViT the CPU spent only
3 ms on attention. On QDQ BERT it spends 18 ms, but only because the int8
`linalg.generic` misses every fast CPU kernel.

`rocket-defer-softmax-normalization` does not apply here either. A quantize
sits between the softmax and `P·V`, so the unnormalized `exp` would be
quantized with the normalized tensor's scale. The dumped dispatch keeps
`linalg.softmax` intact.

**Is the Q/DQ glue the cheaper lever? Partly.**
- There is no separate glue dispatch to delete.
- The part that is pure glue is about 5 ms: the 36 head-split dispatches
  (3.5 ms) and the dequant/add half of LayerNorm (~1.5 ms).
- Folding the Q/K/V bias into the NPU requant (the BS bias lane) makes the
  split a pure layout change. Then the NPU can write it, or `Q·Kᵀ` can read
  it strided: about 3.5 ms.
- Keeping the residual and LayerNorm path "in int8" buys little. LayerNorm
  needs f32 statistics, and its in/out is already int8.

The large Q/DQ-adjacent wins are GELU and softmax as int8 table lookups.
Both are dequant -> f32 function -> quant on a 256-value domain (levers 2
and 4).

**Against `--no-offload`.** 676 ms against 90.1 ms is 7.5x (*superseded:
1.27x against the ukernel-tiled CPU arm; see the note under "Arms"*). It is
7.2x against the `cortex-a76` CPU arm (650 ms). The NPU arm is within 0.012
cosine of the CPU arm (0.9878).

## Ranked levers

| # | lever | est. ms | basis | cost / risk |
|---|---|---|---|---|
| 1 | Attention matmuls on IREE's data-tiled int8 ukernel (`+dotprod`) | **-11 to -13** | 3.9x standalone [measured] on 18.4 ms | **Done: -14.4 ms measured, bit-identical** (see "Lever 1, measured" below). Data tiling was off, and `generic` has no int8 tile |
| 2 | GELU as an int8 lookup table (CPU) | -9 to -10 | LUT dispatch 0.195 vs 1.04 ms per call [measured] | **Done, per-channel table: -8.9 ms measured** (see "Lever 2, measured" below) |
| 2b | ...or GELU in the FFN-up epilogue on the NPU (DPU LUT) | -16 to -18; **-5 to -6 at 48.9 ms** | 12.5 + FFN-up `compact` 3.2 + FFN-down `pack.input` 3.0 + 12 crossings [projection]; levers 2 and 3 have since taken most of it | **Done: -8.0 ms measured (48.0 -> 40.0; symbolic 384 -49 ms)** (see "Lever 2b, measured" at the end). GELU runs in FFN up's DPU pass through the LUT, and FFN down reads FFN up's cube: the GELU dispatch, 12 submissions, FFN up's compaction and FFN down's input pack go. One rounding fewer, as lever 5: cos vs f32 up, vs ORT-QDQ within 0.001 at 128. Step one: "Lever 2b, step one, measured" |
| 3 | Row-major int8 output and input on the requant `M x 1` path, as the fp16 matmul already has | **-8 to -10** | `compact` 7.6 -> ~0, `pack.input` 6.8 -> ~3 (BLIP's in-situ result) [projection] | **Done: -9.0 ms measured, bit-identical** (see "Lever 3, measured" below) |
| 3a | ...or, first and cheaper, fixed-size 16-byte atom copies in pack/compact | -3 to -5 | 7.9 of the 11.4 CPU-ms in pack/compact is the out-of-line `memcpy` [measured]; halved per the loop-benchmark rule | **Done: -3.3 to -4.2 ms measured, bit-identical** (see "Lever 3a, measured" below) |
| 4 | Softmax with an int8 exp table: `exp(s·(q - rowmax))` from 256 entries, mask as a select | -3 to -4 | 20 cycles per element today [measured] -> ~8 [projection] | **Done: -2.7 ms measured (-30 ms at 384), bit-identical** (see "Lever 4, measured" below). The table is `[row max x code]`, 256 KiB: a 256-entry one is not bit-exact. 10.4 cycles per element remain |
| 5 | Fold the Q/K/V bias into the NPU requant; the head split becomes layout only | -3 to -3.5 | 36 dispatches, 3.5 ms [measured] | **Done: -2.0 to -2.5 ms measured (-4 ms at 384)** (see "Lever 5, measured" below). One rounding fewer: cos vs f32 up on every row, vs ORT-QDQ within 0.003. The i8 transposes left cost 1.5 ms; **the Q/V ones now move i64 words: -0.8 ms, bit-exact** (see "The head-split transposes, measured") |
| 6 | Cache the constant bias pack and the per-site record | -3 to -4 | `pack.bias` 2.0 + `record` 2.8 [measured] | **Done: -2.2 ms measured, bit-identical** (see "Lever 6, measured" below). `record` was 1.7 ms by then, and only its planning is constant |
| 7 | One dispatch per LayerNorm instead of two | ~-1 | | **Measured non-lever:** IREE fuses the pair only under module-wide aggressive fusion, which breaks two other BERT dispatches, and its fused LayerNorm is slower (0.200 vs 0.175 ms standalone). See "Lever 7, measured: not a lever" |

**Measured non-levers:**
- **One dispatch per LayerNorm** (lever 7): IREE's fused LayerNorm is
  slower than the pair (0.200 vs 0.175 ms), and the only flag that fuses it
  is module-wide and breaks two other dispatches.
- **IREE's multi-use encoding fusion** (the packs folded into the head-split
  transposes): in the noise once those move i64 words.
- **`ROCKET_NPU_CORES=3`** is +9 ms (99.2 vs 90.1 ms), bit-identical.
  (That was round-robin placement. Under `home`, the default since
  2026-11-30, N = 3 is flat at 53.5 vs 53.4 ms: ISSUES.md P11.)
  `stage` adds 16 ms per inference while `wait.npu` falls only 2.6 ms, and
  jobs overlap 4% of the time. Every dispatch here is serial, so the fan-out
  buys nothing.
- **`cortex-a76` alone** is -2.6 ms (3%), bit-identical. It is cheap but
  small, and it is a prerequisite of lever 1. *Re-measured with lever 1*
  *(2026-11-29): 77.4, 77.1, 77.8 ms against 77.8 x3, so in the noise. Lever 1*
  *needs only `+dotprod`, not `cortex-a76`.*
- **Int8 attention on the NPU** loses, per "The questions" above.
- **Projections on the CPU's int8 ukernel** lose for every family: +2.2 to
  +6.7 ms per family moved, +15.7 ms for the whole FFN (see "Projection
  placement, measured" below).

**Combined**, levers 1, 2, 3, 4, 5 and 6 project to roughly -40 ms, from
about 90 to about 50 ms [projection]. They do not overlap much:
- 1, 2 and 4 are different dispatches;
- 3 and 6 are driver phases;
- 5 deletes dispatches that none of the others touch.

After them the NPU's 21.6 ms would be about 45% of the inference. Only then
do the NPU-side levers matter (FFN down's 3-tile rate, the clock).

**Suggested order:** 3a, then 2 (per-channel table), then 1. 3a is a small,
bit-identical driver change, and it is done (next section). 2 is the single
biggest CPU dispatch and needs no numerics decision. 1 has the most ms but
needs an IREE-side investigation first. *All three are done (2026-11-29), and 3 as
well: QDQ BERT 128 is about 55.5 ms, from 89.8.*

## Lever 3a, measured (2026-11-28)

**The change.** `tensor_layout::copy_block` copies a whole 16-byte atom as a
`[u8; 16]` and keeps `copy_from_slice` for every other length: partial
tails, and the accumulator's 128-byte blocks. All four pack and compaction
loops use it:
- `pack_nhwc_to_nc1hwc2_padded`;
- `compact_atomic_output`;
- `compact_atomic_output_rect`;
- `compact_tiled_accumulator_output`.

In the aarch64 build each whole-atom copy is now one `ldr q`/`str q` pair.
The `memcpy` call that remains is the fallback for partial blocks.

A unit test, `atom_copies_match_the_variable_length_copy_they_replaced`,
compares all four functions byte for byte against the loops as they were. It
covers 1-128 pixels, 1-768 bytes per pixel, padded widths, 128-byte blocks
and short destinations.

**How it was timed.** Two board runtimes were built from the same tree, one
with the change and one with `tensor_layout.rs` as on `main`. They ran the
same modules, interleaved, with `iree-benchmark-module` medians of 10
repetitions.

| model | before | after | output |
|---|---|---|---|
| QDQ BERT-base 128 (this note's module) | 90.1, 89.4 ms | **85.9, 86.1 ms** | byte-identical |
| ResNet50 fp16 (`placement-phase0` `r50_fp16.main`) | 51.6, 51.7 ms | **42.8, 42.6 ms** | byte-identical |
| ResNet50 QDQ per-channel (`qdq-pc` `ap.resnet50.ort_qdq_pc`) | 16.6-21.0 ms | 16.7-19.1 ms | byte-identical |
| MobileNetV2 fp16 | 9.46, 9.44 ms | 9.54, 9.43 ms | byte-identical |
| MobileNetV2 int8 | 9.21, 9.45 ms | **8.94, 8.82 ms** | byte-identical |

The ResNet50 QDQ arms are bimodal on both runtimes. That module chains every
reader, so its pack and compaction total about 0.1 ms per inference and there
is nothing for this change to remove.

`ROCKET_PROFILE` throughput, before -> after:

| model | `pack.input` | `compact` |
|---|---|---|
| BERT | 1554 -> 2115 MB/s | 1393 -> 1922 MB/s |
| ResNet50 fp16 | 1862 -> 2704 MB/s | 928 -> 1569 MB/s |

Per inference:
- BERT's `pack.input` + `compact` falls 14.4 -> ~10.6 ms.
- ResNet50 fp16's falls ~22 -> ~14 ms, which is nearly all of its 9 ms wall
  gain.

What is left in BERT's pack and compaction, ~10.6 ms at ~2 GB/s, is no longer
the per-atom call. Lever 3 (row-major int8 output and input) is what removes
it.

## How it was measured

Board directory: `orangepi:~/bert-prof-2026-11-28/`. It holds:
- `npu.vmfb` (the #154 module), `npu.prof.vmfb`, `npu.a76{,.prof}.vmfb`,
  `cpu{,.a76}.vmfb`;
- the #154 runtime;
- `b.sh`, which wraps bench, prof, run and perf, each after an idle check
  `ps -eo comm | grep -qE '^(iree-(run|benchm)|conv2d_oracle|perf)'`;
- the `perf` data;
- `mm/`, the standalone batch-matmul and LUT modules.

Profiling build:

    rocket-compiler compile --iree-compiler-lib <main-exact lib> \
      --transform-spec rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir \
      --input bq_static.mlir --output npu.prof.vmfb \
      --llvmcpu-target-triple aarch64-linux-gnu \
      --iree-flag=--iree-llvmcpu-embedded-linker-path=<main>/iree-build/build/tools/iree-lld \
      --iree-flag=--iree-llvmcpu-link-embedded=false \
      --iree-flag=--iree-llvmcpu-system-linker-path=aarch64-linux-gnu-ld \
      --iree-flag=--iree-llvmcpu-debug-symbols=true \
      --iree-flag=--iree-hal-dump-executable-sources-to=<dir>

On the board:

    IREE_PRESERVE_DYLIB_TEMP_FILES=$PWD/dylib perf record -F 20000 -e cycles:u \
      --user-callchains -o p.data ./iree-benchmark-module --module=npu.prof.vmfb \
      --device=rocket --device=local-task --task_topology_cpu_ids=4,5,6,7 \
      --function=main_graph --input=1x128xi64=@ids_128.bin \
      --input=1x128xi64=@mask_128.bin --benchmark_repetitions=3
    perf script -i p.data -F tid,time,period,event,ip,sym,dso | gzip > p.txt.gz

Then, on the host: `tools/bench/perf_wall_by_dispatch.py p.txt.gz`.

`perf script` refuses the `cpu` field: the A55 event carries none. Without
`ip` in `-F`, `sym` prints empty.

The standalone modules were compiled with
`iree-build/build/tools/iree-compile` and `LD_LIBRARY_PATH` set to the
main-exact lib. There are two:
- `linalg.batch_matmul` `12x128x64 x 12x64x128`, i8 x i8 -> i32;
- a `128x3072` i8 generic that does a `tensor.extract` from a 256-entry
  constant.

Each was timed with `iree-benchmark-module --device=local-task` at
`--task_topology_cpu_ids=4` and `4,5,6,7`, inputs splat.

## Lever 2, measured (2026-11-28)

**The change.** A new pass, `rocket-tabulate-int8-elementwise`
(`RocketTabulateInt8ElementwisePass.cpp`), runs last in the transform spec,
after every Rocket match.

What it matches: an op with an i8 result, plus the elementwise ops it reads
back to a single i8 tensor. Those ops are:
- `linalg` elementwise ops;
- `iree_linalg_ext.quantize_affine` and `dequantize_affine`, read through
  their own decomposition.

Their other inputs must be scalars or constant tensors. The chain must
contain a transcendental `math` op.

What it does:
- It compiles the chain's bodies into a small straight-line program.
- It evaluates that program for every (channel, code) pair. The channels are
  whatever loops the non-splat constants are indexed by.
- It replaces the root with one gather from a flat `[channels x 256]` i8
  table.

The row comes in as a per-channel `i32` offset operand read through a
broadcast map. A first version used `linalg.index` instead, and IREE
collapsed `128x3072` into one loop and recovered the channel with a `remsi`
by 3072 per element. That version gained only 5.7 ms.

**Where it fires.**
- QDQ BERT: all 12 GELUs, in both arms. They become one shared
  `elementwise_128x3072_i8xi32xi8` executable whose table is a binding.
  The module grows 9.2 MB (12 x 768 KiB).
- The symbolic 1:512 import: none until 2026-11-30, all 12 since (see
  "The symbolic import" below).
- ResNet50 int8, MobileNetV2 int8 and ResNet50 fp16 (`survey/boardset`):
  nothing. Their modules are byte-identical apart from the 69 bytes of the
  spec hash.

**Exactness.** The table holds the chain's own arithmetic, one IEEE f32 op at
a time. The exception is `math.erf`, which is `std::erf` here and IREE's
polynomial at run time.

Checked against IREE's own CPU result for every code on every channel:

| test | mismatches | where run |
|---|---|---|
| test chain, 64 random biases | 0 of 16384 | x86 and aarch64 |
| BERT layer 0's real bias and quantization parameters, 3072 channels | 1 of 786432, off by one code | x86 |

That one entry is enough to move whole-model outputs: max 0.34 against the
untabulated build, through the requantizations that follow, in both arms and
on both targets. Against ORT on the same tokens accuracy is the same or
slightly better [measured]:

| arm | cos vs ORT-QDQ | max abs diff vs ORT-QDQ | cos vs f32 |
|---|---|---|---|
| NPU, before | 0.9879 | 0.639 | 0.9792 |
| NPU, table | **0.9882** | **0.509** | **0.9800** |
| `--no-offload`, before | 0.9899 | 0.413 | 0.9810 |
| `--no-offload`, table | **0.9899** | **0.360** | **0.9814** |

**Timings** (orangepi, 600 MHz, cpu 4-7, main's runtime). Medians of 10,
interleaved, same compiler library, main's spec vs this spec:

| arm | before | table |
|---|---|---|
| QDQ BERT 128, NPU | 90.4, 89.5, 89.8, 89.8 ms | **80.5, 81.2 ms** (first version: 84.6, 84.0) |
| ...with #160's runtime (board at 53-56 C) | 87.7, 87.5 ms | **80.3, 78.8 ms** |

In-model wall time per inference, from `perf` and the wall-time tool:

| | wall ms | CPU-ms |
|---|---|---|
| GELU dispatch, before | 12.47 | 40.5 |
| GELU dispatch, table | **4.05** | 11.75 |

That is 0.34 ms per call, against 0.195 ms for the 256-entry microbenchmark.
The difference is the 768 KiB table per layer, which no longer sits in L1.

**The `--no-offload` arm.** There the GELU is fused into the FFN-up matmul's
epilogue, so the table lands inside that dispatch. Its cycles fall 3.3%,
normalized by the unchanged `128x768x768` matmul in the same `perf` run:
959.8 -> 927.9 against 692.7 / 694.4 CPU-ms. That is about -1% of the arm.

Wall time on the shared board could not resolve it. Before: 683-699 ms;
after: 674-699 ms. The other session's runs contaminated two further pairs
(752 and 983 ms).

### The symbolic import (2026-11-30)

**What was wrong.** Until 2026-11-30 the pass replaced none of the 12 GELUs
in the symbolic 1:512 import (`bq_r512.mlir`), so every arm of it ran `erf`
per element. The chain's IR at the pass is the static one with `128`
replaced by `?`. Two things turned it away:
- The root walk took only roots with a static shape, so
  `tensor<1x?x3072xi8>` was never a root.
- With a dynamic dimension each op's init is
  `tensor.empty(tensor.dim %previous_op, 1)`. The root's init is among
  them. Those `tensor.dim`s are readers outside the chain, so `collect`
  would have refused the chain anyway.

**The fix.** Roots may have dynamic dimensions; the table's key loops must
still be static, which `tabulate` already checked. A `tensor.dim` of an
intermediate result is allowed where `x` dominates it, and is pointed at
`x`: every member has `x`'s shape, since all non-constant reads use identity
maps. Lit: `@gelu_dynamic` in `rocket_tabulate_int8_elementwise.mlir`,
whose table must equal the static `@gelu`'s.

**Where it fires.** `bq_r512.mlir`: 12 chains, in the NPU arm and in
`--no-offload --int8-data-tiling all`. Every other module is byte-identical
apart from the compiler library's hash and the zip CRC-32 that covers it:
- QDQ BERT static, NPU and `--no-offload --int8-data-tiling all`;
- ResNet50 and MobileNetV2 QDQ per-channel (`survey/accuracy-gate`);
- ResNet50 and MobileNetV2 int8 (`survey/boardset`);
- BERT f32, ViT-B/16 fp16 and BLIP fp16 (the survey imports).

**Timings** (orangepi, NPU 600 MHz, governor performance,
`--task_topology_cpu_ids=4,5,6,7`). Medians of 10, three interleaved
rounds, no overlapping NPU user. Same library and spec, with and without
the fix:

| symbolic 1:512 arm | tokens | before | table |
|---|---|---|---|
| `--no-offload --int8-data-tiling all` | 128 | 81.7, 82.2, 82.3 ms | **75.8, 76.0, 76.2 ms** |
| `--no-offload --int8-data-tiling all` | 384 | 324, 323, 324 ms | **299, 299, 298 ms** |
| NPU | 128 | 62.5, 62.5, 62.6 ms | **54.0, 54.2, 54.3 ms** |
| NPU | 384 | 239, 239, 240 ms | **214, 214, 213 ms** |

The static `--no-offload --int8-data-tiling all` arm at 128 ran
67.6, 67.7, 67.9 ms in the same rounds. The NPU arm's gain is the one
lever 2b's branch had attributed to its DPU GELU: that branch's symbolic
base (62.1 ms, 238 ms) was this "before".

**Outputs.** Each run is three calls in one process, all three byte-equal:

| arm | tokens | cos vs f32 | cos vs ORT-QDQ |
|---|---|---|---|
| `--no-offload`, before | 128 | 0.98109 | 0.98880 |
| `--no-offload`, table | 128 | **0.98114** | **0.98898** |
| `--no-offload` static (table) | 128 | 0.98138 | 0.98910 |
| `--no-offload`, before | 384 | 0.62715 | 0.96150 |
| `--no-offload`, table | 384 | 0.61709 | 0.96120 |
| NPU, before | 128 | 0.98013 | 0.98969 |
| NPU, table | 128 | 0.98037 | 0.98967 |
| NPU, before | 384 | 0.62624 | 0.96418 |
| NPU, table | 384 | 0.62713 | 0.96239 |

(At 384 every quantized arm is ~0.62 from f32, ORT-QDQ itself 0.613: the
model was calibrated at 128.) The symbolic `--no-offload` arm was never
byte-equal to the static one at 128. Before the fix it was at cos 0.99190
(max 0.36) from it, after at 0.99357 (max 0.33). The rest of that gap lies
outside the GELU and was not chased.

## Lever 3, measured (2026-11-29)

**The change.** The driver's conv arm now gives a pointwise requantized int8
convolution the fp16 matmul's row-major lowering (#70, #71). A pointwise
convolution is a 1x1, stride-1, unpadded, dense one reading NC1HWC2 surfaces.
It is the matmul `[H*W, Cin] x [Cin, Cout]` over its own NHWC tensors, and
QDQ BERT's 72 projections are such convolutions on a `1 x 128` line.

- `rocket_core::fc::Shape::from_pointwise_conv` maps the convolution to its
  FC shape. Precision, quantization and activation carry over unchanged.
- `fc::Shape::supports_row_major_output` now admits `Precision::Int8`, the
  requantized writer, beside fp16 (`row_major_writer_measured`). It does not
  admit the int8 accumulator, whose 128-byte blocks are a different writer.
- `fc::Plan::try_new_row_major_output` plans width 1, height `H*W`.
  `place_row_major_output` and `place_row_major_input` set the same registers
  as for fp16, at 16-channel atoms. The notch is `N / 16 - 1`,
  `DPU_SURFACE_ADD` is 2 and the CNA line stride is `K / 16`.
- The conv arm takes it only where the declared layout word says no Rocket
  dispatch reads the result's cube (`packed_readers == 0`). It also needs
  height 1 (the matmul line, see the CNN result below), no residual epilogue
  and no grouped convolution. A chained input stays the
  producer's cube; the width-1 lowering reads those bytes unchanged.
- The matmul arm stays fp16-only: its int8 path was never measured.
- The matmul arm's A/B switches now apply here too:
  `ROCKET_MATMUL_OUTPUT=cube` and `ROCKET_MATMUL_INPUT=packed`. Profile labels
  get ` rm out` or ` rm in+out`.

**Hardware gate.** `iree-rocket-hal/tests/int8_row_major_matmul_hw.rs` runs
each case three ways, every tile of a plan as one task of one job:
- the shipping width-`M` cube, packed and compacted;
- `rm out`;
- `rm in+out`.

The data is a hash, not a counting pattern: 254-256 distinct output codes,
under 3% saturated, within one code of a float reference. The cases are BERT's
`128 x 768 -> 768`, `-> 3072` and `128 x 3072 -> 768`, `77 x 768 -> 768` and
`77 x 3072 -> 768` (partial M), `197 x 768 -> 3072`, `384 x 3072 -> 768` and
`1 x 768 -> 768`, each per-tensor and with per-channel BS multiplier and shift
lanes. All 32 row-major runs are **byte-identical to the cube**, and none
writes a byte past `[M, N]`.

The gate can fail: `DPU_SURFACE_ADD` 1 or 4 misplaces channel group 1 in
97-99% of the elements, and 4 also writes past the extent.

FFN down's three column tiles (the C10 slab bound at width 128) become two
row tiles at width 1. On the NPU alone that is 0.78 -> 0.64 ms in the probe.

**Board timings** (orangepi, 600 MHz, cpu 4-7, the board shared with the
lever 1 session; every run waited for an idle board). Base is main's runtime
(6c71355; #181 is compiler-only). New is this branch's runtime. Both ran the
same modules, built by `rocket-compiler` against a main-exact
`libIREECompiler.so` (ef75796 plugin + patch 0003). `iree-benchmark-module`
medians, interleaved:

| model | base | new | output |
|---|---|---|---|
| QDQ BERT-base 128, static | 77.4, 77.7, 77.6 ms | **68.4, 68.6, 68.7 ms** | byte-identical |
| QDQ BERT-base, symbolic 1:512, at 128 | 85.5, 85.5 ms | **76.2, 76.8 ms** | byte-identical |
| ...at 384 | 388, 386 ms | **357, 359 ms** | byte-identical |
| ResNet50 QDQ per-channel (`acc-gate` `ort_qdq_pc`) | 17.5, 16.8 ms | 17.4, 17.3 ms | byte-identical |
| ResNet50 QDQ per-tensor (`ort_qdq`) | 17.2, 16.5 ms | 17.5, 17.0 ms | byte-identical |
| MobileNetV2 int8 QDQ per-channel (`ort_qdq_pc`), first build | 9.67, 8.63, 9.00, 9.14, 9.02 ms | 9.87, 9.80, 9.07, 8.48, 10.6 ms | byte-identical |
| MobileNetV2 int8, our quantizer (`ours`), first build | 9.66, 9.45, 9.89, 9.54, 10.7 ms | 9.57, 9.53, 9.67, 9.89, 9.42 ms | byte-identical |

ResNet50 QDQ chains every reader, so no site takes the new path: the same
runtime path either way, and its spread is the known bimodality. **The CNN images are why the shipped path is height 1 only.** The first build
took any pointwise conv, so each MobileNetV2 int8 module had 9 row-major sites:
the pointwise convs whose result a CPU op reads (`7x7x320 -> 1280`,
`28x28x144 -> 32`, ...). All of them were byte-identical, but the trade does not
pay at these sizes. `ROCKET_PROFILE` per site on `ort_qdq_pc`:
- the width-1 lowering adds NPU time, 47 us per inference in all
  (`28x28x144 -> 32`: 51 -> 63 us per call; `28x28x192 -> 32`: 55 -> 62);
- it removes 125 us of compaction per inference.

The net is about -0.08 ms on a 9 ms model. The board could not resolve it:
the medians above span 8.5-10.7 ms on both runtimes, with another session's
runs and a 58 C board in the window. Rather than ship an unresolved CNN change
under a BERT lever, the conv arm requires height 1. The CNNs then run main's
exact path: none of their convolutions is a height-1 pointwise conv with
whole-atom `Cout` (the classifier's 1000 is not). Extending to images, perhaps
only past some `Cin`/`H*W`, is a follow-up with these numbers as its start.

The shipped (height-1) runtime was re-checked against all seven outputs, which
keep the base hashes. Both MobileNetV2 modules show 0 row-major sites, BERT
keeps its 3 (` rm in+out`), and a fresh static-128 pair measured 78.0 -> 68.7 ms.

**Also checked:**
- the Rocket HAL CTS on the board, at the #112 baseline: core 28,
  buffer 20 (2 skipped), command_buffer 37, conv_schema_harness 10, queue 41
  (5 skipped), 0 failures;
- `cargo test --workspace` and `cargo fmt --check`;
- lit: 83 of 84 against the main-exact library. The one failure,
  `rocket_channels_last_symbolic_pad.mlir`, is in IREE's
  `convert-conv-to-channels-last`, whose objects came from the relink's
  2026-11-25 build directory. This branch changes no compiler source.

**A trap met on the way.** A `libIREECompiler.so` relinked by another session
carried an older, partial `FoldUniformOperands` fix rather than patch 0003.
Its symbolic BERT segfaulted in a CPU worker at 384 on both runtimes. Diff a
borrowed library's patched sources against `iree-build/patches/` before trusting
a symbolic build.

`ROCKET_PROFILE`, per inference, static 128 (71 and 108 inferences):

| phase | base | rm out only (`ROCKET_MATMUL_INPUT=packed`) | rm in+out (shipped) |
|---|---|---|---|
| `pack.input` | 4.84 ms | 4.90 | **1.56** |
| `compact` | 5.24 ms | 1.14 | **1.14** |
| `wait.npu` | 21.47 ms | 19.75 | 21.74 |
| profiled wall | 79.3 ms | 72.8 | **71.5** |

At 384 tokens, symbolic, `pack.input` falls 18.1 -> 7.7 ms, `compact`
19.4 -> 6.0 and `wait.npu` 72.3 -> 68.1.

NPU time per call, static 128:

| op | cube | rm out | rm in+out |
|---|---|---|---|
| `768 -> 768` (x48) | 0.151 ms | 0.162 | 0.181 |
| `768 -> 3072` (x12) | 0.429 ms | 0.436 | 0.456 |
| `3072 -> 768` (x12) | 0.758 ms | **0.561** | 0.633 |

The two halves pull differently:
- **Output.** The row-major write takes `compact` from 5.2 to 1.1 ms. The
  remaining 1.1 ms is a whole-row copy at ~9 GB/s. FFN down's two row tiles
  save 2.4 ms of NPU time; the `768`-wide shapes give back 0.6.
- **Input.** The in-place read takes `pack.input` from 4.9 to 1.6 ms. The CNA's
  row-major read (grouped line fetch off) costs 2.0 ms of NPU time, which
  matches fp16's measured 1-8%. Per shape the input side still nets -9 to
  -59 us per call, so it ships on all three.

What is left of the host pack and compaction, ~2.7 ms per inference, is two
plain copies:
- the dense input into scratch;
- the scratch rows into IREE's buffer.

Both could go if the NPU read and wrote the bindings directly. That needs the
whole-BO `FINI_BO` / `PREP_BO` cost measured first (see #71).

## Lever 1, measured (2026-11-29)

**Why data tiling did not fire.** Two conditions, and both have to hold.
Neither is the multi-device module, and neither is the batch-matmul fold's
generalized form:

1. **IREE's data tiling is off by default** in this tree
   (`Pipelines/Options.h`: `dataTiling = false`).
2. **The `generic` CPU has no int8 tile.** Its features are
   `+reserve-x18` alone. `enumerateMatmulTileArm64`
   (`CPUEncodingExternalModels.cpp`) returns an `8x8x4` tile for
   i8 x i8 -> i32 only with `+dotprod` (or `8x8x8` with `+i8mm`). Without
   either it returns none, and the encodings resolve to the identity layout.

Evidence: one `linalg.batch_matmul` of the `Q·Kᵀ` shape, compiled with plain
`iree-compile`, single device, and with the codegen IR dumped:

| `--iree-llvmcpu-target-cpu` | `--iree-opt-data-tiling` | `mmt4d` in codegen | `sdot` in the object |
|---|---|---|---|
| `generic` | off | 0 | 0 |
| `generic` | on | 0 | 0 |
| `cortex-a76` | off | 0 | 0 |
| `cortex-a76` | on | 2 | 16 |
| `generic` + `+dotprod` | on | 2 | 16 |

The whole module behaves the same way. With `cortex-a76` and data tiling on:
- the multi-device module's CPU target carries `#iree_cpu.cpu_encoding_resolver`;
- the attention dispatches load `#iree_encoding.layout` operands with
  `innerTileSizes = [8, 4]`;
- the object calls `iree_uk_mmt4d` and contains `sdot`.

With `generic` and data tiling on, the same dispatches get
`innerTileSizes = []`. The 48 pack dispatches IREE adds then buy nothing:
88.8 to 95.3 ms against 77.8. The earlier "no mmt4d" observation was most
likely this case. The executable sources are dumped before codegen, and `mmt4d` only
appears after encoding materialization, in codegen.

**Why it could not simply be switched on.** `--iree-opt-data-tiling=true`
data-tiles every matmul in the module. Two models then fail to compile:

| module | what fails |
|---|---|
| QDQ BERT, symbolic length (1:512) | its `P·V` is an f32 `batch_matmul` here. With dynamic dims, the encoded transpose that feeds it hits `affine.delinearize_index` with a non-positive static basis, then "operand #0 does not dominate this use" (24 dispatches) |
| ResNet50 int8, `--no-offload` | four `1024x196x256` 1x1 convolutions lowered to matmuls. The fused residual is stored both encoded and plain, which puts a 100928-byte tile on the stack (limit 32768) |

The other data-tiling paths don't help:
- `--iree-global-opt-data-tiling` data-tiles nothing in this module;
- `--iree-opt-experimental-early-data-tiling` fails on the symbolic module
  too (49 errors).

**The change.**
- **IREE patch 0005**
  (`iree-build/patches/0005-dispatch-creation-data-tiling-integer-batch-filters.patch`).
  It adds two filters to `AnnotateDataTilingHints`:
  - `--iree-dispatch-creation-experimental-data-tiling-integer-only`: every
    operand and result has an integer element type;
  - `--iree-dispatch-creation-experimental-data-tiling-batch-only`: the
    contraction has a batch dimension.

  Both default off, so a library with the patch compiles everything
  byte-identically until they are passed. Its lit test covers both.
- **rocket-compiler** (`src/cpu_target.rs`) gets two options, both written
  into the build record (`llvmcpu_target_cpu_features`, `int8_data_tiling`):
  - `--llvmcpu-target-cpu-features`, default `auto`: `+dotprod` on an
    aarch64 triple, nothing elsewhere. The RK3588's A76 and A55 cores both
    have it.
  - `--int8-data-tiling`, default `auto`: `attention` on aarch64 (both
    filters), `off` elsewhere. `all` is integer-only, for measurements.

  A library without patch 0005 turns `auto` into `off` with a warning, and
  refuses an explicit `attention` or `all`.
- **`--llvmcpu-target-cpu` stays `generic`.** See "The target-CPU
  question" below.

**Where it fires.**
- **QDQ BERT, static 128.** All 24 attention matmuls are data-tiled, and
  IREE adds 48 pack dispatches (`_encoding_*`), 4 per layer: Q, Kᵀ, P, V.
  Each operand also feeds a zero-point row or column sum, so its
  `set_encoding` cannot fuse into its producer. IREE's
  `--iree-dispatch-creation-experimental-multi-use-encoding-fusion` fuses
  two of the four but measured no faster (65.2 / 64.9 against 64.8 / 65.1 ms).
- **QDQ BERT, symbolic 1:512.** 12 int8 `Q·Kᵀ` are data-tiled, with 24 pack
  dispatches. Its `P·V` is an f32 `batch_matmul` (`DxDx64xD`) on this import
  rather than int8, so the integer filter leaves it alone.
- **Nowhere else measured.** Under the new defaults the CPU code (every
  embedded ELF, byte for byte) is identical to `main` in both arms of:
  - MobileNetV2, ResNet50, ViT-B/16, BLIP and BERT-base f32 (the survey
    imports);
  - MobileNetV2 int8 and ResNet50 int8 (`survey/boardset`).

  Their dispatch-site counts are unchanged (NPU/CPU sites: 54/4, 56/21,
  50/199, 170/493, 72/137; int8 54/65, 56/63). `+dotprod` alone changes no
  instruction there: IREE's int8 convolution codegen does not use `sdot`
  without data tiling.

**Exactness.** The int8 accumulation is exact integer arithmetic in both
kernels. Output is byte-identical to `main` in every arm and shape checked:

| module | arm | shapes | vs `main` |
|---|---|---|---|
| QDQ BERT static | NPU, `--no-offload` | 128 | identical |
| QDQ BERT symbolic 1:512 | NPU, `--no-offload` | 128, 384 | identical |
| QDQ BERT static, `--int8-data-tiling all` | `--no-offload` | 128 | identical |

Accuracy against ORT is therefore unchanged: cos 0.988 between the NPU and
`--no-offload` arms at 128, 0.972 at 384 (symbolic).

**Timings** (orangepi, 600 MHz, cpus 4-7). The runtime is one frozen
build of 2026-11-29 for every arm (`iree-benchmark-module` sha256
b471df78...). Medians of 10, interleaved, and every run checked for overlap
with another process and rerun if it overlapped:

| module | `main` | lever 1 | |
|---|---|---|---|
| QDQ BERT static 128, NPU | 77.0, 78.1, 78.2 ms | **63.7, 63.7, 64.3 ms** | **-14.4 ms (-18%)** |
| QDQ BERT symbolic 1:512 at 128, NPU | 86.4, 86.1 ms | **78.6, 79.7 ms** | -7.1 ms (only `Q·Kᵀ` is int8) |
| QDQ BERT symbolic 1:512 at 384, NPU | 389, 388 ms | **308, 306 ms** | -81 ms (-21%) |
| QDQ BERT static 128, `--no-offload` (3 reps) | 707, 690 ms | 661, 701 ms | noise |
| QDQ BERT symbolic at 128 / 384, `--no-offload` | 679, 676 / 2490 ms | 710, 683 / 2466 ms | noise |

**With lever 3** (#182, driver-side). Same two modules, on lever 3's base
and shipped (`new2`) runtimes, interleaved. All four outputs share one md5:

| runtime | `main` compiler | lever 1 compiler |
|---|---|---|
| before lever 3 | 77.2, 78.2 ms | 64.2, 64.3 ms |
| lever 3 | 68.7, 69.2 ms | **55.6, 55.4 ms** |

The two levers add: -13.9 and -9.2 ms apart, -22.2 ms together. Main with
both merged runs QDQ BERT-base 128 in about 55.5 ms.

In the `--no-offload` arm the attention matmuls should cost the same ~60
CPU-ms as in the NPU arm, out of about 2700 CPU-ms (690 ms on four workers)
[projection]. The gain there is below the run-to-run spread.

In-model wall time per inference, from `perf` and the wall-time tool. The
tool now counts the `_encoding_*` pack executables as dispatches; before,
they fell into "host":

| family | `main` wall ms (CPU-ms) | lever 1 wall ms (CPU-ms) |
|---|---|---|
| `Q·Kᵀ` `matmul_like_12x128x128x64_i8xi8xi32` | 9.03 (29.8) | **2.02** (6.5) |
| `P·V` `matmul_like_12x128x64x128_i8xi8xi32` | 9.50 (30.9) | **1.90** (5.5) |
| pack dispatches, `encode_*` (3 families) | none | 1.57 (4.8) |
| **attention total** | **18.5** | **5.5** |
| whole inference (profiling build) | 81.2 | 67.2 |

`Q·Kᵀ` went from 2.1 to 9.6 MAC/cycle summed over the four workers. The
remaining CPU wall is softmax 5.9 ms, the GELU table 4.1, LayerNorm 3.5 and
the head splits 3.5; those are levers 4, 5 and 7.

**The `--no-offload` arm with every int8 matmul data-tiled.**
`--int8-data-tiling all` also puts the 72 projections of a `--no-offload`
QDQ BERT on the ukernel:

| arm | ms | output |
|---|---|---|
| `--no-offload`, `main` | 670, 699 | |
| `--no-offload`, `--int8-data-tiling all` | **70.1, 70.2, 71.2** | byte-identical |
| NPU, lever 1 | 63.7-64.3 | |

So the like-for-like CPU baseline this note quoted (7.5x) measured IREE's
slow int8 generic as much as the NPU. Against a CPU arm on the ukernel, the
NPU build of QDQ BERT is only about 1.1x faster. `all` is not the default,
because ResNet50 int8's `--no-offload` arm does not compile with it (the
stack-limit failure above). But it is the right CPU arm for an
NPU-against-CPU claim on an int8 transformer, and it raises a placement
question: which of the 72 projections are now cheaper on the CPU's ukernel
than on the NPU with its pack and compaction. "Projection placement,
measured" below answers it: none.

**The target-CPU question.** Lever 1 needs `+dotprod`, not `cortex-a76`, so
the default stays `--llvmcpu-target-cpu generic` and gains `+dotprod` as a
feature. That keeps every model but the int8 attention ones byte-identical.

`cortex-a76` was measured as the alternative. It changes every model's CPU
code, and through `+fullfp16` the fp16 rounding too: BLIP's max|err|
against f32 moves from 0.0296 to 0.0290. Survey arms
(`tools/model_survey.py`, 5 repetitions, cpus 4-7, one run each,
interleaved per model). `new` has CPU code byte-identical to `main`, so the
`main`/`new` gap is the board's noise:

| model | NPU arm, `main` / `new` / `cortex-a76` (ms) | `--no-offload`, `main` / `new` / `cortex-a76` (ms) |
|---|---|---|
| MobileNetV2 fp16 | 9.0 / 10.1 / 9.8 | 42.2 / 42.2 / 41.0 |
| ResNet50 fp16 | 43.3 / 42.3 / 45.6 | 834 / 834 / 797 |
| ViT-B/16 fp16 | 187 / 188 / 178 | 1666 / 1675 / 1628 |
| BLIP fp16 | 742 / 743 / 737 | 4556 / 4763 / 4769 |
| BERT-base f32 | 100 / 102 / 97.8 | 1236 / 1338 / 1538 |
| MobileNetV2 int8 (`b.sh`, 20 reps, 2 runs) | 24.0, 24.4 / = / 24.5, 24.4 | 47.4 / = / 48.2 |
| ResNet50 int8 (`b.sh`, 20 reps, 2 runs) | 42.7, 42.9 / = / 43.0, 43.0 | 397 / = / 399 |
| QDQ BERT 128 (`b.sh`, 3 runs) | 77.8 x3 / 63.7-64.3 / 64.7-65.1 | |

`=` is byte-identical CPU code to `main`, not re-timed. QDQ BERT's
`cortex-a76` figures are `cortex-a76` with data tiling on, which in its NPU
module data-tiles the same 24 matmuls.

Every arm of every model keeps its argmax against the f32 oracle, and the
max|err| figures are unchanged except BLIP's under `cortex-a76`. Where the
code is identical the two runs differ by up to 8% (BERT f32's CPU arm) and
11% (MobileNetV2's NPU arm). Against that spread `cortex-a76` is:
- 2.5-4.4% faster on three CPU arms;
- 5% faster on ViT's NPU arm;
- 5% slower on ResNet50's NPU arm;
- 15% slower on BERT f32's CPU arm.

It does not clear the bar for changing every model's bytes. It stays an
option (`--llvmcpu-target-cpu cortex-a76`, recorded as before), and a
repeated, interleaved A/B is what would settle it.

**Reproducing.** Board directory `orangepi:~/lever1-2026-11-29/`:
- `b.sh` waits for an idle board and reruns a bench that another process
  overlapped;
- `gates.sh` is the whole gate run above;
- `v2.*.vmfb` are the QDQ BERT arms, `i8.*.vmfb` the int8 board set;
- `ps.v2.npu.{base,new}.prof.txt.gz` are the `perf` scripts.

The survey work roots are `survey/2026-11-29-lever1-{base,new,a76}` in the
main checkout (not committed). The library for both arms was a relink of a
scratch build with this tree's plugin, plus patches 0003, 0005 and LLVM 0001
(`separate-compiler-build` recipe), and the `main` arm used
`--llvmcpu-target-cpu-features "" --int8-data-tiling off`. With those two
flags the CPU code is byte-identical to a build without patch 0005.

## Projection placement, measured (2026-11-29)

**The question.** With `--int8-data-tiling all`, the `--no-offload` arm runs
the 72 projections on IREE's int8 `mmt4d` ukernel. It is then 70 ms against
the NPU build's 55 ms, not 676. Is any projection family now cheaper on the
CPU than on the NPU, once the NPU's host work and the boundary crossings it
causes are counted?

**Answer: no.** Each family is slower on the CPU, both per call and end to
end. Every `--place 'cpu int8 ...'` arm is slower than the default. The
default placement stays: all 72 projections on the NPU.

**Setup.**
- `main` at `d4cfa52` (#183, which includes #182).
- `libIREECompiler.so` is lever 1's relink, with patches 0003 and 0005 and
  LLVM 0001 (md5 `b70f3ca1...`).
- The board runtime is built from this tree.
- orangepi, 600 MHz, cpus 4-7. The board was idle throughout and stayed at
  40-56 C.

At `main` the two whole-model arms are:
- NPU: 55.4, 55.4, 55.2 ms;
- `--no-offload --int8-data-tiling all`: 70.1, 70.1 ms.

The second arm's output is byte-identical to lever 1's.

### Per family, per call [measured]

The CPU column is wall time per dispatch, from `perf` on a profiling build of
the `--no-offload --int8-data-tiling all` arm
(`tools/bench/perf_wall_by_dispatch.py`, 31 inferences). That dispatch
includes everything IREE fused into it: dequant, bias, requant, and for
FFN up the GELU table.

The NPU column is `ROCKET_PROFILE` on the default build (368 inferences),
NPU hardware plus driver host time.

| family (calls per inference) | CPU, ukernel | NPU total | NPU hw | NPU host | CPU work the NPU arm adds, per layer |
|---|---|---|---|---|---|
| `128x768 -> 768`: Q, K, V, attention out (48) | 0.416 ms | **0.258 ms** | 0.179 | 0.079 | K's dequant + bias + transpose, 0.18 ms (fused into the K matmul on the CPU) |
| FFN up `128x768 -> 3072` (12) | 1.60 ms (GELU fused) | **0.614 ms** | 0.454 | 0.159 | the GELU table dispatch, 0.39 ms |
| FFN down `128x3072 -> 768` (12) | 1.27 ms | **0.770 ms** | 0.630 | 0.140 | |

The NPU arm adds two more costs:
- **Heavier LayerNorm dispatches.** The first LayerNorm dispatch dequantizes
  the NPU's output, so the 24 LayerNorms cost 3.53 ms against 2.74 on the
  CPU arm.
- **A wake-up per submission.** `outside` (28.0 ms per inference) minus the
  CPU-dispatch wall (23.7 ms) leaves about 4.3 ms of runtime and wake-up
  gaps. That is about 0.09 ms per submission, over 48 submissions.

The weight `encode_*` dispatches run once, in a single 23 ms burst at module
load, and are not an inference cost.

**On the CPU the ukernel reaches 181 GMAC/s on the 768-wide projections
(4 workers).** The NPU reaches 422 GMAC/s on hardware time alone and 293
including host time.

FFN down is the NPU's weakest family. It takes 0.630 ms of hardware for the
same MACs that FFN up does in 0.454 ms, because of the 3 column tiles.

Projected per layer (CPU against NPU + its CPU glue + one submission):

| family | CPU | NPU | NPU ahead by |
|---|---|---|---|
| Q, K, V | 1.25 ms | 0.77 + 0.18 + 0.09 = 1.04 ms | 0.21 ms |
| attention out | 0.42 ms | 0.26 + 0.09 = 0.35 ms | 0.07 ms |
| FFN up | 1.60 ms | 0.61 + 0.39 + 0.09 = 1.09 ms | 0.51 ms |
| FFN down | 1.27 ms | 0.77 + 0.09 = 0.86 ms | 0.41 ms |

### End to end [measured]

Each arm is the default build plus `--int8-data-tiling all` plus one
`--place` rule. The globs are over the ONNX node names, for example
`cpu int8 nodes: /inner/encoder/layer.*/attention/output/dense/MatMul`.

FFN down needs `layer.?/output/dense/MatMul` and `layer.??/...`, because
`layer.*/output/dense/MatMul` also matches attention out (`*` crosses `/`).

Timings are `iree-benchmark-module` medians of 10, 3 interleaved rounds,
none overlapped by another process. "vs default" is the median round
against 55.4 ms.

| arm: on the CPU | projections moved | ms (3 rounds) | vs default | per moved call | NPU submissions per inference |
|---|---|---|---|---|---|
| none (default) | 0 | **55.4, 55.4, 55.2** | | | 48 |
| attention out | 12 | 57.7, 57.6, 57.5 | +2.2 ms | +0.18 ms | 36 |
| V | 12 | 58.0, 58.2, 58.2 | +2.8 ms | +0.23 ms | 48 |
| Q, K, V | 36 | 58.7, 59.3, 59.2 | +3.8 ms | +0.11 ms | 36 [measured] |
| Q, K, V, attention out | 48 | 62.4, 62.4, 62.4 | +7.0 ms | +0.15 ms | 24 [measured] |
| FFN up | 12 | 62.2, 61.7, 61.8 | +6.4 ms | +0.53 ms | 36 |
| FFN down | 12 | 62.1, 62.4, 62.1 | +6.7 ms | +0.56 ms | 36 |
| FFN up and down | 24 | 70.9, 71.1, 71.4 | +15.7 ms | +0.65 ms | 24 [measured] |
| all (`--no-offload`) | 72 | 70.1, 70.1 | +14.7 ms | +0.20 ms | 0 |

The submissions marked [measured] are `ROCKET_PROFILE`'s `queue` calls
per inference. The others follow from which projections share a
submission: Q, K and V share one, and each of the other three families has
its own.

Every mixed arm's output lies between the two pure arms: cosine 0.989-0.990
against each. The NPU and CPU arms are 0.988 apart, from their different
requant rounding. The default arm with `--int8-data-tiling all` has the
default's output md5. It data-tiles nothing extra, because there are no CPU
projections left to tile.

**What the table says:**
- **Nothing wins.** The closest is attention out, +2.2 ms. It is the
  smallest per-call gap (0.07 ms projected), and moving it deletes a
  submission per layer.
- **No CPU/NPU overlap.** V on the CPU could in principle run alongside Q
  and K on the NPU. It is the most expensive of the 768-wide moves instead
  (+0.23 ms per call, about the CPU-minus-NPU-hardware gap). Q, K and V
  stay in one serial chain, and moving V deletes no submission.
- **The FFN costs more than projected.**
  - FFN up was projected at 6.1 ms over the 12 layers and measured +6.4.
  - FFN down was projected at 4.9 and measured +6.7.
  - Both together cost +15.7, which is more than the CPU-only arm.

**Why "FFN on the CPU" is slower than all-CPU** [measured,
`ROCKET_PROFILE` and `perf` of that arm]. The 48 attention projections it
leaves on the NPU take 14.3 ms of driver time, against 20.0 ms on the CPU.
That saves 5.7 ms, but the arm pays for:
- K's transpose dispatch (2.1 ms) and the heavier LayerNorms (+0.5 ms);
- about 4.0 ms of gaps over its 24 submissions. That is about 0.17 ms per
  submission, against 0.09 ms in the default arm.
- slower NPU calls: 0.298 ms each (0.204 hardware), against 0.258 (0.179)
  in the default arm.

So the NPU's per-call lead only pays if the NPU segments are long. Short NPU
islands between long CPU runs pay a fixed wake-up and lose their CPU-side
fusions. That makes all-NPU the right policy for this model, not a mix of
devices.

**Recommendation.**
- **Placement:** keep all 72 QDQ BERT projections on the NPU, and add no
  `cpu` rules. No placement or default change was made.
- **`--int8-data-tiling`:** keep `attention` as the default.
  - `all` changes nothing in the NPU arm.
  - In the CPU arm it is the baseline, but it breaks ResNet50 int8's
    `--no-offload` compile (the stack-limit failure in "Lever 1, measured").
  - A narrower 0005 filter is only worth writing if a placement needs CPU
    projections, and none does.
- **Baseline:** the fair NPU-against-CPU figure for QDQ BERT-base 128 is
  **1.27x** (55.4 ms against 70.1 ms, `--no-offload --int8-data-tiling all`).
  The 7.5x figure was against the CPU without the ukernel.
- **What would change the answer:** the NPU's own host cost. Of its 0.079 ms
  of host time per 768-wide call, `pack.bias` is 0.019 ms. That is 2.0 ms per
  inference, rebuilding a constant (lever 6). *Done 2026-11-30: lever 6*
  *removed it and the planning in `record`; the lead is 53.4 against*
  *70.1 ms, 1.31x.*

Lever 6 widens the NPU's lead. Nothing measured here narrows it except a
faster CPU kernel, and the A76 has no i8mm.

**Reproducing.** Board directory `orangepi:~/place-2026-11-29/`:
- `b.sh` is lever 1's bench, perf and run wrapper;
- `rounds.sh N arm...` runs N interleaved rounds;
- `p.{ao,v,qkv,att,up,dn,ffn}.vmfb` are the placement arms;
- `npu`, `npu.all` and `cpuall` are the pure arms, and `*.prof.vmfb` the
  profiling builds;
- `prof.*.128` holds the `ROCKET_PROFILE` tables, `ps.*.txt.gz` the
  `perf` scripts.

Arms were compiled with `rocket-compiler compile ... --int8-data-tiling all
--place 'cpu int8 nodes: <globs>'`. The profiling builds add the three
`--iree-flag`s of "How it was measured".

## Lever 6, measured (2026-11-30)

**What was rebuilt every dispatch.** Sized on the board first, at `main`
`528d36e` (55.8 ms), `ROCKET_PROFILE` over 91 inferences:
- `pack.bias` was 2.0 ms per inference, 0.028 ms a call (0.067 ms on FFN
  up's 3072 lanes). A throwaway A76 micro-benchmark put the BS packer itself
  at 0.3-1.0 us a call. Nearly all of the phase was the `FINI_BO` that
  flushed a freshly written block for the device, every dispatch.
- `record` was 1.83 ms per inference, 0.025 ms a call. The part of it that
  depends only on the shape -- `resolve_shape`'s trial plan, the row-major
  plan and `programs()` -- measured 3.5 us a call on the 768-wide
  projections and 5.7 us on FFN down. The rest of `record` depends on this
  dispatch's buffers (below), so the lever's estimate of 3-4 ms was high: its
  `record` half was mostly not constant.

**The change** (`rocket-hal-driver`):
- **The bias block is cached per site and context** (`command_buffer::
  stage_bias`, `weight_cache::BiasKey`), in the same cache, budget and
  `forget` path as the coefficients. That block is the fp16 bias widened to
  BRDMA's 32-bit operands, or the int8 BS plane with its per-channel
  multiplier and shift lanes. The key holds the bias binding, the
  per-channel scale binding and every argument the packer reads: channels,
  padded channels, precision, both scales' bit patterns, the weight zero
  point and the byte length. A hit needs both bindings' write generations
  unchanged. Destroying either binding drops the entry. Nothing is cached
  when an op already recorded on the command buffer writes either binding.
  A miss packs, flushes and publishes. A hit binds the block, runs no
  packer, and the pre-submit sync skips its handle: it was flushed once, and
  nothing writes it after publication.
- **Fan-out siblings hold their own window** (`ReplicaBias`). A tile
  fan-out's sibling holds the whole block, and a channel-split one (P11)
  holds its slices' BS entries. Each is keyed by context and window, and
  copied and synced once per generation, as the coefficient windows are.
  Before this the window was copied every dispatch.
- **Each executable memoizes its sites' plans** (`plan_memo.rs`), keyed by
  the push-constant bytes: the resolved shape, the row-major plan, the
  `ConvPlan` or `fc::Plan`, and the unrelocated register programs (the
  staged accumulator layout too). P11's fan-out splits are memoized per job
  count with the site. One executable serves many sites with different runtime
  quantization: BERT's `768 -> 768` executable serves 48. So the memo keeps
  every word, up to 1024, and starts over past that. A runtime shape change
  is a new word, so it is planned afresh.
- `weight_cache::forget` runs on every IREE buffer destroy. It now returns
  at once for a buffer no entry was packed from, instead of scanning both
  maps.

**What still runs per dispatch, and why:**
- Copying the cached programs and binding their four addresses
  (`relocate`, row-major placement). The scratch buffers come from a pool
  and differ per command buffer, and IREE re-records every inference.
- Allocating the input-packing, output and regcmd scratch (pool hits).
  These are per dispatch because command buffers can be in flight at once.
- Chaining (`chainable_cube`) and dense-read bookkeeping, which depend on
  what else this command buffer recorded.
- Fan-out context choice and replicas, which depend on the pool's state.
- Retaining bindings, which the HAL contract requires.
- The cache lookups themselves: a hash under a mutex, plus the generation
  reads.

`ROCKET_BIAS_CACHE=0` and `ROCKET_PLAN_MEMO=0` restore the old behaviour.
`ROCKET_BIAS_CACHE=verify` packs anyway on a hit and fails with DATA_LOSS on
any byte difference from the cached block.

**Correctness.** Each model ran three calls in one process through a wrapper
module, so call 1 misses every cache and calls 2-3 hit. Three arms: the
pre-change runtime, the new one, and the new one with
`ROCKET_BIAS_CACHE=verify`. Every output of every call was byte-identical
across arms (atol = rtol = 0), both before and after rebasing onto #202:
- QDQ BERT 128;
- ResNet50 QDQ, per-tensor and per-channel;
- MobileNetV2 QDQ per-channel;
- ResNet50 fp16 and BLIP fp16;
- Qwen3-0.6B decode at `ROCKET_NPU_CORES=3 ROCKET_PLACEMENT=home`, also with
  `ROCKET_PLAN_MEMO=0`, and at one core.

Host tests cover the invalidation rules:
- a write to either source binding;
- a different constant, scale, channel count, padding, context or window;
- destroying either source;
- a runtime-shape change re-planning a site;
- every packer argument reaching the key.

**Timing.** Interleaved `iree-benchmark-module` medians of 10, alternating
which arm runs first. Governor `performance`, NPU 600 MHz, cpus 4-7, NPU
IRQs on cpu6. A run that overlapped any other process holding
`/dev/accel` was discarded and repeated. Base is `main` `19832be` (#202)
for the first three rows and `528d36e` for the rest.

| model | before (ms) | after (ms) | |
|---|---|---|---|
| QDQ BERT 128 | 55.6, 55.4, 55.6, 55.4 | **53.4, 53.2, 53.5, 53.4** | -2.2 ms |
| MobileNetV2 QDQ per-channel | 8.62, 9.26, 8.62, 9.92 | 9.02, 8.45, 7.79, 8.18 | about -0.5, noisy |
| Qwen3 decode, N=3 home | 84.5, 84.3, 85.9, 89.3 | 81.8, 82.3, 89.1, 81.6 | about -3, inside the spread |
| ResNet50 fp16 | 43.0, 43.1, 43.3 | 43.5, 43.2, 42.5 | flat |
| ResNet50 QDQ per-tensor / per-channel | 16.8-17.6 | 16.2-18.5 | bimodal on both, as before |
| BLIP fp16 | 748, 731, 739 | 735, 736, 742 | flat |

`ROCKET_PROFILE`, before -> after, per call. Qwen3 is against `19832be`,
the rest against `528d36e`; "refused" counts the recorded-writer refusals:

| model | `record` | `pack.bias` calls | bias cache |
|---|---|---|---|
| QDQ BERT | 0.023 -> 0.017 ms | all -> 72 (one per site) | 10008 hit, 0 refused |
| ResNet50 fp16 | 0.026 -> 0.012 ms | all -> 214 | 8480 hit, 161 refused |
| ResNet50 QDQ per-channel | 0.032 -> 0.026 ms | all -> 54 | 22140 hit |
| MobileNetV2 QDQ per-channel | 0.023 -> 0.011 ms | all -> 53 | 42400 hit |
| BLIP fp16 | 0.147 -> 0.120 ms | 1710 -> 492 | 1218 hit, 270 refused |
| Qwen3 decode N=3 | 0.242 -> 0.229 ms | 1970 -> 772 | 3596 hit, 600 refused |

On BERT, per inference: `pack.bias` 2.0 -> ~0 ms and `record` 1.65 ->
1.19 ms, about 2.5 ms of host time for the 2.2 ms of wall.

**Why ResNet50 fp16 and BLIP do not move.** Their host phases fell by about
0.8 ms and 0.5 ms per inference. On ResNet50 fp16 that is under 2% of
43 ms, and it overlaps the NPU. On BLIP it is under 0.1% of 735 ms.

**The refusals are a finding.** On Qwen3, BLIP and part of ResNet50 fp16 the
bias binding is written by an op recorded earlier on the same command buffer:
the zero bias of a bias-less matmul or convolution, filled per inference
(confirmed 2026-12-01 with a lookup trace on Qwen3 prefill). The generation
check cannot see a write that has not run yet, so those sites packed every
dispatch. That was the remaining `pack.bias` on those models. The spec now
binds a slice of a module-level zero constant instead (`@rocket_zero_bias_f16`
and `@rocket_zero_bias_i32`), so the bias cache hits from the second call on.

Measured 2026-12-01 on orangepi (#235). Setup:
- NPU 1 GHz.
- Both arms come from one relinked compiler, with the spec before and after
  #235.
- 3 alternating rounds, 16 calls per round (50 for ResNet50).
- Refusals and packs are counted over a separate 6-call `ROCKET_PROFILE` run.

| Model, NPU cores | Refusals | Bias packs | Steady median, before -> after |
|---|---|---|---|
| Qwen3 prefill, 1 | 360 -> 0 | 693 -> 33 | 687-696 -> 685-686 ms |
| Qwen3 prefill, 3 | 360 -> 0 | 551 -> 13 | 577-580 -> 573 ms |
| BLIP 384, 1 | 162 -> 0 | 297 -> 6 | 706-717 -> 704-709 ms |
| BLIP 384, 3 | 162 -> 0 | 296 -> 5 | 649-659 -> 647-649 ms |
| ResNet50 fp16, 1 | 6 -> 0 | 59 -> 54 | 42.0-42.5 -> 41.8-43.2 ms |
| ResNet50 fp16, 3 | 6 -> 0 | 59 -> 54 | 41.9-42.1 -> 41.7-41.8 ms |

Every pack left is on the first call. ResNet50 has one bias-less site, and
its other packs are its real biases, packed once, so it does not move. On
the transformers the gain is 2-12 ms per round, about 1% at three cores and
inside the noise at one. Outputs are byte-identical between the two specs, in
every run of all three models.

**Reproducing.** Board directory `orangepi:~/p14-lever6/`:
- `rt/{base,base2,new,final}` are the runtimes;
- `gate.sh MODEL ARM...` runs the 3-call bit-exact gate (`loop_*.vmfb`, made
  with `iree-compile` from the `module.main_graph` signatures);
- `ab.sh ROUNDS REPS args.MODEL ARM...` runs the interleaved timing;
- `prof.sh` runs the profiles;
- `gate/` and `prof.*` hold the outputs.


## Lever 4, measured (2026-11-30)

**Where the softmax ran, and what it read.** In the ONNX graph each layer's
attention probabilities are
`Q(Where(IsNaN(p), 0, p))` with `p = Softmax(DQ(s) + Where(mask, 0, -inf))`.
Here `s` is the int8 output of the `Q·Kᵀ` requantization (layer 0: scale
0.0831, zero point -9), and the output scale is 0.00378 with zero point -128.
So the softmax input is a dequantized int8 code plus a mask term that is
either 0 or `-inf`. That is the premise the lever needs.

By the end of the transform spec the chain is plain linalg:
- `dequantize_affine`, then an add of `select(mask_i1, 0, -inf)` broadcast
  over the heads;
- the importer's max-with-argmax `linalg.generic`, whose argmax is unused;
- `sub`, `exp`, a `linalg.reduce` sum, `div`, the `cmpf une` / `select`
  NaN guard, and `quantize_affine`.

IREE then raises the middle back into a `linalg.softmax`. Each layer is one
CPU dispatch, `softmax_12x128x128xf32_generic`, made of three parts:
- the dequantize plus the mask add, reading the mask term as a `[128, 128]`
  f32 tensor computed once for all layers;
- the softmax, whose decomposition evaluates the polynomial `exp` once for
  the sum and again for the normalization;
- the NaN guard and the quantization.

That dispatch was 5.95 ms of wall per inference (19.4 CPU-ms), from the
profile below.

**The change.** A new pass, `rocket-tabulate-int8-softmax`. It sits in
`RocketTabulateInt8ElementwisePass.cpp` beside lever 2's pass, so it reuses
that pass's chain interpreter. It runs in the spec just before
`rocket-tabulate-int8-elementwise`, in both arms.

What it matches: an `exp` of `sub(X, rowmax(X))` where all of these hold:
- the row max is a `maximumf`/`maxnumf` reduction over X's last dimension.
  It may be read through a collapse and expand of the leading dimensions, and
  the reduction's other results must be unused. Its init must be at most
  every value of X: `-inf` here.
- X is `g(q)`, or `g(q) + select(m, c, -inf)` with `c` finite. `g` is a
  chain from one int8 tensor `q` through per-tensor constants: the
  dequantization. The `-inf` must be a literal `-inf`; a finite mask value
  such as -10000 is left alone.
- `g + c` is finite and non-decreasing over the 256 codes. That is what makes
  the row max equal `g` of the row's largest unmasked code.

What it emits:
- **A row max on the codes.** One `linalg.generic` reduction, `maxsi` over
  `q`, with masked positions as -128.
- **A gather in place of the `exp`.** The table is `[256 x 256]` f32,
  indexed by (row max, code). Entry `(m, c)` is `exp(g(c) - g(m))`, and a
  masked position reads 0, which is what `exp(-inf)` gives.

The sum, division, NaN guard and quantization are left as they were.

The mask is read as the f32 `select` term, compared with `-inf`, and not as
the `i1` behind it. A first version read the `i1`. Its producer is a gather
of `attention_mask`, which IREE cloned into both new dispatches. IREE then
collapsed the `12 x 128` loops into 1536 and recovered the row with a `remsi`
per element: the lever 2 trap from the other side. The f32 term stays one
tensor, materialized once, as it was for the old dispatch.

**Why the table is 2-D, and why it is bit-identical.**
- `fl(g(a) - g(b))` is not a function of `a - b` alone. At layer 0's scale,
  212 of the 256 code differences give more than one f32 difference. So a
  256-entry table indexed by `q - rowmax` would move today's `exp` in the
  last bits. The `(row max, code)` table holds the exact difference for every
  pair.
- A row reads one 1 KiB slice of the table. The module grows 3.2 MB
  (12 x 256 KiB).
- The `exp` in the table is not `std::exp`. It is `expLikeIreeCpu`, a
  replica of MLIR's `ExpApproximation` (Cephes), evaluated with the same
  fused multiply-adds, clamps and exponent-field `2^n`. IREE's math transform
  applies that approximation to every `math.exp` on a non-ROCm target. So
  each entry is the value the old dispatch computed for that pair.
- Everything after the `exp` is the same ops. Whether the result is
  bit-identical then depends only on IREE summing each row in the same order.
  It does (gate below).
- A row with every position masked sums to 0 here and to NaN before, and
  `0/0` is NaN either way. The NaN guard maps both to zero, so the output is
  the same.

**What IREE forms from it.** Two dispatches per layer:
- `reduction_12x128x128_i8xf32xi8`, the code max. All 12 layers share one
  executable.
- `reduction_12x128x128_f32`: the gather, sum, division and quantization,
  with the gather recomputed for the sum and for the quotient.

IREE does not fuse a reduction into a consumer that feeds another reduction,
so the max cannot join the second dispatch. That is the one thing
`linalg.softmax` had over the rewrite. It costs 12 dispatches and 0.21 ms.

**Correctness.** All outputs were compared byte for byte against a module
built from the same scratch library and spec without the pass:
- QDQ BERT static 128, NPU arm: all-ones mask, and a mask with the last 28
  positions off (which exercises the masked path), three calls in one process
  each;
- QDQ BERT symbolic 1:512, NPU arm, at 128 (both masks) and at 384 (all ones,
  and 84 positions off);
- QDQ BERT static 128, `--no-offload` and `--no-offload --int8-data-tiling
  all`, both masks.

All 16 pairs are **byte-identical**. Accuracy against ORT is therefore what
"Lever 1, measured" reports.

Lit: `rocket_tabulate_int8_softmax.mlir` has four cases:
- BERT's own form, with the mask, collapse and argmax;
- an unmasked rank-3 form;
- a float score, left alone;
- a finite mask, left alone.

The whole plugin suite is 87/87 against the relinked library.

**Other models.** Each was compiled twice, with the same lib-and-spec pairs.
The modules differ only in the build record's two hashes (library and spec)
and the zip CRC over them:
- ResNet50 int8 and MobileNetV2 int8 (`survey/boardset`);
- BERT-base f32, ViT-B/16 fp16 and BLIP fp16 (the 2026-11-29 survey inputs);
- Qwen3-0.6B decode at 127 cached tokens.

The pass does not fire on any of them. Their attention scores are float, and
Qwen3's attention goes through IREE's online decomposition.

**Timings** (orangepi, NPU 600 MHz, governor `performance`, cpus 4-7, N = 1,
NPU IRQs on cpu6). One runtime for every arm: lever 6's `rt/final`, main
`5837013`. This change is compiler-only. Both arms' modules come from one
relink of the scratch compiler build (main's plugin + patches 0003 and
0005); the base arm uses main's spec and the new arm this branch's.
`iree-benchmark-module` medians, interleaved and alternating which arm runs
first. A run that overlapped any other process holding `/dev/accel` was
discarded and repeated (the P11 session shared the board).

| module | base (ms) | lever 4 (ms) | |
|---|---|---|---|
| QDQ BERT static 128, NPU (10 reps) | 53.5, 53.9, 53.6, 53.5 | **51.1, 50.8, 50.8, 50.9** | **-2.7 ms (-5%)** |
| QDQ BERT symbolic 1:512 at 128, NPU (10 reps) | 69.3, 68.8, 69.1 | **65.9, 65.8, 66.0** | -3.2 ms |
| ...at 384 (5 reps) | 277, 276, 276 | **247, 247, 246** | **-30 ms (-11%)** |
| QDQ BERT static 128, `--no-offload --int8-data-tiling all` (10 reps) | 72.0, 72.2, 70.6 | 69.1, 67.9, 67.9 | -3.3 ms |

The gain grows with the sequence: the softmax is `heads x N^2` elements, the
rest of the model mostly `N`.

The fair CPU arm gets the rewrite too, so the NPU lead barely moves: 53.6
against 71.6 ms (1.34x) before, 50.9 against 67.9 ms (1.33x) after.

In-model wall time per inference, from `perf` and the wall-time tool, with
the profiling builds of both arms (non-embedded ELF + debug symbols; 28
inferences each):

| family | wall ms | CPU-ms | cycles / element |
|---|---|---|---|
| `softmax_12x128x128xf32_generic`, before | 5.95 | 19.35 | 19.7 |
| `reduction_12x128x128_f32` (gather, sum, divide, quantize), after | **3.01** | 9.56 | 9.7 |
| `reduction_12x128x128_i8xf32xi8` (code max), after | **0.21** | 0.71 | 0.7 |
| whole inference (profiling build) | 57.93 -> 55.68 | 77.8 -> 68.8 | |

So the softmax costs 10.4 cycles per element where the projection was about
8. What is left is two `fdiv`s per element (the normalization, and the
quantization's division by the output scale) and two scalar gathers (the
gather is recomputed in the quotient). Each of those stays as it is for
exactness. Replacing either division by a multiplication with a reciprocal
would change the rounding.

**Not done, and why.**
- **One dispatch instead of two.** That needs either a reduction fused into
  another reduction's dispatch (IREE's aggressive fusion, which is
  module-wide), or an online max-and-sum. An online max-and-sum rescales
  the partial sum, so it is not bit-identical. The second dispatch costs
  0.21 ms.
- **A 1-D table**, 1 KiB instead of 256 KiB per layer. It is not
  bit-identical, for the reason above. On this model the 2-D table's row
  slice is just as cache-resident.

**Reproducing.** Board directory `orangepi:~/p14-lever4/`:
- `ab4.sh` runs the interleaved timing, one module per arm, with
  `rt/final`;
- `g.sh` runs the 3-call in-process gate, and `g1.sh` the single-call gate
  used for the symbolic and CPU arms;
- `gate/` and `ab.bert.txt` hold the outputs;
- `ps.{base,new}.txt.gz` are the `perf` scripts.

The modules were built with `rocket-compiler compile` against a relink of
the runtime-symbolic-shapes scratch build (`relink5.py`, the
`separate-compiler-build` recipe). There are two libraries: one from main's
tree at `5837013`, one from this branch.

## Lever 5, measured (2026-11-30)

**What the head split was.** ORT's `quantize_static` adds each Q/K/V
projection's bias after the projection's own output Q/DQ. The head split then
reshapes, transposes, scales (Q and K only, by `1/sqrt(sqrt(64))` = 0.3536)
and quantizes again for the attention matmuls:

    Q2(c * T(DQ1(Q1(x @ W)) + b))

The NPU produced `Q1(x @ W)`. The CPU did the rest per element: dequantize,
add the bias, transpose, scale and quantize. That was 36 dispatches and 3.6 ms
of wall per inference at lever 4 (24 `elementwise_transpose_12x128x64` and 12
`elementwise_transpose_768x128`).

**The change.** A new pattern, `FoldProjectionBias`, runs in
`rocket-fuse-qdq-conv` as its own first greedy run, before `FuseQdqMatmul`
claims `Q1`. It rewrites the chain as

    T(Q_{s2/c}(x @ W + DQ(round(b / (sx * sw[n])))))

so the head split becomes an int8 layout change:
- the round trip `Q1`/`DQ1` is dropped;
- the f32 bias goes onto the accumulator's grid `sx * sw[n]`, as
  `quantize_static` rounds a convolution's bias;
- the scale `c` folds into the output scale, `s2 / c`;
- the reshape and transpose move after the quantization, onto the codes.

`FuseQdqMatmul` then takes `Q(matmul + DQ(i32 bias))` as it already did for a
`Gemm`. The bias rides the BS plane, and the NPU writes the final codes. What
is left on the CPU is an i8 `transpose_128x12x64` (Q and V) and
`transpose_128x768` (K).

The head split may be an `expand_shape`, or a `tensor.reshape` to run-time
extents, which is what the symbolic-length import has.

**Offload-only.** On the CPU, IREE fuses the int8 transpose into the
projection's own dispatch. That produces `matmul_like_12x128x64x768` and
`matmul_like_768x128x768`, which miss the data-tiled int8 ukernel. With the
fold, `--no-offload --int8-data-tiling all` went from 67.9 to 144 ms.

So the fold stands down where the projection cannot go to the NPU: under
`rocket.no_npu` (`--cpu`, `--no-offload`), or when a `--place` rule keeps the
node off it. The other offload-only rewrites already do the same. Both
`--no-offload` arms are byte-identical to lever 4's apart from the
library hash.

**Numerics.** The output is no longer bit-identical. It is rounded once, to
`s2 / c`, instead of first to `s1` and then to `s2`. That moves it toward
the float model and away from ORT's emulation of the QDQ graph. The table
gives the cosine and max |error| against ORT on the same tokens; the 128
reference is ORT 1.29, and its QDQ model is at cos 0.9799 against f32. Two
masks were used: all ones, and the last 28 positions off.

| arm | mask | vs ORT-QDQ, lever 4 -> 5 | vs f32, lever 4 -> 5 |
|---|---|---|---|
| NPU static 128 | all ones | 0.99057 -> 0.98949 (max 0.37 -> 0.47) | 0.97997 -> **0.98051** (max 0.65 -> 0.57) |
| NPU static 128 | partial | 0.98922 -> 0.98939 (0.42 -> 0.44) | 0.98233 -> **0.98596** (0.54 -> 0.47) |
| NPU symbolic at 128 | all ones | 0.99034 -> 0.98969 (0.40 -> 0.41) | 0.97893 -> **0.98013** (0.65 -> 0.66) |
| NPU symbolic at 128 | partial | 0.98906 -> 0.98942 (0.44 -> 0.48) | 0.98301 -> **0.98597** (0.53 -> 0.48) |
| NPU symbolic at 384 | all ones | 0.96680 -> 0.96418 (0.86 -> 1.02) | (no f32 export at 384) |

Against the float model it is better on all four rows that have an f32
reference. Against ORT's QDQ emulation it is about 0.001 lower on the all-ones
mask, the same on the partial one, and 0.003 lower at 384. Every 128 arm
stays at cos 0.98 or above against both. The CPU arms are lever 4's bytes, so
their numbers are unchanged.

Lit:
- `rocket_fuse_qdq_conv.mlir` gains the Q form: `expand_shape`, the scale,
  bias codes rounded half to even;
- the V form through `tensor.reshape`, unscaled;
- the same Q chain under `rocket.no_npu`, left alone.

The plugin suite is 87/87.

**Other models.** Each was compiled with the lever 4 library and with this
one; the modules differ only in the library hash:
- QDQ ResNet50 and MobileNetV2 per-channel (`accuracy-gate` `ort_qdq_pc`);
- ResNet50 and MobileNetV2 int8 (`survey/boardset`);
- BERT-base f32, ViT-B/16 and BLIP.

None of them has the chain: the CNNs' biases are already DQ'd i32, and the
float models have no Q/DQ.

**Timings** (orangepi, 600 MHz, `performance`, cpus 4-7, N = 1, `rt/final`).
Interleaved `iree-benchmark-module` medians, every run waiting for an idle
`/dev/accel`:

| module | lever 4 (ms) | lever 5 (ms) | |
|---|---|---|---|
| QDQ BERT static 128, NPU, 4-arm run (10 reps) | 51.0, 50.8, 50.8, 51.1 | **48.9, 48.8, 48.7, 49.0** | -2.0 ms |
| ...earlier 2-arm run (10 reps) | 50.9, 50.7, 51.1, 50.8 | 48.2, 48.4, 48.2, 48.4 | -2.5 ms |
| symbolic 1:512 at 128 (10 reps) | 66.0, 65.8, 65.6 | **63.1, 63.1, 63.3** | -2.6 ms |
| ...at 384 (5 reps) | 248, 248, 248 | **243, 245, 243** | -4 ms |
| `--no-offload --int8-data-tiling all` | 67.9 (unchanged bytes) | 67.9 | 0 |

The fair NPU-against-CPU lead is now 48.9 against 67.9 ms, 1.39x.

The 4-arm run also re-timed lever 4 cleanly. Its "lever 4" module had been
built with `--iree-hal-dump-executable-sources-to`, which changes the linked
CPU ELF: 285 KB, against 216 KB without the flag. Rebuilt without it, lever
4 is 50.9 ms (51.0, 50.8, 50.8, 51.1), the same as the published figure.
Base main was 53.2-53.8 ms in the same run.

From `perf`, per inference:

| family | lever 4 wall ms (CPU-ms) | lever 5 wall ms (CPU-ms) |
|---|---|---|
| `elementwise_transpose_768x128_f32xi8xi8` (K split) | 2.16 (7.07) | -- |
| `elementwise_transpose_12x128x64_f32xi8xi8` (Q, V split) | 1.46 (3.77) | 0.07 (0.19), the attention-output path only |
| `transpose_128x12x64_i8` (Q, V) | -- | 1.25 (3.05) |
| `transpose_128x768_i8` (K) | -- | 0.26 (1.02) |
| **head split total** | **3.62** | **1.51** |

The estimate was -3 to -3.5 ms; -2 to -2.5 was measured. The rest is the
int8 transposes themselves:
- the Q/V one is about 50 us a dispatch for 96 KiB, which is slow for a byte
  move;
- IREE does not fuse it into the `encode_*` pack of the attention matmul that
  reads it.

Two ways past it remain open: have the NPU write the head-split layout, or
fold the transpose into the pack.

**Reproducing.** Board directory `orangepi:~/p14-lever4/`:
- `bert.npu.{new.clean,l5b}.vmfb` and `bqsym.{new,l5}.vmfb`;
- `ab.4arm.txt` and `ab.l5.txt`;
- `ps.l5.txt.gz`.

The ORT references are `ref/{qdq,f32}.{mask,mask100,384}.npy` in this
session's scratchpad. They come from `bert_qdq_128.onnx` /
`bert_qdq_dyn.onnx` and the survey's `bert_base.f32.onnx`.

## Lever 2b, step one, measured (2026-11-30)

**The question.** Lever 2b puts GELU into FFN up's own DPU pass, so the NPU
writes GELU's int8 codes and FFN down reads them with no CPU dispatch and no
submission in between. Everything rests on one untested hardware behaviour
[hypothesis until now]: the DPU LUT running inside a requantized int8
convolution. Every LUT this project runs is a standalone flying-mode DPU
task, and the vendor runtime never fuses one into a convolution
(`activation.rs`).

**The probe.** `iree-rocket-hal/tests/conv_requant_lut_gelu_hw.rs`, behind
`--features hardware-characterization`. A 1x1 convolution at `Cin` 1 with
coefficient 1 makes the accumulator at each of 256 pixels that pixel's input
byte, so one 16x16 job sweeps every int8 code. The BS plane is the production
one (`pack_int8_bias_to_bs`, bias `-zp_in`). The shipped `conv_2d_tile`
program is then patched, register by register, into the standalone LUT
task's recipe:
- BN multiplies by `s_in * K`, which lands `x = (code - zp_in) * s_in` at
  `x * K` in the LUT's fixed domain `[-16384, 16384]`;
- EW runs with only the LUT engaged, its LE/LO tables
  `round(GELU(x_fixed / K) / R * 32768)`;
- OUT_CVT multiplies the Q15 result by `R / (32768 * s_out)` and adds
  `zp_out`.

The quantization parameters are the 12 FFN-up-output and GELU-output pairs of
the ORT-optimized `bert_qdq_128.onnx`. The oracle is lever 2's CPU table:
dequantize, GELU one f32 op at a time with `erff`, quantize half to even.

**Results** [measured], orangepi, one job per layer:

| test | what it checks | result |
|---|---|---|
| `unpatched_requant_applies_the_bias` | the harness: the shipped program with `s_in / s_out` | 0 and 1 of 256 differ, the 1 an exact tie (half away from zero vs even) |
| `identity_table_validates_the_gain_bookkeeping` | `f(x) = x` through the patched program | the same codes as unpatched, ties only |
| `continuous_gelu_misses_only_near_ties` | GELU table, `K = 16384 / edge`, inputs between nodes | **8 of 3072** codes differ, each by 1, each within **0.0086** codes of a rounding boundary |
| `node_aligned_gelu_is_bit_exact` | `K = 32 / s_in`: every code on a table node | **0 of 3072**, atol = rtol = 0 |

- **The LUT works inside the convolution's DPU pass.** With nodes on the
  input codes it reproduces the CPU table code for code on all 12 layers.
  Between nodes the table's own error is under 0.01 of an output step, so
  the only codes it moves sit on a rounding boundary of the exact GELU.
- **The domain edges behave.** Layer 9 reaches `x = -27.6`, past the LE
  table's edge. The flat underflow clamp returns `GELU(edge) = 0` there, as
  `QuantizeLinear` would.
- **Harness trap.** `BsEntry::default()`'s `constant` of 128 is added to
  every coefficient. With coefficient 1 that is a gain of 129, not the 128
  that `Multiplier::for_unit_bs` divides by: the slope came out 129/128 high,
  and a bias landed at 1/129 of its value. With the production plane
  (`constant = -weight_zero_point = 0`) the BS gain is exactly 1.

**Where 2b stands at 48.9 ms** [projection]. The -16 to -18 ms estimate was
made at 89.8 ms. Levers 2 and 3 have since taken most of it: the GELU table
dispatch is 0.39 ms a call (about 4.7 ms per inference), and with row-major
int8 in and out (lever 3) FFN up's `compact` and FFN down's `pack.input` are
small. What 2b can still remove:
- the GELU dispatch, about 4.7 ms;
- one submission per layer, since FFN up and FFN down become consecutive NPU
  dispatches: 12 x about 0.09 ms, about 1.1 ms;
- against that, about 1030 extra register writes (the LUT tables) per FFN-up
  task.

So about -5 to -6 ms, 48.9 -> about 43-44 ms.

*Built the same day; see "Lever 2b, measured" at the end, which also
records the one place it departs from this plan (the table is built at run
time).*

**Why it stops here.** The rest is multi-day: an ABI change, a compiler
pattern with a compile-time table, a driver builder change, and a compiler
library rebuild. The plan, in order:

1. **HAL.** Give `conv::Shape` a LUT epilogue (the table's 1026 entries, `K`,
   `R`) and have `conv_2d_tile` emit BN-mul + EW-LUT + the table block in
   place of the twelve zeroed LUT writes. Port this probe to the production
   builder, and add a case on the row-major `M x 1` path with BERT's
   per-channel multiplier and shift lanes, in the style of
   `int8_row_major_matmul_hw.rs`. Check whether the table survives from one
   task to the next in a job. If it does not, every FFN-up tile reloads it.
2. **Schema and driver.** `Conv2DDef` carries the table, an ABI bump.
   Admission accepts a LUT epilogue on the requantized matmul path only. The
   driver passes it through to the HAL.
3. **Compiler.** A `FoldGeluEpilogue` in `rocket-fuse-qdq-conv`, ahead of
   `FuseQdqMatmul`, in the shape of lever 5's `FoldProjectionBias`. The
   imported chain is `Q2(GELU(DQ1(Q1(x @ W)) + b[c]))` (`bq_static.mlir`:
   the bias is f32, per channel, after the projection's Q/DQ). It becomes
   `Q2(GELU-LUT(x @ W + DQ(round(b / (sx * sw[c])))))`. The table is
   computed at compile time over `[x_min, y_max]`, with `y_max =
   (127 - zp2) * s2`. Past `y_max` the output saturates anyway. It is
   offload-only like lever 5: under `rocket.no_npu` the CPU keeps lever 2's
   table. Lever 2's tabulate pass must not then fire on the folded form.
4. **Chaining.** FFN up's row-major `[M, N]` output is FFN down's row-major
   input (lever 3). Check that nothing is left between them, so the two
   become one submission, and that the driver's producer-cube chaining (P2.2)
   covers int8.
5. **Gate and measure.** As for lever 5: cos against f32 and against ORT-QDQ
   with the full and partial masks, symbolic 1:512 at 128 and 384, and the
   other surveyed models byte-identical.

**Numerics of the fused form.** It is not bit-exact against today's output,
for the same reason lever 5 is not: `Q1` is dropped, so the GELU sees `x @ W
+ b` unrounded. The LUT's error on top of that is the < 0.01-step
interpolation error measured above. Reproducing today's two roundings would
need BS to requantize to `Q1`'s integer codes and BN to add a per-channel
`b[c] / s1` plane. The input lattice would then differ per channel, so a
node-aligned exact table is impossible there too. Accept the one rounding
fewer, as lever 5 did.

**Reproducing.**

    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
      cargo test -p iree-rocket-hal --target aarch64-unknown-linux-gnu --release \
        --features hardware-characterization --test conv_requant_lut_gelu_hw --no-run
    ./conv_requant_lut_gelu_hw-<hash> --ignored --nocapture --test-threads=1

`ROCKET_LUT_DUMP=1` prints the identity and unpatched transfers code by code.
Board copy: `orangepi:~/p14-2b/lutgelu`.

## The head-split transposes, measured (2026-11-30)

**What was left.** After lever 5 the head split is int8 layout only:
`transpose_128x12x64_i8` for Q and V (24 dispatches, 1.23 ms of wall) and
`transpose_128x768_i8` for K (12 dispatches, 0.25 ms). Two ways past them
were open: the NPU writes the head-split layout, or IREE folds the transpose
into the attention matmul's pack (`encode_*`).

**Why IREE does not fold it.** `FuseEncodingOpsIntoDispatchRegions` moves a
`set_encoding` into its producer's dispatch only when the producer has one
use. Here each transposed tensor has two: the pack, and the zero-point
row/column sum for `Q·Kᵀ`. IREE has a flag for exactly that,
`--iree-dispatch-creation-experimental-multi-use-encoding-fusion`. With it
the Q, V and softmax-output packs fuse into their producers (encode
executables 4 -> 1). K's stays, because its chain runs through a multi-use
`expand_shape`, which the flag does not cover. Outputs are byte-identical.
[measured]:

| family, wall ms per inference (`perf`) | base | flag |
|---|---|---|
| Q/V transpose + its pack | 1.23 + 0.42 | 1.31 |
| softmax + P's pack | 3.00 + 0.99 | 3.76 |

The end-to-end median moved only 48.73 -> 48.58 ms (4 interleaved rounds),
inside the noise. The fused dispatch still does both jobs.

**Why the transpose is slow.** 51 us for 96 KiB that moves only whole
64-byte rows. IREE's CPU codegen moves an i8 transpose a byte at a time.
Standalone on the A76s at 4 workers, `[128, 12, 64] -> [12, 128, 64]` takes
80 us as i8 and **24 us** as the same move on `i64` words between two
`iree_tensor_ext.bitcast`s.

**The change.** `FoldProjectionBias` (lever 5) emits its head-split transpose
through `transposeCodes`. When the permutation keeps the innermost dimension
in place and that dimension is a whole number of 8-byte words (Q and V,
head dim 64), the codes are bitcast to `i64`, transposed, and bitcast back.
The bitcasts are cloned into the transpose's dispatch, so they cost no copy.
K's permutation moves the innermost dimension, which is a real byte
transpose, so it stays i8. The fold is offload-only, so the CPU arm is
untouched. Lit: two cases in `rocket_fuse_qdq_conv.mlir` (head dim 8: Q-like
goes to words, K-like stays bytes); the plugin suite is 87/87.

**The NPU-writes-the-layout route was not built.** `[12, 128, 64]` puts each
64-channel head in its own plane. One output surface stride cannot express
that: it is 16 bytes between the four atoms of a head and 8 KiB between
heads. It would take 12 channel-slice tasks per projection, each re-reading
the 96 KiB input and running at Cout 64. K's `[12, 64, 128]` would need a
transposed write, which the DPU writer cannot do. For a ceiling of 1.2 ms
that is a poor trade next to a compiler-only change.

**Results** [measured], orangepi, 600 MHz, `performance`, cpus 4-7, `rt/final`,
interleaved medians:

| module | before (ms) | after (ms) | |
|---|---|---|---|
| QDQ BERT static 128 (5 rounds x 10 reps) | 48.9, 48.9, 48.7, 48.7, 48.9 | **47.9, 48.0, 48.0, 48.1, 48.0** | -0.8 ms |
| symbolic 1:512 at 128 (3 x 10) | 62.8, 62.6, 63.2 | 62.7, 62.9, 62.9 | flat |
| symbolic at 384 (3 x 5) | 243, 242, 243 | **240, 239, 240** | -3 ms |
| the i64 build plus the multi-use encoding flag (4 x 10) | 47.8, 48.0, 48.0, 48.1 | 48.0, 48.4, 48.0, 48.0 | nothing more |

From `perf`: `transpose_128x12x64_i8` at 1.23 ms (3.02 CPU-ms) becomes
`transpose_128x12x8_i64` at **0.24 ms** (0.53 CPU-ms).

**Exact.** Static and symbolic modules give byte-identical outputs to lever
5's (sha256 over the output, full and partial mask, and 384). Every other
surveyed module is the same bytes apart from the 70-byte library hash: QDQ
ResNet50 and MobileNetV2 per-channel, ResNet50 and MobileNetV2 int8, BERT
f32, ViT-B/16, BLIP, and QDQ BERT `--no-offload --int8-data-tiling all`.

**What is left of the head split:** K's byte transpose (0.25-0.5 ms) and the
Q/V packs (0.4-0.5 ms). The multi-use encoding flag is a measured
non-lever.

## Lever 7, measured: not a lever (2026-11-30)

**The pair.** Each LayerNorm is two CPU dispatches, `reduction_128x768_f32`
(50 per inference, 3.5 ms of wall):
- the first dequantizes the NPU output and the int8 residual, adds them and
  the bias, takes the row sum, and **stores the centered rows as f32**
  (384 KiB);
- the second reloads them for the sum of squares, rsqrt, gamma, beta and the
  quantize.

**Why IREE splits it.** Dispatch formation fuses a reduction into a consumer
reduction only under `--iree-dispatch-creation-enable-aggressive-fusion`.
That flag does make every LayerNorm one dispatch (50 -> 25), but it cannot
be used here. It is module-wide, and two other BERT dispatches stop
compiling under it:
- the embedding LayerNorm needs 36 KiB of stack against the 32 KiB limit;
- an attention zero-point sum fused with its neighbours trips IREE's
  large-vector check (8192-byte vectors).

**And the fused dispatch is slower anyway.** A standalone LayerNorm with
BERT's body, built both ways, on the A76s at 4 workers [measured], median of
10, two runs each:

| build | wall | CPU time |
|---|---|---|
| two dispatches (default) | **0.175, 0.176 ms** | 0.47 ms |
| one dispatch (aggressive fusion) | 0.200, 0.201 ms | 0.62 ms |

IREE's fused dispatch costs a third more CPU time than the two it replaces:
the f32 round trip it saves is cheaper than what the fused codegen adds. So
"one dispatch" is not the lever it was assumed to be.

**What would still work, and why it is not done.** A single pass that
computes the sum and the sum of squares together, `var = E[x^2] - mean^2`,
is one reduction and one elementwise consumer. IREE fuses that shape by
default. It changes the numerics, though: f32 cancellation in
`E[x^2] - mean^2`, and not bit-exact against ORT's two-pass LayerNorm. It
would have to be gated against f32 and ORT like lever 5, for a ceiling
below the 1 ms estimate. It is not worth that.

Reproducing: `ln.mlir` (this section's body) compiled with and without
`--iree-dispatch-creation-enable-aggressive-fusion=true`, then
`iree-benchmark-module --device=local-task --task_topology_cpu_ids=4,5,6,7`.

## Lever 2b, measured (2026-11-30)

**Result.** QDQ BERT 128 goes **48.0 -> 40.0 ms**. Symbolic 1:512 goes
62.4 -> 45.8 ms at 128 and 239 -> 190 ms at 384. FFN up now writes GELU's
int8 codes from its own DPU pass, and FFN down reads them in place. The fair
CPU arm is unchanged (67.9 ms, the same module bytes), so the lead is
**1.70x**. The projection was -5 to -6 ms. The rest came from dropping FFN
up's compaction and FFN down's input pack, and from FFN down reading a cube
(below).

**What was built.** Three commits, in the order of the plan in "Lever 2b,
step one, measured".
- **HAL.** `rocket_core::conv::Activation::Lut(LutEpilogue)` carries the
  function (GELU) and two real scales. `LutEpilogue::try_program` derives
  the rest, so equal epilogues build equal programs:
  - the domain is `[-edge, edge]`, where `edge = 1.02 * max((127 - zp) *
    s_out, 4.0)`. That is the largest output the int8 range holds; past it
    the output saturates whatever GELU does. The floor of 4.0 keeps the flat
    underflow clamp at GELU's tail;
  - two 513-entry Q15 banks of `GELU(x) / (1.001 * edge)`;
  - a BN multiplier `input_scale * 16384 / edge` and an OUT_CVT multiplier
    `ceiling / (32768 * s_out)`.
  
  `conv_2d_tile` writes BN-mul, EW-LUT and the table block where the plain
  program has twelve zeroed LUT writes. rocket-core has its own f64 `erf`.
- **Schema and driver.** `Conv2DDef.lut_function` (`LutFunction`: NONE,
  GELU) and `lut_input_scale` are appended. `Conv2DQuantParam.
  LUT_INPUT_SCALE` (3) makes the input scale a push constant. With a
  function set, `output_scale` is the function's real output scale. The
  driver builds `Activation::Lut` in `resolve_shape`. It admits the epilogue
  only on the requantized matmul line: a dense, unpadded, stride-1 1x1 of
  input height 1, with no residual epilogue and groups 1.
- **Compiler.** `FoldGeluEpilogue` sits in `rocket-fuse-qdq-conv`'s first
  greedy run, beside lever 5's `FoldProjectionBias`; the two share
  `matchProjectionBias` and `emitGridBias`. It rewrites `Q2(GELU(DQ1(Q1(x @
  W)) + b))` to `Q2(GELU(x @ W + DQ(round(b / (sx * sw[c])))))`.
  `FuseQdqMatmul` then peels the GELU (`matchGeluChain`: the exported `Div,
  Erf, Add, Mul, Mul`, constants checked). It emits the requantization with
  GELU between the scale and the rounding (`emitGeluRequantTail`), and
  `@match_dynamic_conv2d_int8_requant_gelu` claims that into
  `@rocket_dynamic_int8_requant_gelu_executable`.
  
  Offload-only, like lever 5: under `rocket.no_npu` the chain keeps its
  Q1/DQ1 codes, and lever 2's table takes it as before. Lever 2's pass
  never sees the folded form, because its GELU input is the i32
  accumulator.

**One departure from the plan: the table is built at run time.** The plan
had `Conv2DDef` carry the 1026 entries, computed at compile time. But the
requantized executable is shared by every layer, and the scales are push
constants. A compile-time table would need one executable clone per layer.
The table is a pure function of the function, the two scales and the output
zero point. So the definition carries the function and the input scale, and
the driver builds the table once per site; the plan memo (lever 6) keys it
on the push constants.

**Hardware** [measured], `iree-rocket-hal/tests/conv_lut_epilogue_hw.rs`,
the production builder with no patching:

| test | result |
|---|---|
| every int8 code through each of BERT's 12 FFN-up/GELU quantizations | 9 of 3072 differ from lever 2's CPU table, each by one code, each within **0.0075** of a rounding boundary |
| FFN up on the row-major `M x 1` path, 128/77/384 x 768 -> 3072 and 1 x 768 -> 768, per-channel lanes and per-tensor | cube, rm out and rm in+out **byte-identical**; at most one code from an f64 reference (0.3-0.4% of outputs) |
| the same jobs with the tables stripped from every task but the first | **0 differ**: the table survives from one task to the next within a job |

Every task still carries the table: FFN up at 128 is one task, and at 384
two.

**Chaining (step 4)** [measured]. rocket-assign-layout now packs 12
NPU->NPU edges, where the 48.0 ms module had none: FFN up -> FFN down. At
run time every FFN-up dense write is skipped ("every reader chained"). The
`ROCKET_PROFILE` phases per inference, base -> 2b:

| | base | 2b |
|---|---|---|
| submissions (`execute`) | 48 | **36** |
| `outside` (CPU between NPU work) | 22.4 ms | **16.1 ms** |
| `wait.npu` | 21.7 ms | 20.6 ms |
| `pack.input` | 1.87 ms | 1.52 ms |
| `compact` | 1.22 ms | 0.72 ms |
| FFN up NPU (12 calls) | 5.49 ms, rm in+out | 5.24 ms, cube out |
| FFN down NPU (12 calls) | 7.53 ms, rm in+out | **6.67 ms**, cube in, rm out |

`outside` falls by the GELU dispatch. FFN down's NPU time falls 0.86 ms
because reading a cube is cheaper than lever 3's in-place row-major read.
The LUT itself costs FFN up nothing measurable.

**End to end** [measured], orangepi, 600 MHz, governor `performance`,
`--task_topology_cpu_ids=4,5,6,7`, interleaved medians, idle board before
each run:

| arm | base | 2b |
|---|---|---|
| static 128 (4 x 10), new runtime | 47.9, 47.9, 47.8, 48.0 | **39.9, 40.1, 40.0, 39.7** |
| static 128 base on the old runtime | 48.4, 48.2, 48.1, 48.3 | |
| symbolic 1:512 at 128 (3 x 10) | 62.1, 62.5, 62.6 | **45.6, 45.7, 46.0** |
| symbolic at 384 (3 x 5) | 238, 239, 241 | **190, 190, 190** |

**Why symbolic gains more.** Lever 2's GELU table never applied to the
symbolic import: `rocket-tabulate-int8-elementwise` replaced 12 chains in
the static build and none in `bq_r512`. The symbolic CPU GELU therefore
evaluated `erf` per element. 2b removes it from the NPU arm. A symbolic
`--no-offload` build still computes `erf`, which is a follow-up.

**Accuracy** [measured], cos over the `last_hidden_state`:

| arm | vs f32 base -> 2b | vs ORT-QDQ base -> 2b |
|---|---|---|
| static 128, full mask | 0.98051 -> **0.98230** | 0.98949 -> 0.98857 |
| static 128, partial mask (100) | 0.98596 -> **0.98615** | 0.98939 -> **0.99027** |
| symbolic 128, full mask | 0.98013 -> **0.98223** | 0.98969 -> 0.98861 |
| symbolic 128, partial mask | 0.98597 -> 0.98593 | 0.98942 -> **0.99024** |
| symbolic 384, full mask | 0.62624 -> **0.63319** | 0.96418 -> 0.95499 |

Against f32 it rises or holds on every row. Against ORT-QDQ it is within
0.001 at 128, the same size of move as lever 5's. Outputs are identical over
three in-process calls, and the new runtime gives the base module's output
byte for byte.

**384 needs care.**
- **There is an f32 reference at 384.** An earlier note said
  `ref/f32.384.npy` was not the QDQ model's source. It is: the QDQ model with
  every activation Q/DQ pair bypassed agrees with it at cos **0.99925** (as
  at 128, 0.99915).
- **No quantized arm is accurate at 384.** The model was calibrated at 128,
  and at 384 every quantized arm is about 0.63 from float: ORT's own QDQ run
  (0.611), the base (0.626) and 2b (0.633).
- **The ORT-QDQ drop is the removed rounding, not the LUT.** The same fold
  with the GELU left on the CPU in exact f32 (the matcher removed from the
  spec) is 0.9494 against ORT-QDQ, below the LUT's 0.9550. At 384 the
  output moves by about 0.01 cos for any change in rounding. Against float,
  2b is the closest of the three.

**Other models.** These build to the same bytes apart from the build
record's hashes: QDQ ResNet50 and MobileNetV2 per-channel, ResNet50 and
MobileNetV2 int8, BERT f32, ViT-B/16, BLIP, and QDQ BERT `--no-offload
--int8-data-tiling all`. That leaves 8 bytes, the zip CRC of the member
that holds the hashes. Lit 87/87.

**Reproducing.**
- Compiler: the relink recipe of the earlier sections (B = the
  runtime-symbolic-shapes-survey scratch build, patches 0003/0005 swapped
  in), with this branch as W.
- Board: `orangepi:~/p14-2b/` holds `bert.{base,g}.vmfb`,
  `bqsym.{base,g,cpugelu}.vmfb`. `~/p14-lever4/rt/g2b` is the new runtime;
  `ab5.sh` is `ab4.sh` with a runtime per arm, and `g2.sh` is the
  three-call gate.
- The float-activation reference: bypass every activation
  `QuantizeLinear -> DequantizeLinear` pair of `bert_qdq_dyn.onnx` and run it
  under ORT 1.29.
