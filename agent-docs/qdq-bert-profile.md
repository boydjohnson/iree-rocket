# QDQ BERT-base at 128: where the 90 ms goes, and the next levers

Written 2026-11-28 against `main` at `4bbc35b` (#154, the requantized 1x1
ceiling raised to 3072). This is a profile and a ranked lever list. Nothing
here changes the compiler or the driver.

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

**The NPU build is 7.5x faster than its like-for-like `--no-offload` arm**
(676 / 90.1). Against an a76-tuned CPU arm it is 7.2x.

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

**Against `--no-offload`.** 676 ms against 90.1 ms is 7.5x. It is 7.2x
against the `cortex-a76` CPU arm (650 ms). The NPU arm is within 0.012
cosine of the CPU arm (0.9878).

## Ranked levers

| # | lever | est. ms | basis | cost / risk |
|---|---|---|---|---|
| 1 | Attention matmuls on IREE's data-tiled int8 ukernel (`+dotprod`) | **-11 to -13** | 3.9x standalone [measured] on 18.4 ms | Find why data tiling does not fire in this module [hypothesis: the multi-device module, or the generalized form the batch-matmul fold leaves]; ship `cortex-a76` or `+dotprod` |
| 2 | GELU as an int8 lookup table (CPU) | -9 to -10 | LUT dispatch 0.195 vs 1.04 ms per call [measured] | **Done, per-channel table: -8.9 ms measured** (see "Lever 2, measured" below) |
| 2b | ...or GELU in the FFN-up epilogue on the NPU (DPU LUT) | -16 to -18 | 12.5 + FFN-up `compact` 3.2 + FFN-down `pack.input` 3.0 + 12 crossings [projection] | The int8 requant-path LUT is uncharacterized [hypothesis]. Needs the bias fold and int8 NPU->NPU chaining. |
| 3 | Row-major int8 output and input on the requant `M x 1` path, as the fp16 matmul already has | **-8 to -10** | `compact` 7.6 -> ~0, `pack.input` 6.8 -> ~3 (BLIP's in-situ result) [projection] | **Done: -9.0 ms measured, bit-identical** (see "Lever 3, measured" below) |
| 3a | ...or, first and cheaper, fixed-size 16-byte atom copies in pack/compact | -3 to -5 | 7.9 of the 11.4 CPU-ms in pack/compact is the out-of-line `memcpy` [measured]; halved per the loop-benchmark rule | **Done: -3.3 to -4.2 ms measured, bit-identical** (see "Lever 3a, measured" below) |
| 4 | Softmax with an int8 exp table: `exp(s·(q - rowmax))` from 256 entries, mask as a select | -3 to -4 | 20 cycles per element today [measured] -> ~8 [projection] | A spec or pass rewrite; the numerics are table-exact |
| 5 | Fold the Q/K/V bias into the NPU requant; the head split becomes layout only | -3 to -3.5 | 36 dispatches, 3.5 ms [measured] | One rounding fewer, so the cosine gate applies |
| 6 | Cache the constant bias pack and the per-site record | -3 to -4 | `pack.bias` 2.0 + `record` 2.8 [measured] | Driver; COMPILER_ROADMAP §4 |
| 7 | One dispatch per LayerNorm instead of two | ~-1 | | IREE dispatch formation |

**Measured non-levers:**
- **`ROCKET_NPU_CORES=3`** is +9 ms (99.2 vs 90.1 ms), bit-identical.
  `stage` adds 16 ms per inference while `wait.npu` falls only 2.6 ms, and
  jobs overlap 4% of the time. Every dispatch here is serial, so the fan-out
  buys nothing.
- **`cortex-a76` alone** is -2.6 ms (3%), bit-identical. It is cheap but
  small, and it is a prerequisite of lever 1.
- **Int8 attention on the NPU** loses, per "The questions" above.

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
needs an IREE-side investigation first.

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

