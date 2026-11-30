# Issues

What is still open, ranked. Closed issues, with their measurements and
narratives, are in [agent-docs/issues-resolved.md](agent-docs/issues-resolved.md);
the **Closed issues** index below says where each ID went, so a citation of
"ISSUES.md C15" in code or another doc still resolves.

Findings here started as a review of this repo against
[`rockchip-npu-notes`](../rockchip-npu-notes) (read at commit `fbedbfc`), plus
live state read off `planck` on 2026-09-03, and have been extended by every
survey and profile since. Those notes are independent reverse-engineering of
the same silicon through the same mainline `rocket` driver, from a different
stack. Where they and this repo agree, the agreement is worth something because
the two derivations are independent; where they disagree, one is wrong.

Every claim is tagged with how it was established: **[verified]** = checked in
this tree or on the board; **[notes]** = asserted by rockchip-npu-notes with
its own HW evidence, not re-measured here; **[hypothesis]** = inference;
**[measured]** = taken on the board for a named note in `agent-docs/`.

Severity: **S1** wrong results reach a user, **S2** wrong results reach a
developer or a measurement, **S3** performance, **S4** hygiene.

Related files: [LIMITS.md](LIMITS.md) is the complement (what the stack is
measured to do, and which layer enforces each bound); [ROADMAP.md](ROADMAP.md)
is which MLIR operations the hardware could run but no compiled model reaches
yet.

Reordered and re-ranked 2026-11-29 at main `7f8fbc6`; C11 (it did not
reproduce), C14 (root-caused, fixed at import), C18 (not a defect: fp16
noise at one element), P10 (superseded by the softmax deferral), P12
(Conv1d on the NPU) and P15 (Gather as Slice at import) closed the same day and the ranks below were
renumbered. The old "Suggested order" (last revised 2026-11-25) is kept in the
archive, because its history of overturned verdicts is the context for several
entries below.

**Denominator warning.** The NPU has run at 600 MHz, not 200, since 2026-09-09.
Any board number in an open entry taken before that date has an inflated
`wait.npu` and an understated host share. Entries say when they were measured.

---

## Open issues, ranked

Ranked by value over cost and by how certain the next step is, not by
severity alone. "Next step" is the first thing to do, not the whole fix.

| # | ID | Sev | What | Next step |
|---|---|---|---|---|
| 1 | [P11](#p11-s3--matmuls-past-the-4096-m-and-n-ceilings-stay-on-the-cpu-segformer-and-every-llm-head) | S3 | Matmul M or N past 4096 stays on the CPU: SegFormer, and the LM head of every LLM | M answered (policy; plans and gates exact to 16384, but SegFormer is slower offloaded, so admission stays 4096). N split into 4096-channel jobs; at more than one context every matmul of 1 MiB+ is also split one slice run per core, and the slices fan out with per-core resident weights (2026-11-30), exact; at `ROCKET_NPU_CORES=3 ROCKET_PLACEMENT=home` Qwen3 decode 147 -> 88 ms, prefill 703 -> 604, BLIP 739 -> 681. Next: decide the N>1 placement default (re-measure ViT, MobileNetV2, QDQ BERT) |
| 2 | [P13](#p13-s3--smollm2-360m-prefill-is-slower-on-the-npu-193-s-than-qwen3-06b-132-s-despite-40-fewer-parameters) | S3 | SmolLM2 prefill 1.93 s vs Qwen3 1.32 s, unexplained | Answered 2026-11-29: the `lm_head` on the CPU was 1.39 s of it; offloaded (P11) SmolLM2 is 376 ms at N = 1, half of Qwen3's 697. Close, or keep for eager attention / `slow_memcpy` |
| 3 | [P14](#p14-s3--qdq-bert-levers-still-open-about-3-4-ms-each-of-534) | S3 | QDQ BERT levers 2b, 4, 5, 7 | Lever 6 done 2026-11-30 (55.5 -> 53.4 ms, bit-exact on 7 models). Next: lever 4 or 5 (3-4 ms each); 2b is the large, uncertain one |
| 4 | [P3](#p3-s3--whole-bo-cache-sync--pages-not-bytes-the-regcmd-and-constant-buffer-halves-are-resolved-output-and-replica-syncs-remain) | S3 | Remaining whole-BO syncs | Needs an offset/length in `PREP_BO`/`FINI_BO`; none is a large share of any model |
| 5 | [P4](#p4-s3--the-cbuf-reuse-bits-work-and-buy-nothing-as-tiled-today-the-cost-they-were-meant-to-cut-is-streamed-weights-re-fetched-once-per-output-row) | S3 | Grouped-Cout tiling: ~8% on Wide ResNet50 only | Only if a model with 7+ row tiles at 3x3 `Cin` 512+ matters |
| 6 | [P1](#p1-s3--one-fd-is-one-scheduler-entity-is-one-core) | S3 | Kernel-side placement (M3); `ROCKET_NPU_CORES=3` is +9 ms on BERT | None until a model's dispatches are long enough to fan out |
| 7 | [D1](#d1-s4--the-fc-lowering-here-and-in-the-notes-use-opposite-geometries-and-this-one-may-be-better), [D2](#d2-s4--the-int8-cbuf-bank-slack-was-found-twice-from-two-directions) | S4 | Two geometries and two bank-slack rules to reconcile | Paper exercises; D1 is 12 ViT sites |
| 8 | [C7](#c7-s2--several-instruments-the-memories-describe-as-shipped-do-not-exist), [C6](#c6-s4--dpu_bs_ow_op-ships-as-zero-including-depthwise-where-mesa-sets-0x80) | S2, S4 | Lost diagnostics; a recorded register divergence | Bookkeeping: amend the memories (C7); C6 says nothing waits on it |

**What the ranking assumes.** The offload now beats a fair `--no-offload` arm
on every surveyed model, so a new offload's bar is "does this op do more work
than its dispatch costs", not a rule about site counts (the old P8 law, kept
in the archive: the cost is flat per dispatch and parallelises). Coverage
gaps that leave big ops on the CPU (P11; P12 was the other, closed
2026-11-29) rank above the last few percent
on a model that already offloads.

---

## Closed issues

Each of these is in [agent-docs/issues-resolved.md](agent-docs/issues-resolved.md);
search that file for the ID. Their IDs stay stable so citations elsewhere keep
working, and a citation of "ISSUES.md Resolved" or "ISSUES.md Suggested order"
means the same-named section of that file.

| ID | Sev | Outcome | Closed |
|---|---|---|---|
| C1 | S1 | There is no coefficient-per-channel limit at any kernel size; the apparent cap was a layout bug, and the retraction is recorded | 2026-09-03 |
| C2 | S2 | Measured the opposite of the proposal: RK3588 rounds half *away from zero*, so the oracle was right | 2026-09-07 |
| C3 | S1 | A watchdog-killed NPU job read as a shape result; hung-job guard rebuilt | 2026-09-03 |
| C4 | S3 | Multi-task jobs work, and the driver uses them | 2026-11-23 |
| C5 | S2 | Neither LUT quirk reaches this stack; the one real defect was a doc comment | 2026-09-06 |
| C8 | S1 | An int8 dispatch hung the next fp16 one: `brdma_data_use` left set on the accumulator path | 2026-09-05 |
| C9 | S2 | Kernel size above 3x3: the `Cin` cliff was a starved grant | 2026-09-07 |
| C10 | S2 | A wide input row returned silently wrong data and the planner never split it (11-bit CBUF slab base) | 2026-09-05 |
| C11 | S2 | VGG int8 "aborting under a benchmark loop" does not reproduce: 1,984 clean iterations, 0 hung jobs, 89 ms/iteration steady state; it was C17 | 2026-11-29 |
| C12 | S1 | The "11/1 silent-zero" 3x3 hazard was a watchdog-killed job on a planner that no longer exists | 2026-09-08 |
| C13 | S1 | A dispatch read another's output before it was written; chained dispatches packed early | 2026-09-08 |
| C14 | S2 | The fp16-converter ViT was not computable in f16 as written (decomposed LayerNorm overflows); ORT only ran it in f32. LayerNorm widened to f32 at import: 0.0098 vs f32, top-1 767 | 2026-11-29 |
| C15 | S3 | Attention offloads correctly and is **slower** on every arm measured; implemented, off by default | see entry |
| C16 | S2 | A pooling program with an unread trailing row poisoned the core | 2026-11-23 |
| C17 | S1 | Dense (`Cin <= 4`) feature DMA reads past its input; the int8 stem hang | 2026-11-23 |
| C18 | S2 | Whisper-tiny's CPU arm was not less accurate: every fp16 arm's max\|err\| is one ill-conditioned element (token 534) whose error moves 0.015-0.57 when the input moves by one f16 ulp; mean error is the same in every arm and the f32 import is exact | 2026-11-29 |
| P2 | S3 | Cross-op chaining proven for fp16; ResNet50 169 -> 114 ms bit-identically | 2026-09-08 |
| P5 | S3 | A pool submit does not cost 507 ms on this board | 2026-09-04 |
| P6 | S3 | Constant-weight repacking (30% of MobileNetV2 fp16) closed itself | 2026-09-07 |
| P7 | S2 | Depthwise: demote on by default, pads fold; MobileNetV2 10.0 ms, 3.1x faster than `--no-offload` | 2026-11-25 |
| P8 | S2 | The offload's cost is a flat per-dispatch tax that parallelises. Mechanism stands; the "offload loses" verdict was starved-core int8 and is superseded | 2026-11-25 |
| P9 | S2 | Every IREE transient was a fresh GEM object; reuse made R50 int8 1.46x faster | 2026-11-23 |
| P10 | S3 | The CPU softmax tile lever was superseded by the softmax deferral (#130/#134): no `linalg.softmax` is left in any surveyed attention but BLIP's 16-token text one, and the best bit-identical tile on the new dispatches is ~3 ms per BLIP. `def2` (blip-attention-cpu-ops.md D1) is the remaining lever | 2026-11-29 |
| P12 | S3 | `Conv1d` lowers through the H = 1 2-D path: Whisper-tiny's stem convs on the NPU, bit-exact, 625 -> 592 ms; the placement report names every contraction that was never a candidate. Kernels above 3 at stride > 1 (wav2vec2) still need admission work | 2026-11-29 |
| P15 | S3 | A constant-index `Gather` compiled to a per-element gather dividing by a runtime N; written as `Slice` + `Squeeze` at import (#199). Symbolic BLIP 384 791-799 -> 737-748 ms against static's 723, bit-exact; static models flat, ViT-L ~1% slower | 2026-11-29 |
| M1, M3 | S2, S3 | Applied, measured not to bind | 2026-09-03 |
| M2 | S3 | The NPU ran at 200 MHz; it runs at 600 (a driver patch that was already built) | 2026-09-09 |
| M4 | S2 | Every NPU-vs-CPU number before 2026-09-04 used the wrong CPU baseline (NCHW) | 2026-09-05 |

The 2026-11-23/24 feature entries (int8 chaining, int8 stem, max pool and
residual add, grouped and patchify convolutions, depthwise demotion and pad
fold, the quiescence dwell, row-major matmul operands, MobileNetV2's residual
adds) are in the same file, under **Resolved**.

---

## C6 (S4) — `DPU_BS_OW_OP` ships as zero, including depthwise, where Mesa sets `0x80`

When this was filed the register was pushed as `zero::<DpuBsOwOp>()`,
unconditionally. It now comes from `bs_ow_op_value` (`iree-rocket-hal/src/rocket/conv.rs`),
which still returns 0 by default -- this crate feeds the CPEND operand from
BRDMA (`ow_src = 1`), so the register field is not the operand -- but takes
`ROCKET_BS_OW_OP=<value>`, or `ROCKET_CPEND=mesa` for Mesa's
`0x80 - weight_zero_point` together with `ow_src = 0` (62056c1, #21).

`depthwise-conv.md` [notes, source-confirmed against Mesa `rkt_regcmd.c` and
HW-swept] lists it as one of six fields that must differ for depthwise:

> **`bs_ow_op = 0x80 − weight_zero_point`** (`DPU_BS_OW_OP`, so `128` for
> symmetric/zero-zp fp16 weights). ... the validated direct fp16 path bypasses
> BS and leaves it `0`, but the depthwise job needs the `128`.

This repo's fp16 depthwise is board-validated exact (`fp16-depthwise-exact-coverage`),
so this is a **recorded divergence, not a known defect** — the two derivations
came from different sources (RKNN captures here, Mesa there) and this one has HW
backing. `ROCKET_CPEND=mesa` is the switch that tests one against the other,
and the `cpend_from_configuration` doc comment records the 2026-09-05 board
run: Mesa's wiring passes the int8 and depthwise int8 gates and depthwise fp16
with or without `od_bypass` cleared, and fails only affine int8, where a
per-channel weight zero point needs five operands and the register holds one.
So both wirings are exact where Mesa's applies, and this crate's is the more
general one.

What kept this on the list is gone: it was one of the last un-reconciled
register deltas on the depthwise path while `fp16-depthwise-int8-mix-corrupts`
was open, and that bug was resolved as C8 (see **Closed issues**): `brdma_data_use`
left set on the int32-accumulator path, not anything on the depthwise
program. The same holds for the companion
divergence in the same register, `od_bypass = 1` for fp16 where Mesa sets 0
for depthwise. Kept as a record of the divergence and the knob that measures
it; nothing here is waiting on work.

---

## C7 (S2) — several instruments the memories describe as shipped do not exist

`grep -r` over `.rs`/`.sh`/`.py`, excluding `target/` [verified]. Present:
`ROCKET_PROBE_ONLY`, `ROCKET_PROBE_RESUME_AT`, `run_hardware_case_matrix`,
`ROCKET_DUMP_PRECISION`, `accumulator_written_lanes_probe`,
`accumulator_written_region_map`, `accumulator_per_channel_threshold_probe`.
(`MAX_ACCUMULATOR_COEFFICIENT_BYTES_PER_CHANNEL` was on this list; it has
since been removed with the coefficient limit C1 retracted. The stale doc
link in `iree-rocket-hal/src/rocket/conv.rs` that still named it is gone too
-- re-checked 2026-11-27, this file is the only remaining mention.)

Also present, and I initially got this wrong: **`ROCKET_PAD_INPUT` / `_WEIGHTS` /
`_BIAS` and `ROCKET_POISON_*` do exist.** They are built with
`format!("ROCKET_PAD_{which}")` (`conv2d_oracle_hw.rs`, ~:93), so a literal grep
for the full name finds nothing. Corrected after using them during the C1 work.
Worth remembering as a search hazard in this file generally.

Named in a memory as built, and absent when this was filed -- two rows have
since been built ("yes"), the rest are still absent:

| named in a memory as built | actually in tree |
|---|---|
| `accumulator_truncation_anatomy` | no |
| `ROCKET_ANATOMY_SHAPES` / `_REPEATS` / `_PRECISION` / `_BANKS` / `_CANARY` | no |
| `ROCKET_TILE_LIMIT` | no |
| `ROCKET_PAD_OUTPUT` | yes, added during C1 |
| `ROCKET_IOVA_LEDGER` | no |
| `DISPATCH_TIMEOUT_FLOOR`, `HUNG_JOB_DISPATCH_FLOOR` | yes, rebuilt in 0dbbaae ("Tell a watchdog-killed NPU job apart from a shape result"): `iree-rocket-hal/tests/support/dispatch.rs` and `rocket-hal-driver/src/device.rs` |
| `tools/npu_hang_survey.sh` | no |

Re-checked 2026-11-23 with the same `grep`: the rows marked "no" are still
absent.

The measurements those tools produced are recorded in detail and are probably
sound — the C1 work reproduced the `accumulator-per-channel-coefficient-limit`
numbers exactly (6144 + 512 written bytes at `@0` and `@229376`, 63884
mismatches), which is good evidence the vanished harness was faithful. The tools
themselves were built in a working tree that was never committed. The cost is
that the memories instruct a future session to reproduce findings with
instruments that are not there. The one that mattered most, C3's hung-job
guard in production, has since been rebuilt, so what is still missing is
diagnostics only.

Either recommit them or amend the memories to say they were lost. I have amended
the memories that made load-bearing claims.

---

## P1 (S3) — one fd is one scheduler entity is one core

`rocket-hal-driver` opens `/dev/accel/accel0` exactly once
(`DEVICE_PATH` in `device.rs`'s `create`; since M2 below, context 0 is that
fd and contexts 1..N are fresh opens) [verified], and `iree-rocket-hal`'s `submit_jobs` documents
the intent as:

> N *jobs* are independent work items the kernel scheduler can place on
> different cores -- that is the only lever userspace has

`perf/iova-and-multicore.md` §"Multicore: N fds for N cores, not a core-mask"
[notes] says that specific thing does not work, and says it was measured as the
first attempt:

> The driver creates **one `drm_sched` per core** but **one scheduling *entity*
> per fd**, and a DRM entity pins to one core while it has queued work. ... So
> **one fd with many jobs serializes onto a single core.** A first probe that
> submitted N jobs in one submit on one fd scaled 1.00 / 1.99 / 3.07x: it did
> *not* spread across cores (that 3.07 was an artifact of job batching, not
> multicore).
>
> **Driving N threads, each with its own fd/entity**, makes the kernel dispatch
> across all 3 cores: measured **39.5 -> 84.3 -> 116.1 -> 120.9 jobs/s** at
> 1/2/3/4 threads.

So the doc comment on `submit_jobs` is wrong about the mechanism, and the
`submit_jobs` entry point cannot deliver multicore however it is called. The
lever is N file descriptors, one per worker thread.

The notes add two constraints worth designing against: multicore only helps a
**multi-tile** conv (a single-CBUF-pass conv is one job on one core), and it is
**mutually exclusive with P2** — a cube must be one contiguous BO on one fd, so
a cube-chained sequence is inherently single-fd. Pick per shape.

Also worth knowing while you are there: each fd carries its own independent 4 GB
IOVA window, so N fds also multiply addressable device memory.

**Progress 2026-09-07** (`rocket-hal-driver/MULTICORE.md` §9-§11). The
hardware term is measured: N opens scale 1 / 2.0 / 3.0x on three cores for
both a conv and a matmul, and the fc host phases pipeline to 4.0x. The driver
now has the N-context worker pool (`ROCKET_NPU_CORES`), placement per command
buffer, the copy hop for the four direct-binding sites, a per-context weight
cache and a device-global time-based depthwise dwell -- bit-exact at any N,
gated on four models and the three e2e gates. It buys nothing yet: IREE
orders command buffers on one device timeline and the two-device
partitioning gives this device one dispatch per command buffer, so `overlap`
is 0.0 % on ViT at N=3. Dispatch-level placement is therefore not the lever
on these programs; the notes' "multicore only helps a multi-tile conv" above
is exactly right, and the remaining work was M2, splitting one dispatch's
CBUF tiles across contexts.

**M2 landed the same day** (`MULTICORE.md` §12, 2026-09-07): a multi-tile
conv or matmul fans its tiles out over sibling contexts (`ROCKET_FANOUT`, on
whenever N > 1), bit-exact, with ViT 1.22x faster at four CPU cores and 1.34x
at eight at `ROCKET_NPU_CORES=3`. The default stays N=1, because
MobileNetV2's sub-millisecond dispatches gain only noise. (This M2 is
`MULTICORE.md`'s, not this file's 200 MHz-clock M2; see the naming hazard
under "Suggested order" in the archive.) The `submit_jobs` doc comment that said jobs spread
across cores was corrected 2026-11-27: it now says jobs on one fd serialize
and the lever is N fds. What is still open under P1 is kernel-side placement
(M3, `MULTICORE.md` §7).

---

## P3 (S3) — whole-BO cache sync: ∝ pages, not bytes (the regcmd and constant-buffer halves are resolved; output and replica syncs remain)

`perf/bo-sync-cost.md` [notes]:

> Both walk the BO's **entire** scatter-gather list and do per-page cache
> maintenance. There is **no offset/length** in the uAPI, so you always sync the
> whole BO, even if the NPU only touched a small live sub-region. So the sync
> cost is **∝ the allocated BO size (page count)**, *not* ∝ the bytes actually
> used.

They measured an oversized, repeatedly-synced output BO at ~20% of wall, and
right-sizing it at +11%.

In `device.rs`'s `queue_execute` [verified] the dispatch loop was, per tile
(until C4; see below): `submit(...)` then `for out_handle in job.out_bo_handles { prep_bo(...) }`. So an
N-tile dispatch syncs **the whole output BO N times**, even though each tile
writes a disjoint slice of it. The repo's own comment notes that IREE packs
multiple bindings into one combined transient buffer — which makes the synced BO
potentially much larger than the dispatch's own output, and the notes' cost model
says the sync bills the whole thing.

Separately, the same loop does a fresh `OwnedBuffer::new` (CREATE_BO + mmap,
rounded up to 4096) plus a `fini_bo` for **each tile's regcmd**, on every
dispatch, on every inference (also `queue_execute`; now a
`scratch_pool::ScratchBuffer`, see the progress note below). `regcmd-task-model.md` [notes]
recommends the opposite: cache the full regcmd per
`(tile geometry, precision, accumulate)` and patch only the address fields,
since the program is self-contained and address-only-different between tiles.

Both are cheap to fix and both compound with M3 (each tile is also an IRQ round
trip on a little core).

**Progress 2026-09-07** (`rocket-hal-driver/MULTICORE.md` §12). The second
half is gone: `rocket-hal-driver/src/scratch_pool.rs` keeps every
driver-private GEM buffer -- regcmd, input, bias, output, and the multicore
replicas -- on a free list keyed on (file, size class), so a dispatch no
longer pays `CREATE_BO` + `mmap` + first-touch faults per tile. Worth ViT
1203 -> ~1050 ms, MobileNetV2 requant 290 -> 255, MobileNetV2 fp16 166 ->
146 at one context, which makes it the largest single win of the multicore
series. Also, every task of a dispatch is now submitted before any is waited
for, so the per-tile `PREP_BO` no longer idles the core between tiles. The
first half -- the whole-BO cache sync, ∝ pages not bytes -- stands, and is
now the dominant cost of a fanned-out replica (`stage` 0.47 ms per ViT
dispatch is mostly `fini_bo` over a 512 KiB input replica).

**The constant-buffer half is resolved (2026-11-23, see Resolved).** It had
grown to 41% of ResNet50's wall once COMPILER_ROADMAP 6.3 bound packed
weights straight out of IREE's combined constant buffer. A buffer IREE
declares `SHARING_IMMUTABLE` is now synced once per write
(`buffer::constant_sync_due`) instead of on every dispatch.

**What is left is not constant.** Three syncs still walk a whole BO per
dispatch, and each is needed as it stands:

- the output `PREP_BO`, now once per job rather than per tile since C4, over
  a scratch BO the pool already right-sizes by size class -- the ~5% fixed
  cost `c` inside `wait.npu` that the 2026-09-09 sizing measured;
- a fanned-out replica's staged input, rewritten by the host every dispatch
  (`MULTICORE.md` §12: most of the 0.47 ms per fanned-out ViT dispatch);
- a directly bound *activation*, which a CPU dispatch may have written
  through `local-task`'s persistent mapping, invisible to `generation`.

The first two would shrink with an offset/length on `PREP_BO`/`FINI_BO`
(open question 2.4); none of them is a large share of any measured model.

---

## P4 (S3) — the CBUF reuse bits work and buy nothing as tiled today; the cost they were meant to cut is streamed weights, re-fetched once per output row

`conv.rs` sets only `weight_bank` and `data_bank` on `CNA_CBUF_CON0`; the
`.weight_reuse()` and `.data_reuse()` builders exist and nothing calls them.
`encodings/cbuf-reuse.md` [notes] measured `DATA_REUSE` at +7% in-model on
Gemma prefill under the vendor driver, and 29/120 plausible-looking
corruptions when the job did not hold the core.

**Measured 2026-11-23** on `planck` re-flashed to 7.3.5 (`ssh orangepi`), NPU
at 200 MHz, every tile of a dispatch in one job (C4).
`conv2d_oracle_hw`'s three `hardware-characterization` probes:

- **`weight_reuse_probe`: exact, and no faster.** Wide ResNet50's
  multi-tile convolutions whose weights fit the granted banks (58x58 Cin 128
  3x3, 56x56 Cin 256 -> 512 1x1 s2, 56x56 Cin 256 -> 256 and -> 128 1x1; 6 to
  14 tiles), `WEIGHT_REUSE` on tasks 2..N, 12 ABBA rounds under `Selectors`
  and `Dense` with the phase changing every round: 0 wrong of 96 reuse-on
  dispatches and 0 of 96 off. Median dispatch moves -4.8% to +4.6%, noise.
- **`weight_reuse_honoured_probe`: the bit is real.** Tasks 2..N pointed at
  a zero-filled copy of the weights: with reuse off every one of those tiles
  is wrong (the control -- 255k to 346k mismatches); with reuse on, all three
  shapes are exact. The CNA never fetched the decoy. So resident weights are
  simply not on the critical path: the reload is hidden behind compute.
- **`DATA_REUSE` has no use here.** `ConvPlan` tiles rows and columns and
  every tile computes every output channel, so no two consecutive tasks read
  the same input.
- **`streamed_weight_dma_probe`: the real cost.** When a convolution's
  weights do not fit, the CNA streams the whole weight set *per tile*. For
  3x3 at `Cin` 512 and 1024 the streamed working set takes 9 banks, leaving
  3 for data, so every tile is **one output row**. Holding the shape and
  growing the height: 1.757 ms per tile at 30 wide `Cin` = `Cout` = 512 (4.72
  MB re-streamed, 0.066 GMAC), 7.737 ms per tile at 16 wide 1024 (18.87 MB,
  0.132 GMAC). Weight throughput is flat (2.68 / 2.44 GB/s) while the implied
  MAC rate halves, so these tiles are weight-DMA-bound.

**What that is worth.** The planner's real bank splits, at ~2.5 GB/s, put
Wide ResNet50's weight streaming at ~192 ms of its ~259 ms of NPU time per
inference (537.5 MB fetched for 133.5 MB of weights). About 170 ms of it is
four 3x3 layer kinds at 3/9 banks (30x30 Cin 512 s2, 16x16 Cin 512, 16x16 Cin
1024 s2, 9x9 Cin 1024). MobileNetV2 has nothing here (4.3 MB fetched, 4.3
unique).

**The obvious fix, measured (`cout_group_probe`): worth ~8% on Wide
ResNet50, not the 192 ms.** Split `Cout` into groups whose weights stay
resident, run every row tile of a group before the next, and set
`WEIGHT_REUSE` on tiles 2..N of each group. The probe plans a group as its own
`Cout` = G convolution and times `C/G` repeats of its programs in one job --
the grouped scheme's bus traffic, weights once and input once per group. All
exact; median of five, same board and clock:

| layer (count in Wide ResNet50) | today | grouped, reuse on | |
|---|---|---|---|
| 30x30 `Cin` 512 3x3 s2 (1), 14 tiles | 22.6 ms | 15.5 ms (G=32, 16 groups) | 1.46x |
| 16x16 `Cin` 1024 3x3 s2 (1), 7 tiles | 57.0 ms | 39.5 ms (G=16, 64 groups) | 1.44x |
| 9x9 `Cin` 1024 3x3 s1 (2), 3 tiles | 26.6 ms | 26.3 ms (G=16) | 1.01x |
| 16x16 `Cin` 512 3x3 s1 (5), 4 tiles | 7.2 ms | 9.4 ms (G=32) | 0.77x |

Grouping trades weight re-streaming for re-reading the input once per group
and multiplies the task count, and each task carries a fixed ~50-90 µs (the
completion IRQ round trip and task setup). So it pays only when a group has
many row tiles: 14 and 7 win, 3 and 4 do not. Without the bit the grouped
arm is *slower* than today (24.9 and 76.7 ms on the two winners), which
confirms the win is the reuse and not the regrouping. On Wide ResNet50 that
is two layers, ~25 ms of a ~305 ms inference at 200 MHz (plus perhaps 2-3 ms
on the unprobed 58x58 `Cin` 256 s2); ResNet50-224's streamed 3x3 layers sit
at 3-4 tiles and would not qualify. Building it means `ConvPlan` emitting
output-channel-sliced tiles (a surface offset per group), a rule that groups
only above some tile depth, and keeping each group's tiles in one job (C4
gives that). The ~192 ms of streaming is mostly the unavoidable per-row
weight pass at 3 data banks; cutting it further needs fewer, taller tiles,
which the 16-kernel working set forbids without splitting `Cin` (open
question 4.5.1).

While in that register: `FC_DATA_BANK[10:8]` is live on the conv datapath and
any non-zero value corrupts the output. This repo leaves it 0 [verified] --
correct, and worth not touching.

---

## D1 (S4) — the FC lowering here and in the notes use opposite geometries, and this one may be better

`iree-rocket-hal/src/rocket/fc.rs` maps, from a sweep of 160 RKNN-compiled ONNX
`Linear` models (666 programs) and HW-validated at M=7:

> M is the convolution width and the physical height is exactly one

`matmul-as-conv.md` maps the other way — M becomes the conv's spatial **height**,
width is 1 — and records two hard constraints that follow from it:

- **Feature height < 4 mis-computes at every dtype.** At height 1 the result is
  uncorrelated with the reference (cosine ~0.01–0.06). `M%4==0` is the real
  constraint; `M==1` only "works" because software pads it to 4.
- **The int8 CBUF bank-slack resonance fires only at `datain_width == 1`**
  (`cbuf-bank-slack.md`): int8 feature DMA over-reads by one bank and garbles the
  tail rows, and `IW>=2` shapes use a different descriptor and never resonate.

This repo's height-1/width-M mapping sidesteps **both**: its height is always 1
by construction rather than being M, and its `datain_width` is M, never 1. That
looks like a genuine advantage of the capture-derived mapping, and it is worth
feeding back to the notes — their M%4 padding may be avoidable by transposing
the mapping.

It has a cost of its own, found while closing C10: a wide row hits the CBUF's
11-bit slab base at `(K/32 - 1) * M > 2047` (M 89 at K 768), and past that the
planner splits it into column tiles — three of them for ViT-B/16's M 197 at
K 768. The notes' `1 x M` geometry has no wide row and row-tiles instead: two
tiles at the same shape here, since row capacity is 192 at 9 banks. Both
geometries are now measured exact on `planck` 2026-09-05 at M 90 and 197
(`dtype_boundary_probe` at `90x1`/`197x1` and `1x90`/`1x197`), so the choice
above M 32 is a performance question, not a correctness one, and the tall form
has fewer tiles. `whisper-encoder.md` records the notes hitting exactly this
wall with a width-on-time 1D conv and transposing to time-on-height.

The compiled path now carries a real shape: with the matcher bound raised to
2047 and ONNX's unit-batch `batch_matmul` collapsed in the spec, ViT-B/16's
twelve `197x768x768` out-projections offload as three-column plans, max|err|
0.0014 against the `--no-offload` arm and 5% faster than it (LIMITS.md,
Matmul). Whether the tall geometry would be faster still at those twelve
sites is the open half of this issue.

---

## D2 (S4) — the int8 CBUF bank slack was found twice, from two directions

`cbuf-bank-slack.md` [notes] prescribes `data_bank = min(fd_banks + 1, 11)` for
the int8 feature cube, from a `(Mtile, Ktile)` resonance with no closed form.

`Shape::data_bank_demand` (now `rocket-core/src/conv.rs`, ~:2541) [verified] arrives somewhere similar
by a different route: it bills the *rounded* `cbuf_atoms` rather than the exact
int8 channel count, with its own doc comment recording that billing the exact
count under-grants a bank at Cin 33..48, 97..112, 225..240 and every 64
thereafter, measured on RK3588 at Cin 48, 112 and 240 where the byte shortfall
predicts 3.88/3.88/0.12 lost rows and the hardware loses exactly 4, 4 and 1.

Same phenomenon, two independent derivations, both HW-backed. Reconciling them
is cheap and would either raise confidence in the CBUF planner or find a gap in
one of them — this repo's rule is width-dependent while the notes' is a flat +1,
so they must disagree somewhere.

---

## P11 (S3) — matmuls past the 4096 M and N ceilings stay on the CPU: SegFormer, and every LLM head

Found in the 2026-11-29 multimodal pilot ([survey-multimodal.md](agent-docs/survey-multimodal.md),
main `ef75796`), which is the first survey whose declined-candidate histogram is
not empty for a reason other than a matcher gap: of its 15 declined
candidates, **13 are the M ceiling and one is the N ceiling** (the other is
the 7x7 stride-4 stem, a separate limit).

| where | shape | ceiling that declines it |
|---|---|---|
| SegFormer-b0 stage 1 and decode head (13 matmuls) | M = 128 x 128 = 16384 | `MAX_ADMITTED_MATMUL_M` = 4096 (`rocket-core/src/admission.rs:508`), from the 11-bit `CNA_DATA_SIZE0.datain_width` |
| SmolLM2-360M `lm_head` | N = 49152, about 6 GMAC at M = 128 | output channels must be 1..=4096 |
| BLIP's `lm_head` | `16x30524x768` | the same N ceiling; 3.2% of BLIP's A76 cycles |
| Qwen3-0.6B `lm_head` | N = 151936 | the same N ceiling (open-questions 4.2.1) |

**What is known.** [verified] Both ceilings are admission constants; the
hardware measured clean at fp16 up to the widest extent tried at every rung
(open-questions 4.9.1). **What is not known** is whether M past 2^11 rows is a
structural limit or only the widest extent anyone has measured, which is the
rule this repo already applies: *a limit is policy until `find_structural_limits`
says otherwise.* The pilot's own reading is that a tiled-M plan
(4 x 4096) would claim the SegFormer matmuls *if* the ceiling is only the
11-bit register [hypothesis].

**What it is worth.** [measured] SegFormer-b0 leaves 13 of its 62 matmul
sites on the CPU and runs 1.39x over its CPU arm. The LM head is small in BLIP
(3.2% of A76 cycles); at M = 128, SmolLM2's is about 6 GMAC on the CPU, which
the pilot lists as one of three unisolated reasons its prefill is slower than
Qwen3's (P13). Whether the head matters for an LLM's decode step has not been
measured here.

**Answered 2026-11-29: M is policy, N is structural per job.** `find_structural_limits`
said both were policy: the planner planned `M` and `N` "ok" to 65536. That
was the planner's answer, not the hardware's. Emitting the register programs
(`iree-rocket-hal/examples/matmul_field_probe.rs`, where `Bits::new` asserts
each field's width) overflowed four fields the planner never checked:

| field | width | what overflowed it |
|---|---|---|
| `CNA_DATA_SIZE0.datain_width` | 11 bits | a one-entry tile (fp16 `K` <= 32, int8 `K` <= 64): the slab-base rule bounds tile width only at two or more entries, so 4096 x 32 planned as one 4096-wide tile. **A live bug inside today's ceiling**, reached by any `M` 2048..4096 matmul with small `K` whose output is chained (the cube writer); the row-major writer was already transposed |
| `DPU_DATA_CUBE_NOTCH_ADDR` | 13 bits | a column-tiled output row: the notch is `full width - tile width`, so a width-M row stops near 10238 pixels |
| `DPU_DATA_CUBE_CHANNEL` | 13 bits | `N` past 8192 in one job |
| `CNA_WEIGHT_SIZE2.weight_kernels` | 14 bits | `N` past 16383 |

All four are planner rules now (`rocket-core/src/conv.rs`: `MAX_DATAIN_WIDTH`,
`MAX_OUTPUT_NOTCH`, `MAX_JOB_OUTPUT_CHANNELS`). Width-M plans that already
encoded keep their plans byte for byte. A 7680-shape sweep diffed old against
new and changed only widths 2048 and 4096 at one CBUF entry per pixel, every one of
which used to overflow.

- **M.** Past the notch ceiling, `fc::Plan::try_new` plans the transposed width-1, height-M
  lowering and keeps writing the NC1HWC2 cube. That cube is the same bytes,
  so packing, chaining and compaction are unchanged, and the tiles are bands
  of rows. This is the tiled-M plan. It needed no new tile type, because the row-major
  writer already used this geometry. Measured on orangepi:
  - the HAL `onehot` read map is exact for `1 x M` at M 16384 (K 32 to 256),
    32768 and 65536; for fp16 one-entry column tiles at 2048, 3000, 4096,
    8192 and 10000 (notch 8000); and for int8 ones at 4096 (K 32, 64) and
    8192 (K 64), against an exact 2047 control. These shapes run on the
    int8 conv arm too, whose admission has no width bound;
  - with the admission constant raised to 16384 in a scratch build, the compiled
    differential (`tools/e2e_matmul_regression.py`) was bit-exact for `M`
    16384 alone, and chained 16384 x 32 -> 128 -> 32 with fan-out on and off;
  - SegFormer-b0 then offloaded 75 of 76 candidates (was 62) and its CPU
    dispatch sites fell from 196 to 191, with argmax still equal to the f32 oracle.
- **But SegFormer got slower:** 413 / 428 ms -> 483 / 496 ms on 4xA76 (two
  alternated rounds, same runtime; the CPU arm is 611 ms both ways). All 13
  matmuls have `K` or `N` = 32 (about 470 MMAC in total), and on the CPU they were fused with
  their epilogues. On the NPU they cost about 72 ms per inference (NPU time about 29 ms).
  So `MAX_ADMITTED_MATMUL_M` **stays 4096**, and its doc comment says why.
  The default build leaves SegFormer exactly as it was: 62 / 196 sites, and a vmfb that
  differs only in the embedded library hash. Raising the constant is one line,
  for a model whose rows past 4096 are compute-heavy (an LLM prefill past
  4096 tokens), and that model has to be measured.
- **Found on the way: planning a tall image was quadratic.** `Tile::split_greedy_to_capacity` scanned
  every remaining row per tile: 1.3 ms to plan M 16384 on the host, paid at
  every command-buffer record. It now starts the scan at the tallest tile that can fit
  (`max_input_rows / stride`), which gives the same plans (the sweep above) in
  under a microsecond. Tall plans inside today's ceiling get the same speedup
  (M 4096 row-major: 68 us -> 0.4 us).
- **N** is structural for one job at 8192. The LM heads (BLIP 30524,
  SmolLM2 49152, Qwen3 151936) need an output-channel split: N in column
  tiles, each with its own weight, bias and output-surface offset, which the planner does
  not do. `find_structural_limits` now says `HardwareLimit` for them rather than
  "ok". N from 4097 to 8192 is policy, but no surveyed model sits in that range.

**Done 2026-11-29: N splits into output-channel jobs, and every LM head
offloads.** `rocket_core::conv::ConvPlan` now carries `channel_slices`
(`Shape::output_channel_slices`). Past one job's limit, which is the
precision's measured 4096 rather than the 8192 field, so every job sits in an
already-gated class, dense fp16 and requantized int8 plan as balanced slices
aligned to 32 channels. Qwen3's 151936 is 37 x 4000 + 3936; BLIP's 30524 is
7 x 3840 + 3644. Each slice is planned exactly as a standalone shape of its
width, and the narrower slice must land on the same CBUF split and tile grid,
or the plan is refused. A job is (slice, spatial tile).
`ConvPlan::channel_slice_offsets` moves the job's operands:

- coefficients, by whole output blocks. The 16-kernel fp16 or 32-kernel int8
  block is outermost in the packed stream, so a slice's bytes are exactly the
  packing of its own kernels (tested against the packer at fp16, affine and
  symmetric int8, 1x1 and 3x3, and tails that end mid-block), and
  `rocket-pack-weights` output is unchanged;
- BS entries, by 4 bytes a channel at fp16 and by whole 64- or 80-byte blocks
  at int8;
- output, by whole NC1HWC2 surfaces. On the row-major writer it moves
  `first * elem` bytes into each row, and the notch stays the whole row's,
  so that writer caps a row-major `N` at 65536 fp16. Qwen3's 151936 takes
  the cube.

The HAL adds those offsets to each job's tile offsets
(`ConvPlan::job_program`), so the driver's relocation, packing and
compaction did not change: it is still one dispatch, one pack and one
compact. The driver's matmul arm indexes programs by job, and a split
matmul stays on the home context: fan-out would copy the whole coefficient
stream to each replica. The FFI's `tile_count` is now the job count, and the
reserved word is `channel_slice_count`. Depthwise, the int8 accumulator and
the other rungs refuse a split. The conv executable refuses a split plan,
because only the matmul arm runs one. `MAX_ADMITTED_MATMUL_N` is the split's
own ceiling, 262144. `matmul_field_probe` emits every head with no field
overflow.

Gates on orangepi, at atol = rtol = 0:

- **HAL `onehot` read map**, one shape per process, default policy (4096-wide
  jobs). Exact at fp16 `N` 4096 (control), 4097, 8192, 30524 (`M` 1 and 16),
  49152 (`M` 1 and 128, 2 tiles x 12 slices), 151936 (`K` 256 and 1024),
  262144, a 3x3 `Cout` 9000 convolution, and int8 30524 and 9001. Under the
  unbacked policy (8192-wide jobs), exact at 8200, 30524 and 151936.
- **Negative control.** A build that dropped the weight offset failed 192 to
  143936 channels a case. Dropping the output and bias offsets failed every
  channel, and a 32-byte weight skew failed every channel too. **Trap:** the
  map's selector is `c * 17 mod K`, so at K 768 with 3840-wide slices a
  whole-slice weight error aliases and only the tail slice fails. Use K 1024
  for slice read maps.
- **Compiled differential** (`tools/e2e_matmul_regression.py`): new
  `matmul_n_4097`, `matmul_lm_head_blip` (16x768x30524),
  `matmul_lm_head_smollm2` (128x960x49152, row-major) and
  `matmul_lm_head_qwen3` (1x256x151936). All 17 outputs were bit-exact, with
  fan-out off and with `ROCKET_NPU_CORES=3`. Plugin lit was 84/84.

**Measured** (orangepi, 600 MHz, performance governor, NPU IRQs on cpu6).
Before and after use the same runtime, and the same compiler relinked at the
pre-split commit; `survey/qwen3-lmhead-split-2026-11-29/`:

| model | head | before (head on CPU) | after (head on NPU) | `--no-offload` | correctness |
|---|---|---|---|---|---|
| Qwen3-0.6B prefill-128 | 128x1024x151936 | 1314 / 1317 ms | **734 / 708 ms (1.8x)** | 8805 ms (2026-11-29 Mali session) | max\|err\| 0.047 both, argmax == |
| Qwen3-0.6B decode, P = 127 | 1x1024x151936 | 143 ms (148 on 8 cores) | 146 ms (155 on 8 cores) | 447 ms (478) | max\|err\| 0.023 both, argmax and top5 == |
| BLIP fp16 | 16x768x30524 | 743 ms (689) | 740 ms (673) | 4475 ms (4106) | max\|err\| 0.030, argmax and top5 == |

Times are medians on cpus 4-7, with 8 cores in parentheses. BLIP now
offloads 171 of 171 candidates (CPU sites 493 both ways). Qwen3 decode is
197 of 197 (CPU sites 989 -> 988).

**The decode step is 2-5% slower, and the profile says why.** On one NPU
core the head is 28 ms a step: 311 MB of fp16 weights at about 11 GB/s
across its 38 jobs. On the four A76s it took about 22 ms of wall time
(`ROCKET_PROFILE` "outside" fell from 48.9 to 26.8 ms a step). Moving it
roughly halves the step's CPU time (213 -> 114 ms of process CPU), but at
M = 1 the CPU cluster streams weights faster than one NPU core does. Prefill
is the opposite case: the CPU's 0.6 s 20 GMAC head becomes NPU compute.
Admission stays raised for all three models: prefill gains 1.8x, BLIP is
flat, and decode loses 3 ms.

**Done 2026-11-29: a split's slices fan out over the three cores.** A
channel-split plan now fans out by slice rather than by tile
(`command_buffer.rs`, `build_slice_replicas`). Each context runs a
contiguous run of whole slices (`slice_contexts`: Qwen3's 38 go 13/13/12)
and holds only those slices' coefficients. Each slice's bytes are already
one contiguous range of the packed stream, and so are its BS entries and
output surfaces. So a sibling's operands are three windows of the whole
tensors (`ChannelSliceOffsets` from its first slice to the next context's),
and `conv::relocate_windowed` binds a job's addresses relative to them.

- **Weights.** A sibling's coefficient window lives in `weight_cache` under a
  key that carries the window (`Key.window`). It is copied and synced once
  per generation, so steady state names a resident buffer and syncs nothing,
  the same rule as the home context's compiled constant (P3). Nothing
  replicates the whole head: Qwen3 holds 2 x 98 MiB on the siblings (the
  cache's 195 MiB peak). The source is the home packing, or the compiled
  binding when `weights_packed`. A split stays home when a recorded op
  writes that binding first, or when the cache is off.
- **Bias and input.** The whole (small) input is copied per dispatch. The BS
  window was too until P14 lever 6 (2026-11-30): it is now resident like
  the coefficients, in `weight_cache` under the sibling's context and
  window, copied and synced once per generation of the bias binding.
- **Output.** On the cube writer a sibling writes its window of whole
  surfaces. On the row-major writer it writes into a whole-size buffer at
  the rows' own offsets. Before compaction its runs are copied into the home
  scratch (`OutputCompaction.slice_gather`), so compaction is unchanged. No
  cube is offered to a chained reader from a fanned-out dispatch.
- **Knobs.** `ROCKET_SLICE_FANOUT=0` keeps the slices home.

Two findings came out of measuring it, and both had to change for N = 3 to
win anywhere:

- **Round-robin placement copies every compiled weight binding, every
  dispatch.** M1 places each command buffer on a context in turn. On a
  sibling, `stage_direct` copies the dispatch's whole compiled coefficient
  binding into scratch, every time (6.3 made that binding the packed
  weights). Decode at `ROCKET_NPU_CORES=3` is **362 ms** for that reason.
  Placement buys no overlap anyway, because IREE puts a device's command
  buffers on one timeline (MULTICORE.md §11). `ROCKET_PLACEMENT=home`
  (`pool::Home`) keeps every command buffer on context 0, so the siblings
  only run fanned-out work. The default is still round robin.
- **Tile fan-out did the same.** A multi-tile dispatch's replicas copied the
  whole compiled binding per dispatch (`ReplicaWeights::Direct`). On
  Qwen3 prefill at three contexts that was about 300 ms of `stage` and
  300 ms of replica allocation an inference: 953 ms against 700. Tile
  fan-out now requires coefficients the weight cache can reach
  (`tile_fanout_weights_ok`). A dispatch whose weights are a compiled binding
  keeps its tiles home. `ROCKET_FANOUT_DIRECT_WEIGHTS=1` restores the old
  copy for an A/B. Runtime-packed weights (the e2e cases) still tile-fan
  out as before.

Gates on orangepi, at atol = rtol = 0:

- **Compiled differential** (`tools/e2e_matmul_regression.py`): all 17
  outputs bit-exact at `ROCKET_NPU_CORES=3` with home placement and with round
  robin. The four N-split cases (`matmul_n_4097` and the BLIP, SmolLM2 and
  Qwen3 heads) were also bit-exact at N = 1, and at N = 3 with
  `ROCKET_SLICE_FANOUT=0` and with `ROCKET_FANOUT=0`. Under
  `ROCKET_PROFILE` the heads' waits split evenly over ctx0/1/2.
- **Models.** Qwen3 decode and prefill-128, BLIP and SmolLM2 prefill-128
  produce **byte-identical outputs** (sha256) under the #196 binary, N = 1,
  N = 3 round robin, and N = 3 home with slice fan-out on, off and with all
  fan-out off.
- **HAL `onehot` read map.** Exact at fp16 N 4096 (control), 151936 (K 1024),
  49152 (M 128), 30524 (M 16) and int8 30524. It drives plans on one file
  without the driver, so it checks that the job programs are unchanged, not
  the fan-out.

**Measured** (orangepi, 600 MHz, governor `performance`, NPU IRQs on cpu6,
`--task_topology_cpu_ids=4,5,6,7`). Each is the median of three interleaved
rounds of five; the vmfbs are #196's. "N = 3" means
`ROCKET_NPU_CORES=3 ROCKET_PLACEMENT=home`:

| model | head on CPU | #196 (N = 1) | this, N = 1 | N = 3, slices home | **N = 3, slices fanned out** |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B decode, P = 127 | 143 ms | 147 | 146 | 146 | **128 ms** |
| Qwen3-0.6B prefill-128 | 1314 (earlier run) | 700 | 697 | 711 | **670 ms** |
| BLIP fp16 | 743 (earlier run) | 741 | 737 | 741 | **734 ms** |
| SmolLM2-360M prefill-128 | 1765 | -- | 376 | 374 | **348 ms** |

- **Decode** is 18 ms faster than with the slices at home, and 15 ms faster
  than with the head on the CPU. The head's NPU time per step went from
  28.3 ms on one core to 9.9 ms over three, which is 311 MB at about
  31 GB/s aggregate (`ROCKET_PROFILE`). That is the 3.0x of
  [P1](#p1-s3--one-fd-is-one-scheduler-entity-is-one-core), so three cores
  did not saturate DRAM. The first call pays the windows once: about 55 ms
  to copy them and 98 ms to allocate them.
- **Prefill** gains 27-41 ms, and SmolLM2 26 ms. BLIP's 16 x 30524 head is
  too small to matter.
- The head-on-CPU decode and SmolLM2 columns use the same runtime, with the
  pre-split compiler relinked at 41eb13c. For prefill and BLIP that column is
  #196's earlier run.
- Artifacts: `survey/p11-fanout-2026-11-29/` (SmolLM2, new and base), and
  #196's `survey/qwen3-lmhead-split-2026-11-29/`.

**Done 2026-11-30: matmuls inside one job's channels split by policy and fan
out too.** Decode's other 196 matmuls were single-job N <= 4096 GEMVs: about
880 MB of weights streamed on one core, 88 ms of the step. At more than one
context the driver now re-plans such a matmul as one slice run per context
(`split_for_fanout` in `command_buffer.rs`) and sends it down the fan-out path
above unchanged. The pieces:

- **Planner.** `Shape::output_channel_slices_at_least(jobs)` gives balanced
  slices aligned to 32 channels, never narrower than 32 and never fewer than
  the job limit already needs. Qwen3's widths go 352/352/320, 704/704/640 and
  3 x 1024. `ConvPlan::try_split_output_channels` and
  `fc::Plan::try_split_output_channels` re-plan with the same lowering. Every
  slice is a shape the unsplit planner already makes, and its bytes are a
  range of the same packed stream, so the compiler and the packing do not
  change.
- **Policy** (`fc::output_channel_fanout_jobs`): split into `contexts` jobs
  when the coefficients are at least `FANOUT_MIN_WEIGHT_BYTES` (1 MiB) and the
  precision splits output channels (fp16, requantized int8). There is **no
  row cap**: splitting by output channel divides MACs as well as weight
  traffic, so prefill and vision matmuls gain too (table below).
- **Driver gate.** The split happens only when its slices can actually fan
  out: slice fan-out on, the weight cache on, a cacheable coefficient source,
  and every sibling's window resident or fitting the cache budget
  (`weight_cache::resident_or_room`). A window the budget refuses would be
  copied every dispatch, which costs more than the split saves, so the
  dispatch keeps its unsplit plan. With one context nothing is split that was
  not before, so `ROCKET_NPU_CORES=1` programs are unchanged.
- **Cache budget.** The default is now 256 MiB plus 512 MiB per sibling (was
  256 MiB per context). Qwen3 decode's sibling windows peak at 750 MiB, head
  included, against the 768 MiB the old N = 3 default allowed.
- **Knobs.** `ROCKET_SLICE_SPLIT=0` turns the policy off.
  `ROCKET_SLICE_SPLIT_MIN_KB` overrides the floor. `ROCKET_SLICE_FANOUT=0`
  turns both off.

Gates on orangepi, at atol = rtol = 0:

- **Compiled differential** (`tools/e2e_matmul_regression.py`, now 18 outputs
  with `matmul_gemv_qwen3`, a 1x1024x2048 q_proj): all exact at
  `ROCKET_NPU_CORES=1` and at 3 with `ROCKET_PLACEMENT=home`. At N = 3 the
  policy splits the classifier (M 1, N 1001), vecmat, the 8x3584 and 8x4096
  ceilings, ViT's MLP (M 197) and the new GEMV.
- **HAL `onehot` read map**, forced through the split with
  `ROCKET_CHANNEL_SPLIT_JOBS=3` (new in `conv2d_oracle_hw`). Exact at fp16 K
  1024 and N 1024, 2048, 3072 and 1008 (padded last slice), at M 16 and at M
  128 (2 tiles x 3 slices), and at int8 N 1024 and 3072. The unsplit N 2048
  control was exact too.
- **Models.** Qwen3 decode and prefill-128 logits and BLIP's output are
  **byte-identical** (sha256) across seven configs: the P11 binary at N = 1
  and N = 3 home; this one at N = 1, N = 3 home with the split on, off and
  with all fan-out off; and N = 3 round robin.

**Measured** (same board setup as above, the #196 vmfbs, median of three
interleaved rounds of five; "N = 3" is `ROCKET_NPU_CORES=3
ROCKET_PLACEMENT=home`):

| model | N = 1 | N = 3, P11 fan-out | N = 3, split off | **N = 3, split on** |
|---|---:|---:|---:|---:|
| Qwen3-0.6B decode, P = 127 | 147 ms | 129 | 130 | **88.4 ms** (84.2 in the tuning run) |
| Qwen3-0.6B prefill-128 | 703 | 668 | 674 | **604 ms** |
| BLIP fp16 | 739 | 731 | 730 | **681 ms** |

- **Decode** is 1.66x faster than at N = 1 and 1.46x faster than the head-only
  fan-out. That is 11 tokens a second, against 2.3 on the CPU (444 ms, measured
  2026-11-28). Under `ROCKET_PROFILE` the three contexts' NPU waits
  are balanced (560 / 564 / 557 ms over 11 steps). The first call pays about
  600 ms (270 before) to allocate and copy the siblings' windows.
- **Prefill** gains another 64-70 ms and **BLIP** 50 ms. Both are the
  no-row-cap result. In the tuning run a cap of `M` <= 16 left both flat (670
  and 730 ms), while no cap gave 605 and 673.
- **The floor.** A 256 KiB floor and the 1 MiB one split the same matmuls on
  all three models. A 4 MiB floor, which leaves BLIP's 1.2 MB 768x768
  projections whole, was 5 ms slower on BLIP. Nothing surveyed sits between
  256 KiB and 1 MiB, so the floor is set by reasoning, not measured.
- Some runs on the board took twice as long, with host-side time doubled as
  well: 171-192 ms decode, at N = 1 too. They did not reproduce on demand.
  The interleaved round medians absorb them. If a single run looks 2x off,
  rerun it before believing it.
- Artifacts: board `~/qwen3-lmhead-split-2026-11-29/{p127,pf,blip}/ibm-ss3`
  and `irm-ss3`, and `~/p11-split-gemv/` (the probe and its logs).

**Next step.** N = 3 still needs two knobs, `ROCKET_NPU_CORES=3` and
`ROCKET_PLACEMENT=home`; round robin is a loss on every compiled model
measured here. Making `home` the default at N > 1 wants a re-measure of the
models M2 was tuned on (ViT, MobileNetV2), whose numbers predate 6.3. That
re-measure now also covers the split policy, which changes every N = 3
matmul of 1 MiB or more, int8 included. Only Qwen3 and BLIP were timed with
it, and QDQ BERT, the int8 case, was not. For M: nothing, until a model with
compute-heavy matmuls past 4096 rows is surveyed.

---

## P13 (S3) — SmolLM2-360M prefill is slower on the NPU (1.93 s) than Qwen3-0.6B (1.32 s) despite 40% fewer parameters

Found 2026-11-29 ([survey-multimodal.md](agent-docs/survey-multimodal.md),
finding 3). The NPU arm is 2.4x the CPU arm, and SmolLM2's CPU arm is itself
4.6 s against Qwen3's 10.3 s, so the two are not on the same export path and
the comparison is **suggestive only**. Three differences could matter, and none
was isolated:

- this export uses eager attention, which leaves 64 `batch_matmul` and 32
  softmax as separate CPU dispatches, where Qwen3's ran through the decomposed
  `iree_linalg_ext.attention` path;
- 128 `slow_memcpy` sites (4 per layer, probably the grouped-query head
  expansion);
- the 49152-wide `lm_head` (about 6 GMAC at M = 128) on the CPU, past the N
  ceiling (P11). P11 now offloads it as 12 channel-slice jobs; this model
  has not been re-measured with it on the NPU.

**Answered 2026-11-29: it was the `lm_head`.** SmolLM2 was re-exported,
re-imported and compiled at main with the P11 split
(`survey/p11-fanout-2026-11-29/smollm2_360m`). The same mlir was also
compiled with the pre-split compiler relinked at 41eb13c (`base/`), and
both ran on one runtime. orangepi, 600 MHz, cpus 4-7, median of five:

| build | NPU sites | prefill-128 | correctness vs f32 oracle |
|---|---:|---:|---|
| head on CPU (pre-split) | 224 | 1765 ms | max\|err\| 0.157 (sd 2.51), argmax and top5 == |
| head on NPU, N = 1 | 225 | **376 ms** | identical |
| head on NPU, slices on 3 cores (P11) | 225 | **348 ms** | byte-identical to N = 1 |

The head on the CPU was **1.39 s of the 1.77 s**. With it offloaded,
SmolLM2's prefill is about half of Qwen3-0.6B's (697 ms at N = 1, the same
day), in line with its 40% fewer parameters. The pilot's 1.93 s was a
single run on an older main. The other two suspects, eager attention (64
`batch_matmul` and 32 softmax on the CPU) and 128 `slow_memcpy` sites, are
still there (770 CPU dispatch sites), and they are no longer the question
this entry asked.

**Next step.** Close this entry, or re-scope it to the eager-attention export
if SmolLM2's remaining CPU time matters. A decode step for SmolLM2 has not
been measured.

---

## P14 (S3) — QDQ BERT levers still open, about 3-4 ms each of 53.4

QDQ BERT-base at 128 went 89.8 -> 55.4 ms through levers 3a, 2, 3 and 1,
and -> 53.4 ms through lever 6
([qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), final state at the
top); its fair CPU baseline is 70.1 ms, a 1.31x lead. The levers, with the
table's own estimates:

| lever | est. | basis | note |
|---|---|---|---|
| 6. Cache the constant bias pack and the per-site record | -3 to -4 ms | `pack.bias` 2.0 + `record` 2.8 ms [measured] | **Done 2026-11-30: -2.2 ms, bit-exact** (below) |
| 4. Softmax with an int8 exp table | -3 to -4 ms | 20 cycles per element today -> ~8 [projection] | A spec or pass rewrite; the numerics are table-exact |
| 5. Fold the Q/K/V bias into the NPU requant | -3 to -3.5 ms | 36 dispatches, 3.5 ms [measured] | One rounding fewer, so the cosine gate applies. Related: P15's head-split gather |
| 2b. GELU in the FFN-up epilogue on the NPU (DPU LUT) | -16 to -18 ms | [projection] | The int8 requant-path LUT is uncharacterized [hypothesis]; needs bias fold and int8 NPU->NPU chaining |
| 7. One dispatch per LayerNorm instead of two | about -1 ms | | IREE dispatch formation |

**Lever 6, done (2026-11-30).** Measured in
[qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), "Lever 6, measured".
- **Bias block.** Each site's packed bias block (fp16 widened, or the int8 BS
  plane with its per-channel lanes) is cached per context in `weight_cache`.
  The key is every packer argument plus both source bindings; a hit needs
  both bindings' generations unchanged, and destroying either binding drops
  it. A hit is flushed once, not every dispatch.
- **Fan-out windows.** Each fan-out sibling holds its own window of the block.
- **Plan memo.** Each executable memoizes its sites' plans and unrelocated
  programs by push-constant word (`plan_memo.rs`).
- **Results.** QDQ BERT goes 55.5 -> 53.4 ms: `pack.bias` 2.0 ms -> ~0, and
  `record` 0.023 -> 0.017 ms a call. Outputs are byte-identical over three
  in-process calls on BERT, ResNet50 QDQ (per-tensor and per-channel),
  MobileNetV2 QDQ, ResNet50 fp16, BLIP and Qwen3 decode at N=3. MobileNetV2
  int8 and Qwen3 decode read about 0.5 and 3 ms faster, inside their spread;
  ResNet50 fp16 and BLIP are flat. Their host phases fell by under 1 ms.
- **Why the estimate was high.** By `528d36e` `record` was 1.8 ms, not 2.8,
  and only about a fifth of it (the planning) is constant. The rest depends
  on this dispatch's buffers.
- **Open finding.** On Qwen3, BLIP and part of ResNet50 fp16 the bias binding
  is written by an op recorded earlier on the same command buffer (likely a
  per-inference zero fill), so the cache refuses those sites and they still
  pack every dispatch.

Lever 2b is the large remaining one and the least certain.

**Measured non-levers** (do not retry): `ROCKET_NPU_CORES=3` is +9 ms
(every dispatch is serial); `cortex-a76` alone is in the noise once lever 1
is on; int8 attention on the NPU loses; and projections on the CPU's int8
ukernel lose for every family (+2.2 to +6.7 ms per family). The A76 has no
i8mm.

---

---

## Method note

Two things went wrong here repeatedly, and both are cheap to avoid.

**Single-knob sweeps of a multi-register geometry.** Three attempts missed C1
this way: the repo's `ROCKET_ACC_SURF_ADD` sweep, my `ROCKET_ACC_SIZE_E` sweep,
and the `surf_add` half of my first joint attempt. When a mode bit
(`mc_surf_out`) reinterprets what its neighbours mean, a null result from moving
one of them says nothing at all. Diffing against a known-good emitter is what
broke it open; no amount of further sweeping would have.

**Measuring on `planck` under governor `ondemand`.** The 2026-09-09 P7
re-test was run twice. Under `ondemand` it read the four-worker 200 MHz
control at 1.078x against this file's documented 1.18x, and gave the
default-topology 200 MHz control the wrong *sign* (1.02x faster against a
documented 1.05x slower) -- which nearly produced a "the verdict flipped"
conclusion from what was really CPU frequency noise. Under `performance` both
controls reproduce. The A76 cluster idles at a 408 MHz floor under `ondemand`,
so any host-bound arm is measured at whatever clock the governor happened to
pick. Check `scaling_governor` before quoting a number, and re-run a control
that disagrees with a recorded result rather than reporting the disagreement
as a finding.

**Degenerate test patterns.** `OraclePattern::Counting` sets every input and
coefficient to 1, so any shape whose output is constant across pixels and
channels — every 1x1 kernel without padding — cannot detect a permuted layout,
only unwritten lanes. It reported "0 mismatches" for a writer that was putting
every lane in the wrong place. Use `Dense` (varies in y, x, channel) for
anything that tests addressing, and treat a 100%-pass on `Counting` at k=1 as
evidence of coverage only. Better still, score the layout explicitly:
`ROCKET_ACC_LAYOUT_SCAN=1` names the cube instead of leaving "wrong somehow".
