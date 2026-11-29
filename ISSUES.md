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
reproduce), C14 (root-caused, fixed at import) and C18 (not a defect: fp16
noise at one element) closed the same day and the ranks below were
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
| 1 | [P11](#p11-s3--matmuls-past-the-4096-m-and-n-ceilings-stay-on-the-cpu-segformer-and-every-llm-head) | S3 | Matmul M or N past 4096 stays on the CPU: SegFormer, and the LM head of every LLM | M answered (policy; plans and gates exact to 16384, but SegFormer is slower offloaded, so admission stays 4096). N split into 4096-channel jobs 2026-11-29, exact; Qwen3 prefill 1314 -> 721 ms, BLIP flat, decode +3 ms. Next: fan a split's slices across the 3 cores (decode head 28 ms on one core) |
| 2 | [P10](#p10-s3--iree-compiles-the-cpu-softmax-with-a-4-wide-vector-tile-a-16-wide-tile-is-bit-identical-and-139x-faster-and-nothing-in-this-stack-can-set-it) | S3 | CPU softmax 4-wide tile; 16-wide is bit-identical and 1.39x on the kernel | **Superseded by #130/#134 (re-measured 2026-11-29)**: no `linalg.softmax` is left in any surveyed attention but BLIP's 16-token text one; the best bit-identical tile on the new max+exp/sum dispatches saves ~3 ms per BLIP. Close; `def2` (blip-attention-cpu-ops.md D1) is the remaining lever |
| 3 | [P12](#p12-s3--rank-3-convolutions-conv1d-never-reach-a-matcher-and-the-placement-report-cannot-show-it) | S3 | Conv1d never reaches a matcher, and the placement report cannot see it | **Fixed on `claude/p12-conv1d-lowering-e85554`, not merged**: both Whisper stem convs on the NPU, exact; the report names every non-candidate contraction. Move to Closed on merge |
| 4 | [P15](#p15-s3--symbolic-blip-at-384-is-65-ms-9-slower-than-static-a-constant-index-gather-divides-by-a-runtime-n) | S3 | Symbolic BLIP 65 ms (9%) behind static: the QKV head-split gather divides by a runtime N | Rewrite constant-index `Gather` to `Slice` at import |
| 5 | [P13](#p13-s3--smollm2-360m-prefill-is-slower-on-the-npu-193-s-than-qwen3-06b-132-s-despite-40-fewer-parameters) | S3 | SmolLM2 prefill 1.93 s vs Qwen3 1.32 s, unexplained | Isolate the three suspects (eager attention, `slow_memcpy`, `lm_head`) |
| 6 | [P14](#p14-s3--qdq-bert-levers-still-open-about-3-4-ms-each-of-554) | S3 | QDQ BERT levers 2b, 4, 5, 6, 7 | Lever 6 first: it is driver work and helps every model |
| 7 | [P3](#p3-s3--whole-bo-cache-sync--pages-not-bytes-the-regcmd-and-constant-buffer-halves-are-resolved-output-and-replica-syncs-remain) | S3 | Remaining whole-BO syncs | Needs an offset/length in `PREP_BO`/`FINI_BO`; none is a large share of any model |
| 8 | [P4](#p4-s3--the-cbuf-reuse-bits-work-and-buy-nothing-as-tiled-today-the-cost-they-were-meant-to-cut-is-streamed-weights-re-fetched-once-per-output-row) | S3 | Grouped-Cout tiling: ~8% on Wide ResNet50 only | Only if a model with 7+ row tiles at 3x3 `Cin` 512+ matters |
| 9 | [P1](#p1-s3--one-fd-is-one-scheduler-entity-is-one-core) | S3 | Kernel-side placement (M3); `ROCKET_NPU_CORES=3` is +9 ms on BERT | None until a model's dispatches are long enough to fan out |
| 10 | [D1](#d1-s4--the-fc-lowering-here-and-in-the-notes-use-opposite-geometries-and-this-one-may-be-better), [D2](#d2-s4--the-int8-cbuf-bank-slack-was-found-twice-from-two-directions) | S4 | Two geometries and two bank-slack rules to reconcile | Paper exercises; D1 is 12 ViT sites |
| 11 | [C7](#c7-s2--several-instruments-the-memories-describe-as-shipped-do-not-exist), [C6](#c6-s4--dpu_bs_ow_op-ships-as-zero-including-depthwise-where-mesa-sets-0x80) | S2, S4 | Lost diagnostics; a recorded register divergence | Bookkeeping: amend the memories (C7); C6 says nothing waits on it |

**What the ranking assumes.** The offload now beats a fair `--no-offload` arm
on every surveyed model, so a new offload's bar is "does this op do more work
than its dispatch costs", not a rule about site counts (the old P8 law, kept
in the archive: the cost is flat per dispatch and parallelises). Coverage
gaps that leave big ops on the CPU (P11, P12) rank above the last few percent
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

## P10 (S3) — IREE compiles the CPU softmax with a 4-wide vector tile; a 16-wide tile is bit-identical and 1.39x faster, and nothing in this stack can set it

**Re-measured 2026-11-29 at `main` `a0e5ebd`: superseded by #130/#134. The
dispatch this entry measured no longer exists, and the tile lever left in
its replacement is ~3 ms per BLIP inference, not 33.** Everything below
the line is the 2026-11-24 finding, kept as found.

**The `linalg.softmax` is gone from every surveyed attention.**
**[verified]** `rocket-defer-softmax-normalization` (#130; f32 and BERT's NaN
guard #134; first in the spec, both arms) rewrites `truncf(exp(x - max) / l) · V` into
`(exp(x - max) · V) / l` before dispatch formation, so IREE never raises a
`linalg.softmax` there. The 10 survey models were compiled at main, both
arms, with `--iree-hal-dump-executable-configurations-to`. Exactly one
dispatch in all 20 builds still has a softmax root: BLIP's 16-token text
self-attention, `softmax_12x16x16xf32` (192 rows of 16). Every vision,
ViT and BERT attention softmax is now three CPU dispatches. In BLIP's
vision layer they are:

| dispatch | work | IREE's config |
|---|---|---|
| `reduction_6924x577_f32` (d21) | row max of `x/8`, then `exp(x/8 - max)` stored as f32 | `vector_common_parallel = [4, 0]`, `vector_reduction = [0, 8]`, exp `vector_inner_parallel = [0, 4]` |
| `elementwise_3995148_f32xf16` (d22) | `truncf` of E for the AV matmul | `vector_common_parallel = [4]` |
| `reduction_12x577x577_f32` (d25) | row sum of the f32 E, then the deferred divide of the AV output | `vector_common_parallel = [1, 1, 0]`, `vector_reduction = [0, 0, 4]` |

ViT-B/16 (`2364x197`), ViT-L/16 (`3152x197`) and BERT at 128 and 384
(`1536x128`, `4608x384`) get the same d21 form and config.

The 2026-11-24 diagnosis was one 4-wide vector per iteration, so every
iteration was a single dependent `exp` chain. d21 no longer has that
problem: its exp pass tiles **4 rows × 4 columns**, i.e. four independent
chains, the same ILP the 16-wide tile bought.

**Standalone kernels, tile variants.** **[verified]** The three dispatches
were written out as standalone `linalg.generic` functions. Compiled with
plain `iree-compile` (llvm-cpu, `aarch64-linux-gnu`, `generic`,
`+dotprod`, the main-exact library), each gets exactly the lowering config
the BLIP build gives it. The lowering config was edited between
`--compile-to=executable-configurations` and `--compile-from=...`. Runs:
orangepi, governor `performance`, `iree-benchmark-module` built from this
tree, 15 repetitions × 20 iterations, median ms. Inputs are synthetic
(scores N(0, 3) after the 1/8 scale). **Every variant's output is
byte-identical to the default's** (md5 per kernel).

| kernel, variant | 4×A76 | 1×A76 |
|---|---|---|
| d21 default (4 rows, exp 4 wide, max 8 wide) | **3.69** | 13.5 |
| d21, exp 16 wide | 3.98 | 14.1 |
| d21, exp and max 16 wide | 4.26 | 14.0 |
| d21, 8 rows | 3.61 | 12.7 |
| d21, 1 row, exp and max 16 wide | **3.45** | 12.8 |
| d25 default (1 row, sum 4 wide) | **1.62** | 4.51 |
| d25, sum 16 wide | 1.64 | 4.51 |
| d25, 4 rows (distribution 12×4) | 1.58 | 4.01 |
| d25, 8 rows (distribution 12×8) | **1.58** | 3.35 |
| d25, distribution 12×4 only | 1.58 | 4.47 |
| d22 (`truncf`, memory-bound) | 1.72 | 1.75 |

The best variants save 0.24 ms (d21) + 0.04 ms (d25) per vision layer:
**about 3.4 ms per BLIP inference, ~0.4% of 745 ms.** The 16-wide exp tile
that won 1.39x on the old dispatch is now *slower* (3.98 vs 3.69): with
four rows already in flight, a wider row adds register pressure, not ILP.
The whole vision softmax chain is 7.0 ms a layer at 4×A76 (3.69 + 1.72 +
1.62), against 9.96 ms for the old `softmax` dispatch alone.

**Landing option 1 was not built.** **[hypothesis, from IREE `5332c68`]**
Both of its routes end in the same mechanism. A tuning spec
(`--iree-codegen-tuning-spec-path`, read by `MaterializeTuningSpecs` in
the llvm-cpu configuration pipeline) and a pre-configuration
`compilation_info` both reach `MaterializeUserConfigs`. That pass runs
after `DecomposeSoftmax`, so it sees the decomposed generics, not a
`linalg.softmax`. A user config sets the dispatch's `translation_info`,
and `initCPULaunchConfig` then returns early for the whole dispatch. So
the hook would have to spell a complete config, distribution tiles
included, for every op in the dispatch, as fixed attributes. A transform
script cannot compute those from the shape. A hook that matches by
structure, not by shape, would therefore pin one distribution for
192-row and 6924-row reductions alike. That is the first CPU lowering
hook in the stack, with that fragility, for ~0.4%. Not worth it unless a
bigger CPU-codegen lever comes along that needs the same plumbing.

**What is left on this path is a dispatch-formation lever, not a tile.**
The chain writes E as f32 (16 MB per layer) and reads it twice: once
for the `truncf` (d22, 1.72 ms of pure memory traffic) and once for the
f32 row sum (d25). The `def2` form in
[agent-docs/blip-attention-cpu-ops.md](agent-docs/blip-attention-cpu-ops.md)
§D1 sums the f16 E inside the max+exp dispatch. It measured 6.0 ms a
layer against `def`'s 6.4 there. It is not bit-identical to today's
output; its accuracy against f64 was equal. That doc already lists it as
D1's open refinement. Today's chain at 7.0 ms against `def2`'s 6.0
suggests ~1 ms a layer, ~12 ms per BLIP inference [hypothesis: different
methods, kernel wall here vs `perf` cycles there]. The rest of the old
entry's ~33 ms was taken by #130 itself (783 -> 745 ms).

**Recommendation: close P10 as superseded by #130/#134**, and track `def2` under
D1, where it already lives.

**To reproduce the re-measure:** dump configs with `rocket-compiler compile
... --iree-flag=--iree-hal-dump-executable-configurations-to=<dir>` (both
arms; `--iree-hal-dump-executable-benchmarks-to` refuses a multi-device
module). Then write the three dispatches as standalone functions in the
dumped source's op form, and edit configs between the two
`executable-configurations` phases, as before.

---

Found 2026-11-24 profiling BLIP fp16 at `main` `74787f0` on `orangepi`
(governor `performance`, NPU 600 MHz, `--task_topology_cpu_ids=4,5,6,7`).
BLIP runs 825 ms against 5305 ms `--no-offload`, and its CPU half is now the
larger half: **[verified]** `ROCKET_PROFILE` puts `outside` (CPU dispatches) at
~512 ms per inference against `wait.npu` 283, `record` 46, `pack.input` 26,
`compact` 27.

**Where the CPU time is.** **[verified]** `perf record -e cycles:u
--user-callchains` on a system-linked build (the recipe in the `rocket-compiler
compile --iree-flag` help), A76 counter only:

| CPU dispatch group | share of A76 cycles |
|---|---|
| vision self-attention, 577 tokens | ~70% |
| ↳ `softmax_12x577x577xf32` | **24.0%** |
| ↳ `batch_matmul_12x577x577x64` (QKᵀ) | 19.5% |
| ↳ `batch_matmul_12x577x64x577` (AV) | 18.7% |
| ↳ head split / broadcast reshapes | ~8% |
| vision GELU (the f32 `erf` alone 7.5%) | 13.5% |
| LM head `16x30524x768` (refused, `N` > 4096) | 3.2% |
| cross-attention | ~2.7% |
| every LayerNorm (252 of the 621 CPU sites) | ~2.6% |
| the whole 16-token text side | ~0.3% |

Site counts mislead here: LayerNorm is 40% of the CPU *sites* and 3% of the
CPU *time*.

**Why the softmax is slow.** **[verified]** The dispatch reads f16 scores,
scales by 1/8, runs `linalg.softmax` in f32 along the 577-wide row, and
truncates to f16. IREE (`a869dc3`, unpatched) configures the decomposition
with `vector_inner_parallel = [0, 0, 4]` and `vector_reduction = [0, 0, 4]`
(8 for the sum): one 4-wide f32 vector per loop iteration. The `exp` is a
vectorized `fmla` polynomial, not a libm call, but one vector per iteration
makes every iteration one long dependent chain. `perf annotate` on the
standalone kernel shows IPC below 1, about 44 cycles per 4 elements. Three
further costs, read off the assembly:

- `exp` is computed **twice**, once in the sum pass and again in the
  normalize pass (45% and 48% of the kernel's cycles; the max pass is 6%).
- The normalize pass divides with a vector `fdiv` per element instead of
  multiplying by a reciprocal.
- With FP reassociation off (IREE's global default is `O0`), the sum is 8
  dependent scalar `fadd`s per iteration.

**Standalone kernel, `12x577x577`.** **[verified]** Median ms, 4×A76 / 1×A76.
The lowering config was edited between `--compile-to=executable-configurations`
and `--compile-from=executable-configurations`. Every variant has the same
4.1e-05 error against an f64 reference.

| variant | 4×A76 | 1×A76 | output vs default |
|---|---|---|---|
| IREE default (tile 4) | 9.96 | 38.2 | — |
| tile 8 | 8.98 | 34.9 | bit-identical |
| **tile 16** | **7.23** | **27.5** | **bit-identical** |
| tile 32 | 6.93 | 26.3 | bit-identical |
| tile 32 + reassociated sum | 6.31 | 23.6 | 1.5e-05 (one f16 ulp) |

**Flags that do not fix it.** **[verified]**
`--iree-llvmcpu-use-decompose-softmax-fuse=false` produces a byte-identical
binary (codegen's tile-and-fuse recomputes the `exp` anyway).
`--iree-llvmcpu-target-cpu=cortex-a76` changes nothing.
`--iree-llvmcpu-reassociate-fp-reductions=true` (the same binary as
`--iree-opt-level=O2` for this dispatch) is 7% on the kernel and **826 -> 817
ms on BLIP end to end** (the `--no-offload` arm 4990 -> 5006), so not worth
taking alone.

**The attention matmuls do not share the problem.** **[verified]** QKᵀ and AV
(f16 in, f32 accumulate) under IREE's default (`DoubleTilingExpert`, 8×8
register tile, K step 4) run 8.16 / 8.24 ms at 4×A76 and 31.1 / 29.7 ms on
one core: ~16.4 GFLOP/s, about 43% of the A76's f32 NEON peak, scaling 3.8x.
That default beat every alternative tried. Data tiling is +32%, and data
tiling with microkernels is +35% (QK) / +88% (AV): this A76 has `asimdhp` and
`asimddp` but **not `fhm`**, so there is no f16→f32 widening-FMA microkernel
to win with. Tiles 4×16, 16×4, 8×8 k1/k8 and 6×16 were all slower, and 8×12
was 5x slower (register spill). The fused `iree_linalg_ext.attention` op is
correct (4.8e-4 vs f64) but **1902 ms** at 4×A76 against ~26 ms for QKᵀ +
softmax + AV unfused, and nothing in this IREE raises the three ops into it
anyway. So the softmax tile is the only CPU code-generation lever found in
BLIP's attention. Offloading attention is C15's question, and it lost there.

**What a fix is worth.** Tile 16 saves ~2.7 ms per call × 12 vision layers ≈
**33 ms per BLIP inference (~4%)**. The same dispatch shape appears in every
transformer in the survey (ViT-B/16, ViT-L/16, BERT at 128 and 384), whose
softmax shares have not been measured.

**Ways to land it, none built:**

1. A compiler hook that pins the softmax dispatch's lowering config: IREE's
   tuning-spec mechanism (`--iree-codegen-tuning-spec-path`) or a
   `compilation_info` attribute attached before configuration. Nothing in
   `rocket-compiler` or the plugin sets CPU lowering configs today, so this
   would be the first. Wherever it lands, it must apply to both arms: the
   `--no-offload` baseline must get the same CPU softmax, or the survey ratio
   stops being like-for-like.
2. Upstream: change IREE's CPU heuristic so the softmax decomposition's
   parallel vector size is not the native vector width. That benefits every
   CPU target, at the cost of carrying the change until a rebase.

**To reproduce:** the standalone MLIR is one `linalg.softmax` between an
`extf`/`mulf` generic and a `truncf` generic, which is exactly the source
`--iree-hal-dump-executable-sources-to` shows for BLIP's
`main_graph$async_dispatch_27`. Benchmark it with `iree-benchmark-module
--device=local-task --task_topology_cpu_ids=4,5,6,7`.

---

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

**Next step.** Fan a split matmul's slices out across the three NPU cores.
The slices are independent and need no reduction, so each replica needs
only its own slices' coefficients. That needs per-context resident weights
(the replica path today copies the whole stream, every dispatch for a
compile-time-packed operand) and channel-ranged compaction rects. At the
3.0x three opens measure on three cores ([P1](#p1-s3--one-fd-is-one-scheduler-entity-is-one-core)),
the decode head would be about 10 ms and the step about 128 ms [projection]. For M: nothing,
until a model with compute-heavy matmuls past 4096 rows is surveyed.

---

## P12 (S3) — rank-3 convolutions (`Conv1d`) never reach a matcher, and the placement report cannot show it

Found 2026-11-29 ([survey-multimodal.md](agent-docs/survey-multimodal.md),
finding 1). Whisper-tiny's two stem convolutions (`onnx.Conv` over rank 3,
lowered to `linalg.conv_1d_nwc_wcf` as `conv_3000x384x3x80` and
`conv_1500x384x3x384`) are never offered to any matcher, so they appear in
neither the candidate list nor the decline histogram.

**The report hid it.** The placement report counts *candidates*, and these are
not candidates: the report said 24 candidates and 24 accepted, exactly the 4
layers x 6 projections, and read as total coverage. It was found by comparing
the candidate count against an op census (two `conv` sites left on the CPU).
This is the same shape as the gap C15 found for `batch_matmul`, whose
reconciliation against final placement showed 24 sites the decision record had
never heard of. [verified] The fix to the *report* is separate from the fix to
the *compiler*: the audit should reconcile candidates against the final
placement of every contraction-shaped op, not only the ones a matcher read.

**What it is worth.** Small for Whisper-tiny: about 0.94 GMAC of roughly 18 G
for the encoder. Large for the models that open with a 1-D stack: wav2vec2 has
seven Conv1d layers, with kernels up to 10 and strides up to 5, and most of its
work is in them.

**Next step.** Lower rank-3 conv through the H = 1 2-D path (compiler work, not a hardware question). wav2vec2's kernels
up to 10 and strides up to 5 will then meet the existing limit that planning
above 3x3 has capture backing only at stride 1 (the same note SegFormer's
7x7 stride-4 stem hit). Then teach the audit to name an unmatched contraction.

### Fixed 2026-11-29 (branch `claude/p12-conv1d-lowering-e85554`, base `a36c394`)

**The compiler half.** `rocket-expand-conv1d-to-conv2d`
(`RocketExpandConv1dPass.cpp`, in the spec right before the patchify
rewrite) writes a `linalg.conv_1d_nwc_wcf` as a `conv_2d_nhwc_hwcf` of unit
height. A 1xK kernel has no matcher and no admission class (both describe
square 1x1 and 3x3 only), so when the planner *and* the admission envelope
accept the squared problem, the kernel is written KxK with the taps in the
middle row and zero rows above and below, and the input padded to K rows.
The products against zero weights add exact zeros, so it is the same
convolution bit for bit; it costs K times the multiply-adds on the NPU. If
the squared problem is refused, the 1xK form is kept, so a CPU never pays
for a squared kernel, and the record gives the true reason. No limit moved:
wav2vec2's 10-wide stride-5 layer stays 1x10 and is recorded as
non-square, and a 1x2 stride-2 layer comes out in the form
`rocket-patchify-conv-to-matmul` turns into a matmul. Off the NPU
(`--no-offload`, a `--place` rule) the pass does nothing, so the CPU arm
compiles as before.

Three things it has to get exactly right, each found by a convolution that
offloaded but not on the path it should have [verified]:

- **The pad is several reshapes away.** The channels-last conversion and
  the spec's unit-extent fold leave the ONNX pad as `collapse(expand(pad))`
  on a rank-2 `[W, C]` tensor. Stacking a height-only pad on top of that
  offloaded the convolution with the padded input materialized on the CPU
  (`3x3002x80`). The pass walks the reshapes back to the pad and merges the
  rows into it.
- **The pad-1 templates match a spelling.** They read a rank-5
  `1x1xHxWxC` pad and a collapse. A rank-4 pad of the same amounts is
  marked by `rocket-fold-conv-pad` and claimed by nothing. The pass emits
  the rank-5 form.
- **The bias decides which loop claims it.** The main loop runs after
  `rocket-annotate-original-placement` tags every convolution, so no DAG
  template can match there. A pad-1 convolution is claimed in the first loop
  by the pad-1 *bias* template, which exists only once `rocket-fuse-conv-relu6`
  has lifted a `broadcast` or `transpose(broadcast)` bias onto the BS plane.
  The pass rebuilds the bias as a rank-4 broadcast. Without it the plain 3x3
  matcher claims the convolution and the pad is fused into a CPU dispatch.

Whisper's two stems now run on `rocket_dynamic_pad1_executable{,_s2}` and
read their unpadded `3000 x 1` rows; the CNA pads.

**The report half.** `rocket-plan-candidates` now also records every
contraction-shaped op that is not a candidate, as `rocket.plan_uncovered`
with operand shapes, a reason and the location: a convolution of any rank
under the convolution interface (a multiply in the body, which leaves pooling
out), `batch_matmul`, and a contraction written as a `linalg.generic`. The
audit prints them in their own section ("none" when there are none),
`--report-json` gains `uncovered` and `summary.uncovered`, `--strict-offload`
fails on each one no `--place` rule put on the CPU, and `model_survey.py`
pools them into the reason histogram as `no_matcher` and adds a column.
Whisper's NPU arm now names its 8 attention `batch_matmul`s; before the
compiler half, its CPU arm names the two Conv1d's too. The byte gate below
names BERT's 24 and BLIP's 72 attention `batch_matmul`s, which is C15's gap
read off the record rather than an op census.

**Whisper-tiny encoder fp16, orangepi** (7.3.6, NPU 600 MHz, governor
`performance`, NPU IRQs on cpu6). `tools/model_survey.py`, 6 repetitions,
cold sample discarded, one run per build, base lib = `a36c394` relinked
[measured]:

| build | NPU sites | CPU sites | candidates | not candidates | NPU 4xA76 ms | NPU 8c ms | CPU 4xA76 ms | CPU 8c ms | NPU max\|err\| vs f32 ORT |
|---|---|---|---|---|---|---|---|---|---|
| `a36c394` | 24 | 65 | 24 (24 accepted) | (not recorded) | 625 [623-633] | 658 [652-666] | 860 | 779 | 0.299, top-5 != |
| this change | 26 | 65 | 26 (26 accepted) | 8 `batch_matmul` | 592 [587-605] | 625 [623-634] | 855 | 769 | **0.0956**, top-5 == |

The CPU arm is unchanged, at max|err| 0.7618 in both builds. On the NPU
arm the two `conv` CPU dispatches are gone, and the input transpose dispatch
now writes f16 instead of f32. The CPU site count stays at 65 because the
GELU after each convolution is now its own CPU dispatch instead of being
fused into the convolution's. The NPU arm is about 33 ms (5%) faster. The
CPU time of the two convolutions was not profiled, so this run does not say
how the 33 ms splits. The error drop is **not** evidence about the stem
convolutions: C18 showed that every fp16 arm's max|err| on this model is the
same one element, which moves between 0.015 and 0.57 when the input moves
by one f16 ulp, and that the stem convolutions match ORT f32 to 4e-4 on the
CPU arm.

Gates:

- Lit 86/86. New: `rocket_expand_conv1d.mlir` (the real reshaped-pad
  form, stride 2, valid, pointwise, k10 s5 kept 1x10, 1x2 s2 to patchify,
  dilated, the bias broadcast, `rocket.no_npu`), `rocket_conv1d_match.mlir`
  (the whole spec on an ONNX-form Conv1d: the pad-1 executable claims it and
  reads the unpadded 64 x 1 input), and three uncovered cases in
  `rocket_plan_candidates.mlir`, with a sum pool and an elementwise square
  that must not be listed.
- `cargo test -p rocket-compiler` 140/140, 4 new.
- Board, `tools/e2e_conv_regression.py`, three new cases at Whisper's exact
  shapes in the ONNX form, each pinned to its pad-1 executable: ternary
  `conv1d_whisper_stem` (80 -> 384, W 3000) and `conv1d_whisper_stem_s2`
  (384 -> 384, stride 2), **max|error| 0 at atol = rtol = 0** (1,152,000
  and 576,000 elements); `conv1d_whisper_stem_s2_normal`, realistic
  magnitudes, max|error| 0.0019 under the fp16 tolerance.
- Byte gate, base lib against new lib (each with its own spec and
  `rocket-compiler`): the ten CNN builds (static and ranged int8 and fp16
  ResNet50, MobileNetV2, the survey's fp16 exports), the symbolic BERT and
  the static BLIP on the NPU arm, plus the `--no-offload` arms of ResNet50
  fp16 and MobileNetV2 fp16. All 14 are the same size and differ in 126
  bytes: the spec and library sha256 in the build-identity record, and the
  container checksums. Their reports' candidates, placement, reconciliation
  and layout are identical.

**Still open.** Kernels above 3 (wav2vec2's 10/5 and its 3/2s at stride 2)
need square-kernel admission at those strides, which is C9's territory and a
measurement, not this rewrite. `depthwise_conv_1d_nwc_wc` (a Conformer's
depthwise conv) is not lowered and is listed as a non-candidate. The 1x2
stride-2 patchify path is lit-tested only, with no board run.

---

## P15 (S3) — symbolic BLIP at 384 is 65 ms (9%) slower than static: a constant-index `Gather` divides by a runtime N

Found 2026-11-29, left over from #181 ([runtime-shapes-design.md](agent-docs/runtime-shapes-design.md),
"Both levers, symbolic"). #181 took symbolic BLIP at 384 from 920 to 805 ms
against a static 739. [measured] `perf` puts the rest mostly on the QKV head
split:

- IREE emits each `Gather` of a constant index over the `[N, 3, 12, 64]`
  reshape as a flat gather loop, and its index math divides by N.
- Static's N is the constant 577, so the divides compile to multiplies.
  Symbolic's N is a runtime divide per element.
- That is `elementwise_broadcast_D_f16`: **46.8 ms against static's 12.5**.

**Next step.** Rewrite a constant-index `Gather` into a `Slice` at import.
The note records that this removes the divides and would help static models
too. It changes every model with such
a gather, so it needs the full byte gate (twelve builds identical apart from
the library hash) before it lands.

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

**Next step.** Export SmolLM2 with the same attention path as Qwen3 and
re-measure; the `lm_head` now offloads (P11), so a re-run measures both. Single runs; the numbers want
a paired repeat before being quoted as a ratio.

---

## P14 (S3) — QDQ BERT levers still open, about 3-4 ms each of 55.4

QDQ BERT-base at 128 went 89.8 -> 55.4 ms through levers 3a, 2, 3 and 1
([qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), final state at the
top); its fair CPU baseline is 70.1 ms, a 1.27x lead. The levers that remain,
with the table's own estimates:

| lever | est. | basis | note |
|---|---|---|---|
| 6. Cache the constant bias pack and the per-site record | -3 to -4 ms | `pack.bias` 2.0 + `record` 2.8 ms [measured] | Driver work; **helps every model**; COMPILER_ROADMAP section 4 |
| 4. Softmax with an int8 exp table | -3 to -4 ms | 20 cycles per element today -> ~8 [projection] | A spec or pass rewrite; the numerics are table-exact |
| 5. Fold the Q/K/V bias into the NPU requant | -3 to -3.5 ms | 36 dispatches, 3.5 ms [measured] | One rounding fewer, so the cosine gate applies. Related: P15's head-split gather |
| 2b. GELU in the FFN-up epilogue on the NPU (DPU LUT) | -16 to -18 ms | [projection] | The int8 requant-path LUT is uncharacterized [hypothesis]; needs bias fold and int8 NPU->NPU chaining |
| 7. One dispatch per LayerNorm instead of two | about -1 ms | | IREE dispatch formation |

Lever 6 is first because it does not depend on the model: the same constant is
rebuilt every inference everywhere. Lever 2b is the large one and the least
certain.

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
