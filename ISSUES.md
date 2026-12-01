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
(Conv1d on the NPU) and P15 (Gather as Slice at import) closed the same day,
and P13 (SmolLM2's CPU `lm_head`) and P11 (matmuls past 4096, and the N > 1
placement default) on 2026-11-30; P16 (scratch taken at execute time)
closed and P17 (the transient-buffer cache's growth it uncovered) opened on
2026-12-01; the ranks below were renumbered. The old "Suggested order" (last revised 2026-11-25) is kept in the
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
| 1 | [P3](#p3-s3--whole-bo-cache-sync--pages-not-bytes-the-regcmd-and-constant-buffer-halves-are-resolved-output-and-replica-syncs-remain) | S3 | Remaining whole-BO syncs | Needs an offset/length in `PREP_BO`/`FINI_BO`; none is a large share of any model |
| 2 | [P4](#p4-s3--the-cbuf-reuse-bits-work-and-buy-nothing-as-tiled-today-the-cost-they-were-meant-to-cut-is-streamed-weights-re-fetched-once-per-output-row) | S3 | Grouped-Cout tiling: ~8% on Wide ResNet50 only | Only if a model with 7+ row tiles at 3x3 `Cin` 512+ matters |
| 3 | [D1](#d1-s4--the-fc-lowering-here-and-in-the-notes-use-opposite-geometries-and-this-one-may-be-better), [D2](#d2-s4--the-int8-cbuf-bank-slack-was-found-twice-from-two-directions) | S4 | Two geometries and two bank-slack rules to reconcile | Paper exercises; D1 is 12 ViT sites |
| 4 | [C7](#c7-s2--several-instruments-the-memories-describe-as-shipped-do-not-exist), [C6](#c6-s4--dpu_bs_ow_op-ships-as-zero-including-depthwise-where-mesa-sets-0x80) | S2, S4 | Lost diagnostics; a recorded register divergence | Bookkeeping: amend the memories (C7); C6 says nothing waits on it |
| 5 | [P17](#p17-s3--irees-transient-buffer-cache-kept-growing-after-a-functions-first-call-on-qdq-bert-and-qwen3-prefill-fixed-latency-still-to-measure) | S3 | The transient-buffer cache kept allocating after call 1 (BERT, Qwen3 prefill). Fixed: deallocas give memory back in program order behind a frontier, and the counts are flat from call 1 on four models | Re-run the paused latency rounds, then close |
| 6 | [C19](#c19-s4--qwen3-prefill-segfaults-on-an-all-zero-attention_mask) | S4 | Qwen3 prefill segfaults on an all-zero `attention_mask`, CPU-only build too | Find the out-of-bounds read; decide whether the import should clamp or reject |

**What the ranking assumes.** The offload now beats a fair `--no-offload` arm
on every surveyed model, so a new offload's bar is "does this op do more work
than its dispatch costs", not a rule about site counts (the old P8 law, kept
in the archive: the cost is flat per dispatch and parallelises). Coverage
gaps that leave big ops on the CPU (P11 and P12, both closed since)
rank above the last few percent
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
| P1 | S3 | One fd is one scheduler entity is one core: the N-context pool, fan-out and `home` placement are built, and `auto` (one context per NPU core, 3 on RK3588) is the default core count. CTS and the conv, pooling and matmul e2e gates byte-identical at 1 and 3; eight models byte-identical, level or faster at 1000 MHz (ViT 1.12x, Qwen3 decode 1.72-1.80x, prefill 1.11-1.16x). Siblings cost device memory and first-call time only where work fans out to them (0.23-1.0 GB, +57-417 ms). Two fixes on the way: the home worker is no longer pinned to one core (MobileNetV2 QDQ's loss), and the weight cache budget really caps sibling windows (reserved at admission, asked by LLM heads too; decode at 512 MiB was 2x slower than N = 1, now 1.40x faster). M3 (kernel-side placement) not built | 2026-11-30 |
| P2 | S3 | Cross-op chaining proven for fp16; ResNet50 169 -> 114 ms bit-identically | 2026-09-08 |
| P5 | S3 | A pool submit does not cost 507 ms on this board | 2026-09-04 |
| P6 | S3 | Constant-weight repacking (30% of MobileNetV2 fp16) closed itself | 2026-09-07 |
| P7 | S2 | Depthwise: demote on by default, pads fold; MobileNetV2 10.0 ms, 3.1x faster than `--no-offload` | 2026-11-25 |
| P8 | S2 | The offload's cost is a flat per-dispatch tax that parallelises. Mechanism stands; the "offload loses" verdict was starved-core int8 and is superseded | 2026-11-25 |
| P9 | S2 | Every IREE transient was a fresh GEM object; reuse made R50 int8 1.46x faster | 2026-11-23 |
| P10 | S3 | The CPU softmax tile lever was superseded by the softmax deferral (#130/#134): no `linalg.softmax` is left in any surveyed attention but BLIP's 16-token text one, and the best bit-identical tile on the new dispatches is ~3 ms per BLIP. `def2` (blip-attention-cpu-ops.md D1) is the remaining lever | 2026-11-29 |
| P11 | S3 | Matmuls past 4096 M or N: M is policy (plans and gates exact to 16384, but SegFormer is slower offloaded, so admission stays 4096); N splits into 4096-channel jobs, every LM head offloads, and at N > 1 matmuls of 1 MiB+ split one slice run per core (#196/#201/#202). `home` is now the default placement at N > 1 (round robin was 1.13-8.3x slower); the default core count stays 1. At N = 3: Qwen3 decode 147 -> 83 ms, prefill 717 -> 618, BLIP 742 -> 699, ViT 186 -> 164, bit-exact | 2026-11-30 |
| P12 | S3 | `Conv1d` lowers through the H = 1 2-D path: Whisper-tiny's stem convs on the NPU, bit-exact, 625 -> 592 ms; the placement report names every contraction that was never a candidate. Kernels above 3 at stride > 1 (wav2vec2) still need admission work | 2026-11-29 |
| P13 | S3 | SmolLM2 prefill was slower than Qwen3's because its 49152-wide `lm_head` ran on the CPU (1.39 s of 1.77 s); offloaded by P11 it is 376 ms at N = 1 and 348 ms on three cores, about half of Qwen3's. Its eager attention and `slow_memcpy` sites stay on the CPU, a property of the export | 2026-11-30 |
| P14 | S3 | QDQ BERT-base 128 went 55.5 -> 40.0 ms through levers 6, 4, 5, the i64 head-split transposes and 2b (GELU in FFN up's DPU pass through the LUT; FFN up and FFN down chain on the NPU); 1.70x the fair CPU arm. Levers 5 and 2b drop one rounding each (cos vs f32 up); lever 7 is a measured non-lever | 2026-11-30 |
| P16 | S3 | Dispatch scratch is taken when the command buffer executes, not when it is recorded, and given back when the last dispatch naming it completes: allocations stop after call 1 on four models at 1 and 3 cores, `warm_up` makes one call, steady-state scratch fell from a whole inference's worth to about one dispatch's (ResNet50 43.7 -> 4.7 MiB, Qwen3 prefill at 3 cores 496.5 -> 68.5). CTS and the conv, pooling and matmul gates pass, byte-identical to main at 1 and 3; model outputs byte-identical; steady state level | 2026-12-01 |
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

---

## P17 (S3) — IREE's transient-buffer cache kept growing after a function's first call on QDQ BERT and Qwen3 prefill: fixed, latency still to measure

Found 2026-12-01 while closing P16 [measured]. With scratch taken at execute
time, `warm_up`'s single call sizes the scratch pool for every later call on
all four measured models. It did not quite reach steady state on two of
them: after one call, QDQ BERT-base 128's first real call was up to 2 ms
above steady, and Qwen3-0.6B prefill's at `ROCKET_NPU_CORES=3` 19-29 ms
(3-5%). What still grew was the `buffer cache` (`buffer_cache.rs`, P9), the
driver's free list of GEM objects behind IREE's `queue_alloca` transients.

**Cause [verified].** A trace of every take, give, alloca, dealloca and
destroy, split by call (`ROCKET_BUFFER_TRACE=1 RUN_CALL_MARKERS=1`, read
with `tools/buffer_trace.py`), shows QDQ BERT making the same 49
`queue_alloca`s every call, all of three sizes (96, 288 and 384 KiB). No size
appears only after call 1. What changes is how many are out at once:

- Counted as freed when the program issues each `queue_dealloca` (program
  order), the peak is 6 (4 / 1 / 1) on every call.
- Counted as freed when the GEM object actually came back, it was 35 on
  call 1, 42 on call 2 and 48 on call 3 (25 / 11 / 12).

Every fresh allocation after call 1 was for a size that already had 8-24
objects out, all of them waiting on a dealloca that had been issued but not
yet run. `queue_alloca` took memory as soon as it was issued, while
`queue_dealloca` gave it back only when its waits were reached. So the set
was everything the host had issued minus everything the device had finished,
and it grew with how far the host ran ahead. That distance is shortest on
call 1, when every dispatch is planned. It is P16's record-ahead again, one
layer up. This confirms the hypothesis filed here, a peak-live difference.

**Fix [verified].** `queue_dealloca` gives its GEM object back to the cache
when it is *issued*, together with its wait list as a frontier
(`buffer::give_back_ordered`). Only `queue_alloca` may take an entry whose
frontier is still pending (`allocator::allocate_behind_frontier`), and it
adds the frontier to its own waits. Its signal, which everything using the
new buffer waits on, therefore comes after the old buffer's last use. This is
IREE's own death-frontier contract for pools. Synchronous `allocate_buffer`
and `trim` only ever see entries that are free now, and an entry whose
frontier failed is never handed out. `ROCKET_BUFFER_ORDERED=0` restores
give-back at destroy in the same binary.

**Measured 2026-12-01** on orangepi (NPU 1 GHz, cpus 4-7, `examples/run.rs`,
the P16 models). Fresh buffer-cache allocations after 1 / 2 / 6 calls, one
`ROCKET_PROFILE` process per count. "Base" is P16 (`d8163b1`, merged to main as #244, driver unchanged); "off"
is this change with `ROCKET_BUFFER_ORDERED=0`, which matched base:

| Model | cores | main `9770bff` | base | this change |
|---|---|---|---|---|
| QDQ BERT | 1 | 31 / 42 / 49 | 37 / 47 / 49 | 9 / 9 / 9 |
| QDQ BERT | 3 | 33 / 45 / 49 | 38 / 45 / 50 | 9 / 9 / 9 |
| Qwen3 prefill | 1 | 199 / 219 / 229 | 216 / 226 / 229 | 68 / 68 / 68 |
| Qwen3 prefill | 3 | 148 / 186 / 221 | 165 / 213 / 226 | 68 / 68 / 68 |
| MobileNetV2 fp16 | 1, 3 | 11 / 11 / 11 | 11 / 11 / 11 | 10 / 10 / 10 |
| ResNet50 fp16 | 1, 3 | 32 / 32 / 32 | 32 / 32 / 32 | 20 / 20 / 20 |

The counts are flat from call 1 on every model, and lower: the cache now
holds the program-order working set. For BERT that is 6 transients of about
1.0 MiB, where it used to hold up to 48 (about 9.9 MiB).

Correctness: the HAL CTS (buffer 20, command_buffer 37, core 28, queue 41,
conv schema 10, queue x50) has 0 failures at `ROCKET_NPU_CORES` 1 and 3.
All 96 profile runs (four models; main, base, this change and off; 1, 2 and
6 calls; 1 and 3 cores) give one output digest per model. The conv, pooling
and matmul e2e gates were not run.

**Next step.** Latency was paused for a sibling session's survey: the
interleaved base / this change rounds, cold and after one `warm_up`, at 1
and 3 cores. Only BERT's rounds ran, and one of its cold runs was disturbed
mid-run by outside load, so all four models need rerunning. In BERT's clean
runs, the first call after `warm_up` was 0.4-0.8 ms below its run's median
at 1 core (base: -0.4 to +1.6) and -0.4 to +0.5 at 3 cores (base: +1.3 to
+1.8). Steady medians were level (38.0 vs 38.1 and 37.4 vs 37.6 ms, medians
of the runs). Then close this entry, update `rocket-runtime/rust/README.md`'s
warm-up table, and drop the P17 caveat from `Function::warm_up`'s docs. Board
scripts: `orangepi:~/p17-2026-12-01/` (`ab.sh` with arms main / base / new /
off, `prof.sh`, `time.sh`, `cts.sh`).

## C19 (S4) — Qwen3 prefill segfaults on an all-zero `attention_mask`

Found 2026-11-30 by warming Qwen3-0.6B prefill (seq 128, past 0) with zeros
[verified]. `iree-run-module` itself segfaults (rc 139) whenever
`attention_mask` is all zeros, on the NPU module and on the `--no-offload`
CPU module alike. Zero `input_ids` and `position_ids` with the real mask run
fine. So it is the compiled model's CPU code, not the NPU path. The likely
mechanism is ORT's GQA form computing a sequence length from the mask (its
sum minus one, so -1) and gathering with it unchecked [hypothesis].

An all-zero mask is not a meaningful input, but a segfault is a poor answer
to it, and anything that feeds zeros by default trips on it. That includes
the Rust binding's `WarmUp::Shapes`, whose docs now say to warm such a model
with representative inputs.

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
