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
placement default) on 2026-11-30; the ranks below were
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
| 1 | [P14](#p14-s3--qdq-bert-lever-2b-still-open-of-480) | S3 | QDQ BERT lever 2b | 2026-11-30: levers 6, 4, 5 and the i64 head-split transposes took 55.5 -> 48.0 ms (5 drops one rounding, cos vs f32 up); lever 7 is a measured non-lever. 2b step one done: the DPU LUT runs bit-exact inside the requantized conv. Next: the rest of 2b (-5 to -6 ms), multi-day and planned in qdq-bert-profile.md |
| 2 | [P3](#p3-s3--whole-bo-cache-sync--pages-not-bytes-the-regcmd-and-constant-buffer-halves-are-resolved-output-and-replica-syncs-remain) | S3 | Remaining whole-BO syncs | Needs an offset/length in `PREP_BO`/`FINI_BO`; none is a large share of any model |
| 3 | [P4](#p4-s3--the-cbuf-reuse-bits-work-and-buy-nothing-as-tiled-today-the-cost-they-were-meant-to-cut-is-streamed-weights-re-fetched-once-per-output-row) | S3 | Grouped-Cout tiling: ~8% on Wide ResNet50 only | Only if a model with 7+ row tiles at 3x3 `Cin` 512+ matters |
| 4 | [P1](#p1-s3--one-fd-is-one-scheduler-entity-is-one-core) | S3 | Kernel-side placement (M3); the default core count is still 1 | Since P11 closed (2026-11-30), N = 3 with the default `home` placement is level or faster on 7 of 8 models (ViT 1.13x, Qwen3 decode 1.78x) and within noise on MobileNetV2 QDQ. Before defaulting to `auto`: the HAL CTS and the conv and pooling e2e gates at N = 3, and the memory cost of resident sibling windows |
| 5 | [D1](#d1-s4--the-fc-lowering-here-and-in-the-notes-use-opposite-geometries-and-this-one-may-be-better), [D2](#d2-s4--the-int8-cbuf-bank-slack-was-found-twice-from-two-directions) | S4 | Two geometries and two bank-slack rules to reconcile | Paper exercises; D1 is 12 ViT sites |
| 6 | [C7](#c7-s2--several-instruments-the-memories-describe-as-shipped-do-not-exist), [C6](#c6-s4--dpu_bs_ow_op-ships-as-zero-including-depthwise-where-mesa-sets-0x80) | S2, S4 | Lost diagnostics; a recorded register divergence | Bookkeeping: amend the memories (C7); C6 says nothing waits on it |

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

**2026-11-30 (P11, in the archive):** command buffers now stay on context 0
by default (`ROCKET_PLACEMENT=home`), and only fanned-out work runs on the
siblings; `ROCKET_PLACEMENT=round-robin` restores M1. Under round robin a
sibling re-staged each dispatch's compiled weights every dispatch, which is
what made N = 3 lose (QDQ BERT +9 ms, Qwen3 decode 690 ms). At home N = 3
is level on BERT (53.5 vs 53.4 ms) and 1.13x on ViT, and the default core
count stays 1 (the reasons are in P11's entry).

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

## P14 (S3) — QDQ BERT lever 2b still open, of 48.0

QDQ BERT-base at 128 went 89.8 -> 55.4 ms through levers 3a, 2, 3 and 1,
-> 53.4 ms through lever 6, -> 50.9 ms through lever 4, -> 48.9 ms
through lever 5 and -> 48.0 ms through the i64 head-split transposes
([qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), final state at the
top). Its fair CPU baseline, which lever 4 speeds as well, is 67.9 ms, a
1.41x lead. The levers, with the table's own estimates:

| lever | est. | basis | note |
|---|---|---|---|
| 6. Cache the constant bias pack and the per-site record | -3 to -4 ms | `pack.bias` 2.0 + `record` 2.8 ms [measured] | **Done 2026-11-30: -2.2 ms, bit-exact** (below) |
| 4. Softmax with an int8 exp table | -3 to -4 ms | 20 cycles per element today -> ~8 [projection] | **Done 2026-11-30: -2.7 ms (-30 ms at 384), bit-exact** (below) |
| 5. Fold the Q/K/V bias into the NPU requant | -3 to -3.5 ms | 36 dispatches, 3.5 ms [measured] | **Done 2026-11-30: -2.0 to -2.5 ms (-4 at 384), one rounding fewer** (below) |
| Head-split transposes left by 5 | -1.5 ms | 36 dispatches [measured] | **Done 2026-11-30: -0.8 ms (-3 at 384), bit-exact**: Q/V moved as i64 words (below) |
| 2b. GELU in the FFN-up epilogue on the NPU (DPU LUT) | -16 to -18 ms; -5 to -6 at 48.9 ms | [projection] | **Step one done 2026-11-30: the LUT runs bit-exact inside the requantized convolution** (below). The rest is multi-day and planned |
| 7. One dispatch per LayerNorm instead of two | about -1 ms | | **Measured non-lever 2026-11-30**: IREE's fused LayerNorm is slower (below) |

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

**Lever 4, done (2026-11-30).** Measured in
[qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), "Lever 4, measured".
- **Premise held.** The softmax input is `DQ(s) + select(mask, 0, -inf)`,
  with `s` the int8 `Q·Kᵀ` requantization. IREE re-raised it into one
  `linalg.softmax` dispatch per layer: 5.95 ms of wall, 19.7 cycles per
  element.
- **The pass.** `rocket-tabulate-int8-softmax` takes the row max on the
  int8 codes (`maxsi`, masked codes out). It replaces the `exp` with a gather
  from a `[256 x 256]` f32 table indexed by (row max, code); a masked position
  reads 0. The sum, division, NaN guard and quantize are unchanged.
- **Why `[256 x 256]`.** The table has to be 2-D: `fl(g(a) - g(b))` is not a
  function of `a - b`, so a 256-entry table is not bit-exact. Its `exp` is a
  replica of MLIR's Cephes approximation, the one IREE's CPU backend uses, so
  every entry is the old value.
- **Results.** QDQ BERT 128: 53.6 -> 50.9 ms. Symbolic 1:512: 69.1 -> 65.9 ms
  at 128 and 276 -> 247 ms at 384. The fair CPU arm goes 71.6 -> 67.9 ms. All
  byte-identical, with both a full and a partial attention mask.
- **Other models.** ResNet50/MobileNetV2 int8, BERT f32, ViT, BLIP and Qwen3
  decode compile to the same bytes apart from the build record's hashes.
- **What is left.** The softmax is now 3.2 ms, 10.4 cycles per element. That
  is two `fdiv`s and two scalar gathers per element, plus a separate
  code-max dispatch (0.21 ms) that IREE will not fuse into the
  sum's dispatch.

**Lever 5, done (2026-11-30).** Measured in
[qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), "Lever 5, measured".
- **The fold.** `FoldProjectionBias` (in `rocket-fuse-qdq-conv`, ahead of
  `FuseQdqMatmul`) rewrites `Q2(c * T(DQ1(Q1(x @ W)) + b))` as
  `T(Q_{s2/c}(x @ W + DQ(round(b / (sx * sw)))))`. The bias rides the NPU's
  BS plane, the scale folds into the output scale, and the head split is an
  int8 reshape plus transpose. It accepts a `tensor.reshape` head split, so
  symbolic imports get it too.
- **Offload-only.** Under `rocket.no_npu` it stands down: on the CPU, IREE
  fused the int8 transpose into the matmul dispatch and lost the data-tiled
  ukernel (68 -> 144 ms).
- **Results.** QDQ BERT 128 goes 50.9 -> 48.9 ms (-2.0; -2.5 in a second
  run). Symbolic goes 65.8 -> 63.2 ms at 128 and 248 -> 244 at 384. The
  head split costs 3.6 -> 1.5 ms of wall.
- **Not bit-exact.** One rounding fewer: cos against f32 rises on every
  row, and against ORT-QDQ it is within 0.003 (0.9895 at 128).
- **Other models.** QDQ and int8 CNNs, BERT f32, ViT and BLIP build to the
  same bytes apart from the library hash.
- **What was left.** The int8 transposes, 1.5 ms; the Q/V ones now move
  i64 words (below).

**Head-split transposes (2026-11-30).** Measured in
[qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), "The head-split
transposes, measured".
- **Moved as i64.** The Q/V transposes only move whole 64-byte rows, but
  IREE's CPU codegen moved them a byte at a time. `FoldProjectionBias` now
  bitcasts the codes to i64, transposes and bitcasts back. QDQ BERT 128 goes
  48.9 -> 48.0 ms, symbolic 384 243 -> 240 ms, symbolic 128 flat. Outputs
  are byte-identical; every other surveyed module is the same bytes.
- **Not built.** The NPU writing `[12, 128, 64]` needs 12 channel-slice
  tasks per projection, and K a transposed write the DPU cannot do. The
  multi-use encoding fusion flag, which folds the packs into the
  transposes, is in the noise.

**Lever 7, not a lever (2026-11-30).** Measured in
[qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), "Lever 7, measured:
not a lever". IREE fuses the LayerNorm pair only under
`--iree-dispatch-creation-enable-aggressive-fusion`. That flag is
module-wide, and under it the embedding LayerNorm overflows the 32 KiB stack
limit and an attention zero-point sum trips the large-vector check. The
fused LayerNorm it builds is also slower: 0.200 ms standalone against 0.175
for the pair. A one-pass `E[x^2] - mean^2` form would fuse by default, but
it changes the numerics for well under 1 ms.

**Lever 2b, step one (2026-11-30).** Measured in
[qdq-bert-profile.md](agent-docs/qdq-bert-profile.md), "Lever 2b, step one,
measured".
- **The hypothesis holds.** `conv_requant_lut_gelu_hw.rs` patches the
  shipped requantized 1x1 program so that BN maps the biased accumulator
  into the LUT's fixed domain, EW runs the LUT, and OUT_CVT requantizes the
  Q15 result. Run with BERT's 12 GELU quantizations, a table whose nodes sit
  on the input codes reproduces lever 2's CPU table on all 3072 codes
  (atol = rtol = 0). A continuous table is off by one on 8 codes, each within
  0.0086 of a rounding boundary.
- **Worth less now.** Levers 2 and 3 have taken most of the projected 16-18
  ms. What is left is the 4.7 ms GELU dispatch plus one submission per
  layer, about -5 to -6 ms.
- **Stopped at the plan.** The rest is an ABI change, a compiler fold
  shaped like lever 5's, a HAL builder change and a library rebuild:
  multi-day. The plan is in the profile section. The fused form drops `Q1`
  as lever 5 dropped one rounding, so it is gated against f32 and ORT, not
  bit-exactly.

**Measured non-levers** (do not retry): one dispatch per LayerNorm
(lever 7, above); IREE's multi-use encoding fusion; `ROCKET_NPU_CORES=3`
is +9 ms under round robin (every dispatch is serial), and flat (53.5 vs 53.4 ms)
under the `home` placement that is the default since 2026-11-30 (P11);
`cortex-a76` alone is in the noise once lever 1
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
