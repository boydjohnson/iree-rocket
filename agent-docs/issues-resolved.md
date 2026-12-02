# Closed issues: narratives and measurements

Moved out of `ISSUES.md` on 2026-11-29, verbatim apart from this header. That
file is what is still open, ranked; this one is what was settled and how, with
the measurements behind it. Code comments, tests and other docs cite these by
ID ("ISSUES.md C15"), so `ISSUES.md` keeps an index that maps each closed ID
to its outcome and points here.

Contents, in file order:

- **P8**, the per-dispatch cost law. Closed as a verdict, 2026-11-25; the
  mechanism stands.
- **Closed, narratives kept**: P2, P7, C15, P10, P12, P15, P13, P11, P14, P1, P16, P17, C20, whose full text
  other files cite.
- **Resolved**: everything else, newest first.
- **Suggested order, as of 2026-11-27**: the old priority list, kept for its
  record of verdicts that were overturned (P7, P8) and what moved them.

Heading text below still says "ISSUES.md" and "this file" in places; read
those as this file or `ISSUES.md` by context. Severity tags are as in
`ISSUES.md`: S1 wrong results reach a user, S2 a developer or a measurement,
S3 performance, S4 hygiene.

---

## P8 (S2) — the offload's cost is a flat per-dispatch tax that *parallelises*; the dispatches the offload adds are not it, and `taskset -c 4,5` doubles the deficit it reports

**Superseded 2026-11-25 as a verdict; the mechanism stands.** The
re-measurement in Suggested order item 2 found the offload faster than a
fair, like-for-like CPU build on all ten surveyed models (P7 has
MobileNetV2 at 3.1x precision-matched). Read "no configuration beats the CPU"
and "more sites make the model slower" below as the starved-core int8
reading of 2026-09, not a current law. What still holds is the cost model:
a flat per-dispatch tax that parallelises.

Measured on `planck` 2026-09-05 [verified], one MobileNetV2 int8 model
(`mnv2.int8.mlir`) through the rocket-compiler pipeline, governor
`performance`, NPU IRQs on cpu6, the post-C8 board binary, and every arm gated
on all three NPU cores reading `suspended` before it starts. This was started
as M4's lever 1 ("layout propagation ... this is the whole game") and it
refutes it.

### The law: cost is linear in offloaded convolutions and flat per convolution

Same model, same pipeline, only the matcher list changed, app on cpu4-5:

| arm | NPU sites | ms/inference | over CPU-only | per NPU site |
|---|---:|---:|---:|---:|
| `int8.cpu` (M4's like-for-like build) | 0 | 132 | — | — |
| `int8.dwonly` (depthwise matchers only) | 13 | 211 | 79 | **6.1 ms** |
| `int8.denseonly` (dense int8 matchers only) | 34 | 398 | 266 | **7.8 ms** |
| `int8.base` (everything) | 50 | 500 | 368 | **7.4 ms** |

`132 + 7.4 x sites` fits all four. The tax does not care *which* convolution:
a 7x7x1344 depthwise costs what a 112x112x144 1x1 dense costs. It also matches
`ROCKET_PROFILE`'s own `outside` figure exactly -- 7.46 ms averaged over 549
dispatches.

### Three things that should have removed it, and did not

Each is a real, working mechanism, verified in the IR; each is worth close to
nothing on the clock.

| change | dispatch sites | ms/inference (cpu4-5) |
|---|---:|---:|
| `int8.base` | 265 | 501–514 |
| + transpose propagation before the matcher loop | 263 | 498–501 |
| + `inline` on the `@call_rocket_*` wrappers | 249 | 478–495 |
| + int8 epilogue as `linalg.generic`, fused | **145** | 479–487 |
| epilogue **deleted outright** (wrong results, an upper bound) | 171 | 467–483 |

**Scope, stated precisely.** M4's lever 1 bundles two different mechanisms
under one name: the *compiler*-level NCHW/NHWC transposes stranded around each
opaque Rocket call (its "172 transposes and 39 memcpys"), and the *driver*-level
NC1HWC2 round trip between chained NPU dispatches (its "820 ms of compaction",
which is P2's cube aliasing). **Only the first is tested here.** The second is
untouched and still open — but the profile now bounds it: `compact` is 1.03 ms
of the ~10 ms an offloaded convolution costs, so P2 cannot be more than about a
tenth of the deficit even if it removes the round trip entirely.

1. **The transposes are free.** `iree-global-opt-propagate-linalg-transpose`,
   run inside the transform spec *before* the matcher loop claims the convs,
   really does make the whole activation chain NHWC:
   `broadcast -> transpose -> conv -> transpose -> requant(NCHW)` becomes
   `conv -> requant(NHWC)`, and `elementwise_transpose_144x12544_i32xi32xi8`
   becomes `elementwise_12544x144_i32xi32xi8`. M4 counted 172 of those. Removing
   them is worth **0%**, because a transpose fused into an elementwise op that
   has to run anyway moves the same bytes in a different order. (It also costs
   the classifier matmul its offload: propagation folds the constant RHS
   transpose into the matmul's indexing maps, giving the N-K form that
   `@match_rocket_matmul` correctly declines. So it is not landed.)
2. **The dispatch count is not the cost.** Cutting 120 of 265 sites buys 4%.
3. **Neither is the epilogue.** Deleting the `%raw + %init` add and the
   full-size `linalg.broadcast` that feeds it -- the ceiling on any fusion or
   hardware-bias fix for it -- buys 7%.

So "17 offloaded convolutions cost +112 net dispatches, and that is what the
5079 ms of `outside` is" (M4) is **wrong** — `outside` contains no driver
compaction at all, and the dispatches it does contain are not what costs. The dispatch count and the cost
happen to correlate because both scale with the number of offloaded
convolutions; ablating one without the other separates them.

### What does move it: CPU slots

| | cpu4,5 | cpu4-7 | cpu0-7 |
|---|---:|---:|---:|
| `int8.base` | 501 / 509 ms | 321 / 318 ms | 262 / 265 ms |
| `int8.cpu` | 130–132 ms | 130–131 ms | — |

**The CPU-only arm does not care how many cores it gets and the offloaded arm
nearly halves.** `ROCKET_PROFILE` says where: per NPU dispatch, `outside` goes
7.46 -> 3.36 -> 2.83 ms across the three, while every phase the driver owns is
flat (`compact` 1.03 / 1.06 / 0.88, `record` 0.72 / 0.81 / 0.48, `wait.npu`
0.71 / 0.75 / 0.55). None of the win is in this driver.

The reading that fits: the CPU-only build is a serial chain of large fused
kernels with few workgroups each, so it is latency-bound and two A76s are
already enough; the offloaded build's extra work is unfused per-element passes
over `i32` tensors, which is embarrassingly parallel and starves on two cores.
The offload is losing to *unfused epilogue work*, not to dispatch overhead --
and every offload number this repo has ever quoted was taken at `taskset -c
4,5`, which is the configuration that punishes it most. **The deficit is 3.9x
at two cores and 2.0x at eight.** Quote both, or quote the core count.

### 284 threads per inference, and pooling them is a wash

`strace -f -c` over one inference counts **284 `clone3`** against 50 NPU
dispatches: `device::run_after_wait` does a `std::thread::spawn` for every
`queue_*` operation whose wait is not already satisfied, and `queue_alloca` /
`queue_dealloca` / barriers vastly outnumber `queue_execute`. Each carries a
stack `mmap`, an `mprotect`, `set_robust_list`/`rseq`, and a `munmap`.

Replacing the spawn with a condvar worker pool (same blocking semantics -- a
new worker whenever every existing one is busy, so nothing serializes) cut it
to **282 threads for a whole 11-inference run** instead of ~3200, and measured
**-3% at cpu4-5 and +3% at cpu4-7**, consistently, three passes each. Not
landed. The likely reason it does not help is that a freshly spawned thread
starts runnable on the waker's own CPU while a parked one has to be woken and
possibly migrated; the creation cost it saves was never the problem. Recorded
so the idea does not get re-derived.

### What landed

The int8 epilogue is a plain `linalg.generic` instead of a hand-written
`flow.dispatch.workgroups`, and `@__transform_main` runs `inline` on the
`@call_rocket_*` wrappers. Both halves are needed: a pre-formed dispatch is
opaque to dispatch-region formation, and a `linalg.generic` left inside a
never-inlined `util.func` just becomes its own dispatch (P6 item 2's trap).
Together IREE fuses the epilogue with the zero-point correction and
requantization that follow it, const-eval hoists the depthwise HWC->CHW filter
transpose that had been running as 13 CPU dispatches per inference over
constant weights, and MobileNetV2 int8 goes **265 -> 145 dispatch sites**.

Measured 2026-09-05 with each arm run **first** in half the passes, because
the original A/B always ran `landed` second and this board drifts within a
sequence. Six runs of each arm at each core count, medians:

```text
                    cpu4-5                          cpu4-7
  int8.base     498 506 509 506 506 507  -> 506   318 316 315 319 318 313  -> 317
  int8.landed   446 488 480 475 500 476  -> 478   285 291 292 286 281 288  -> 287
                        -5.5%                            -9.5%
```

The sign is the same in both orders (base-first: 506 vs 480 and 317 vs 289;
landed-first: 506 vs 476 and 317 vs 285), and at cpu4-7 the two distributions
do not overlap at all. `int8.base` is the tighter of the two, 313-319 ms across
six runs.

**Where the difference is, per NPU dispatch, at cpu4-7:**

```text
  phase          int8.base   int8.landed
  outside          3.512        2.970      <- all of it
  execute          2.802        2.775
    record         0.871        0.842
    compact        1.101        1.117
    wait.npu       0.745        0.736
    pack.input     0.214        0.215
    quiesce        1.062        1.061
```

Exactly as the change predicts: it removes CPU dispatches and touches nothing
the driver does, so the gain is entirely in `outside` and every driver phase is
flat. The weight cache is the independent confirmation that the inlining
worked -- **478 misses over 34 inferences becomes 49 over 35**, one per binding
on the first inference only. Those 429 recurring misses were the depthwise
filter transposes: each inference produced a fresh transient buffer for the
transposed filter, so the packed-coefficient cache could never hit it.

**The per-op table is unchanged**, as it should be: it only covers phases the
driver owns, and this change touches none of them. It does refine P2's bound,
though, because compaction is *concentrated* rather than spread. Worst op,
`int8.base` at cpu4-7, 35 calls:

```text
  conv int8acc 112x112x24->144 k1x1 s1   31.5 ms/call   npu 6.9   compact 18.1
```

18.1 ms of compaction on one op against a 1.10 ms average over all 1700
dispatches -- this single convolution is a third of the model's entire
`compact` total. So "P2 caps at ~10%" is right for the model and wrong for the
op: a cube-aliasing fix would be worth little on the 7x7 tail and most of
`112x112x24->144`. Pick the shapes before building it. (These figures are
within noise of the ones M4 recorded at cpu4-5 -- 32 ms/call, 7 ms NPU, 17.7 ms
compaction -- which is itself the point: nothing about this phase moved.)

**Instrument warning.** `ROCKET_PROFILE=1` is not safe for an A/B at cpu4-5. It
makes `int8.base` *faster* (478 ms median profiled against 506 unprofiled) and
erases the whole difference (base 476/478/480 against landed 479/480/485,
three interleaved passes). That is consistent with the rest of this issue --
two CPUs is a scheduling-starved configuration, so an instrument that adds a
mutex and a yield per phase changes the thing it is measuring. At cpu4-7 the
profile and the un-profiled A/B agree. Use `ROCKET_PROFILE` for composition,
and a plain interleaved run for totals.

Logits are **bit-identical** to the pre-change build (all 1001, max|diff| 0.0)
— the change is purely structural. fp16 is unaffected in placement (37
NPU sites either way, 148 -> 145 CPU sites from the inline alone); its own
epilogue still carries a genuine `f16 -> f32` widen and was left alone.

### Measured 2026-09-06: the requantized path makes the int8 offload FASTER than the CPU

This is P8's lever 1, built and measured. **MobileNetV2-static-int8 with 29 of
its 34 dense convolutions on the requantized path is 1.54x faster than a
like-for-like CPU build on a full machine**, where the accumulator build it
replaces was 1.5x *slower*. Same model, same input, same pipeline; the only
difference between the two offload arms is `rocket-fuse-int8-requant-epilogue`
and the raised channel bounds.

Protocol, because a number here means nothing without it: `planck`, governor
`performance` on both A76 clusters, `iree-benchmark-module
--benchmark_min_time=3s`, six interleaved passes with the arm order rotating
each pass so no arm is ever always second, a quiet-NPU wait and a 2 s dwell
before every run. The CPU arm is `rocket-compiler --no-offload`, not plain
`iree-compile` (see the NHWC baseline trap). Medians of six:

| cpus | cpu-only | accumulator | requantized | requant vs cpu | requant vs accumulator |
|---|---:|---:|---:|---:|---:|
| `4,5` | 277.5 ms | 485.0 ms | 371.5 ms | 1.34x slower | **-23.4%** |
| `4-7` | 277.0 ms | 283.0 ms | 198.0 ms | **1.40x faster** | **-30.0%** |
| `0-7` | 267.0 ms | 240.5 ms | 173.5 ms | **1.54x faster** | **-27.9%** |

Spread is tight (the `0-7` requantized arm is 172-177 ms across six passes)
and the CPU arm is 267 ms in all six.

**Where the win is, from `ROCKET_PROFILE` at `0-7`** -- composition only, one
run each, which is what that instrument is for:

| phase | accumulator | requantized | delta |
|---|---:|---:|---:|
| `compact` | 50.3 ms | 21.0 ms | **-29.3** |
| `outside` | 182.5 ms | 162.5 ms | -20.0 |
| `wait.npu` | 43.4 ms | 30.6 ms | -12.8 |
| `record` | 34.4 ms | 26.2 ms | -8.3 |
| `pack.weights` | 65.8 ms | 65.8 ms | 0 |

Both arms issue the same 47 NPU dispatches, so none of this is dispatch count.
The largest single term is **compaction, more than halved**, which is the
mechanism working exactly as stated: the accumulator path writes `i32` through
128-byte native accumulator blocks, the requantized path writes `i8` into
16-byte slots, so there is a quarter of the output traffic to compact. `outside`
falls because the CPU requantization epilogues are gone, and the device itself
is quicker writing `i8`.

**What this does and does not overturn.** P8's law -- cost is flat per offloaded
dispatch and it parallelises -- still holds in shape: at `4,5` the requantized
arm is still 1.34x slower than the CPU, and the offload still needs cores. What
changed is the constant. The right reading is P8's own: the deficit was `i32`
activation traffic and unfused epilogues, and removing them removes it.
`pack.weights` at 65.8 ms is now the largest driver-side phase in both arms and
is untouched by this work -- it is the next thing to look at, and the weight
cache reports 0 hits over 49 misses, which is worth a look on its own.

### Where the remaining time is, and two levers measured to be worth nothing

Measured 2026-09-06 on the requantized build, after it started beating the CPU.

**`pack.weights` is a cold-start cost, not a steady-state one.** The single-run
profile shows 65.8 ms and reads like the largest driver phase; over 35
inferences it runs **49 times in total**, once per weight binding, with the
weight cache reporting **1666 hits, 49 misses**. It is doing exactly what
`weight_cache.rs` says it does. The visible effect is on the first inference
only:

    1 iteration    262 ms
    3 iterations   214 ms
    50 iterations  176 ms

So packing the coefficients at compile time -- expressing the blocked layout
as MLIR on the constant filter and letting const-eval fold it, with a
`Conv2DDef` flag telling the driver to skip its packer -- would buy about 68
of the ~86 ms cold-start penalty and 7.5 MiB of driver cache, and **nothing at
all in steady state**. Worth doing for first-inference latency; not a
throughput lever. Weigh it against carrying a second implementation of the
blocked coefficient layout, which is the kind of duplication that produced the
depthwise tap-major bug.

**Done 2026-09-10** (COMPILER_ROADMAP.md 6.3), without the second
implementation: the packers moved into `rocket_core::weights`, and the
`rocket-pack-weights` pass calls them over `rocket-plan-ffi`. Measured on the
fp16 survey models: MobileNetV2 `pack.weights` 39.8 ms and the 6.5 MiB cache
gone, cold wall 184-195 -> 146-149 ms; Wide ResNet50 815 ms gone, 1290 ->
551 ms; bit-identical.

**Transpose propagation is still worth nothing, re-measured under conditions
that had changed.** P8 measured `iree-global-opt-propagate-linalg-transpose`
at 0% when every transpose fused into an `i32` epilogue that had to run
anyway. Those epilogues are now gone for 29 convolutions, so the premise
looked different and it was re-run. It is not:

| placement | 4-7 | 0-7 |
|---|---:|---:|
| shipped (29 requant / 5 accumulator) | 198.0 ms | 172.0 ms |
| + propagation, after the fusion pass | 196.0 ms | 175.5 ms |

-1.0% and **+2.0%**, six interleaved passes each, and it costs the classifier
matmul its offload exactly as P8 recorded (propagation folds the constant RHS
transpose into the matmul's indexing maps). Running it *before* the fusion
pass is worse still: it rearranges the epilogue chain enough that
`rocket-fuse-int8-requant-epilogue` declines, and placement inverts to 5
requantized / 29 accumulator. The transposes remain fused into elementwise
passes that run regardless. **Do not spend on this a third time.**

**What the CPU is actually doing**, 93 dispatch sites in the shipped build,
by kind:

| count | kind |
|---:|---|
| 13 | `elementwise_i32xi32xi32xi8` |
| 12 | `elementwise_transpose_i8` |
| 10 | `slow_memcpy` |
| 9 | `elementwise_i8` |
| 5 | `transpose_i8` |

The largest category was **one `i32` epilogue per depthwise convolution** --
all 13 depthwise convolutions were still on the `int8_accumulator` path, each
materializing an `i32` activation tensor and requantizing it on the CPU, the
exact cost the dense path had just shed for a 28% win. **That lever was taken
the same day; the next section has the result.** This breakdown is left as it
was measured, because it is what pointed at it.

### Requantized depthwise, 2026-09-06: 1.80x faster than the CPU

The follow-through on the section above. All 13 of MobileNetV2's offloaded
depthwise convolutions moved from `int8_accumulator` to the requantized path,
so the `elementwise_i32xi32xi32xi8` per layer -- the largest remaining CPU
dispatch category -- is gone. 42 of the model's 47 convolution dispatches are
now requantized.

| cpus | cpu-only | dense requant | + depthwise | vs cpu |
|---|---:|---:|---:|---:|
| `4,5` | 277.5 ms | 375.0 ms | 279.0 ms | **1.01x -- parity** |
| `4-7` | 277.0 ms | 196.5 ms | 158.5 ms | **1.75x faster** |
| `0-7` | 267.0 ms | 171.5 ms | 148.5 ms | **1.80x faster** |

Same protocol as the dense measurement. -13% to -26% against the dense-only
build. The two-core column is the one to notice: this configuration has
punished the offload in every measurement this repo has ever taken -- 3.9x
slower at its worst, 1.34x after the dense conversion -- and it is now level.
Accuracy is unchanged (max|diff| 0.3298, same argmax and top-5).

The hardware was measured first (`conv_depthwise_requant_hw.rs`, bit-exact at
six widths including all four MobileNetV2 asks for), so nothing here was built
on hope.

**A failure mode worth naming, because it is silent.** The first depthwise
matcher checked for a 1x1 kernel, copied from the dense 1x1 variant, and every
depthwise convolution in this model is 3x3. It declined everything and the
accumulator matchers claimed the convolutions straight back: no error, no test
failure, placement simply unchanged -- exactly what "the matcher does not
exist" looks like. The only instrument that catches it is a matched-case test
asserting the dispatch reaches the *specific* executable, which
`rocket_int8_requant_match.mlir` now carries for both dense and depthwise.

### Cin 1344 is exact in every isolated test and wrong inside the model

**Resolved 2026-09-08 as C13 -- see Resolved.** It was never this
convolution. The section below is kept as it was measured, because its
method (every shape-level instrument exact, the model wrong) is what pointed
at the chain rather than the dispatch. The bound now ships at 1344 and the
`Cout` floor at 16.

Open, 2026-09-06. Raising the requantized matchers' `Cin` bound from 512 to
1344 puts 32 of MobileNetV2-static-int8's 34 dense convolutions on the
requantized path and **breaks the model**: logits go from max|diff| 0.33
against a CPU arm to 5.01, mean 0.07 to 0.92, and the argmax moves from 447
to 977. Bisected by raising the bound one step at a time -- `Cin` 528 and 816
are both clean (max 0.43 and 0.33, argmax correct) -- to exactly one
convolution: **7x7 `Cin` 1344 -> `Cout` 448**.

That convolution is exact everywhere it is tested on its own:

| instrument | result |
|---|---|
| `dtype_boundary_probe`, `selectors-affine` | exact |
| `dtype_boundary_probe`, `onehot` (the addressing-sensitive read map) | exact |
| `dtype_boundary_probe`, `Cin` ladder to 1792, `Cout` ladder to 2048 | exact |
| `e2e_conv_regression` at the identical shape | **max error 0**, not 1 |
| same shape with a million-scale bias (`requant_int8_1x1_large_bias`) | exact |

So neither the shape, the addressing, nor the folded bias magnitude is the
discriminator, and the compiled differential -- which is the strongest
instrument here, since it runs the real compiler against a CPU reference on
real data -- is *bit-exact* for the convolution that ruins the model. What
differs in the model and not in the fixture is unidentified.

The bound therefore ships at `Cin` 816: the widest the model is measured
correct at, well below everything the isolated tests support. `Cout` was
raised 768 -> 1792 in the same session and is clean on the model.

~~**Do not raise `Cin` past 816 on isolated evidence.** This issue exists
because isolated evidence said 1792 and the model said 816. The next step is
an instrument that can see *which* dispatch first diverges inside a real
model -- comparing intermediate tensors, not logits -- because every
shape-level instrument this repo has already says the shape is fine.~~
Superseded by C13 (Resolved): the divergence was a chained dispatch packed
before its producer ran, not the shape, and the requantized int8 1x1 bound is
1344 now (`rocket-core/src/admission.rs`). The intermediate-tensor
instrument is still worth having; it is open question 3.4.2.

### The ranked levers this leaves

1. ~~**Stop materializing `i32` activations and stop leaving their epilogues
   unfused.**~~ **Done and measured 2026-09-06. This was the whole 7.4 ms, and
   removing it reversed the deficit: MobileNetV2-static-int8 is now 1.80x
   faster than a like-for-like CPU build on a full machine and level with it
   at two cores, from 1.5x slower.** The structural version is the requantized
   int8 path -- `i8` out, bias on the BS plane, no CPU epilogue at all -- which
   removes the `i32` tensor rather than fusing passes over it.

   Three things had to happen and all three are in the tree: the path itself,
   which had been built on 2026-09-03 and left unmerged while both this file
   and ROADMAP.md ranked work against it; `rocket-fuse-int8-requant-epilogue`,
   which puts a real quantized model into the canonical form its matchers
   claim; and the same treatment for depthwise. 42 of the model's 47
   convolution dispatches are requantized. The two measured sections above
   carry the numbers and the protocol.

2. ~~**Re-take every offload number at a realistic core allocation.**~~ Done
   2026-09-05; see the re-measurement table below. It confirms this issue's law
   across a second precision and shows the 7.4 ms constant is the `4,5` value
   of one that falls to 1.6 ms at `0-7`.
3. **P2 (the driver-level NC1HWC2 round trip) is still open** and is the one
   part of M4's lever 1 this did not test. Size it against `compact`'s 1.10 ms
   average out of ~10 ms per convolution before building it -- but note the
   cost is concentrated, not spread: one convolution
   (`112x112x24->144 k1x1`) carries 18.1 ms of compaction per call and a third
   of the model's total, so the lever is shape-selective.
4. Compiler-level transposes, dispatch counts, and thread churn are all
   measured and all worth ~nothing. Do not spend on them again.

### Moved here from M4, 2026-09-05

M4 is resolved and its narrative is gone, but three of its measurements are
evidence for the open question this issue is about, so they are kept here
rather than in the ledger. The first two were taken at `cpu4-5` before the
allocation rule below existed; read them with that in mind.

### The first hang-free int8 numbers, 2026-09-05, and where the time goes

**The fp16 half of the phase numbers below is superseded** — P7 carries the
2026-09-07 profile, in which `record` is 1.5 ms rather than 15 and `outside`
is 70.9 rather than 88. The int8 figures here have not been retaken.


With ISSUES.md C8 fixed the int8 offload finally completes a benchmark loop, so
these are the first int8 figures that are not contaminated by watchdog kills or
by a per-boundary dwell. Both arms are MobileNetV2 (`mnv2.int8.mlir`) through
the **same** rocket-compiler pipeline -- the CPU arm built with the matcher
`dim_bounds` rewritten to `umin = umax = 999999`, which is what
`--no-offload` now automates --
and both are aarch64 modules run on `planck` with the governor on
`performance`, NPU IRQs on cpu6 and the app on cpu4-5:

    int8.npu   17 NPU sites of 265 dispatch sites   484-515 ms   2.07 items/s
    int8.cpu    0 NPU sites of  64 dispatch sites   131-132 ms   7.60 items/s

**The offload is 3.7x slower than the like-for-like CPU build.** Five
consecutive 5 s runs of the NPU arm, zero hangs.

`ROCKET_PROFILE=1` says why, and it is not the NPU:

    outside      5079.0 ms   IREE's non-driver work: the CPU dispatches
    execute      2195.0 ms   the driver's own per-dispatch work
      compact     820.0 ms   DPU atomic slots -> IREE's dense ABI buffer
      wait.npu    772.8 ms   the hardware jobs themselves
      record      627.7 ms
      quiesce     207.0 ms   195 depthwise<->dense dwells at 1.06 ms
      pack.input  153.4 ms
      pack.weights 78.0 ms
    wall         7901.7 ms   host 7112.3, npu 789.4, npu share 10.0%

Two things fall out. **The device is 10% of the wall clock**, so nothing about
the NPU's 200 MHz clock (M2) or its IRQ placement (M3) can move this much.
And **output compaction alone (820 ms) costs more than every hardware job put
together (773 ms)** -- the per-dispatch NC1HWC2 round trip is the offload's
actual price, exactly as `rocket-layout-repack-per-dispatch` predicted.

The per-op table makes it concrete. The worst op,
`conv int8acc 112x112x24->144 k1x1 s1`, spends 32 ms per call: 7 ms on the NPU
and **17.7 ms in compaction**. Offloading it is a loss no matter how fast the
DPU gets.

So the lever is layout propagation between chained NPU dispatches, not clock,
not IRQ affinity, and not more offload sites -- more sites at this cost make it
worse, which is what the 17-site build against 0-site's 3.7x is already saying.

**Corrected 2026-09-05.** "More sites make it worse" holds and is now
quantified: a flat 7.4 ms per offloaded convolution, whichever convolution it
is. "The lever is layout propagation" does not: it was built and measures 0%.
The 3.7x is also configuration-dependent — it is 2.0x when the process is not
confined to two CPUs.

### What the 64% `outside` actually is: fusion the offload destroys

`outside` is IREE's own dispatches, and the question it raises is whether the
answer is more HAL coverage. Counting dispatch entry points by family in the
two arms -- the same two modules, `strings`ed for
`main_graph$async_dispatch_N_<family>` -- says no:

| family | NPU build | CPU-only | delta |
|---|---:|---:|---:|
| `elementwise_transpose` | 172 | 0 | **+172** |
| `matmul_like` | 0 | 136 | **-136** |
| `elementwise` | 96 | 36 | +60 |
| `conv` | 16 | 72 | -56 |
| `slow_memcpy` | 39 | 0 | **+39** |
| `transpose` | 24 | 4 | +20 |
| `elementwise_broadcast` | 20 | 0 | +20 |
| `matmul` / `reduction` | 0 | 8 | -8 |
| **total** | **368** | **256** | **+112** |

**These are not ops we failed to offload. They are ops offloading created.**
The CPU-only build fuses conv + bias + dequant/requant + activation into 136
`matmul_like` kernels; the NPU build has none, because nothing fuses across a
Rocket dispatch boundary. Every epilogue becomes its own dispatch, and 172 of
them carry a transpose because the NPU wants a different layout than its
neighbours. `slow_memcpy` x39 is IREE's own name for the unfused fallback copy:
39 dispatches that exist only to move bytes, none of which the CPU build needs.

So 17 offloaded convolutions cost **+112 net dispatches**, and that is what the
5079 ms of `outside` is.

**Does the HAL already support these?** Partly, and it does not help. The HAL
has `build_add_regcmd`, `build_unary_regcmd` and `build_conv_then_add_regcmd`
(`iree-rocket-hal/src/rocket/elementwise.rs`), but the transform spec matches
none of them -- every `@match_*` is a convolution except
`@match_pooling_nchw_sum_avg` and `@match_rocket_matmul`. Adding an elementwise
or transpose matcher would treat the symptom: each one is another Rocket
dispatch and another pack/compact round trip, and at the measured 17.7 ms of
compaction against a 7 ms convolution an elementwise op would be almost pure
overhead.

**The ranked lever list this supports** — item 1 was built and measured on
2026-09-05 and is **refuted** by this issue's own measurements above, which
replace this list:

1. ~~**Layout propagation between chained dispatches.** Removes the 172
   transposes and the 39 memcpys at their source *and* the driver's 820 ms of
   compaction. This is the whole game; see
   `rocket-layout-repack-per-dispatch`.~~ The mechanism works — the transposes
   really do disappear — and it is worth **0%**. Cutting 120 of 265 dispatch
   sites is worth 4%. The cost is a flat 7.4 ms per *offloaded convolution*
   that scales with available CPUs, not with dispatches. Only the
   compiler-level half of this item was tested; the driver-level NC1HWC2 round
   trip (P2) is still open, and the profile bounds it at ~10%.
   **Scope of the refutation, stated 2026-09-09 so it is not over-read:**
   what was built and measured was transpose propagation
   (`iree-global-opt-propagate-linalg-transpose`) in a build whose every
   NPU result went through an `i32` CPU epilogue. It refutes *that*. It does
   not bear on the driver chain P2 later landed (which is worth 1.24x on
   ResNet50) nor on the compiler owning the packed layout as an edge
   encoding, which is COMPILER_ROADMAP.md section 6 and has not been
   measured at all.
2. **Epilogue fusion into the Rocket dispatch.** The requantized int8 path
   already does this for requantization -- that is why it returns i8 with no
   CPU epilogue -- and `build_conv_then_add_regcmd` is the same idea for a
   residual add. It recovers part of the `matmul_like` fusion the offload lost.
3. Standalone elementwise/transpose matchers, **not before (1)**: each adds a
   boundary rather than removing one.

Stated plainly, because every past instinct in this repo has been the
opposite: at the current per-dispatch cost, **more offload sites make the model
slower**. The 17-site build losing to the 0-site build by 3.7x is not a
coincidence, it is +112 dispatches.

### Re-measured 2026-09-05: both precisions, both arms, three core allocations

Every arm built by the flag, `planck`, governor `performance` on both A76
clusters, NPU IRQs on cpu6, post-C8 board binary (`62e3ca3d`), every run gated
on all three NPU cores reading `suspended`, three interleaved passes at
`--benchmark_min_time=5s` (two at `0-7`). **Zero hangs in 32 runs.** Medians:

| arm | sites (rocket / cpu) | `4,5` | `4-7` | `0-7` |
|---|---|---:|---:|---:|
| `int8.cpu` (`--no-offload`) | 0 / 64 | 132 ms | 132 ms | 156 ms |
| `int8` offload | 50 / 95 | 482 ms | 282 ms | 240 ms |
| **int8 deficit** | | **3.65x** | **2.14x** | **1.53x** |
| `fp16.cpu` (`--no-offload`) | 0 / 55 | 91.9 ms | 91.4 ms | 82.0 ms |
| `fp16` offload | 37 / 145 | 313 ms | 168 ms | 140-169 ms |
| **fp16 deficit** | | **3.41x** | **1.84x** | **1.71x** |

Three things fall out, none of which the old numbers could have shown.

**The deficit is a property of the measurement as much as of the offload.**
Same four binaries, same board, same minute: int8 is 3.65x slower or 1.53x
slower depending only on which cores the process may use. Any single figure
quoted without its allocation is arbitrary within a 2.4x band. The standing
"3.7x" was the worst cell in this table.

**The CPU baselines do not scale and the NPU arms do.** Going from two A76s to
four moves `int8.cpu` 132 -> 132 ms and `fp16.cpu` 91.9 -> 91.4 ms -- nothing --
while the offload arms move 482 -> 282 and 313 -> 168. The extra cores are not
speeding up the model; they are absorbing the offload's own overhead. That is
this issue's "the cost parallelises" seen from the other side, and it is why
`taskset -c 4,5` inflates the deficit: it starves the overhead, not the work.

**The flat per-site tax holds across precisions, and its constant is set by
the core allocation.** The law above was established within int8 alone.
Dividing (offload - baseline) by offloaded sites here:

| allocation | int8 (50 sites) | fp16 (37 sites) |
|---|---:|---:|
| `4,5` | 7.00 ms | 5.98 ms |
| `4-7` | 3.00 ms | 2.07 ms |
| `0-7` | 1.67 ms | 1.57 ms |

The two precisions agree to within 15% at every allocation and to within 6% at
`0-7`, so the tax is indifferent to precision as well as to shape. And the
constant itself falls **4.4x** between the narrowest and widest allocation.
The 7.4 ms is not a hardware or driver constant; it is the two-A76 value of
one.

**What is still true.** No configuration beats the like-for-like CPU build, at
either precision, at any allocation -- the best cell in the table is still 1.5x
slower. M4's conclusion is unchanged; only its magnitude was wrong, and it was
wrong in the pessimistic direction by up to 2.4x.

**Rule, restated.** Quote the allocation next to the number, run both arms at
the same one, and prefer `0-7` or `4-7` -- `4,5` measures a starved machine.
`~/bench/m4sweep.sh` on planck takes the whole table.

---

---

## Closed, narratives kept

These are closed, but code comments, tests and the other docs cite
their measurements and method notes, so their full text is kept here rather
than cut to a Resolved entry. P2, P7 and C15 moved out of the open section
2026-11-27, verbatim apart from P2's header; P10, P12 and P15 moved
2026-11-29, verbatim apart from their headers, P12's and P15's "Fixed"
subheadings and relative links; P13 moved 2026-11-30, verbatim apart from
its header, its closing paragraph and relative links; P11 moved 2026-11-30,
verbatim apart from its header and relative links; P14 moved 2026-11-30,
with its header, opening paragraph and lever-2b row updated, a "Lever 2b,
done" paragraph added, and relative links; P1 moved 2026-11-30, verbatim
apart from its header, one relative reference and a "Done 2026-11-30"
section added. P17 moved 2026-12-01, with its header updated and its "Next
step" paragraph replaced by the latency rounds. Read each one's
header for its outcome.

---

## P2 (S3) — CLOSED 2026-09-08 (steps 2, 4 and 5 landed; ResNet50 169 -> 114 ms bit-identically): cross-op chaining is HW-proven for fp16, and this repo's fp16 output cube is already the right layout

`rocket-layout-repack-per-dispatch` records the per-dispatch NC1HWC2 pack/unpack
as debt with no mechanism to avoid it, and correctly says no scaffolding exists.
`encodings/cross-op-chaining.md` [notes] supplies the hardware fact that makes
the fix legal:

> For an fp16 matmul whose output is the default fp16-narrowed cube
> (`fp32tofp16=1`), the **output cube and the input feature cube are the same
> layout**: both `feat_idx`, channel atom C2=8. ... The host does not need to
> de-tile `C1` to row-major and re-scatter it; the second matmul can read the
> first's output BO at the same IOVA.

proven two ways: A's raw output BO is byte-identical to `C1` de-tiled then
re-packed (`memcmp`, 0/4096 lanes differ), and B reading A's output BO directly
is bit-exact to the host round-trip.

**This repo is already in that configuration** [verified]:
`DpuOutCvtScale.fp32tofp16_en` is set whenever `quantization.is_none()`
(the `DpuOutCvtScale` push in `iree-rocket-hal/src/rocket/conv.rs`, ~:1916;
now also gated on `!writes_fp32_result()`), and
`Precision::Fp16::output_element_bytes()` is 2 (`rocket-core/src/conv.rs`), so C2 = 16/2 = 8 on both the input and the output side. The
aliasing precondition holds today, for free.

It is fp16-only, and the notes tabulate why: int8 (int32 C2=4 out vs int8 C2=16
in) and the fp32-accumulator fp16 output (C2=4) both mismatch. Element-wise ops
preserve the cube, so a `conv → activation → conv` run chains too.

Also carry the two costs the notes measured, so this is not oversold: matched
tiling pins the consumer's K-tile to the producer's N-tile, which fragments the
consumer's K-accumulation (they measured pack −30% but wait +14%); and the whole
chain is single-fd, so it forfeits P1. On their transform-bound encoder it was
net-positive; on compute-bound LLM prefill the ceiling was 2–3% and not worth
building. Which regime MobileNetV2's back-to-back 1x1 convs sit in is the thing
to measure first — and measure it under a pinned governor (M1), because the term
being removed is exactly the host-side term the governor penalizes.

**Resized 2026-09-04.** The round trip was 53 ms per inference when this was
written; P6 item 3 found that most of that was the transforms running on the
little cluster plus a redundant zero pass, and it is now 26 ms (`compact` 18,
`pack.input` 8.4) against a 146 ms model. Still the largest thing in the
driver, and still worth doing — but the "measure the regime first" advice
above now has a second half: measure it *after* P6 item 3, or the case for
chaining will look twice as strong as it is. MobileNetV2 fp16 does have
adjacent NPU dispatch pairs (roughly 15 of 37 dispatches follow another NPU
dispatch immediately), so the mechanism has somewhere to apply here.

**Resized again 2026-09-07.** 24.4 ms (`compact` 17.7, `pack.input` 6.7)
against a **127 ms** model — 19% of wall, and the second-largest term after
P7's `outside`. See P7 for the profile. Two things to carry into any attempt:

- **The cost is concentrated, not spread.** One convolution,
  `112x112x24->144 k1x1`, is 5.4 ms of compaction per inference on its own —
  30% of the whole `compact` budget. P8's lever 3 said this and the current
  profile confirms it: the lever is shape-selective, and a chaining
  implementation that pays a fixed cost per dispatch to save an average one
  will lose.
- **The reach is gated on P7.** Chaining needs producer *and* consumer on the
  NPU, and this model alternates dense (NPU) with depthwise (CPU). The
  biggest compaction, the one above, feeds a *depthwise* convolution — so it
  is not chainable at all until P7 moves. Sizing P2 against the whole 24.4 ms
  overstates what it can reach today.

---

**Sized on ResNet50 fp16, 2026-09-08 -- the model where the NPU wins.**
The reach of chaining is the set of edges where one NPU dispatch feeds
another with nothing between them, and on the current ResNet50 build that
set is **empty**: all 51 NPU results feed the plain fp16 shim's CPU epilogue
(`extf` + bias add against a full-size hoisted f32 bias tensor), then a
second CPU dispatch (ReLU + `truncf`) before the next convolution, and the
bottleneck outputs go through a CPU residual add as well. Measured from the
per-op profile (`taskset -c 4-7`, rebuilt runtime, 245 ms/inference:
`outside` 100.1, `wait.npu` 79.2, `compact` 28.6, `pack.input` 15.7) and
split by the role each shape plays in a bottleneck:

| edge class | calls/inf | `pack.input` | `compact` | `npu` |
|---|---:|---:|---:|---:|
| conv1 (1x1 in, reads the block input) | 16 | 8.6 | 4.1 | 23.8 |
| conv2 (3x3) | 16 | 3.5 | 2.1 | 33.2 |
| conv3 (1x1 out, feeds the residual add) | 13 | 1.3 | 8.9 | 10.7 |
| conv3 + downsample at 56x56x64->256 | 4 | 1.1 | 12.6 | 6.0 |
| downsample 56x56x256->512 s2 | 1 | 1.2 | 0.9 | 4.0 |

So the order of work, with what each step is worth per inference:

1. **Fuse the fp16 epilogue into the dispatch** -- bias on the BS plane for
   every convolution and ReLU on the BN stage where the model has one. This
   is the ReLU6 machinery generalised to `relu` and to bias-only, on the
   f16-import chain (`truncf` then a `cmpf ugt`/`select` clamp) rather than
   the demoted one. It is not chaining, but it is the prerequisite for it
   *and* the larger lever: it removes two full-tensor CPU passes behind each
   of 51 convolutions, most of the 100 ms `outside`, and leaves conv1 ->
   conv2 -> conv3 as direct NPU -> NPU edges once the shim's `extf` and the
   graph's `truncf` cancel.
2. **Chaining on those edges** (the driver keeps conv1's and conv2's output
   cube and conv2 and conv3 read it): `pack.input` 4.7 + `compact` 6.2 =
   **10.9 ms**, 4.5 % of wall. Bounded by the fact that the *wide* tensors
   (conv3's Cout 256..2048 outputs, 21.5 of the 28.6 ms of compaction) all
   cross the residual add.
3. **Residual add on the NPU** (`build_conv_then_add_regcmd`, ROADMAP Phase
   3's epilogue field) makes every edge direct: the whole `pack.input` +
   `compact` term, **~44 ms**, 18 % of wall, plus the 16 CPU adds.

Nothing in this list is worth building before step 1, and step 1 pays on
its own.

**Step 1 landed 2026-09-08.** `rocket-fuse-conv-relu6` gained two patterns:
bias-only (every dense fp16 1x1/3x3 convolution seeded with a per-channel
bias now hands it to the BS plane through the plain executables' bias
binding, which had only ever carried zeros) and bias + ReLU on the
f16-import chain (`truncf` then `cmpf ugt`/`select`, the clamp moving onto
the BN stage through four new `relu` targets: stride 1 and 2, with and
without the folded pad 1). The shims widen with a `linalg.generic` rather
than a pre-formed dispatch, so the widen and the model's own narrow cancel
once the wrapper is inlined -- that is what makes the edge direct. Two
match-loop facts fell out: an epilogue-rooted matcher must live in the
first loop, and a conv-rooted one in the second, because the walk reaches
the convolution before its epilogue and a conv-rooted matcher in the first
loop pre-empts everything behind it (the pad-1 matchers moved for this).

ResNet50 fp16 on `planck`, `taskset -c 4-7`, 3 repetitions, medians:

| | dispatches (NPU / CPU) | NPU results feeding an NPU dispatch | ms |
|---|---|---|---:|
| before | 51 / 130 | 0 of 51 | 230 |
| after | 53 / 22 | **32 of 53** | **162** |

1.42x on the model, max|diff| 0.0116 against onnxruntime (the CPU arm is
0.0151), same argmax and top-5; the CPU arm is 1035 ms. MobileNetV2 fp16
(f32 import, the demoted spelling) is unchanged in placement at 37 sites,
129 ms, max|diff| 0.028 against onnxruntime with the same top-5. Every
conv1 -> conv2 -> conv3 edge is now NPU -> NPU with nothing between, which
is exactly the set step 2 chains; what still crosses the CPU is the 16
residual adds, the 7x7 stem, the padded max pool and the head.

**Re-sized after step 1** (`ROCKET_PROFILE`, same build, per inference;
the profiler inflates wall to 237 ms, composition only): `wait.npu` 108.2
(46 %), `outside` 47.9, `compact` 37.0, `pack.input` 20.6. By role, the
edges step 2 can chain are conv1 -> conv2 and conv2 -> conv3:

| edge class | `pack.input` | `compact` |
|---|---:|---:|
| conv1 (reads the block input, from the CPU add) | 9.2 | 3.7 |
| conv2 | 3.2 | 3.9 |
| conv3 (feeds the CPU residual add) | 1.6 | 9.7 |
| conv3 + downsample at 56x56x64->256 | 1.5 | 15.0 |

So **step 2 is worth 12.4 ms**, 5 % of the profiled wall and at most 7 % of
the real one: conv2's and conv3's packing plus conv1's and conv2's
compaction. Three quarters of the remaining `compact` is conv3 writing the
wide block output for the residual add, and half of `pack.input` is conv1
reading it back, so **step 3 (the residual add on the NPU) is now the
larger lever by four to one**: it unlocks ~57 ms of pack and compact plus
the 16 CPU adds, against step 2's 12. Build step 3 first, and step 2 on
the edges it leaves.

**Step 3 landed 2026-09-08.** `Conv2DDef.epilogue_add` and
`epilogue_activation` put the residual add and its ReLU in the DPU's EW
core after the convolution's own tiles, inside the same dispatch, with the
skip as a fourth binding; the driver runs the tiles, then one EW task on
the same in-order queue (no fan-out for such a dispatch), and compacts the
sum. `conv_residual_add_hw` validated the multi-tile cube handoff and the
EW-stage ReLU exactly before any wire or compiler work. The pass rewrites
the f16-import chain `conv -> truncf -> linalg.add(skip) -> relu` (a named
`linalg.add`, since specialisation runs first) into one epilogue generic
over the accumulator, with the skip collapsed to the convolution's rank.

ResNet50 fp16 on `planck`, `taskset -c 4-7`, medians:

| | dispatches (NPU / CPU) | NPU results feeding an NPU dispatch | ms |
|---|---|---|---:|
| after step 1 | 53 / 22 | 32 of 53 | 162 |
| after step 3 | 53 / 8 | **51 of 53** | 164 |

Correctness is unchanged (max|diff| 0.0116 against onnxruntime, same top-5)
and the wall is flat, and the profile says exactly why: `outside` fell
47.9 -> 26.4 ms (the sixteen CPU adds), but each residual dispatch now
packs its skip tensor (`pack.input` 20.6 -> 29.5) and its EW task is
hardware time (`wait.npu` 108 -> 131). An even trade on its own. What it
buys is the reach of step 2: `pack.input` + `compact` is now **61.5 ms**
per inference and 51 of the 53 edges it sits on are NPU -> NPU, so the
driver chain -- consumer reads the producer's cube, no compaction, no
repack, the skip too -- is worth up to 37 % of the model. That is the next
thing to build, and it is what P2 always was.

What stays on the CPU: the 7x7 stem, the padded max pool, the head's
pooling transpose and the classifier epilogue. MobileNetV2's residual adds
have no ReLU after them (linear bottlenecks) and are not claimed; a
`NONE`-activation twin of the target is one matcher away. **(Done
2026-11-24 -- and it was a pattern and a driver fix away too; see Resolved,
"MobileNetV2's residual adds run on the NPU".)**

**Step 2 landed 2026-09-08 -- the input half.** A dispatch whose input was
written by an earlier dispatch on the same command buffer now reads that
dispatch's output cube in place (`OutputCube`, `chainable_cube`,
`ROCKET_CHAIN=0` to turn it off, `=debug` to trace every edge -- both
switches retired 2026-09-10 when the decision moved to the compiler,
COMPILER_ROADMAP.md 6.2; `ROCKET_LAYOUT=debug` traces the declarations
now). No wire or
compiler change: the producer already writes feature-atomic NC1HWC2 surfaces
into scratch, and the repack the consumer used to do reproduces those exact
bytes, so the consumer simply points its regcmd at the producer's scratch BO
and the pack is skipped. This is the aliasing `encodings/cross-op-chaining.md`
proved legal and the section above has carried since.

The claim is `pack(compact(cube)) == cube`, and it holds when the two
dispatches name the identical device byte range, the pixel counts are equal
(surfaces are `pixels * 16` apart, so a producer with physical height padding
strides differently), the logical pixel widths are equal with no channel
padding beyond them, and the pixel is a whole number of 16-byte atoms -- the
last two because a repack zeroes padding lanes where a producer leaves its
padding channels. Fanned-out and accumulator dispatches offer no cube: the
first has no single scratch (each context wrote its own tiles), the second
writes 128-byte blocks. `tensor_layout.rs`'s `chain_identity_tests` pins the
identity and each way it fails, since nothing at runtime can check it. Since
2026-09-10 the identity is a pure function, `rocket_core::layout::
chain_identity` over `CubeGeometry` (COMPILER_ROADMAP.md 6.1): the driver's
`OutputCube` and every consumer geometry are built through it, those tests
assert its verdict beside each byte-level case, and the compiler can ask it
over `rocket-plan-ffi` ABI 4.

ResNet50 fp16 on `planck`, `taskset -c 4-7`, medians of 3, same
`resnet50.res.vmfb` with the feature only turned off and on:

| | `pack.input` | `compact` | ms |
|---|---:|---:|---:|
| chaining off | 24.0 | 26.0 | 169 |
| chaining on | **0.6** | 25.6 | **145** |

**1.17x**, and the output is bit-identical to the same build with chaining
off and to the step-3 reference -- byte for byte, not within a tolerance,
which is the point of the identity above. 66 of the 68 conv operand repacks
are gone: all 50 feature inputs and all 16 residual skips. The 2 that remain
have no NPU producer on their command buffer (the stem, behind the CPU max
pool). MobileNetV2 fp16 is 134 -> 132 ms and bit-identical, with 1 of 34
edges chained -- its depthwise convolutions sit on the CPU between every pair
of dense ones, so its reach is gated on P7, exactly as the 2026-09-07 sizing
above said. **Corrected 2026-09-08 by measuring it** (P7): with the seven
admissible depthwise offloaded the chain still takes that same one edge.
The model's edges are behind the CPU residual add (10), the explicit pad
in front of every depthwise (7) and the whole-atom rule (8 of the 14 direct
NPU -> NPU edges, at 88/136/24 channels); P7 alone opens nothing.

~~**What is left of P2 is the compaction, and it needs something this layer
does not have.**~~ `compact` was unmoved at 25.6 ms, 18% of wall, because the
producer still wrote the dense IREE buffer: nothing in a command buffer can
prove that buffer has no other reader -- a later CPU dispatch, a later
submission, or the model's own output -- and eliding the write on a guess is
silent corruption. **Landed 2026-09-08 as step 4 below**, with the signal
coming from the compiler. The other open edges are the elementwise, pooling
and matmul dispatch kinds, which record no cube yet: on a matmul-heavy model
(ViT, Qwen3) that is where the same lever would apply.

**A trap worth keeping.** The first cut matched producers by
`iree_hal_buffer_t` pointer alone and chained **zero** residual skips: IREE
packs neighbouring transients into one allocation, so the most recent write
to that buffer is usually a different tensor at a different offset, and every
skip -- the wide tensors, `Cout` 512..2048 -- was declined as if blocked. The
fix is to compare device byte *ranges* and skip writes that miss: 0 of 16
skips became 16 of 16. `ROCKET_CHAIN=debug` printed the offsets that said so.

**Step 4 landed 2026-09-08 -- the compaction half.** A dispatch skips
writing its dense output buffer when every reader of its result took the
output cube in place. The proof that there is no other reader is a count,
not a flag, and it comes from the compiler: `rocket-mark-dense-readers`
(run by `rocket-compiler` at the flow phase, next to the placement pin)
walks each Rocket convolution's result once dispatch regions are final and
counts the Rocket dispatches that read it, through `flow.tensor.reshape`;
any other reader -- a CPU dispatch, `util.return`, a tied operand -- makes
the count 0. The count rides as one more push constant
(`Conv2DDef.runtime_dense_readers`, the trailing constant of every
convolution target, literal 0 in every shim). The driver tallies, per
recorded dispatch, how many later dispatches on the same command buffer
chained to its cube and whether anything read its dense bytes instead (a
consumer that declined, a kind that records no cube, a copy), and
`apply_ops` drops the compaction iff `chained == count > 0` and no dense
read was seen (`compaction_elidable`). Every failure mode keeps the write:
a reader on a *later* command buffer leaves the tally short, which is why a
count survives IREE's partitioning where a boolean would not; an executable
compiled without the constant says 0. A driver-only version was considered
and rejected: a transient from `queue_alloca` is not proof of a single
command buffer, because IREE also allocas a result consumed by a later
execute region.

`planck`, `taskset -c 4-7`, medians of 4 interleaved passes, same binary
and same `.vmfb`, `ROCKET_LAZY_COMPACT=1` against `=0` (the knob was retired
in #52, when the compiler started declaring each dispatch's layout; the
table is the measurement from before that):

| model | kept / skipped per inference | off | on | |
|---|---|---:|---:|---:|
| ResNet50 fp16, 224x224 | 2 / 51 | 142 ms | **114 ms** | **1.25x** |
| ResNet50 fp16, 512x512 | 2 / 51 | 858 ms | **626 ms** | **1.37x** |
| VGG19 fp16 | 5 / 11 | 533 ms | 502 ms | 1.06x |
| MobileNetV2 fp16 (f16 import) | 45 / 2 | 87 ms | 88 ms | noise |

Output bit-identical on and off for all four, and identical to the same
model compiled before this change. ResNet50-224's profile: `compact` 0.45
ms x 2650 calls -> 0.26 ms x 118 over the run, `wait.npu` share 62 -> 74 %.
The compiler's own census matches the driver's: 51 of ResNet50's 52
convolutions are read only by Rocket dispatches (66 reader edges, the 16
residual skips counted twice), VGG19 11 of 16 (the other five feed max
pools, which are Rocket dispatches that cannot chain), MobileNetV2 2 of 46.
The two kept on ResNet50 are the stem (read by the CPU max pool) and the
last conv (read by the head).

With step 2 and step 4 together, ResNet50-224 is 169 -> 114 ms, and what
the driver still does on the host for it is ~10 % of wall (`outside` is the
CPU stem/pool/head). ~~What is left of P2 is breadth, not depth: the
elementwise, pooling and matmul kinds publish no cube, so nothing chains
through them and nothing feeding them elides.~~ Step 5, below.

**Step 5 landed 2026-09-08 -- breadth.** Matmul, pooling and element-wise
dispatches now publish an output cube, take a producer's cube for their
inputs, and carry the reader count (`runtime_dense_readers` on
`MatmulDef`, `PoolingDef` and the three `Elementwise*Def`s; every shim
passes it). `OutputCube` grew a `surface_pixel_count`: the PPU strides its
surfaces by the pixel count rounded up to four, so a pool's cube matches a
conv's only when the count is a multiple of four (VGG's 224/112/56/28
images all are; a 7x7 is not), and `chain_identity_tests` pins the
mismatch. Matmul's cube is width M, height 1, no row padding; the `[K,N]`
operand is a coefficient stream and never chains.

That was the smaller half. The larger one was that on every plain-conv,
pool and matmul edge nothing could have chained anyway, because the shims
widened their f16 result inside a `flow.dispatch.workgroups` that also
folded in linalg's accumulator init -- opaque to fusion, so a CPU dispatch
sat between the two Rocket dispatches on every such edge. Only the fused
bias/ReLU shims (ResNet50's) used a plain generic, which is why ResNet50
chained and MobileNetV2's f32 import did not. Two compiler changes fix it:
every shim's widen is a plain `linalg.generic` (the placement pin, which
postdates the workgroups form, keeps it off the NPU), and
`rocket-fold-neutral-init`, run after inlining, drops the `+ init` /
`max(.., init)` term when the init is a `linalg.fill` of the neutral element
-- which arith itself never does, since `x + 0.0` is not `x` at `-0.0` --
leaving a bare `extf` that the consumer's `truncf` cancels. And on an f32
import the demote pass now narrows *through* a zero `tensor.pad`
(`pad(truncf(x))`, not `truncf(pad(x))`), so `rocket-fold-conv-pad` and
the pad-1 matchers see the same `pad -> conv` an f16 import gives them; the
promote pass rebuilds the f32 pad for anything left unclaimed.

Two chain fixtures joined the conv gate, both bit-exact and both chaining
end to end with the middle compaction skipped: `fp16_conv_pool_conv_chain`
(pool reads conv A's cube, conv B reads the pool's) and
`fp16_matmul_chain`. On the models, `planck`, `taskset -c 4-7`, chain on
vs `ROCKET_CHAIN=0`, medians:

| model | NPU -> NPU edges chained | compactions skipped | chain off | on | |
|---|---|---|---:|---:|---:|
| VGG (f32 import, 16 conv + 5 pool), 10 s runs x3 | **20 of 20** (11 conv, 5 conv->pool, 4 pool->conv) | 20 of 21 | 676 ms | **617 ms** | **1.10x** |
| VGG19 (f16 import, 16 conv; pools on CPU), 10 s x3 | 11 of 16 | 11 of 16 | 544 | **498** | 1.09x |
| ResNet50 fp16 224x224 | 66 of 68 (unchanged) | 51 of 53 | 142 | 115 | 1.24x |
| MobileNetV2 fp16 (f16 import) | 1 -> 6 of 47 | 2 | 87 | 88 | noise |

All bit-identical chain on/off and against the earlier builds. The first
row is the one this step is about: before it, the same model had 50 CPU
dispatch sites (15 explicit pads, 16 widens, the rest shims' narrows) and
5 chained edges; it now has 4 CPU sites, all of them the classifier, whose
K = 25088 is past the matmul caps -- that is the `outside` 195 ms per
inference in its profile and the whole reason the model is not faster.
`pack.input` and `compact` are 0.0 and 0.1 ms per inference on it.

Two things measured on the way that are not wins: a 3 s
`--benchmark_min_time` on a 600 ms model is six iterations and the arms
overlap by 15 % run to run -- the 10 s runs above are what settled both
VGGs -- and the CNA padding the input itself was not faster than IREE's CPU
pad plus a repack on this VGG (617 ms either way); it is the chaining the
fold enables that pays, not the pad itself. Once during these measurements
the board wedged (a benchmark left the NPU busy and the next process hung
in `PREP_BO`, uninterruptible); it did not reproduce after a reboot in six
further runs of both arms and is recorded rather than explained.

What is left is coverage, not chaining: VGG19's torchvision export pools in
f16 and the pooling matchers were f32-only, so its five pools stay on the
CPU (and break the chain between blocks) -- since #49 the f16 NCHW average
pool is matched (`@match_pooling_nchw_sum_avg_f16`), and since #173
(2026-11) f16 max pooling is matched too, but only the stride-2, pad-1 form
(ResNet's stem pool); VGG's 2x2 stride-2 pools are probably still on the CPU,
unchecked; ViT/Qwen3's matmul edges chain
where the M/K/N caps admit both sides; and a matmul or pool whose consumer
is the CPU (every classifier) keeps its dense write, as it must.

---

## P7 (S2) — CLOSED: the depthwise demote is on by default and the pads fold into the CNA, and MobileNetV2 is 10.0 ms against a four-worker `--no-offload` arm of 30.9 (f32 import) or 54.2 (fp16 export) — so the "whole fp16 offload loses to a fair CPU baseline" verdict this entry carried is overturned, 3.1x precision-matched, with the NPU arm itself down 7.3x from 73.1 (2026-11-25)

**Superseded 2026-11-24: the depthwise demote is on by default, and
MobileNetV2 fp16 ties `--no-offload` (30.8 ms each, base 35.3).** Everything
below predates removing the quiescence dwell, which was the whole deficit;
see the Resolved entry. What is left of P7 is host work around the 17 CPU pad
copies (`pack.input`, `compact`), i.e. conv padding, not the demote.
**And that is resolved too (2026-11-24): the pads fold into the CNA and
MobileNetV2 fp16 is 13.5 ms, 2.3x faster than `--no-offload`.** See the
Resolved entry "Depthwise padding folds into the CNA".

> **The 30.8 ms `--no-offload` arm behind both figures in this note is the
> f32 import**, not the fp16 export the survey builds for this model -- which
> is 54.2 ms at the same allocation and clock. Both claims are sound; the
> precision just was not labelled. The f32 arm is the fairer baseline, and
> the last subsection of this entry has why, plus the one thing about it that
> is still open.

They are the whole of the `outside` term (70.9 ms of a 127 ms model; see
the profile below): ten executables over 17 dispatch
sites, `112x112x48` down to `7x7x1344`, all `linalg.depthwise_conv_2d_nhwc_hwc`
at f32. They stay on the CPU for one reason —
`RocketDemoteConvInputsPass` deliberately excludes depthwise, so an f32
depthwise never becomes the f16/f16/f32 the matchers require and no depthwise
matcher can ever fire.

### The fp16 depthwise channel ceiling moved 512 -> 1536 (2026-09-09), and this verdict did not

Separate from the demote gate above, and worth keeping apart from it. The
*already-f16* MobileNetV2 import needs no demotion, so its depthwise
convolutions reach the matchers directly -- and six of the seventeen were
still on the CPU, because the fp16 depthwise admission ceiling was 512 while
the model's own widest are C=576 and C=960. That 512 was where the depthwise
matchers were first written and nothing had gone back to it: `ConvPlan`
plans fp16 depthwise to `MAX_DEPTHWISE_CHANNELS` (1792), and the int8
depthwise rung had already moved to 1344.

Raised to 1536 in `rocket-core`'s `admission` table, backed end to end:
`tools/e2e_conv_regression.py` gained `depthwise_fp16_c576`, `_c960`,
`_c1536` and `_c1536_s2` (the last NCHW, the only layout the stride-2 fp16
depthwise matcher exists in), each compiled to a Rocket and a CPU module from
the same MLIR and compared on `planck`: max|error| 1.6e-4 to 2.4e-4, 0
mismatches, at atol 1e-3.

MobileNetV2 fp16 goes 47 -> 53 dispatch sites, all 17 depthwise convolutions
now offloaded, max|diff| 0.0156 against its own `--no-offload` arm with top-1
and top-5 unchanged. The wall time says the same thing this section already
said, on `planck` at 600 MHz, `performance` governor, medians of three:

| arm | sites | 4 A76 workers | all 8 cores |
|---|---|---|---|
| NPU, depthwise <= 512 | 47 | 58.9 ms | 77.5 ms |
| NPU, depthwise <= 1536 | 53 | 63.5 ms | 77.3 ms |
| `--no-offload` | 0 | **47.0 ms** | 81.4 ms |

The six extra sites cost 4.6 ms at four workers and nothing at eight. A
depthwise convolution here is still the cheapest op in the model and still
does not pay for its own dispatch, which is what the rest of this section is
about; the raise changes what is *admissible*, not that verdict. It is kept
because admission is a statement about what has been measured, and because a
model whose depthwise convolutions are not this cheap -- a wide MobileNetV3
or EfficientNet stage -- can now reach the NPU at all. Nothing in that class
has been measured here.

### The recorded reason for that exclusion does not apply to this model

The pass's scope comment, and `depthwise-f16-demote-breaks-model`, say
demoting depthwise makes MobileNetV2 wrong: max|err| 3.5 on the logits, top-1
incorrect on every input, with every isolation passing. That was measured on
**static-int8** — a command buffer mixing fp16 depthwise with int8 dispatches,
which is C8's territory, not a statement about depthwise.

Measured on the plain fp16 model, 2026-09-04, against a CPU-only aarch64 f32
build of the same MLIR:

```text
  37 sites (today)          max|err| 0.0192   top-1 and top-5 stable
  44 sites (+7 depthwise)   max|err| 0.0500   top-1 and top-5 stable
```

against a top-2 logit gap of 0.257, and byte-identical across five consecutive
single-shot runs with no hang. **Correctness is not the blocker for fp16.**

### It is slower

```text
  147/149 ms   37 sites
  185/188 ms   44 sites
```

Only 7 of the 17 match at all: the fp16 depthwise matchers cap at `Cin <= 512`
and ten of these are 528, 816 or 1344 (the HAL itself is exact to 1536, see
`depthwise-channel-ceiling-split`). Those seven cost 32.7 ms of driver time per
inference, of which 9.6 ms is the NPU:

```text
  op                                     total   rec  pk.in   npu  cmpct
  113x113x144->144 k3x3 s2 dw            10.13  2.46   3.19  2.85   1.22
  114x114x48->48   k3x3 s1 dw             6.12  1.76   1.26  2.04   0.90
  58x58x192->192   k3x3 s1 dw             6.10  1.37   1.11  1.71   1.72
  30x30x288->288   k3x3 s1 dw (x2)        5.08  1.13   0.97  1.52   1.19
  57x57x192->192   k3x3 s2 dw             3.70  0.86   1.11  1.03   0.51
  29x29x288->288   k3x3 s2 dw             1.54  0.38   0.44  0.45   0.15
```

Two costs on top of that, both of which only exist because these are the ops
being moved:

- **`quiesce` 7.4 ms per inference**, 1.06 ms x 7. That is
  `DEPTHWISE_TO_DENSE_QUIESCENCE`, the dwell after a depthwise completion and
  before a dense submit. A model whose depthwise and dense convolutions
  alternate pays it at every boundary.
- **`outside` *rises* 88 -> 118 ms.** Offloading these does not remove CPU
  work, it adds some: the matched depthwise needs explicit padding
  (`112x112 -> 114x114`), which IREE forms as its own CPU dispatch. The
  padding is why the shapes above read 113/114/58/30 rather than
  112/56/28.

So the arithmetic is: 9.6 ms of NPU work bought with 23 ms of driver host
time, 7.4 ms of hardware dwell and 30 ms of extra CPU padding. The
depthwise convolutions are the cheapest ops in the model per byte moved —
one filter per channel, no Cout reduction — which is exactly the profile that
loses to a per-dispatch layout round trip.

### Re-measured 2026-09-07 with depthwise ReLU6 fused: the verdict holds, at a quarter of the cost

This is item 0 below, done. The hypothesis was right in direction and too
small to change the answer.

|   | ms | vs 37 sites |
|---|---:|---:|
| 37 sites (dense ReLU6 fused) | 133.0 | — |
| 44 sites, depthwise clamps on the CPU | 142.5 | 1.071x slower |
| 44 sites, depthwise ReLU6 fused into BN | **140.0** | **1.053x slower** |

Six interleaved passes each, `taskset -c 4-7`, governor `performance`,
medians. Accuracy at 44 sites is max|diff| 0.0320 against a `--no-offload`
CPU arm (0.0184 at 37 sites), top-1 and top-5 stable.

**So the 26% is now 5.3%**, and two separate things did that. Most of it is
M2's scratch pool, which removed the per-dispatch allocation the seven extra
depthwise dispatches were each paying -- the 186-vs-148 above predates it.
The rest, 2.5 ms of the 9.5 ms gap, is the depthwise clamps: the section
below was right that offloading un-fuses them and that the recorded
`outside` rise contains them, but they are a fifth of the gap, not the bulk
of it.

**What is in the tree.** All of the depthwise fusion machinery, and it is
hardware-validated: `rocket-fuse-conv-relu6` handles
`DepthwiseConv2DNchwChwOp` (the NCHW chain is
`conv -> transpose -> expand_shape -> clamp`, and the bias broadcast retains
dimension 1, so the canonical clamp is NCHW with a `(d1)` bias map),
`#rocket_dynamic_depthwise_relu6_target` and its stride-2 twin exist with
their shims and matchers, and `conv_fp16_bias_activation_hw` runs bias alone,
bias + ReLU and bias + ReLU6 under the depthwise register program as well as
the dense one -- all six exact. What was *not* in the tree then is the demote,
which stayed off until 2026-11-24 (it is on by default now;
`ROCKET_DEMOTE_DEPTHWISE=0` turns it off -- see Resolved).

**What is left of the gap** is items 2-4 below, unchanged: the explicit pad
IREE materializes as its own dispatch, the `DEPTHWISE_TO_DENSE_QUIESCENCE`
dwell, and the `Cin` 512 matcher cap. Item 1, P2's chaining, is the one that
would move it most and is also the one gated on this item -- see P2.

### The 2026-09-07 profile, and why the earlier accounting understated the clamps

Two things happened after the measurement above, and both move it.

**The `outside` rise has a second cause the measurement never named.** It is
attributed entirely to the explicit padding IREE materializes. But IREE
currently fuses each depthwise convolution's ReLU6 **into the depthwise
dispatch itself** — read the flow IR and one dispatch does depthwise + bias +
clamp + `truncf` to f16 in a single pass. Offloading the depthwise breaks
that fusion and hands back 17 more standalone CPU clamp dispatches. Those are
inside the 88 -> 118 ms rise and were paid but not attributed. The mechanism
to fuse them into the NPU instead now exists for dense convolutions
(`rocket-fuse-conv-relu6`, `#rocket_dynamic_relu6_target`); extending it to
depthwise is an increment on work that has landed, not new ground —
though it does need a depthwise arm of `conv_fp16_bias_activation_hw` first,
because that test covers the dense path only.

**The denominator moved.** The 147/149 ms baseline is now 133 ms (the dense
ReLU6 fusion), so the same absolute cost is a larger fraction, and P6's
`record` term — which is 2.46 + 1.76 + 1.37 + ... of the per-op table above —
has largely gone with the M2 scratch pool.

### The current profile, 2026-09-07

`ROCKET_PROFILE=1`, `taskset -c 4-7`, m2 driver, ~39 inferences, per
inference. Both arms are the same binary and the same input; the fused arm is
the ReLU6 build.

| phase | 37 sites, unfused | 37 sites, ReLU6 fused |
|---|---:|---:|
| `outside` | 79.6 | **70.9** |
| `wait.npu` | 25.9 | 25.4 |
| `compact` | 17.7 | 17.7 |
| `pack.input` | 6.6 | 6.7 |
| `record` | 1.6 | 1.5 |
| wall | 136.7 | 127.2 |

The whole 9.4 ms is `outside` and every driver phase is flat, which is what
removing a CPU dispatch should look like — and it is also the evidence that
moving the bias onto the BS plane and turning BN on costs the hardware
nothing (`wait.npu` -0.6 ms, noise).

**What this profile says about where to spend.** `outside` is **54% of the
model** and P7 is what it is made of: these 17 convolutions. `compact` plus
`pack.input` is 24.4 ms, 19%, and that is P2 — but P2's cross-op chaining
only pays between *adjacent* NPU dispatches, and this model alternates dense
(NPU) with depthwise (CPU), so P2's reach is itself gated on this item. The
knot is P7 -> P2 -> ROADMAP's conv padding row, and P7 is the end to pull.

### Re-measured 2026-09-08 with the driver chain on: chaining reaches nothing here, and the verdict holds

P2 step 2 landed (the consumer reads its NPU producer's output cube in
place), and item 1 below said that was the lever that would move this most.
Measured, it moves it by nothing, and the reason is structural rather than a
tuning.

Same two-line demote (`DemoteInputsToF16<linalg::DepthwiseConv2D{NhwcHwc,
NchwChw}Op>` and the promote twins), same source model rebuilt for the run
(`mnv2.fp16.mlir` is no longer on disk; the width-1.4 f32-constant form is
the fp16 export widened with `widen_to_f32.py`, batch pinned, imported at
opset 20 -- 37 sites, and 44 with the demote, exactly the 2026-09-07
placement). `planck`, six interleaved passes, medians, governor
`performance`, NPU IRQs on cpu6. All three arms are the same binary; the
third is the 44-site build with `ROCKET_CHAIN=0`.

|   | `taskset -c 4-7` | + `--task_topology_cpu_ids=4,5,6,7` |
|---|---:|---:|
| 37 sites | **130.5** ms | **108** ms |
| 44 sites, chain on | 137.0 (1.050x slower) | 127.5 (**1.18x slower**) |
| 44 sites, chain off | 136.5 | 126.5 |

Correctness is unchanged: max|diff| 0.0078 against the `--no-offload` arm
at 44 sites (0.0073 at 37), same top-5, and chain on/off are bit-identical.

**Chaining took one edge in both arms -- the same one.** `ROCKET_CHAIN=debug`
on the 44-site build: 1 taken (the 7x7x448 -> 1792 head), 32 declined for
*no producer on this command buffer*, 8 declined because the consumer's
pixel is not a whole number of 32-byte atoms (88-, 136- and 24-channel
project outputs, which pack 176 -> 192, 272 -> 288 and 48 -> 64 bytes).
Classifying every Rocket call's input operand in the post-match IR says what
the 32 are:

| Rocket conv inputs (44-site build) | fed by | chainable today |
|---|---|---|
| 10 expand 1x1 | `linalg.add` -- the residual add, on the CPU | no |
| 10 project 1x1 | the CPU clamp after a still-unclaimed wide depthwise | no |
| 7 depthwise 3x3 | `tensor.pad` -- the explicit pad, on the CPU | no |
| 7 project 1x1 | the offloaded depthwise, directly | only if whole-atom |
| 7 expand 1x1 | a project conv, directly (no residual) | only if whole-atom |

So the reach was never "17 depthwise convolutions sitting between NPU pairs".
Offloading the seven admissible ones opens at most 14 direct NPU -> NPU
edges, 8 of which the whole-atom rule declines, and every other edge on the
model is behind one of three CPU ops: the residual add (10 edges), the pad
(7), and the clamps of the depthwise the `Cin` 512 cap leaves behind (10).
On this model P2's reach is gated on those three, not on P7 alone; the
2026-09-07 statement above that "P2's reach is itself gated on this item"
was the right direction and too small a claim.

**The hardware term is the binding one, and chaining cannot touch it.**
Whole-run profile, 37 vs 44 sites at `taskset -c 4-7`: `outside` -1030 ms
(the CPU depthwise and their clamps, gone), against `wait.npu` **+633**,
`pack.input` +354, `compact` +265, `record` +47. The seven depthwise
convolutions cost 60 % of the CPU time they replace *in NPU time alone*, at
the 200 MHz M2 leaves the clock at; the layout round trip is the other 600.
A perfect chain -- every pack and compact on those seven edges free -- would
leave 44 sites at roughly 125 ms against 130, a 4 % win at best, and the
four-worker column says the CPU side has more headroom than that
(108 -> ~127 is the CPU depthwise getting four workers while the NPU path
gains nothing).

What this changes in the list below: item 1 is done and worth ~0 until the
pad, the residual add and the whole-atom rule move; item 2 (the pad) is now
also a P2 blocker and the first thing to build; and M2 is the only lever
that touches the term that actually binds. The demote stays off.

### Re-measured 2026-09-09 at 600 MHz: the clock is worth 8-10 points, and it is not the thing that decides this

M2 is resolved (see **Resolved**), and it was the term this issue named as
binding. Governor `performance`, four interleaved passes, medians,
`mnv2_14.f32.mlir`, against a `--no-offload` arm from the same pipeline:

| allocation | clk | base (37) | dw (44) | nooff | dw vs base |
|---|---|---:|---:|---:|---|
| default topology | 200 MHz | 99.4 | 99.8 | 108.0 | 1.004x slower |
| default topology | 600 MHz | 87.5 | **81.0** | 108.0 | **1.080x faster** |
| four workers | 200 MHz | 83.1 | 93.2 | **54.5** | 1.122x slower |
| four workers | 600 MHz | 73.1 | 74.7 | **54.5** | 1.022x slower |

The clock moves the depthwise arm 8-10 points relative to the baseline in
*both* allocations, enough to flip the sign at the default one. That is what
this issue predicted, and the prediction was the reason it ranked the clock
first. `max|diff|` vs `--no-offload` is 0.0051 (dw) and 0.0050 (base), top-1
stable at both clocks, zero faults in ~60 runs.

> **Superseded 2026-11-25 — read the note at the end of this entry first.**
> The paragraph below concluded that MobileNetV2 fp16's offload is underwater
> at a fair allocation. It is not: the same comparison, precision-matched to
> this one's f32 import, is now 10.0 ms offloaded against 30.9 ms
> `--no-offload` -- 3.1x the other way. The table above is kept as the
> 2026-09-09 record.

**The verdict holds anyway, and the reason has moved.** At four workers
`--no-offload` is **54.5 ms** against a best NPU arm of 73.1 — the CPU is
**1.34x faster**, at either clock. The CPU baseline nearly doubles from four
workers (108.0 → 54.5, 1.98x) while every NPU arm gains 8-14%. So this is no
longer "depthwise loses to the layout round trip"; the whole fp16 offload on
this model is underwater once the CPU is allocated fairly, and whether the
depthwise demote is on is a detail inside a losing trade. The 81.0-vs-108.0
row is the only arm here that beats its CPU baseline and it does so only at an
allocation that starves the CPU of workers — `taskset` does not set IREE's
worker count. This is M4's baseline trap and P8's "what moves it: CPU slots"
arriving together.

**Two corrections to the 2026-09-08 entry above.** Its edge census is stale:
compaction now skips 67 dense output writes in the 37-site build against
**464** in the 44-site one, because the residual-add-on-NPU and lazy-compaction
work landed the same day it was taken. And **governor `ondemand` cannot
measure this**: it read the four-worker control at 1.078x against the
documented 1.18x and gave the default-topology control the wrong *sign*. Under
`performance` both controls reproduce. See the method note.

**Reproducing it is one compiler build.** Since 2026-11-24 the demote is **on
by default**: `rocketDemoteDepthwiseEnabled()` in `RocketDemoteConvInputsPass`
reads `ROCKET_DEMOTE_DEPTHWISE` and only `=0` turns it off; unset or any other
value leaves it on. The `PromoteInputsToF32` twins are registered
unconditionally because they only fire on ops carrying `kDemotedAttrName`.
Verify by dispatch-site count rather than by trusting the variable (37 off and
44 on when this entry was measured; 54 on and 37 off at main, per Resolved), and pass
`--llvmcpu-target-triple aarch64-linux-gnu` or the vmfb is x86. Board script:
`planck:~/p7ab.sh`.

---

### What would change the verdict, in order

0. ~~**Re-measure the 44-site arm with depthwise ReLU6 fused**~~ — done
   2026-09-07, see above. Worth 2.5 ms of the 9.5 ms gap; the verdict holds
   at 1.053x rather than 1.26x.
1. ~~**P2's cross-op chaining.**~~ Built (P2 step 2) and measured
   2026-09-08 above: it takes the same single edge with or without the
   depthwise offloaded, because every depthwise input sits behind the
   explicit pad and 8 of the 14 direct edges fail the whole-atom rule. It
   cannot reach the `wait.npu` term, which is the one that binds.
2. **The pad.** Folding it into the dispatch (the driver already pads on the
   input packing path) removes the added CPU dispatch and its buffer -- and,
   since 2026-09-08, it is what stands between every offloaded depthwise and
   its producer's cube, so it is a P2 blocker on this model too.
3. **The quiesce dwell.** 7.4 ms is pure empirical caution; it is C8's
   neighbour and should be re-derived rather than kept at a millisecond.
   (Off by default since 2026-11-24; see Resolved.)
4. **The `Cin <= 512` matcher cap**, last, because raising it only adds more
   of a currently-losing trade until the three above land. The HAL is exact
   to 1536.

Reproducing either arm needs no source edit now: the default build demotes
every depthwise (the 54-site arm at main), and `ROCKET_DEMOTE_DEPTHWISE=0`
builds the arm that keeps them f32.

---

### Overturned 2026-11-25: the four-worker verdict has inverted, and the NPU arm fell 7.3x

The paragraph above -- "the whole fp16 offload on this model is underwater
once the CPU is allocated fairly" -- was the number this file's **Suggested
order** told readers to rank work against. It is no longer true, on either
CPU baseline. `orangepi`, governor `performance`, NPU 600 MHz, cpu 4-7,
medians of 5 warm repetitions:

| arm | 2026-09-09 | now | source |
|---|---:|---:|---|
| NPU, best arm | 73.1 ms | **10.0 ms** (9.90-10.2) | measured 2026-11-25 |
| `--no-offload`, f32 import | 54.5 ms | **30.9 ms** | #81, 2026-11-24 |
| `--no-offload`, fp16 export | — | **54.2 ms** (54.1-54.2) | measured 2026-11-25 |
| verdict | CPU 1.34x faster | **NPU 3.1x faster** | precision-matched |

**The NPU arm fell 7.3x, from 73.1 to 10.0, and that is the whole of the
change.** The verdict flips on either baseline: 3.1x against the f32 CPU arm
and 5.4x against the fp16 one.

**3.1x is the figure to quote.** The 2026-09-09 claim was f32 on both sides,
so the precision-matched successor is the f32 CPU arm, and the f32 arm is
1.76x faster than the fp16 one because IREE's CPU codegen is good at f32 on
an A76 and poor at fp16. The subsection below has the evidence and what is
still open about it; **the first version of this note got that wrong**, taking
54.5 and 54.2 for the same measurement and calling the CPU arm unmoved. It
is not unmoved -- those are two different baselines, and the f32 one halved.

What moved it is not one thing, which is why no single entry claimed it: the
depthwise pad fold (item 2 of the list just above, now done), the fp16
epilogue fusion and residual-add-on-NPU of P2, lazy compaction, and P3's
sized constant sync. Each was recorded against its own baseline and none
went back to this row.

**Two caveats, stated because they are the reason to re-run rather than
trust this table.** The 2026-09-09 arm is `mnv2_14.f32.mlir`, an f32 import
with per-op demotion at 37 or 44 NPU sites; the 2026-11-25 arm is
`mobilenet_v2.fp16.npu.vmfb` from `tools/model_survey.py`, an fp16 export at
54 NPU sites and 5 CPU ones. Those are different pipelines, and the matching
`--no-offload` arms are the evidence that they are nonetheless the same
comparison. And a single model is a single model -- but the 2026-11-24
ten-model survey has every one of them beating its own `--no-offload` arm by
2.6x to 35x, so this is not a MobileNetV2 artefact.

**What this does to P7 itself.** Nothing directly: the depthwise demote
question is still decided by the rows above it, and the demote is on by
default since 2026-11-24. What changes is the frame -- "a detail inside a
losing trade" was the reason this entry gave for not caring which way the
demote went, and the trade is not losing any more. The three remaining items
in the list above are worth re-pricing against a 10.0 ms model rather than a
73.1 ms one, where a 7.4 ms dwell or a CPU pad is a far larger share.

### The 30.8 ms baseline is the f32 import, and it is the fairer one

The first pass at this reconciliation flagged the 30.8 ms `--no-offload` arm
behind "ties `--no-offload`" and "2.3x faster" as unattributable, because no
core allocation reproduces it. Measured 2026-11-25 on
`mobilenet_v2.fp16.cpu.vmfb`, medians of 5 warm repetitions:

| `--task_topology_cpu_ids` | ms |
|---|---:|
| `4,5,6,7` | 54.4 |
| `0,...,7` | 57.8 |
| omitted (default topology) | 181 |

So allocation is not it, and the default topology is 3.3x *slower* rather
than faster. **The answer is in #81's own commit body**, which says it in one
line: *"The survey mnv2 is an f32 import"*. The 30.8/30.9 ms arm is
`--no-offload` on the **f32** import; the 54.2 ms arm is `--no-offload` on
the **fp16** export, which is what `tools/model_survey.py` builds for this
model. Both are real, neither is wrong, and nothing labelled which.

**The fp16 CPU arm is 1.76x slower than the f32 one, so a precision-matched
comparison is the honest one.** IREE's CPU codegen is good at f32 on an A76
and poor at fp16, so quoting an fp16 NPU arm against an fp16 CPU arm flatters
the offload by that factor. Both multiples, same conditions (cpu 4-7,
600 MHz):

| baseline | `--no-offload` | NPU | ratio |
|---|---:|---:|---|
| f32 import (#81, 2026-11-24) | 30.9 ms | 10.0 ms | **3.1x faster** |
| fp16 export (survey, 2026-11-25) | 54.2 ms | 10.0 ms | 5.4x faster |

**3.1x is the number to quote**, because it is precision-matched and because
the 2026-09-09 claim it overturns was f32 on both sides. The verdict does not
depend on the choice -- the old claim was that the CPU is 1.34x *faster*, and
on either baseline the NPU now wins -- but the magnitude does, and 5.4x
overstates it.

**Still open: the f32 arm reads 54.5 in September and 30.9 in November.** The
2026-09-09 four-worker row is `mnv2_14.f32.mlir` at 54.5; #81's f32 arm is
30.9 at the same allocation and clock. That is another 1.76x, and it is
either a different model file or eleven weeks of CPU-side change in IREE and
the spec. Settling it needs an f32 `--no-offload` build from current `main`
measured beside the fp16 one, which this pass could not do: no host
`libIREECompiler.so` newer than the pad fold exists in this checkout. Until
then the September row and the November row should not be subtracted from
each other.

---

## C15 (S3) — RESOLVED as *implemented and off by default*: attention offloads correctly and is slower on every arm measured (ViT-B f32 1.16x, BERT-384 1.41x, ViT-B fp16 1.30x on the strided packer); the CPU was barely spending anything on it, and re-measuring on a 4.1x faster coefficient packer moved that by 36 ms of 97 and did not change the sign

**[verified]** `rocket-compiler audit` on ViT-B/16 (f32 import) reports 74
convolution/matmul candidates: 73 matmuls accepted and one refusal, the
`224x224 Cin 3 Cout 768 k16x16 s16` patch-embed stem. But the section 3
*reconciliation* -- the half that reads final placement rather than the
decision record -- showed 25 contraction-shaped CPU dispatch sites, 24 of them
`batch_matmul`: twelve layers times `Q K^T` and `attn V`, the attention core.
They were absent from the decision record entirely, because
`readRocketCandidate` reads row-major `linalg.matmul` and these are
`linalg.batch_matmul` with a real head batch.

Worth noting what found this. The decision record alone said "74 candidates,
73 accepted" and read as near-total coverage; only reconciling it against
final placement showed 24 contraction sites the record had never heard of.

**Implemented** as `rocket-unbatch-matmul` (`RocketUnbatchMatmulPass.cpp`),
which splits a static-batch `linalg.batch_matmul` into one `linalg.matmul`
per batch element so the existing matmul path claims them, behind
`rocket-compiler --batch-matmul`. There is no way to give the descriptor a
batch instead: every batch element has its own right-hand operand and a
convolution shares one coefficient set across every pixel, so B independent
matmuls is what the hardware can run.

It works, and it is **correct**: ViT-B/16 goes 73 -> **361 NPU dispatch
sites**, the reconciliation drops to a single contraction-shaped CPU dispatch
(the k16x16 stem), and the logits are max|diff| **0.0074** against the ONNX
Runtime f32 oracle with top-1 and top-5 unchanged.

**And it is 1.16x slower**, so it stays off. `planck`, 8 workers,
`iree-benchmark-module`:

| arm | sites | ms |
|---|---:|---:|
| NPU, attention on CPU (default) | 73 | **592** |
| NPU, attention offloaded (`--batch-matmul`) | 361 | 687 |
| `--batch-matmul --no-offload` (like-for-like CPU) | 0 | 3471 |

**Why, from `ROCKET_PROFILE=1` on both arms** -- and this is the number that
settles it rather than the wall time:

| phase | 73 sites | 361 sites | delta |
|---|---:|---:|---:|
| `outside` (everything not this driver) | 208.8 | 205.8 | **-3.0** |
| `record` | 117.0 | 158.7 | +41.7 |
| `wait.npu` | 130.3 | 163.3 | +33.0 |
| `compact` | 93.1 | 128.7 | +35.6 |
| `pack.input` | 28.2 | 43.2 | +15.0 |

Offloading the entire attention core bought **3 ms** of CPU time and cost 125.
The CPU was barely spending anything on it: 24 dispatch sites, ~1.4 % of
`outside`. A FLOP count agrees -- attention is roughly 4 % of this model's
arithmetic, against the projections and the MLP -- but the measured share is
lower still, because those matmuls are small and the CPU runs small
contractions well.

Two details worth keeping. `wait.npu` went *up* 33 ms: the NPU takes longer
doing the attention matmuls than not doing them, because `[197,64] x
[64,197]` is a poor shape for the array. And these are the only matmuls in
the model whose *right-hand operand is an activation* -- attention multiplies
two things the model just computed -- so their coefficient packs can never
hit the weight cache the way a projection's do (288 fresh packs per
inference, ~0.16 ms each, ~45 ms).

**What would change the verdict.** `record` is 20 % of this model's wall at 73
sites and grows with dispatch count; that is COMPILER_ROADMAP section 4's
target, and section 4's status note now carries this measurement. If
compile-time plan materialization removed `record`, this trade would be
roughly 125 - 42 = 83 ms of cost against 3 ms of benefit -- still losing.
The honest conclusion is that attention offload needs the *shape* to get
better (a batched descriptor, or fusing the pair so the intermediate never
lands), not the dispatch tax to get cheaper.

**Confirmed on a second model, 2026-09-09: BERT-base at 384 tokens, 1.41x
slower.** The ViT measurement above could have been an artifact of one model,
one head width, or the per-dispatch cost as it stood that week -- so it was
re-run through `tools/model_survey.py` on a graph with no convolution in it at
all, whose attention has twelve heads against ViT-B's twelve at a wider
sequence, and after the epilogue-fusion and lazy-compaction work landed.
`planck`, f32 import, medians of 7 warm repetitions:

| arm | candidates | NPU sites | contraction on CPU | cpus 4-7 |
|---|---:|---:|---:|---:|
| NPU, attention on CPU (default) | 72 | 72 | 24 | **636 ms** |
| NPU, attention offloaded (`--batch-matmul`) | 360 | 360 | **0** | 894 ms |
| `--no-offload` (like-for-like CPU) | 72 | 0 | 96 | 5074 ms |

Same shape of result, larger margin. It is again *correct* -- every one of the
360 candidates offloads, `max|err|` 0.0165 against the f32 oracle on a
distribution of sd 0.60, argmax and top-5 unchanged -- and again the failure
is dispatch granularity rather than the matcher or the hardware. 24 sites
become 288, each a `384x64 x 64x384` too small to amortize its own dispatch,
and `ROCKET_PROFILE` on the default arm puts the per-dispatch host tax
(`pack.input` + `compact` + `record` + submit) at about 1.6 ms averaged over
72 dispatches -- so 288 more of them is a few hundred milliseconds of new cost
against attention work the CPU was not spending much on. The CPU dispatch
count *rises* too, 199 -> 1063, because splitting the batch multiplies the
surrounding reshape and transpose glue.

The same profile says where this model's time actually is, which is not
attention: of 636 ms, **314 ms (48%) is `outside`** -- layernorm, GELU,
softmax and the transposes -- **206 ms (32%) is `wait.npu`**, and **110 ms
(17%) is the NC1HWC2 round trip** (`compact` 69, `pack.input` 41). One
asymmetry in there is worth its own look: the MLP down-projection
(`384x3072x768`, `K` = 3072) takes **9.87 ms** per dispatch on the hardware
against the up-projection's (`384x768x3072`, `N` = 3072) **2.99 ms** for
identical arithmetic, because `K` becomes `Cin` and charges CBUF feature
residency while `N` becomes `Cout` and charges none. The up-projection pays
instead on the way out, 31 ms of `compact` per inference against 7.5.

**Re-measured end to end on the strided packer, 2026-11-25: the packing is
11 ms an inference, not 45, it recovers 36 of the 97 ms, and the verdict is
unchanged.** The paragraph above prices attention's one structural
disadvantage -- its right-hand operands are activations, so their coefficient
packs can never hit the weight cache -- at 288 fresh packs an inference,
~45 ms, and that figure was arrived at by arithmetic. It is now measured, on
both sides, and it was right.

`orangepi` (Armbian 7.3.5, governor `performance`, NPU 600 MHz),
ViT-B/16 **fp16** this time rather than the f32 import above,
`--task_topology_cpu_ids=4,5,6,7`, medians of 5 warm repetitions, arms
ABBA-interleaved, two full passes each:

| arm | NPU sites | contraction on CPU | per-coefficient packer | strided packer |
|---|---:|---:|---:|---:|
| NPU, attention on CPU (default) | 50 | 24 | **205 ms** | **205 ms** |
| NPU, attention offloaded (`--batch-matmul`) | 338 | 0 | **302 ms** | **266 ms** |
| delta | | | +97 ms (1.47x) | **+61 ms (1.30x)** |

Both arms are correct: `max|err|` 0.0410 against the ONNX Runtime oracle on
the same inputs, argmax and top-5 unchanged, on both packers. The default arm
does not move, which is the control -- it has no `pack.weights` phase at all,
because its filters are constants the 6.3 hoist already packed at compile
time.

**Two independent A/Bs agree.** The table above is cross-binary: the board's
`iree-benchmark-module` of 2026-11-24 predates the strided packer, and
`git diff` over the three directories the board binary statically links
(`rocket-core/src`, `iree-rocket-hal/src`, `rocket-hal-driver/src`) shows
only `weights.rs` and a comment-only hunk of `weight_cache.rs` between it and
the fresh build -- so the packer is the only behavioural difference. Its
`pack.weights` rate of 163 MB/s confirms it empirically, against 674 for the
new one. `ROCKET_WEIGHTS_REFERENCE_PACKER` then does the same comparison
*inside one binary against one module*, with the packer as the only variable:
298 ms forced down the per-coefficient arm against 268 ms, -30 ms. So the
saving is 30-36 ms by two routes that share no binary.

To reproduce the two arms,
`tools/model_survey.py run --model vit_b_16 --arm npu --arm npu-bmm --board
orangepi`; `npu-bmm` is the `--batch-matmul` arm. The board binary has to be
built *after* 2026-11-24 or it is the per-coefficient arm, which is the whole
point of the table -- `check_binary_is_current` in that harness warns about
exactly this.

**`ROCKET_PROFILE` at 11 repetitions, same module, same pinning, shows the
change is confined to one phase** -- these are one profile's totals over its
repetition count, which is fine for a *difference between two packers* on one
arm and not fine for attributing the arm's own cost, which is done further
down -- which is what makes this a controlled
result rather than two walls that happened to differ:

| phase, ms an inference | per-coefficient | strided | delta |
|---|---:|---:|---:|
| `pack.weights` (3168 calls = 288 x 11) | **44.9** | **10.9** | **-34.0** |
| `outside` | 108.2 | 106.0 | -2.2 |
| `record` | 28.0 | 28.9 | +0.9 |
| `pack.input` | 15.0 | 14.9 | -0.1 |
| `wait.npu` | 102.6 | 102.3 | -0.3 |
| `compact` | 30.2 | 29.8 | -0.4 |

`pack.weights` moves by 34 ms and nothing else moves at all. The profiled
wall falls 339.6 -> 303.3 ms an inference, a 36.2 ms drop against that 34.0
ms of host work, so the transfer is about 1:1 -- as it has to be, because
this driver does not overlap host and device: the same profile reports
`host 2565.5 ms, npu 1169.5 ms, wall 3735.1` for eleven inferences, and the
first two sum to the third.

**The in-situ factor is 4.13x, not the microbenchmark's 7.7x**, and that gap
is the one number here worth carrying forward. `weight_pack_rate_hw` on this
board measures 1x1 fp16 `[197, 197]` at 0.3725 -> 0.0483 ms, 7.72x at 208 ->
1609 MB/s, `taskset -c 4-7` with nothing else running. The same packs driven
by IREE's dispatches reach 163 -> 674 MB/s. A packing microbenchmark on this
board overstates what the model will see by about 1.8x; price the next one
accordingly.

**That factor was measured independently, on a different arm, and the two
agree -- but the mechanism is the other one's, not the one guessed here.**
COMPILER_ROADMAP.md 6.3's unhoisted cold-start A/B (#93) prices the same
packer on *constant* filters in ResNet50-224 and MobileNetV2 and gets
**4.0-4.1x in situ against a 5.5-7.4x harness**: a different model, a
different filter kind, and a cold first inference rather than this entry's
steady state, landing on the same number. So ~4x is a property of the board
under a real dispatch stream rather than an artifact of either setup.

It also falsifies the explanation this entry first gave. The obvious guess is
worker-thread contention -- four IREE workers competing for the same cores and
bandwidth -- and 6.3 rules that out as the main cause: over the same 48.62 MiB
the *per-coefficient* arm moves 181 MB/s in situ against the harness's 205,
inside the rebuild spread, so the slow arm behaves identically in both
settings. Contention would have slowed it too. What moves is the fast arm,
732 against 1133, and the cause is **first touch**: the harness re-packs one
filter in a loop with source and destination resident, while the driver packs
each filter once out of pages nothing has touched. With five times less
arithmetic left, that traffic stops being hidden.

Whether that is the mechanism *here* is not established, and the difference
matters for anyone extending this. 6.3's operands are cold constant pages;
this entry's are activations the previous dispatch just wrote, 288 times an
inference, into scratch buffers the pool reports as 94% reused (15146 against
925 allocated over eleven inferences) -- so they should be warmer than 6.3's,
yet the factor is the same. Either first touch still dominates even on a
reused scratch destination, or contention contributes here where it did not
there. Neither measurement separates them, so the honest reading is that
**the 4x is reproducible while its cause is established only for the constant
case.**

**What this does and does not change.** It recovers **36 of the 97 ms, 37% of
the loss** -- SOFTMAX.md section 11.4 predicted 39 ms and 41% from the
prototype at one shape, so the projection was good to within the in-situ
factor. It is still the largest single nameable piece of the delta and still
not enough to flip the sign.

**Where the remaining 61 ms sits, taken as marginal cost rather than from one
profile.** Section 4 of COMPILER_ROADMAP.md retracted its own `record`
numbers for a reason that applies here: `record` is mostly `CREATE_BO`, the
`mmap` and the first-touch page faults, paid once per buffer rather than once
per dispatch, so dividing one profile's total by its repetition count charges
a per-process cost to every inference. Taking the difference between 11 and
31 repetitions removes it:

| phase, ms an inference | default | `--batch-matmul` | marginal delta | naive at 11 reps |
|---|---:|---:|---:|---:|
| `outside` | 108.32 | 108.31 | **-0.02** | -2.31 |
| `compact` | 3.05 | 27.58 | +24.52 | +24.98 |
| `record` | 3.20 | 21.94 | **+18.74** | +22.74 |
| `wait.npu` | 83.82 | 101.10 | +17.28 | +17.87 |
| `pack.weights` | 0 | 11.10 | +11.10 | +10.86 |
| `pack.input` | 3.27 | 12.32 | +9.05 | +9.85 |
| everything else | 2.74 | 7.72 | +4.99 | +4.96 |

Two of those columns differ in ways worth naming. `record` is 18.7 marginal
against 22.7 naive, so about 4 ms an inference of what the first table read
as a per-dispatch tax was section 4's amortizing allocation -- the trap is
real, and on this arm it is modest. `pack.weights`, by contrast, is 11.10
marginal against 10.86 naive: it does **not** amortize, which is the direct
confirmation that attention's packs are per-inference work and the central
claim of this entry.

**The phase deltas are an upper bound, because instrumenting them costs
something.** They sum to +85.7 ms against a profiled wall delta of +87.3,
so the table is internally consistent -- but the *un*-profiled warm median
delta is 61 ms. The default arm's profiled marginal wall is 205.3 ms against
a 205 ms median, i.e. free; the offloaded arm's is 292.7 against 266, because
`ROCKET_PROFILE` times ten phases per dispatch and this arm has 338 of them
rather than 50. So scale the column by 61/87 for each phase's real share:
`compact` ~17, `record` ~13, `wait.npu` ~12, `pack.weights` ~8,
`pack.input` ~6. The ordering is what matters and it does not change --
`compact` and `record` lead, and packing is now third.

And the benefit side is the real verdict, which this sharpens rather than
softens. Moving the *entire* attention core onto the NPU changes `outside`
by **-0.02 ms an inference**: not the ~2 ms the single-profile reading
suggested, but **nothing measurable at all, for 61 ms spent.** The f32 ViT
measurement above bought 3 ms for 125; the shapes, the precision, the board
and nine weeks of per-dispatch work have all changed, and the answer has
only got cleaner. The conclusion stands as written: attention offload needs
a better *shape* -- a batched descriptor, or fusing the pair so the
intermediate never lands -- not a cheaper tax.

---

## P10 (S3) — CLOSED 2026-11-29 (superseded by the softmax deferral, #130/#134; re-measured in #197, ~3 ms per BLIP left): IREE compiles the CPU softmax with a 4-wide vector tile; a 16-wide tile is bit-identical and 1.39x faster, and nothing in this stack can set it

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
[agent-docs/blip-attention-cpu-ops.md](blip-attention-cpu-ops.md)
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

## P12 (S3) — CLOSED 2026-11-29 (#193; both Whisper stem convs on the NPU, bit-exact, and the report names every non-candidate contraction): rank-3 convolutions (`Conv1d`) never reach a matcher, and the placement report cannot show it

Found 2026-11-29 ([survey-multimodal.md](survey-multimodal.md),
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

### Fixed 2026-11-29 (#193, merged as `957dc04`)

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

## P15 (S3) — CLOSED 2026-11-29 (#199; constant-index `Gather` written as `Slice` + `Squeeze` at import, symbolic BLIP 384 737-748 ms against static's 723, bit-exact): symbolic BLIP at 384 is 65 ms (9%) slower than static: a constant-index `Gather` divides by a runtime N

Found 2026-11-29, left over from #181 ([runtime-shapes-design.md](runtime-shapes-design.md),
"Both levers, symbolic"). #181 took symbolic BLIP at 384 from 920 to 805 ms
against a static 739. [measured] `perf` puts the rest mostly on the QKV head
split:

- IREE emits each `Gather` of a constant index over the `[N, 3, 12, 64]`
  reshape as a flat gather loop, and its index math divides by N.
- Static's N is the constant 577, so the divides compile to multiplies.
  Symbolic's N is a runtime divide per element.
- That is `elementwise_broadcast_D_f16`: **46.8 ms against static's 12.5**.

**Fixed (#199, 2026-11-29).**
`slice_constant_gathers` in `tools/import_onnx.py` writes a `Gather` with a
scalar constant index as `Slice` + `Squeeze` before import. IREE folds that
into the consumer as an offset, so the 36 `elementwise_broadcast_D_f16`
gathers become 36 `transpose_Dx12x64_f16` dispatches with no index
arithmetic. Left alone: shape arithmetic (`Gather(Shape(x), k)`, int32/int64
data), 1-element index tensors, run-time indices, and gathers over
initializers. `tools/fixtures/p15_constant_gather.py` is the host gate. On
the QKV split at N = 577 and 197, the gather form has 12 divides/remainders
in 3 dispatches and the slice form has none. Both are bit-identical to ORT.

[measured] orangepi, 600 MHz, `performance`, `--task_topology_cpu_ids=4,5,6,7`,
the #196 runtime and a main-exact compiler. Median of 5, three interleaved
passes. Old and new are the same compiler on main's import and this one:

| ms | old import | new import |
|---|---|---|
| symbolic BLIP 384 | 791-799 | **737-748** |
| symbolic BLIP 256x384 | 505-511 | **460-462** |
| static BLIP 384 | 727-739 (846 on the cold first run) | 723-724 |
| ViT-B/16 (torchvision) | 182-184 | 182-185 |
| ViT-L/16 (torchvision) | 624-625 | 627-633 |

- **Symbolic BLIP at 384 is now 14-25 ms (2-3%) behind static**, down from
  about 65. 256x384 gains the same 45 ms.
- **Static models gain little.** Their divides were already multiplies.
  Static BLIP gains 4-16 ms. ViT-B is flat. ViT-L is 3-8 ms (about 1%)
  slower in every pass. Its gathers become a fused bias-add + transpose plus a
  transpose, 489 -> 441 dispatch sites, and the new form is not cheaper there
  [measured, not profiled].
- **Byte gate.** 17 imports, main's `tools/` against this branch's, with
  `.mlir` compared byte for byte. 13 are identical, so their builds are
  identical too: same compiler, same `.mlir`. They are the five survey CNNs,
  BERT and BERT-384, the board-set int8 MobileNetV2 and ResNet50, symbolic
  ResNet50, symbolic BERT, and the ResNet50 and ConvNeXt shape sets. A scan
  of every other pinned ONNX finds no site in any of them: the int8/QDQ
  variants, VGG19, Whisper, Qwen3, and C14's float16-converter ViT. Four
  change, and only at the gather sites:
  - **BLIP static and symbolic:** 36 gather dispatches become 36
    transposes, one for one. Every other dispatch, all 171 NPU sites, the
    candidates, layout and reconciliation are identical.
  - **ViT-B:** 249 -> 225 sites, ViT-L 489 -> 441, NPU unchanged (50, 98).
    The 36/72 QKV gathers, the cls-token gather and the QKV bias add before
    them become 12/24 bias-add + transposes, 12/24 transposes, and one fused
    cls-token LayerNorm.
- **Accuracy.** On the board, every changed build's output is **bit-identical**
  to its old-import build: ViT-B, ViT-L, static BLIP 384, and symbolic BLIP at
  384 and 256x384. Against the f32 ORT oracle the error is unchanged: BLIP
  static 0.0296, symbolic 0.0291 at 384 and 0.0332 at 256x384, ViT-B 0.0038,
  ViT-L 0.0033, all argmax-equal.

The rest of the symbolic gap was not profiled.

---

## P13 (S3) — CLOSED 2026-11-30 (answered: the CPU `lm_head` was 1.39 s of the 1.77 s; with P11 offloading it, SmolLM2 prefill-128 is 376 ms at N = 1 and 348 on three cores): SmolLM2-360M prefill is slower on the NPU (1.93 s) than Qwen3-0.6B (1.32 s) despite 40% fewer parameters

Found 2026-11-29 ([survey-multimodal.md](survey-multimodal.md),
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

**Closed 2026-11-30** without re-scoping: the question was answered. The
eager attention and `slow_memcpy` CPU time is a property of this export, not
an unexplained result; re-open it under a new ID if SmolLM2's remaining CPU
time matters. A decode step for SmolLM2 has not been measured.

---

## P11 (S3) — CLOSED 2026-11-30 (M is policy, admission stays 4096; N splits into channel-slice jobs that fan out over the three cores, #196/#201/#202; `home` is the default placement at N > 1 and the core count stays 1): matmuls past the 4096 M and N ceilings stay on the CPU: SegFormer, and every LLM head

Found in the 2026-11-29 multimodal pilot ([survey-multimodal.md](survey-multimodal.md),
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
  P1 (below), so three cores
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

**Done 2026-11-30: `home` is the default placement at N > 1; the default
core count stays 1.** Before this, N = 3 took two knobs (`ROCKET_NPU_CORES=3`
and `ROCKET_PLACEMENT=home`), and the default placement was round robin.
Eight models were re-measured on one runtime (main `5837013`), in three arms:
N = 1, N = 3 with round robin, and N = 3 with home placement. The re-measure
covers the models M2 was tuned on (ViT, MobileNetV2), the split policy's
int8 case (QDQ BERT), and the P11 models. The setup was orangepi at 600 MHz,
governor `performance`, NPU IRQs on cpu6 and `--task_topology_cpu_ids=4,5,6,7`.
Each cell is the median of three interleaved rounds of five repetitions,
from `iree-benchmark-module`. Before each run the script waited for no other
NPU user, and it discarded and retried any run that another process
overlapped.

| model | vmfb | N = 1 | N = 3, round robin | **N = 3, home** | home vs N = 1 |
|---|---|---:|---:|---:|---:|
| MobileNetV2 fp16 | lever1 survey, 2026-11-29 | 9.15 ms | 10.2 | **8.85** | -3% |
| MobileNetV2 QDQ per-channel | P14 lever 6 | 8.10 (32 runs) | 8.73 (20 runs) | **8.84** (32 runs) | +0.4 ms mean, noise (below) |
| QDQ BERT-base 128 | P14 lever 6 | 53.4 | 62.5 | **53.5** | flat |
| ResNet50-224 fp16 | P14 lever 6 | 43.2 | 48.4 | **42.7** | -1% |
| ViT-B/16 fp16 | P15 (#199) | 186 | 185 | **164** | -12% |
| Qwen3-0.6B decode, P = 127 | P14 lever 6 | 147 | 690 | **82.8** | -44% |
| Qwen3-0.6B prefill-128 | #196 | 717 | 1362 | **618** | -14% |
| BLIP fp16 | P14 lever 6 | 742 | 1027 | **699** | -6% |

- **Every output is byte-identical** (sha256) across all three arms on all
  eight models, including all 57 of Qwen3's results. The new runtime
  reproduces the same hashes at N = 1, at N = 3 with the new default, and at
  N = 3 with `ROCKET_PLACEMENT=round-robin` (MobileNetV2 QDQ, BERT, ViT and
  decode were checked).
- **Home never loses to round robin by more than noise.** On the other seven
  models it takes 11-88% off round robin's time (round robin is 1.13x to
  8.3x slower). Round robin is
  worse than it was before the split policy: decode is 690 ms against 362 at
  #201. The ViT M2 win (1.22x at N = 3) survives only under home, as 1.13x.
  Under round robin it is gone: 185 against 186 ms.
- **QDQ BERT's "+9 ms at `ROCKET_NPU_CORES=3`"** (P14's measured non-levers,
  taken 2026-11-28 at 90 ms) was round robin. Home is flat: 53.5 against
  53.4 ms.
- **MobileNetV2 QDQ is the one model where N = 3 home does not win, and the
  difference is inside its noise.** Every arm, N = 1 included, is bimodal
  per process: a run lands near 7.9 or near 9.6 ms and stays there. The first
  three rounds read 7.88 / 8.59 / 9.64 ms (N = 1 / round robin / home), so it
  was re-run four more times. Pooled over 32 processes per arm, the means are
  N = 1 8.51 ms, round robin 8.74 (20 processes, never in either mode,
  always about 8.7), and home 8.93. Home beats N = 1 in 36% of pairings.
  Arms that took the split policy off (`ROCKET_SLICE_SPLIT=0`, 17 processes)
  or all fan-out off (5 processes) land on the same two modes. So does
  floating the workers instead of pinning them (`ROCKET_PIN_WORKERS=0`, 12
  processes). None of them moves the mean by more than about 0.3 ms, so
  nothing was isolated.

The decisions:

- **Placement: `home` is the default** (`pool::parse_placement`).
  `ROCKET_PLACEMENT=round-robin` (or `rr`) restores M1's policy for an A/B.
  An unknown value warns and uses home. With one context the two policies are
  the same, so N = 1 is unchanged. Re-timed on the new runtime at N = 3 with no
  placement variable: decode 81.8 / 83.7 / 84.3 ms against main's explicit
  home at 83.6 / 82.0 / 90.8; ViT 164 / 162 / 165 against 163 / 163 / 164.
  Round robin by the variable is 680-751 ms and 185-195 ms.
- **Core count: the default stays `ROCKET_NPU_CORES=1`** (option B not taken).
  N = 3 home is faster or level on seven of the eight models, and 1.1-1.8x
  on ViT and the LLMs. But it is about 5% slower in the mean on MobileNetV2
  QDQ. It also costs what N = 1 does not: two more DRM files and pinned
  workers per process, sibling weight windows resident in the weight cache
  (Qwen3 decode holds 750 MiB, against a default budget of 256 MiB + 512 MiB per
  sibling), and a first call that pays to fill them (about 600 ms on Qwen3).
  The HAL CTS and the conv and pooling e2e gates run at the default and have
  not been run at N = 3 since the split policy. A model that gains sets
  `ROCKET_NPU_CORES=3` (or `auto`) and needs nothing else now. Choosing N
  without a knob is P1's (below; answered: `auto` is the default)
  and open-questions 3.2.2's question, not this entry's.
- **M** needs nothing until a model with compute-heavy matmuls past 4096 rows
  is surveyed (see "Answered 2026-11-29" above).

Artifacts: board `~/p11-default/` (the `ab.sh` and `gate.sh` scripts, the
`ab.*.log` round logs, and `gate/` outputs; the runtimes are `rt/main` and
`rt/new`).

---

## P14 (S3) — CLOSED 2026-11-30 (lever 2b landed: GELU in FFN up's DPU pass through the LUT, FFN up and FFN down chained on the NPU, 48.0 -> 40.0 ms; QDQ BERT 128 is 1.70x the fair CPU arm): QDQ BERT lever 2b still open, of 48.0

QDQ BERT-base at 128 went 89.8 -> 55.4 ms through levers 3a, 2, 3 and 1,
-> 53.4 ms through lever 6, -> 50.9 ms through lever 4, -> 48.9 ms
through lever 5, -> 48.0 ms through the i64 head-split transposes and
-> 40.0 ms through lever 2b ([qdq-bert-profile.md](qdq-bert-profile.md),
final state at the top). Its fair CPU baseline, which lever 4 speeds as
well, is 67.9 ms, a 1.70x lead (1.41x at 48.0). The levers, with the table's own estimates:

| lever | est. | basis | note |
|---|---|---|---|
| 6. Cache the constant bias pack and the per-site record | -3 to -4 ms | `pack.bias` 2.0 + `record` 2.8 ms [measured] | **Done 2026-11-30: -2.2 ms, bit-exact** (below) |
| 4. Softmax with an int8 exp table | -3 to -4 ms | 20 cycles per element today -> ~8 [projection] | **Done 2026-11-30: -2.7 ms (-30 ms at 384), bit-exact** (below) |
| 5. Fold the Q/K/V bias into the NPU requant | -3 to -3.5 ms | 36 dispatches, 3.5 ms [measured] | **Done 2026-11-30: -2.0 to -2.5 ms (-4 at 384), one rounding fewer** (below) |
| Head-split transposes left by 5 | -1.5 ms | 36 dispatches [measured] | **Done 2026-11-30: -0.8 ms (-3 at 384), bit-exact**: Q/V moved as i64 words (below) |
| 2b. GELU in the FFN-up epilogue on the NPU (DPU LUT) | -16 to -18 ms; -5 to -6 at 48.9 ms | [projection] | **Done 2026-11-30: -8.0 ms (48.0 -> 40.0), symbolic 384 -49 ms, one rounding fewer** (below) |
| 7. One dispatch per LayerNorm instead of two | about -1 ms | | **Measured non-lever 2026-11-30**: IREE's fused LayerNorm is slower (below) |

**Lever 6, done (2026-11-30).** Measured in
[qdq-bert-profile.md](qdq-bert-profile.md), "Lever 6, measured".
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
[qdq-bert-profile.md](qdq-bert-profile.md), "Lever 4, measured".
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
[qdq-bert-profile.md](qdq-bert-profile.md), "Lever 5, measured".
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
[qdq-bert-profile.md](qdq-bert-profile.md), "The head-split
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
[qdq-bert-profile.md](qdq-bert-profile.md), "Lever 7, measured:
not a lever". IREE fuses the LayerNorm pair only under
`--iree-dispatch-creation-enable-aggressive-fusion`. That flag is
module-wide, and under it the embedding LayerNorm overflows the 32 KiB stack
limit and an attention zero-point sum trips the large-vector check. The
fused LayerNorm it builds is also slower: 0.200 ms standalone against 0.175
for the pair. A one-pass `E[x^2] - mean^2` form would fuse by default, but
it changes the numerics for well under 1 ms.

**Lever 2b, step one (2026-11-30).** Measured in
[qdq-bert-profile.md](qdq-bert-profile.md), "Lever 2b, step one,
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

**Lever 2b, done (2026-11-30).** Measured in
[qdq-bert-profile.md](qdq-bert-profile.md), "Lever 2b, measured".
- **What runs.** `Activation::Lut` gives a requantized int8 convolution a
  LUT epilogue: BN maps the BS output into the LUT's domain, EW looks GELU
  up, and OUT_CVT requantizes. `Conv2DDef.lut_function` and
  `lut_input_scale` carry it, and the driver builds the table from the
  dispatch's scales. The plan had the definition carry the table, but the
  executable is shared by every layer. The driver admits it on the
  requantized matmul line only.
- **The fold.** `FoldGeluEpilogue` (in `rocket-fuse-qdq-conv`, beside lever
  5's fold) rewrites `Q2(GELU(DQ1(Q1(x @ W)) + b))` onto the
  `@rocket_dynamic_int8_requant_gelu_executable` form. It is offload-only:
  without the NPU, lever 2's table keeps the GELU.
- **Results.** QDQ BERT 128 goes 48.0 -> 40.0 ms. Symbolic goes 62.4 ->
  45.8 ms at 128 and 239 -> 190 ms at 384; lever 2's table had never applied
  to the symbolic import. FFN up and FFN down now chain on the NPU (12
  packed edges; 48 -> 36 submissions per inference). FFN up's compaction
  and FFN down's input pack go, and FFN down's NPU time falls 0.86 ms
  reading a cube.
- **Hardware.** `conv_lut_epilogue_hw.rs`: 9 of 3072 codes are one off the
  CPU table, each within 0.0075 of a tie. The row-major arms are
  byte-identical to the cube. The table survives from task to task within
  a job; every task still carries it.
- **Accuracy.** One rounding fewer, like lever 5: cos vs f32 rises or holds
  on every row, and vs ORT-QDQ it is within 0.001 at 128. At 384 every
  quantized arm, ORT's included, is about 0.63 from float (the model was
  calibrated at 128). `f32.384.npy` is a valid float reference after all.
- **Other models.** Every other surveyed module, and QDQ BERT
  `--no-offload`, is the same bytes apart from the build hashes.

**Measured non-levers** (do not retry): one dispatch per LayerNorm
(lever 7, above); IREE's multi-use encoding fusion; `ROCKET_NPU_CORES=3`
is +9 ms under round robin (every dispatch is serial), and flat (53.5 vs 53.4 ms)
under the `home` placement that is the default since 2026-11-30 (P11);
`cortex-a76` alone is in the noise once lever 1
is on; int8 attention on the NPU loses; and projections on the CPU's int8
ukernel lose for every family (+2.2 to +6.7 ms per family). The A76 has no
i8mm.

---

## P1 (S3) — CLOSED 2026-11-30 (`auto`, one context per NPU core, is the default core count: CTS and e2e gates byte-identical at 1 and 3, every model level or faster, siblings cost memory only where work fans out; M3 not built): one fd is one scheduler entity is one core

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

**2026-11-30 (P11, above):** command buffers now stay on context 0
by default (`ROCKET_PLACEMENT=home`), and only fanned-out work runs on the
siblings; `ROCKET_PLACEMENT=round-robin` restores M1. Under round robin a
sibling re-staged each dispatch's compiled weights every dispatch, which is
what made N = 3 lose (QDQ BERT +9 ms, Qwen3 decode 690 ms). At home N = 3
is level on BERT (53.5 vs 53.4 ms) and 1.13x on ViT, and the default core
count stays 1 (the reasons are in P11's entry).

**Done 2026-11-30: `auto` is the default core count.** The three things
this entry's ranked row asked for were measured on orangepi, first on the
600 MHz module and then on a devfreq `rocket.ko` that replaced it
mid-task (`~/rocket-ko/armbian-ppu-088-dvfs-7.3.6`, NPU devfreq governor
`performance`, `cur_freq` 1000 MHz). `MULTICORE.md` §13 has the
1000 MHz tables; this is the record of both passes.

- **Gates.** The HAL CTS passes at `ROCKET_NPU_CORES=1`, `3` and the new
  default on both modules (buffer 20, command_buffer 37, core 28,
  conv_schema_harness 10, queue 41, queue x50 with 0 failures; the
  baseline's skips). The conv, pooling and matmul e2e gates
  (`--skip-raw`; the raw half never goes through the pool) pass at 1 and 3
  at 600 MHz, and at 1 and the default at 1000 MHz. Every Rocket output
  file is byte-identical between the arms (234, 56 and 69 files), which is
  atol = rtol = 0 across N for every case, the realistic-magnitude ones
  included. At N = 3, 17 conv cases and all 17 matmul cases put work on a
  sibling; pooling never fans out. The compile half used the
  frosty-murdock relinked compiler (main at #213 plus #217) and its spec;
  both arms ran the same `.vmfb`s, apart from embedded temp paths.
- **Costs** (`~/p1-default/memrun.py`; device memory is the rise of
  `/proc/meminfo` `Shmem`, since GEM pages are not mapped into the process
  and peak RSS does not move). The four models with no fan-out
  (MobileNetV2 fp16 and QDQ, QDQ BERT, ResNet50 fp16) pay at most 3 MiB
  and 3 ms. The four with fan-out pay device memory and first-call fill,
  about the same at both clocks: ViT +233 MiB and +57 ms, BLIP +730 and
  +227, Qwen3 decode +754 and +409, prefill +1037 and +417 (one prefill
  cold call took 2.6 s). The extra `open()`s cost 7 us.
- **Steady state.** At 600 MHz, N = 1 against the default with the home
  worker still pinned: MobileNetV2 fp16 9.21 -> 8.81 ms, BERT 39.8 -> 39.8,
  ResNet50 42.8 -> 42.5, ViT 188 -> 163, decode 147 -> 85.9, prefill 709
  -> 661, BLIP 740 -> 701. At 1000 MHz, with the final code: MobileNetV2
  fp16 1.05x, BERT and ResNet50 level, ViT 1.12x, decode 1.72-1.80x,
  prefill 1.11-1.16x, BLIP 1.03-1.05x.
- **MobileNetV2 QDQ's loss was CPU pinning**, not multicore. At N > 1
  `pin_worker` put worker 0 on cpu4, which IREE's
  `--task_topology_cpu_ids=4,5,6,7` also uses, and under `home` worker 0
  runs every unit. Pinned, the default averaged 8.70-9.29 ms against
  8.09-8.27 at N = 1; with every worker floating it was 8.06-8.14. Now the
  workers that run units under the placement (`Placement::busy_workers`,
  1 under `Home`) float like a lone worker: 8.12 against 8.27 over 20
  rounds at 1000 MHz, 15 of 20 runs in the low mode against 14.
- **`ROCKET_WEIGHT_CACHE_MB` was not a cap.** Windows publish only after
  their dispatch runs, so every split recorded before the first execute
  passed `resident_or_room` against the same free room, and the overflow
  was refused at publish and re-copied every call. An LLM head, already
  split past one job's channels, never asked at all. Decode at a 512 MiB
  budget took 281-283 ms against 148 at N = 1, on main as well. Fixed: an
  admitted window reserves its room until published, bias blocks count
  reservations, and both split paths ask through
  `command_buffer::sibling_windows_fit`. At 768 / 512 / 256 MiB decode is
  93 / 106 / 132 ms with 0 refusals, and device memory falls with the
  budget. Outputs are byte-identical at every budget.

The decision is option 3 in its simplest form: `ROCKET_NPU_CORES` unset is
`auto` (`pool::parse_contexts`), and `1` restores the old default. No
per-module policy is needed, because a module with nothing to fan out
already pays nothing; memory is capped by `ROCKET_WEIGHT_CACHE_MB`. A
single-shot LLM run pays more on its first call than three contexts save
on it (409 ms against 66 per decode step). Serving and generation loops
do not.

Left under P1: nothing but M3 (`MULTICORE.md` §7), which now has a
measured reason (the sibling memory and the first-call fill above) and
stays optional because it forks the uAPI. Noticed on the way, not
pursued: at a devfreq-reported 1000 MHz the N = 1 times are only 1-5%
faster than at 600 MHz and NPU waits fell 2-10%, against ResNet50's 2.3x
from 200 -> 600 MHz.

Artifacts: board `~/p1-default/` (`cts.sh`, `cost.sh`/`cost2.sh`,
`ab.sh`, `gate.sh`, `run1000.sh`/`run1000b.sh` and their `k1000*` logs;
`rt/main` is main `e51298f`, `rt/new` the default with the home worker
pinned, `rt/new2` and `rt/new3` the unpinned worker without and with the
head's budget check).

---

## P16 (S3) — CLOSED 2026-12-01 (scratch taken when the command buffer executes: allocations stop after call 1 on four models at 1 and 3 cores, `warm_up` makes one call, steady-state scratch about one dispatch's; byte-identical to main): the scratch pool reaches its working size only on a function's second call

Measured 2026-11-30 on orangepi (NPU 1 GHz, cpus 4-7) while adding
`Function::warm_up` to the Rust binding [measured]. The first call of a
function fills the weight, bias and plan caches and IREE's buffer pools, and
none of them misses again. But the call after it is still slow: ResNet50
fp16's call 2 takes 44-47 ms against a steady 40, MobileNetV2's is
0.5-1 ms over, and Qwen3 prefill's 25-35 ms (1 core) or 50-70 ms (3 cores).
`ROCKET_PROFILE` at 1, 2 and 3 calls shows that only the scratch pool is
still growing: ResNet50 allocates 81 scratch buffers on call 1, 11 more on
call 2, and none after.

A trace of every scratch acquire and release (`#[track_caller]` sites, with
call markers) rules out a leak or a key that changes [verified]:

- Every site requests the same sizes, the same number of times, on every
  call (for ResNet50, 23 buffers of 512 KiB and 132 regcmd pages per call).
- Every buffer is back on the free list at the end of every call.
- What differs is how many are live at once. 512 KiB buffers peak at 15 on
  call 1 and at 23 from call 2 on. In call 1 acquires and releases
  interleave (`++++++++------+++++--...`). From call 2 on, all 23 are
  acquired before the first is released.

The cause is where scratch is allocated. `command_buffer.rs` allocates the
input-pack and output scratch while IREE records a command buffer (sites
3725 and 4015), and bakes their DMA addresses into the register program.
They go back to the pool when the NPU worker has executed the command buffer
and IREE has released it. On call 1, recording is slow (every dispatch is
planned for the first time, about 28 ms of `record`), so the worker keeps
up. From call 2 on, recording is nearly free, IREE records the whole
inference while the NPU runs its first dispatch, and the scratch for every
dispatch is live at once. A pool sized by call 1 is short by that difference.

So `warm_up` makes two calls (`WARM_UP_CALLS`), which measures at steady
state on MobileNetV2, ResNet50 and QDQ BERT at 1 and 3 cores
(`rocket-runtime/rust/README.md`). Decided 2026-12-01: `warm_up` keeps two
calls until the fix below lands; then `WARM_UP_CALLS` becomes 1.

Qwen3 prefill at `ROCKET_NPU_CORES=3` (measured 2026-12-01) is worse: its
scratch pool keeps growing for six calls. With `ROCKET_PROFILE`, it has 1073
buffers allocated after two calls, then +174, +39, +33 and +14 on calls 3-6.
With three cores consuming the recorded work in parallel, the peak number of
live buffers keeps creeping up, so after `warm_up` the first call is still
6-7% above steady. At one core the growth all but stops after call 2 (+10,
+6). Execute-time allocation removes this growth as well. Separately, the
bias cache misses on every prefill call at both core counts (about 45-240
`miss (new)` per call). That is a steady-state cost, not a warm-up one. The
cause was the spec's zero bias for bias-less matmuls, a `linalg.fill` that
ran into a fresh transient on every inference. It is now a module constant
(`@rocket_zero_bias_f16`, imported with `transform.rocket.import_global`):
prefill's bias packs fell from about 115 to 0 per call after the first, and
its steady state from 687-696 to 685-686 ms at one core.

**Next step.** Allocate scratch when the command buffer executes, and patch
its addresses into the register program then. `relocate()` already does
this for multicore replicas. Call 1 would then hold what steady state holds,
one call would warm, and steady-state scratch memory would fall from a whole
inference's worth to one dispatch's. It touches every dispatch kind that
allocates at record time (conv input pack and output, pooling, element-wise,
matmul), the pack and compaction descriptors, the job's BO handle lists and
the replicas, so it needs the HAL CTS and the e2e gates at N = 1 and N = 3.
A pool pre-sized at an "end of inference" was considered and rejected: the
driver cannot see that boundary, and its queue drains mid-call on call 1.

**Fixed 2026-12-01** (`rocket-hal-driver/src/deferred_scratch.rs`). Recording
takes no scratch. Inside `dispatch`, every request for driver-private scratch
(packed input, output cube, staged binding, verify probe, residual and sum
cubes, every sibling's replica) gets a *slot* in the command buffer's table,
standing in for a buffer with placeholder values no real buffer can have:

- a DMA address in the top 1 GiB of the 32-bit IOVA window (`drm_mm` places
  bottom-up);
- a GEM handle from `0x40000000` (the kernel hands out the lowest free one);
- a host pointer into a `PROT_NONE` reservation, so anything that touched a
  slot's bytes before execution would fault rather than corrupt memory.

`Buffer::try_new` now keeps a high-water mark of every IOVA end and handle it
has created; while it stays below both ranges a placeholder cannot be a real
value. If it ever reaches them, recording stops deferring and takes real
buffers as before, and a dispatch recorded across that moment fails INTERNAL
rather than guess.

The register program is the only place a DMA address goes, and only through
nine operand address registers (CNA feature and coefficients, DPU and PPU
destinations, the four DPU RDMA bases, PPU RDMA source), matched by register
offset. After `dispatch_impl` records an op, its programs are scanned once:
each address register holding a placeholder becomes a patch (task, word, slot,
offset into the slot), and every slot of an *earlier* op that this one names,
through a patch, a job handle or a replica's source pointer (a cube read in
place, `chainable_cube`), has its life extended to this op. When
`apply_ops_until_dispatch` reaches the op it gives the op's own slots pooled
buffers, rewrites the patched words with real addresses (idempotent, so a
reusable command buffer re-executes correctly), and resolves the placeholder
handles and pointers in the packing, staging, replica, sync and compaction
descriptors as it uses them. On its next call, when every earlier op has
completed, it gives back every slot no later op names. `queue_execute` gives
back the rest whatever way the execution ends. `ROCKET_DEFERRED_SCRATCH=0`
restores record-time allocation in the same binary, and `ROCKET_PROFILE` now
reports peak scratch in use and held.

The one cost moved onto the worker is a pool pop and a push per buffer; a
fresh `CREATE_BO` happens only on a function's first call, as before.

**Measured 2026-12-01** on orangepi (NPU 1 GHz, cpus 4-7, `examples/run.rs`;
models MobileNetV2 fp16, ResNet50 fp16 224, QDQ BERT-base 128 with lever 2b,
Qwen3-0.6B prefill 128; ResNet50 and Qwen3 are the zero-bias builds of #235). Main is
`9770bff`; "off" is this change with `ROCKET_DEFERRED_SCRATCH=0`.

Fresh scratch allocations after 1 / 2 / 6 calls (`ROCKET_PROFILE`, one
process per count; "off" matched main within a few buffers everywhere):

| Model | cores | main | this change |
|---|---|---|---|
| MobileNetV2 fp16 | 1 | 70 / 76 / 76 | 35 / 35 / 35 |
| MobileNetV2 fp16 | 3 | 78 / 84 / 84 | 43 / 43 / 43 |
| ResNet50 fp16 | 1 | 83 / 91 / 91 | 25 / 25 / 25 |
| ResNet50 fp16 | 3 | 89 / 97 / 97 | 31 / 31 / 31 |
| QDQ BERT | 1 | 72 / 105 / 119 | 6 / 6 / 6 |
| QDQ BERT | 3 | 70 / 106 / 122 | 6 / 6 / 6 |
| Qwen3 prefill | 1 | 385 / 437 / 458 | 81 / 81 / 81 |
| Qwen3 prefill | 3 | 667 / 922 / 1178 | 91 / 91 / 91 |

QDQ BERT, like Qwen3 at 3 cores, was still allocating on call 6 before. Scratch
memory after 6 calls, as peak bytes handed out at once / peak bytes of GEM
objects the pool kept alive (regcmd buffers included), "off" against this
change: MobileNetV2 17.3 / 17.3 -> 3.3 / 7.9 MiB, ResNet50 43.7 / 43.7 ->
2.8 / 4.7, BERT 18.5 / 18.9 -> 0.6 / 0.8, Qwen3 prefill 187.8 / 188.8 ->
38.5 / 40.0 at 1 core and 495.8 / 496.5 -> 64.0 / 68.5 at 3. What is left is
the largest dispatch's operands, plus Qwen3's output cubes waiting for their
chained readers.

Correctness, all at `ROCKET_NPU_CORES` 1 and 3:

- HAL CTS (buffer 20, command_buffer 37, core 28, queue 41, conv schema 10,
  queue x50): 0 failures.
- The conv, pooling and matmul e2e gates: the raw oracles pass, and the
  compiled halves pass with main's and this change's `iree-run-module`. Every
  kept NPU output (95, 27 and 54 `.npy` files) is byte-identical between the
  two at both core counts.
- Model outputs: the 72 `ROCKET_PROFILE` runs above (four models, three call
  counts, main / this change / off, two core counts) give one output digest
  per model, all 57 Qwen3 results included.

Latency, 3 interleaved rounds of main and this change, 20 calls a run (16 for
Qwen3), ms, ranges over rounds; "after 1" is the first real call after one
`warm_up` call, "steady" the runs' medians over the later calls:

| Model, cores | cold first call, main / this | after 1, main / this | steady, main / this |
|---|---|---|---|
| MobileNetV2, 1 | 20.0-39.5 / 16.4-17.1 | 8.6-9.5 / 8.1-8.6 | 8.1-8.7 / 8.0-8.6 |
| MobileNetV2, 3 | 20.0-22.7 / 17.8-19.4 | 9.9-10.1 / 8.0-9.1 | 7.9-8.6 / 7.9-8.4 |
| ResNet50, 1 | 63.5-64.5 / 53.6-55.6 | 43.6-48.8 / 40.7-43.6 | 40.2-42.3 / 39.2-40.2 |
| ResNet50, 3 | 65.8-68.0 / 56.4-59.0 | 43.1-45.4 / 40.6-43.5 | 40.0-40.7 / 39.7-41.4 |
| QDQ BERT, 1 | 49.2-53.6 / 46.5-50.2 | 39.8-40.2 / 37.7-39.6 | 37.4-37.7 / 37.1-37.6 |
| QDQ BERT, 3 | 52.4-58.5 / 49.1-49.9 | 39.8-42.9 / 37.9-38.0 | 37.3-37.8 / 37.3-37.8 |
| Qwen3 prefill, 1 | 833-930 / 801-1092 | 708-719 / 672-687 | 677-690 / 679-694 |
| Qwen3 prefill, 3 | 1261-1900 / 1182-1192 | 650-664 / 586-604 | 570-587 / 567-575 |

Steady state is level (medians within 0.6 ms on the three smaller models,
682.0 vs 684.3 and 573.5 vs 569.2 on Qwen3). The cold first call is faster
everywhere, by 3-10 ms on the CNNs. Qwen3's 1092 is one run, the first after
the e2e gates; its other rounds were 801 and 810. `WARM_UP_CALLS` is 1 and
`rocket-runtime/rust/README.md` has the table re-measured that way.

One call still leaves QDQ BERT up to 2 ms and Qwen3 prefill at 3 cores 19-29
ms above steady. That is not scratch: IREE's transient-buffer cache keeps
allocating after call 1 on those two models. ISSUES.md P17.

Board artifacts: `orangepi:~/p16-2026-12-01/` (`cts.sh`, `ab.sh`, `prof.sh`,
`time.sh`, their logs and outputs; `rt/` and `lib/` hold main's and this
change's `iree-run-module` and runtime library).

---

## P17 (S3) — CLOSED 2026-12-01 (deallocas give memory back in program order, behind a frontier: transient allocations flat from call 1 on four models, one `warm_up` call reaches steady state on QDQ BERT and Qwen3 prefill, steady state level, outputs byte-identical): IREE's transient-buffer cache kept growing after a function's first call on QDQ BERT and Qwen3 prefill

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
6 calls; 1 and 3 cores) give one output digest per model.

The conv, pooling and matmul e2e gates were run after the merge, on
2026-12-01, with main's `iree-run-module` (`13c6168`, #247) and base's (#244),
at `ROCKET_NPU_CORES` 1 and 3. Only the compiled halves were run; the raw
oracles test `iree-rocket-hal`, which this change does not touch, and they
passed for P16. Every compiled case passed in all 12 runs. Every kept `.npy`
(234 conv, 56 pooling and 69 matmul files, inputs and NPU outputs) is
byte-identical between the two runtimes at both core counts.

**Latency, measured 2026-12-01** on orangepi, with the same setup as the
counts. Each run is one `examples/run.rs` process; the base and this-change
arms alternate over 3 rounds, cold and after one `warm_up`, at 1 and 3 cores.
Each run makes 20 calls (16 for Qwen3), and Qwen3 is warmed with
`--warm-up=inputs`. Times are in ms. "After 1" is the first call after
`warm_up`. "Gap" is that call minus its own run's median. Ranges are min-max
over the 3 rounds.

| Model, cores | cold first call, base / this | after 1, base / this | gap, base / this | steady, base / this |
|---|---|---|---|---|
| MobileNetV2, 1 | 17.0-20.7 / 16.5-17.4 | 8.9-9.1 / 8.0-9.1 | +0.3 to +0.6 / -0.5 to +0.6 | 8.2-8.6 / 8.0-8.6 |
| MobileNetV2, 3 | 17.8-18.5 / 18.0-21.7 | 8.2-9.0 / 8.1-9.0 | -0.2 to +1.1 / +0.1 to +0.8 | 7.8-8.4 / 8.0-8.5 |
| ResNet50, 1 | 54.6-58.3 / 54.9-57.6 | 40.6-43.5 / 39.0-42.2 | +0.6 to +3.4 / -0.7 to +2.0 | 39.8-40.2 / 39.5-40.3 |
| ResNet50, 3 | 56.3-58.5 / 58.2-58.9 | 40.1-43.0 / 40.1-40.1 | -0.2 to +2.7 / -0.2 to +0.1 | 39.8-40.3 / 40.0-41.9 |
| QDQ BERT, 1 | 48.1-56.4 / 44.1-54.6 | 37.5-37.7 / 36.9-37.4 | 0.0 to +0.5 / -0.3 to +0.3 | 37.1-37.6 / 36.9-37.2 |
| QDQ BERT, 3 | 48.8-50.4 / 44.8-46.6 | 37.9-41.8 / 36.5-37.9 | +0.6 to +4.3 / -0.7 to +0.6 | 37.0-37.5 / 36.8-37.5 |
| Qwen3 prefill, 1 | 804-807 / 742-769 | 680-698 / 672-684 | -5.4 to +11.7 / -10.6 to -1.0 | 678-692 / 679-685 |
| Qwen3 prefill, 3 | 1169-1191 / 1149-1158 | 587-595 / 562-581 | +16.5 to +26.5 / -9.4 to +5.5 | 568-573 / 566-576 |

One call now reaches steady state on all four models. The first call after
`warm_up` is within its run's own spread of the median, about ±1 ms on BERT
and ±10 ms on Qwen3 prefill. Base was +17 to +27 ms on prefill at 3 cores and
up to +4.3 on BERT at 3 cores.

Steady state is level: the medians of the runs' medians are within 0.5 ms on
every model (ResNet50 at 3 cores, 40.31 vs 39.98, is the widest). The
41.9 ms steady ceiling there comes from one cold run whose first half ran
2.5 ms slow.

The cold first call is faster on the two models whose cache used to grow,
because call 1 itself now reuses buffers: BERT is about 4 ms faster, and
Qwen3 prefill 20-60 ms. On the CNNs it is level within the rounds' spread.

No run was retried for overlap. Each run's per-call list was scanned for a
mid-run step change, and none was larger than ResNet50's 2.5 ms.

Board artifacts: `orangepi:~/p17-2026-12-01/` (`ab.sh` with arms main / base / new / off,
`prof.sh`, `time.sh`, `cts.sh`; `log/` holds every run, and
`log/old-contaminated/` the first BERT rounds, one of which outside load
disturbed).


---

## C20 (S1) — CLOSED 2026-12-01 (the fan-out gather now cleans the home output scratch; ConvNeXt-tiny fp16 is exact and deterministic again at 1 and 3 cores, deferred scratch stays on): a slice-fanned matmul left dirty CPU cache lines in a scratch buffer that the next dispatch took as its NPU output

Found 2026-12-01 gating release candidate v0.1.0-rc3 against rc1 (#218).
ConvNeXt-tiny fp16 on the NPU was wrong on rc2 and rc3, with a different
output on every run (top-1 549 instead of 21, max |err| vs ONNX Runtime
about 4.1). rc3's compiled module run on rc1's runner gave rc1's exact
output, so the module was fine. Nothing in the kernel log: silent
corruption, not a hung job.

**Narrowing [measured].** All on the rc3 runner, the same module and input,
three runs per arm, md5 of the output:

| arm | result |
|---|---|
| default (3 cores) | wrong, a different hash each run |
| `ROCKET_NPU_CORES=1` | correct, 3 of 3 |
| `ROCKET_DEFERRED_SCRATCH=0` (P16 off) | correct |
| `ROCKET_BUFFER_ORDERED=0` (P17 off) | still wrong |
| `ROCKET_FANOUT=0` | correct |
| `ROCKET_SLICE_FANOUT=0` | correct |
| `ROCKET_WEIGHT_CACHE=0` (slice fan-out needs it) | correct |
| `ROCKET_BIAS_CACHE=0` | still wrong |
| `ROCKET_SCRATCH_POOL=0` | correct |

`ROCKET_DISPATCH_TIMES=1` showed every command buffer on context 0, so
execution was serial on one worker. Two cores never raced for a buffer.
What the failing arms share is P11's channel-split matmul fan-out
(ConvNeXt's stage-3 and stage-4 MLP matmuls, 1.18 and 4.7 MiB of f16
coefficients) together with pooled scratch reuse.

**Cause [verified].** A split matmul's siblings write their slices into
their own output scratch, and `queue_execute` copies those runs into the
home output scratch on the CPU (`slice_gather`) before compaction. That
was the one CPU write into a scratch BO with no `FINI_BO` after it. Every
packer, staged copy and replica copy cleans what it wrote. The kernel's
sync is not symmetric on arm64: `FINI_BO` is `dma_sync_sgtable_for_device`
(a clean), `PREP_BO` is `..._for_cpu` (an invalidate). An output buffer is
never `FINI_BO`'d before its job, only `PREP_BO`'d after. So a dirty line
from the gather that is written back while the NPU writes the next user's
output lands on top of the NPU's bytes. Whether it does depends on when
that line is evicted, which is why every run differed.

The gather is older than P16, and so is the missing clean. Before P16 a
command buffer held its scratch until IREE destroyed it, so the gathered
buffer was reused only by a later command buffer, long after its lines had
been evicted. P16 gives scratch back as soon as the last dispatch naming it
completes, so the very next dispatch of the same size class takes the
gathered buffer as its output while the lines are still dirty. With the
pool off (`ROCKET_SCRATCH_POOL=0`) every slot gets a fresh, already-clean
BO, which is why that arm passed too.

**Fix.** The gather resolves the home scratch's GEM handle
(`OutputCompaction::scratch_handle`) and `FINI_BO`s it on the home file
before compaction, as every other CPU write into scratch already is. The
rule is now written down in `scratch_pool.rs`: every CPU write into a
scratch buffer is followed by `FINI_BO`. Deferred scratch stays on by
default; nothing in P16's design changed.

**Regression test.** `tools/e2e_matmul_regression.py` gains
`slice_fanout_then_matmul`: two pairs of an M = 196, K = 384, N = 1536
matmul (1.18 MiB of coefficients, so it splits one slice run per core at
N > 1) followed by an unsplit K = 256 one, whose output scratch is the same
pool class. Ternary data, exact compare. Before the fix the unsplit outputs
differed from the CPU on every run: 10 of 10 standalone runs, max |err| 76
and 77 with 62,456 and 89,124 of 301,056 elements wrong in the gate itself.
With the fix all four outputs are exact. At N = 1 nothing splits and it is
four plain matmuls.

**Measured 2026-12-01** on orangepi (NPU 1 GHz `performance`, cpus 4-7),
with the fixed runtime built from this change:

- ConvNeXt-tiny fp16 (the rc3 module and the survey input): md5
  `75136bfaf20b`, rc1's correct output, on 20 of 20 runs at the default core
  count and 20 of 20 at `ROCKET_NPU_CORES=3`. The unfixed runtime built from
  the same tree gives a different wrong hash on every run.
- Outputs, one call per arm through `examples/run.rs` at 1 and 3 cores, are
  byte-identical between this change and `ROCKET_DEFERRED_SCRATCH=0` on
  MobileNetV2 fp16, ResNet50 fp16, QDQ BERT and ConvNeXt-tiny fp16. The first
  three also match P16's recorded digests.
- The conv (65 outputs), pooling (20) and matmul (22, the new case included)
  e2e gates pass at `ROCKET_NPU_CORES` 1 and 3, compiled halves; the raw
  oracles test `iree-rocket-hal`, which this change does not touch.

**Latency** (P16's cases, P16's method: 3 alternating rounds of 20 calls,
16 for Qwen3 prefill with `--warm-up=inputs`; ms, min-max over the rounds;
"before" is main `a711c7f`):

| Model, cores | cold first call, before / fixed | after 1, before / fixed | gap, before / fixed | steady, before / fixed |
|---|---|---|---|---|
| QDQ BERT, 1 | 46.7-53.4 / 45.5-50.4 | 36.8-38.2 / 37.1-38.9 | -0.5 to +0.8 / +0.2 to +2.0 | 36.9-37.4 / 36.9-37.7 |
| QDQ BERT, 3 | 45.4-47.1 / 45.1-48.5 | 36.2-37.2 / 36.7-37.6 | -1.2 to 0.0 / -1.0 to +0.5 | 37.1-37.4 / 37.0-37.7 |
| Qwen3 prefill, 1 | 760-770 / 756-768 | 673-690 / 674-681 | -6.5 to +5.8 / -6.3 to -2.7 | 677-687 / 675-685 |
| Qwen3 prefill, 3 | 1154-1183 / 1159-1167 | 573-581 / 572-586 | -4.2 to +10.4 / -7.3 to +10.8 | 565-582 / 570-579 |

At one core nothing splits and the new clean never runs, so those rows show
only the noise. P16's gain is intact: one `warm_up` call still reaches
steady state on both models. Steady state is level; the medians of the
runs' medians are 37.14 / 37.12 and 37.24 / 37.27 on BERT, and 679.1 / 678.6
and 570.7 / 576.4 on prefill. The last, +5.7 ms (1.0%), is inside that
arm's round-to-round spread. It is also about what one whole-BO clean per
split matmul (most of prefill's projections) would cost, so read it as
possibly real.

Board artifacts: `orangepi:~/dsr/` (`run.sh` for the ConvNeXt repro,
`exp/` for the standalone pair, `models.sh`, `time.sh`, `ab.sh`; `log/` and
`out/` hold every run).

Also found: the gates' `--keep-remote` directories fill the board's 3.9 GB
`/tmp` tmpfs. Four 660 MB matmul directories from earlier sessions were
left there, and a full `/tmp` fails a gate with `scp ... Failure`, which
looks like a gate failure until the log is read.


---

## Resolved

What was settled and how, newest first, in place of the narratives — those are
in this file's git history (`git log -p ISSUES.md`). Everything cited below is
something that still exists: a commit, a file, or a memory.

**C18 (S2): Whisper-tiny's CPU arm was not less accurate than its NPU arm —
2026-11-29. Not a defect: every fp16 arm's max |err| is the same one
ill-conditioned element, and where that element lands is fp16 rounding
noise.** The survey scored the encoder's fp16 arms against the f32 ORT oracle
at max |err| 0.76 (CPU, `--no-offload`) and 0.30 (NPU; 0.0956 once P12 moved
the stem `Conv1d`s to the NPU), which read as the CPU arm being worse.
Measured on the host (x86, IREE llvm-cpu) and on the board's A76
(`rocket-compiler --no-offload`, aarch64), against the survey's own
artifacts (`survey/p12/{base,new}/whisper_tiny_encoder` in the P12
worktree).

- **The CPU codegen is exact at f32 [verified].** The f32 import on the CPU
  arm is 1e-4 from ORT f32 on the host and 3e-4 on the board; every
  intermediate is within 3.4e-3 (layer 3's 488-magnitude `fc1` and `fc2`
  outputs) and within 2.2e-4 everywhere before them.
- **It is one element [verified].** Every fp16 arm's worst element is token
  534, channel 354 (the residual stream's outlier channel). Away from that
  token, every IREE arm is within 0.023-0.049. Mean |err| is 0.00180-0.00183
  in all of them: board CPU, host CPU, NPU before and after P12.
- **Where it lands is noise [verified].** With one module on the host,
  moving 1% of the input elements by one f16 ulp (and recomputing the
  oracle) moves that element's error between 0.015 and 0.57; the mean does
  not move (0.00178-0.00183). ORT's own fp16 run of the same graph lands
  between 0.015 and 1.39 there over the same inputs. Its answer also moves
  with its thread count: its max |err| on the surveyed input is 0.59 at
  one thread and 1.36 at eight. Exposing 45 intermediates as outputs
  moved the board CPU arm from 0.76 to 0.045, and left the host's 0.258
  bit-identical. So 0.76, 0.30 and 0.0956 are three draws from one
  distribution, and their order means nothing.
- **What makes the element sensitive [verified].** The error is born in
  layer 3's self-attention. On the host it is all in head 2's query for
  token 534 (0.236 of the 0.253 that reaches the output). Head 2 attends
  that token to keys 526, 524 and 1499, two of which are outlier tokens. A
  ~1-ulp error in the token's `self_attn_layer_norm` row (max 0.0087) tilts
  those weights. The board's row has a slightly *larger* error (0.0114) and
  carries only −0.017. `fc1` unit 1430 at that token is a condition-23
  contraction (terms of ±10 summing to 13.8). It turns the attention
  output's error into ±1 there, and `fc2`'s largest weight in column 354
  (−0.38) carries it to the output. Random half-ulp noise on that same row
  gives an output sd of only 0.011, so what decides the size is the
  *direction* of the arm's rounding error, set by everything upstream. None
  of the operators is wrong: the `LayerNormalization` statistics are good to
  4e-5 relative (f32 stash, as `stash_type=1` asks), and `fc2` given the
  same input is condition 1.
- **The stem convolutions were never the suspect they looked like.** The
  exporter's ORT BASIC constant fold (`ort_constant_fold` in
  `tools/export_onnx.py`) saves the graph after ORT's CPU provider has
  inserted its `InsertedPrecisionFreeCast_` regions, so the fp16 export
  already runs the whole stem (both `Conv1d`s, both GELUs, the transpose and
  the position add) in f32 with f32 copies of the f16 weights. That is the
  `conv_3000x384x3x80_f32xf16xf32` dispatch. On both CPU arms `conv1`
  matches ORT f32 to 3e-6. `conv2` is off by 4e-4, and so is ORT's own fp16
  run: that is the f16-rounded weights, not the conv. P12's 0.299 -> 0.0956
  was a redraw.
- **Reproducer and gate**: `tools/fixtures/c18_whisper_fp16_spread.py
  --survey-dir <whisper work dir>` (host only, about five minutes). It gates
  what should hold (the f32 import is exact; the fp16 mean |err| is the same
  on every nudged input) and prints the max |err| spread without gating it.
  At the defaults: max 0.025-0.568, mean within 2.8%.
- **Lesson for the survey**: on an fp16 arm, max |err| measures how noisy
  the worst element is, not the arm. Compare arms on mean |err| or on the
  arm-to-arm diff, and read a max-error gap only after checking it is not
  one element. `result.json` already carries `mean_abs_err`; it said
  0.00182 vs 0.00181 from the start.

**C14 (S2): the HuggingFace float16-converter ViT was not computable in f16
as written; ONNX Runtime only ever ran it in f32 — 2026-11-29. Fixed at
import: IREE fp16 max|diff| 6.02 -> 0.0098 against the f32 oracle (ORT's own
fp16 run: 0.034), top-1 600 -> 767, top-5 identical.** Host CPU only throughout; no NPU, no board.
`onnx-community/vit-base-patch16-224-ONNX` `model_fp16.onnx`, imported with
`tools/import_onnx.py` and compiled `iree-compile --iree-hal-local-target-device-backends=llvm-cpu`
for the host (the fault is in what the input conversion is handed, so the
host build shows it exactly as `rocket-compiler --no-offload` did).

- **Where it first diverges [verified].** Every LayerNorm's variance and
  every block's intermediates were exposed as graph outputs and compared,
  IREE against ORT, on the same input. Layers 0-4 agree to f16 rounding
  (relative error under 1.5% everywhere). The first divergence is
  `layer.5/layernorm_before`: its input, `layer.4/output/Add`, is still
  within 1.3% (max 304), and its output is off by 82%. The variance there is
  **INF on 5 of 197 tokens**, 13 by layer 6, all 197 by layer 11.
- **Why [verified].** The converter leaves LayerNorm decomposed in f16:
  `ReduceMean`, `Sub`, `Pow(d, 2)`, `ReduceMean`, `Add eps`, `Sqrt`, `Div`,
  `Mul gamma`, `Add beta`. HF ViT's residual stream has outlier channels on a
  few tokens from layer 4 on (304 at layer 4's output, 932 at layer 5's,
  1500 by layer 8), so `Pow(x - mean, 2)` passes 65504 and is INF in f16, and
  even where no single square overflows, the 768-wide sum does (174144 at
  layer 5, 4.5e6 by layer 10). `d / Sqrt(INF)` is 0, so those tokens
  normalize to `beta`, and the error compounds through the residual stream.
- **Why ONNX Runtime was right [verified].** Its CPU provider has no f16
  kernel for `Pow`, `Sqrt`, `ReduceMean` (or `Erf`), so `InsertCastTransformer`
  wraps each one in `Cast`, and the duplicate-cast removal leaves the whole
  LayerNorm, input `Cast` through the final `Add`, in f32: the optimized
  graph (`SessionOptions.optimized_model_filepath`) shows every one of those
  nodes reading and writing `InsertedPrecisionFreeCast_*` tensors. A lone
  f16 `Pow(400, 2)` is INF in ORT too. So ORT's 0.04 against f32 was never a
  measurement of this graph in f16, and IREE was computing the graph as
  written.
- **A second, independent defect [verified]: torch-mlir sums an f16
  `ReduceMean` in f16.** `DecomposeAtenMeanDimOp` emits
  `aten.sum.dim_IntList` in the result dtype, then divides. The mean of 768
  values of 100.0 comes back INF (ORT: 100); PyTorch eager would accumulate a
  half sum in f32. On ViT this alone would already overflow every
  layer-5-onward variance, but fixing only this (an import-time widening of
  every f16 `ReduceMean`) left the logits wrong (top-1 380, max|diff| 6.6),
  because the `Pow` still overflows. Native f16 `LayerNormalization`, f16
  `MatMul` (it accumulates wide: no partial-sum overflow at K 3072, exact to
  the ulp against ORT) and f16 `Erf` (2.2e-4 from exact, same as ORT) are
  all fine in IREE.
- **The fix**, in `tools/import_onnx.py`: `widen_half_layernorm` matches the
  decomposed chain (same-axis reductions, exponent 2, a constant epsilon,
  each link read only by the next, and the `* gamma + beta` tail when there
  is one) and runs it in f32 behind a `Cast` with f32 copies of its
  constants, casting the result back to f16: ORT's own f32 region, op for
  op. `widen_half_reduce_mean` then widens any f16 `ReduceMean` left over.
  ViT: 25 LayerNorms widened, 0 left over.
- **The oracle is still ORT on the model as shipped.** `<stem>.pinned.onnx`
  stays unwidened and is what the oracle runs; the rewrite is written to
  `<stem>.widened.onnx` (only when something was widened) and that is what
  gets imported. Two reasons: an oracle should not depend on our rewrite,
  and ORT cannot load the widened LayerNorm at all -- its `LayerNormFusion`
  fuses the f32 chain, absorbs the input `Cast`, and then refuses the node
  for mixing f16 and f32. (A first version left `gamma`/`beta` f16, which ORT
  does load; on ViT it moved ORT's own answer by 0.035, the whole fp16 cost,
  which is how the oracle question came up.)
- **Reproducer**: `tools/fixtures/c14_half_layernorm.py` (host only, about a
  minute). Two cases: one f16 `ReduceMean`, and a converter-shaped decomposed
  LayerNorm with an outlier row. Both raw arms reproduce the overflow (INF;
  19.7 on the outlier row); both widened arms match ORT on the raw graph (0,
  and 0.00049 = one f16 ulp). Exit status is the gate.
- **Blast radius: none.** No model the survey or the board set imports has a
  decomposed f16 LayerNorm or any f16 `ReduceMean` (torchvision ViT, BLIP,
  ConvNeXt, BERT, the CNNs, Qwen3, Whisper-tiny: all native
  `LayerNormalization` or none), so their `.mlir` is unchanged.
- **Still upstream**: torch-mlir's f16 `ReduceMean` accumulation. Not
  patched here (it needs a rebuilt `libIREECompiler.so` and would change the
  numerics of any f16 sum); the import rewrite covers every case this repo
  has met. The f32 import remains a good choice for a model that ships both
  (per-op demotion), but it is no longer the only correct one.
- **Lesson**: an ORT fp16 oracle can be an f32 oracle in disguise. When ORT
  is right and IREE is not, read ORT's optimized graph for
  `InsertedPrecisionFreeCast_` before suspecting the importer.

**C11 (S2) — CLOSED 2026-11-29. VGG int8 does not abort under a repeated
benchmark loop any more: 1,984 benchmark iterations, 0 hung jobs, 89 ms per
iteration steady state. It was C17.** The 2026-09-05 report was "VGG int8
aborts at the hung-job floor under `iree-benchmark-module` once
`--benchmark_min_time` reaches 2 s, on `main` as well as with the pooling
matchers, while every single `iree-run-module` is clean". Its own later note
guessed C17 (the dense `Cin <= 4` feature DMA over-reading its input; VGG's
first convolution is a `Cin` 3 input) and asked for a re-run, because VGG was
not on the re-flashed board. This is that re-run.

- **Conditions.** `orangepi` (RK3588), Armbian `7.3.6-edge-rockchip64`,
  `rocket.ko` with PPU + 600 MHz clock + `088` (`rocket_npu_clk_hz` 600000000,
  `rocket_autosuspend_ms` 1000), governors `performance`, NPU IRQs 85-87 on
  cpu6. Nightly run 46295465148 (`rocket-compiler`, `iree-benchmark-module`,
  repo SHA `ef75796`, iree-src `5332c68`). `main` was `a36c394` that day; the
  commits between them are #182-#189, whose code changes are the row-major
  int8 requantized *height-1 pointwise* conv path (`command_buffer.rs`, QDQ
  BERT) and a CPU-target flag, neither of which a VGG conv-and-pool graph
  reaches. Model: torchvision VGG19 f32 (`tools/export_onnx.py vgg19`),
  `quantize_prepare.py --synthetic-calibration 32`, `import_onnx.py`,
  `rocket-compiler calibrate` and `compile --quantize-ranges` (accuracy is
  meaningless with synthetic ranges; this is an offload and loop test).
  Placement: 19 candidates, 18 accepted (the 16 convolutions and two of
  the three FC layers) in 23 Rocket dispatch sites, the 5 extra being max
  pools; 81 hardware jobs; 1 CPU contraction (the 4096x1000 FC).
- **Method.** `taskset -c 4-7 ./iree-benchmark-module
  --device=rocket --device=local-task --task_topology_cpu_ids=4,5,6,7
  --function=main_graph --input=1x3x224x224xf32=@vgg19.prepared.input.bin
  --benchmark_min_time=<T>`, one process per run, all three NPU cores
  `suspended` before each, `journalctl -k | grep -c "job timed out"` before and
  after (the abort prints medians, so the count is the check), board max
  temperature logged (39.8 C before the first run, 55.5 C after the last).
- **Result, full offload (pooling on the NPU):**

  | `--benchmark_min_time` | runs | iterations per run | ms / iteration | aborts |
  |---|---|---|---|---|
  | 0.001s | 1 | 1 | 113 (cold first call) | 0 |
  | 0.5s | 1 | 6 | 92.2 | 0 |
  | 2s | 6 | 31-32 | 87.7-89.5 | 0 |
  | 5s | 6 | 77-79 | 88.3-89.5 | 0 |
  | 30s | 2 | 475 | 88.2, 88.4 | 0 |

- **Result, pooling kept on the CPU** (`--place 'cpu op: MaxPool'`, 18
  Rocket sites, the original "main arm" column; the same board state):
  0.001s 97.4 ms (1 iteration), 0.5s 82.4 (7), 2s x3 80.3-80.4 (34), 5s x3
  80.0-80.6 (86-87); 0 aborts. So neither the pooling matchers nor the int8
  convolutions alone hang in a loop.
- **Kernel log.** No `job timed out` in any run (count 8 before and after: all from before
  this session), and nothing but the 50 `NPU clk -> 600000000
  Hz` runtime-resume lines between 15:17 and the end.
- **Correctness spot check.** One `iree-run-module` on each arm of the
  full-offload module: NPU vs the module's `--no-offload` twin, argmax 632 on
  both, max|diff| 0.070 on logits spanning -3.49..4.44.
- **Steady state.** The like-for-like `--no-offload` arm is 835 ms per
  iteration (3 iterations, 2 s run, short on purpose: [`board-thermal-cpu-arms`
  memory]), so the NPU arm is 9.4x faster. The old table's 982 and 792 ms were
  one iteration per process on the 200 MHz `planck` era module; they are not
  comparable and nothing here should be read against them.

The "what this blocks" caveat -- every VGG number includes a cold weight cache
-- is retired for VGG int8: it can be timed in a loop. The only VGG timing
figures that remain in `ISSUES.md` and `LIMITS.md` are max|error| values, not
times, so there was nothing else to restate. `ROCKET_DISPATCH_TIMES` and the
conv-only arm were not needed: nothing hung. The mechanism, per C17, is that
the driver read the last stem tile past the end of IREE's exactly sized input
buffer, and whether the next page was mapped depended on where the allocator
had put it, which is why it was per-process and stochastic. The fix (staging
a short-mapped dense input) is in `rocket-core`
(`ConvPlan::dense_input_read_bytes`) with kernel patch `088` as the other half.

Not re-run: the 2026-09-05 session's exact `vgg.int8.mlir` (untracked, gone),
so "fixed by C17" rests on the symptom disappearing under the conditions that
produced it plus C17's measured mechanism, not on a before/after of one
binary. A pre-C17 runtime was not rebuilt to confirm the abort there.

The original entry, unchanged:

> Found 2026-09-05 while benchmarking VGG for the Phase 0 pooling work. **Not
> introduced by that work**: the arm built from `main`'s own transform spec,
> with no pooling offloaded at all, hangs identically.
>
> `iree-benchmark-module` on `bench-vgg/vgg.int8.mlir`, `taskset -c 4-7`,
> governors `performance`:
>
> | `--benchmark_min_time` | main arm | branch arm |
> |---|---|---|
> | 0.001s | 982 ms, clean | 792 ms, clean |
> | 0.5s | 997 ms, clean | 799 ms, clean |
> | 2s | **abort**, hung-job floor | **abort**, hung-job floor |
> | 5s | **abort**, hung-job floor | **abort**, hung-job floor |
>
> Single `iree-run-module` invocations are clean and produce correct logits, so
> the discriminator is repeated invocation in one process -- the same shape as
> C8, but **not the same cause**: C8's `ROCKET_PM_DWELL=suspend
> ROCKET_PM_DWELL_AT=transition` workaround does not clear this (still 1 hang,
> both arms), and C8 itself is resolved. (Neither knob is in the tree any more:
> the `ROCKET_PM_DWELL` family was removed with C8's fix, 62056c1, and
> `ROCKET_PM_DWELL_AT` survives only in docs.)
>
> VGG's int8 convolutions reach the NPU through the same `int8_accumulator`
> path MobileNetV2 uses, and MobileNetV2's int8 arm no longer hangs, so
> whatever this is either scales with something VGG has more of, or is a
> different mechanism wearing the same symptom.
>
> **What this blocks.** VGG can only be timed one iteration per process, which
> means every VGG number in this file and in LIMITS.md includes a cold weight
> cache. The comparisons are still valid -- every arm pays it equally -- but the
> absolute numbers are pessimistic for the NPU arms and should not be quoted
> against a steady-state figure from another model.
>
> Next step: `ROCKET_DISPATCH_TIMES` to name which dispatch hits the floor and
> at which iteration, then whether it is the int8 path alone (build a VGG arm
> with only the conv matchers, no pooling) or the mix. **C16 does exactly that
> for ResNet50 int8 and names the pooling dispatches** -- which this arm has
> none of. C16 is resolved (2026-11-23) as a *pooling* program that leaves PPU
> state behind (see Resolved), and this arm offloads no pooling, so C11 is a
> different mechanism unless VGG's pools reach the NPU in some build.
>
> **Probably C17 (2026-11-23), not re-run.** VGG's first convolution is a
> `Cin` 3 dense input (`features.0`, lowered to 226x226), read straight out of
> IREE's buffer, and C17 is exactly "clean once, hangs under a repeated
> benchmark loop, depending on what the allocator put after that buffer". The
> fix there should clear this; the VGG model was not on the re-flashed board
> to confirm it.

**MobileNetV2's residual adds run on the NPU — 2026-11-24. fp16 12.0 ->
10.0 ms, 3.1x faster than `--no-offload`.** The ten linear-bottleneck adds
(`conv + skip`, nothing after) were CPU dispatches between NPU ones. The
residual epilogue (conv tiles + one EW task, P2 step 3) had only ever been
built as `relu(conv + skip)`, and only for the f16-import spelling.

- `rocket-fuse-conv-relu6`'s `FuseConvResidualLinear` builds the linear
  epilogue for a 1x1 s1 conv with `Cout % 16 == 0`, in both spellings: an
  f16 import (truncf, f16 skip) and an f32 import the demote narrowed (no
  truncf, f32 skip -- added as is, so a declined match stays exact), through
  an NCHW transpose or the rank-5 expand. A sum something ReLUs is left
  alone.
- Spec: `#rocket_dynamic_residual_target` (`epilogue_activation = "none"`;
  the driver, serializer and layout pass already carried it), executable,
  an f16-skip shim and a `_wide` one that narrows an f32 skip, four matchers
  ({plain, demoted} x {f16, f32 skip}).

9 of 10 adds fold (the 56x56 Cout-24 one fails the EW cube's 16-channel
rule). CPU dispatch sites 18 -> 5, NPU->NPU edges packed 36 -> 58.

**It was slower until a driver fix: 12.0 -> 14.4 ms.** With the CPU islands
gone the model became one long command buffer, and `note_dense_read`
marked *every* recorded op whose write overlapped a dense read -- every
dispatch that had ever written bytes IREE's transient allocator later
reused. `ROCKET_LAYOUT=debug`: 25 compactions per inference kept with every
declared reader chained ("dense read seen"), `compact` 1.1 -> 4.5 ms, and
the host work serialized on one CPU. `observed_writes` marks only the most
recent writer of each byte read (walking back, subtracting each writer's
extent; unit-tested), which is the bytes the read can actually see. Kept
compactions 30 -> 5 per inference, the 5 being the dispatches with a CPU
reader. Outputs bit-identical across the two runtimes on both builds.

cpu 4-7, 600 MHz, medians of five, three interleaved passes, 0 NPU
timeouts (old = main's runtime, new = with the fix):

    nooff 31.1 / 30.8 / 30.8
    main (stem)   old 11.9 / 12.1 / 12.0   new 11.7 / 11.6 / 11.6
    residual      old 14.4 / 14.4 / 14.4   new 9.98 / 10.2 / 9.96 ms

So the driver fix alone is worth 0.4 ms on main and the pair 2.0 ms. Per
inference on the residual build: `queue` 4, host 4.4 ms, `compact` 0.4,
`wait.npu` 7.3 -- the NPU is now 63% of wall. Correctness: f32-oracle
max|err| 0.0639 (= `--no-offload`), top-5 unchanged, max|diff| vs main
0.0039 (the sum now formed in the EW core and stored f16).

Gates: lit 55/55 (new `rocket_fuse_conv_residual_linear.mlir`: rank-5 f32,
NCHW f32, Cout-24 and ReLU declines; `rocket_fp16_residual_match.mlir`: the
spec claims it), `lazy_compaction_tests`, compiled e2e. Hardware: the EW
task with its ReLU off is `conv_residual_add_hw` (exact since 2026-09-08).

What is left on this model: the input transpose, the Cout-24 add (two CPU
dispatches), the head's two small elementwise ops, and the conv -> avgpool
edge (49 vs 52 surface stride).

**The stem's pad and ReLU6 fold — 2026-11-24. MobileNetV2 fp16 13.4 ->
12.2 ms, 2.55x faster than `--no-offload`.** After the depthwise fold, the
stem was the last convolution with work around it on the CPU: its pad ran
fused into the input transpose, and its clamp ran as its own CPU elementwise
(`dispatch_1`, 112x112x32), because no *dense* stride-2 ReLU6 matcher existed
-- only stride 1 -- and the fold pass's "a ReLU6 convolution keeps its pad"
rule covered dense convolutions.

- Spec: `#rocket_dynamic_pad1_relu6_target` (+ `_s2`), executables, shims
  and four matchers (`@match_dynamic_conv2d_3x3_pad1_relu6{,_s2}{,_undemoted}`).
- `rocket-fold-conv-pad` marks a ReLU6 dense convolution in the form those
  claim (`isClaimablePaddedDense`: 3x3, pad 1, stride 1/2) and only in the
  rank-5 channels-last spelling the templates use -- a rank-4 NHWC pad would
  be marked, claimed by nothing, and lose the plain ReLU6 matcher.

CPU dispatch sites 19 -> 18, NPU->NPU edges packed 35 -> 36 (the stem ->
first-depthwise edge). cpu 4-7, 600 MHz, medians of five, three interleaved
passes, 0 NPU timeouts:

    nooff 31.1 / 31.2 / 31.2   fold 13.6 / 13.4 / 13.3   stem 11.9 / 12.4 / 12.4 ms

Per inference: `queue` 18 -> 17, `outside` 4.0 -> 2.4 ms, `pack.input`
1.2 -> 0.6, `compact` 1.5 -> 1.1. **Not bit-identical to the fold build, by
design**: max|diff| 0.0029, f32-oracle max|err| 0.0639 -> 0.0659, top-5
unchanged. The stem's bias now rides the f16 BS plane, the same one-rounding-
per-channel trade every other fused-ReLU6 convolution here already makes (the
same 0.0029 / 0.0659 the fused base arm showed against dw).

Hardware: `stem_3x3_pad1_matches_oracle` (conv2d_oracle_hw.rs) runs the dense
ARGB input path with the CNA padding at 224x224 Cin 3 -> 32 s2 (5 tiles,
`Dense` and `Counting`), s1, Cin 1 and 4, and 112x112 -- 7/7 exact. Every
padded Cin <= 4 case before was one 28x28 tile at stride 1. Gates: lit 53/53
(`rocket_fold_conv_pad.mlir` marked/5x5/rank-4 cases,
`rocket_fp16_pad1_relu6_match.mlir` stem s2 + s1 claims), compiled e2e.

What is left on this model: the residual adds (the linear bottleneck's
`conv + skip`, no activation) run on the CPU and feed the next blocks'
1x1 expansion convolutions dense (`rocket-assign-layout`: "the producer is a
CPU dispatch"); and the final conv -> avgpool edge (49 vs 52 surface
stride).
**The residual adds: done the same day, 12.0 -> 10.0 ms; see the entry
above.**

**Depthwise padding folds into the CNA — 2026-11-24. MobileNetV2 fp16
30.8 -> 13.5 ms, 2.3x faster than `--no-offload`, bit-identical.** Each of
MobileNetV2's 17 depthwise convolutions read its "same" pad from a CPU
`tensor.pad` copy, so every depthwise sat in a CPU island between two NPU
dispatches. The fold pass could not see those pads: the channels-last
conversion leaves a depthwise NCHW and pads its input while still NHWC, so the
chain is `transpose(collapse(pad(x)))`, and the pad-1 targets were all dense.

- `rocket-demote-conv-inputs-to-f16` demotes through that transpose (truncf on
  `x`, where the producer's widen cancels it).
- `rocket-fold-conv-pad` moves a zero pad below the NCHW transpose and marks
  the convolution, for the form a template claims (3x3, pad 1, stride 1/2,
  fused ReLU6 after it); the old "a ReLU6 convolution keeps its pad"
  tie-break now exempts exactly that form.
- `rocket-promote-unclaimed-conv-inputs` rebuilds either chain in f32 for an
  unclaimed convolution.
- The spec gains `#rocket_dynamic_depthwise_pad1_relu6_target` (+ `_s2`), their
  shims and four matchers (demoted / undemoted x stride 1/2).

The survey export pads every convolution symmetrically (the asymmetric
stride-2 pads in the conv-padding note were an older ONNX import's), so all
17 fold. CPU dispatch sites 69 -> 19 (`rocket-pin-unclaimed-dispatches`),
`slow_memcpy` executables 7 -> 0, NPU->NPU edges packed by
`rocket-assign-layout` 19 -> 35. cpu 4-7, 600 MHz, medians of five, three
interleaved passes, 0 NPU timeouts:

    nooff 30.7 / 31.2 / 30.8   dw 30.8 / 31.5 / 31.3   fold 13.5 / 13.9 / 13.2 ms

Output bit-identical to the dw build (f32-oracle max|err| 0.0639, top-5
unchanged). The profile says why the gain is larger than 17 copies: per
inference `queue` submissions 34 -> 18 (each CPU island was a round trip),
host 24.8 -> 8.9 ms (`outside` 9.1 -> 4.0, `compact` 7.1 -> 1.5,
`pack.input` 5.6 -> 1.2), `wait.npu` 7.9 -> 7.2.

Hardware: `iree-rocket-hal/tests/depthwise_pad1_hw.rs` runs all ten distinct
MobileNetV2 depthwise shapes with the CNA padding, bit-exact, plus C12, 16,
136, 152 and 112x112 C144. **Harness trap it hit:** size a depthwise output
from `Shape::padded_out_channels` (granule 32 fp16 channels), not `Cin`. A
cube sized for `Cin` 144 is overrun by the DPU's 160 and the job hangs, at
every `Cin % 32 != 0`, padded or not -- which reads exactly like a hardware
channel limit, and briefly looked like one. `depthwise_7x7_probe_hw.rs` had
the same sizing and only ran multiples of 32; fixed. Gates: lit 53/53 (new
`rocket_fold_depthwise_pad.mlir`, `rocket_fp16_depthwise_pad1_match.mlir`, a
depthwise case in `rocket_demote_through_pad.mlir`), compiled e2e.

What is left on this model: the dense stem's pad (a ReLU6 dense conv keeps its
pad; it would need a dense pad-1 ReLU6 template) and the stem -> depthwise
edge, which still repacks (`pack.input` on the first depthwise, 0.6 ms).
**Both done the same day; see "The stem's pad and ReLU6 fold" above.**

**Depthwise demotion on by default — 2026-11-24. MobileNetV2 fp16 35.3 ->
30.8 ms, tying `--no-offload`.** P7 kept `ROCKET_DEMOTE_DEPTHWISE` off
because the 54-site arm lost; the 2026-09-10 profile pinned that loss on the
quiescence dwell, which the entry below retired. Re-measured on the survey's
`mobilenet_v2` fp16 export, one compiler, cpu 4-7, 600 MHz, medians of five,
three interleaved passes, 0 NPU timeouts:

    nooff 30.8   base(37) 35.3   dw(54) 30.8   dw + ROCKET_QUIESCE_DEPTHWISE=1 49.2 ms

f32-oracle max|err| 0.0639 / 0.0659 / 0.0639 (dw / base / nooff), top-5
identical across all three; dw vs base max|diff| 0.0029. So
`RocketDemoteConvInputsPass` demotes every depthwise by default and
`ROCKET_DEMOTE_DEPTHWISE=0` builds the old arm (7x7 stride-1 still demoted).
Verified by site count: 54 by default, 37 with `=0`, and the default `.vmfb`
is byte-identical to the measured dw arm. Per inference, dw still spends
`outside` 9.8 ms, `compact` 7.1 and `pack.input` 5.7 against `wait.npu` 7.8:
the 17 CPU pad copies in front of each depthwise break the NPU chain on both
sides, so folding that pad (conv padding) is the next lever on this model.
Gates: lit `rocket_demote_large_depthwise.mlir` (both gate settings, 51/51),
compiled e2e (pass).

**The depthwise -> dense quiescence dwell is off by default — 2026-11-24.
ConvNeXt-T fp16 103 -> 93.5 ms.** `DEPTHWISE_TO_DENSE_QUIESCENCE` slept
1 ms between a depthwise completion and the next dense submit, against a
report -- with no recorded rate, and from before C8's fix -- that the dense
job then intermittently wrote only its first 16 channels. Earlier campaigns
had bounded the rate at ~0.15% and kept it.

`depthwise_to_dense_transition_campaign` (iree-rocket-hal/tests/
dpu_mode_multicore_hw.rs) runs three depthwise -> dense pairs with no dwell:
MobileNetV2's original 3x3 s2 pair, and ConvNeXt-T's 7x7 depthwise ->
pwconv1 at stages 1 and 3. Each pair runs two ways: two jobs with the dense
SUBMIT issued the instant the depthwise PREP_BO returns (the depthwise output
copied at that instant, so an early fence would show as an unwritten tail),
and one job whose dense tasks the kernel's IRQ thread starts microseconds
after the depthwise task retires -- tighter than any path the driver takes. A
detector self-check proves an unwritten output fails first. On `orangepi`
(Armbian 7.3.5 rocket + PPU/600 MHz/088 patches), 10000 rounds of each: **60000
transitions, 0 wrong outputs, 0 NPU timeouts.** Then 500 whole ConvNeXt-T fp16
inferences with the dwell off (18 transitions each), **all bit-identical** to
a dwell-on golden. With the earlier ~2020 that is ~71000 transitions, a rule-
of-three bound of ~0.004%.

So the dwell is opt-in (`ROCKET_QUIESCE_DEPTHWISE=1`, which replaces
`ROCKET_QUIESCE_OFF`). ConvNeXt-T fp16 ABAB on cpu 4-7, same `.vmfb`:
104/102/103 -> 93.1/93.5/93.8 ms, 0 timeouts. The fp16 MobileNetV2 depthwise
arm paid the same 17 ms per inference (P7). What stays open is whether a conv
can retire on a PPU bit (agent-docs/open-questions.md 1.1.2); the campaign
shows only that no transition this driver makes exhibits the hazard. Gates:
the campaign (500 rounds by default), compiled e2e 54/54 incl. the `mixed_*`
transition cases.

**ConvNeXt's 7x7 depthwise convolutions on the NPU — 2026-11-24.
ConvNeXt-T fp16 113 -> 103 ms.** The four-model survey left ConvNeXt's 18
depthwise convolutions (all 7x7, stride 1) on the CPU in f32. Two things
held them there: the depthwise demotion was then an experiment gate
(`ROCKET_DEMOTE_DEPTHWISE`; on by default since later that day, see the entry
above), off because MobileNetV2's small 3x3 depthwise
convolutions lose on the NPU; and depthwise admission stopped at 3x3, with
the planner applying the *dense* 7x7 `Cin` ceiling (208) to depthwise too.

`depthwise_7x7_convnext_probe` measured all four ConvNeXt stages (62x62x96,
34x34x192, 20x20x384, 13x13x768) exact against an f32 reference, max|err| 0,
0.21-0.90 ms each -- the dense ceiling is a coefficient-stream limit, and a
depthwise filter streams one 7x7 plane per channel. (Harness trap, caught by
running the same probe at 3x3, which is gated exact: the depthwise packer
takes the filter `[C][kh][kw]`, not HWC; handing it HWC reads as max|err|
1-3 at every kernel size.)

So: the planner exempts 7x7 depthwise from the dense ceiling up to
`DEPTHWISE_7X7_MAX_CHANNELS` (768); admission covers fp16 7x7 stride-1
depthwise to 768; `@match_dynamic_depthwise_conv2d_nchw_7x7` claims it; and
`rocket-demote-conv-inputs-to-f16` demotes a 7x7 stride-1 depthwise
regardless of the gate (`DemoteLargeDepthwise`) -- ~5x a 3x3's work per
dispatch. 3x3 depthwise stays gated, so MobileNetV2 does not change.

ConvNeXt-T: 18 more NPU sites (42 -> 60), nothing refused; 114/112/114 ->
102/102/104 ms ABAB on cpu 4-7, 0 timeouts; f32-oracle max|err| 0.0053 ->
0.0061, top-5 unchanged. With `ROCKET_QUIESCE_OFF=1` it is 94 ms: the
depthwise -> dense quiescence dwell costs ConvNeXt ~9 ms (every block
alternates the two), and is the next lever there. Gates: board
`depthwise_7x7_convnext_probe` (all four stages exact), lit
`rocket_demote_large_depthwise.mlir` (51/51), compiled e2e
`fp16_depthwise_7x7` (54/54), admission unit tests.

**Grouped convolutions run as per-channel-slice tasks — 2026-11-24.
ResNeXt50 fp16 102 -> 57 ms, bit-identical.** The block-diagonal rewrite
(entry below) made ResNeXt's grouped convolutions offloadable at G x the
multiply-adds and filter bytes: ~51 ms of NPU per inference, half of it
stage 4, and a 138 MB `.vmfb`. A grouped convolution is independent dense
convolutions over channel slices, and in NC1HWC2 a slice of whole atoms is a
contiguous run of surfaces whose stride depends only on the pixel count --
so slice `s` is the ordinary dense plan for its `Cs -> Fs` channels with its
input and output bases moved `s * Cs` / `s * Fs` channels' worth of surfaces
into the full cubes, and every slice's tasks go in one job.

`grouped_conv_probe_hw.rs` measured it first: bit-identical to the
block-diagonal convolution at every ResNeXt stage and slicing, and 0.29-0.49
ms against 1.35-14.95 ms per conv (stage 4's 14x14 stride-2 site 34x). 32-64
channel slices were fastest everywhere; 16-channel ones paid ~2x per slice.

- **rocket-core `grouped`**: `GroupedConv` -- validation (fp16, dense, whole
  input atoms and an unpadded output granule per slice), the slice policy
  (32-channel slices, 64 at >= 512 channels), surface/bias/weight offsets,
  the slice-by-slice packer -- and `detect_block_diagonal_groups`. The
  compile-time packer and the driver both read it, so the stream and the
  programs cannot disagree.
- **plan-FFI ABI 6**: `rocket_detect_block_diagonal_groups`,
  `rocket_pack_grouped_conv_weights`.
- **Schema**: `Conv2DDef.groups` (default 1, compatible append; > 1 requires
  `weights_packed`), serialized by `RocketTarget.cpp`.
- **`rocket-pack-weights`**: a block-diagonal fp16 constant filter is packed
  per slice and the dispatch moves to an `_packed_g<G>` clone carrying
  `groups`; a grouping the lowering refuses falls back to the dense packing.
  Detection is always safe: a filter zero off its blocks computes the same
  thing grouped.
- **Driver**: `groups` > 1 plans the slice shape once and relocates its tile
  programs per slice (input/output surfaces, weight chunk, bias channels);
  no fan-out for grouped dispatches. Refuses a grouped executable it cannot
  slice rather than running it dense.

ResNeXt50 fp16: 16 grouped dispatches, packed weights 138 -> 55 MB (`.vmfb`
55 MB), output **bit-identical** to the block-diagonal build;
102/102/103 -> 59.6/56.8/56.8 ms ABAB on cpu 4-7, 0 timeouts; f32-oracle
max|err| 0.031 unchanged. Across both changes ResNeXt50 is 189 -> 57 ms.
Gates: board `grouped_conv_matches_block_diagonal` (rocket-core's own
slicing and packing at every stage, stride 1 and 2, plus 8 groups of 8:
bit-identical), lit `rocket_pack_weights.mlir` (+grouped case; 50/50),
compiled e2e `fp16_grouped_conv` now required to dispatch through
`_packed_g8` (53/53), unit tests in rocket-core, plan-FFI and the driver
(+decode of `groups`).

**Grouped convolutions run as block-diagonal dense ones — 2026-11-24.
ResNeXt50 fp16 189 -> 103 ms.** ResNeXt's sixteen 3x3 convolutions have 32
groups (4-32 channels each) and import as `linalg.conv_2d_ngchw_gfchw`, which
nothing converted or claimed: they ran on the CPU in f32 (~125 ms of
`outside` per inference against ResNet50's ~6.5) and broke every chain
around them (3 NPU->NPU edges against ResNet50's 35).

`rocket-block-diagonal-grouped-conv` rewrites one into the dense
`conv_2d_nchw_fchw` it equals, with the filter zero off the diagonal blocks,
before the channels-last conversion -- so the importer's expand/collapse
cancel and the pad, bias and ReLU reach the dense op as a dense model's do,
and every later pass applies unchanged. It costs G x the MACs and filter
bytes. Three guards, each learned the hard way:

- **The filter is folded to a constant in the pass** (through the reshapes
  and the `extf` an fp16 import puts in front of it). Left as a constant
  expression, IREE's const-expr hoisting will not lift a value that grows
  32-fold, and the expansion ran on the CPU every inference (the `.vmfb`
  stayed 50 MB with `elementwise_broadcast_9x32x...` dispatches). Raising
  `--iree-opt-const-expr-max-size-increase-threshold` also works but is
  global and would hoist every bias broadcast. A non-constant filter is
  declined.
- **Only inside the fp16 dense envelope** (1x1/3x3, stride <= 2, `Cin` 1152
  at 3x3): an unclaimed block-diagonal conv would run on the CPU at G x.
- **Offload builds only**: the pass takes `offload`, true in the spec;
  `rocket-compiler --no-offload` flips it (`spec::neutralize`), so the CPU
  baseline keeps the true grouped convolution.

ResNeXt50 fp16: all 16 convs accepted on the NPU, 35 packed NPU edges, CPU
dispatch sites 34 -> 21, `.vmfb` 50 -> 138 MB (the dense filters, packed at
compile time); 189/190/188 -> 103/103/103 ms ABAB on cpu 4-7, 0 timeouts;
max|err| vs the f32 oracle 0.031 (unchanged), argmax equal. Per inference
the block-diagonal convs cost ~51 ms of NPU, **half of it stage 4** (1024
channels: 14.8 ms for the stride-2 site, ~5 ms each at 7x7) -- the inflation
and ~19 MB filters bite there. A true grouped conv in the HAL (one job, a
task per channel slice; groups of >= 16 channels need no inflation at all)
is the follow-up for stages 3-4. Gates: lit
`rocket_block_diagonal_grouped_conv.mlir` (exact block values, the extf
fold, `offload=false`, three declines; 50/50), compiled e2e
`fp16_grouped_conv` (8 groups of 8, max|err| 0.0011; 53/53), `rocket-compiler`
spec tests (the shipped no-offload spec turns the pass off).

**fp16 stem on the NPU by space-to-depth, chained into its pool —
2026-11-24. ResNet50-224 fp16 55.3 -> 52.3 ms.** The direct fp16 7x7
stride-2 stem loses on the NPU (entry below: ~3.4 ms at `Cin` 3 on the CNA's
dense image path). Stride 2 over an image is stride 1 over the image folded
2x2 into channels, so `rocket-space-to-depth-stem` rewrites a float 7x7 s2
convolution over <= 4 channels into a 4x4 s1 convolution over 4x the
channels (the 8x8-padded kernel regrouped, `w'[a, b, (dy, dx, c)] = w[2a+dy,
2b+dx, c]`), which the CNA reads as feature surfaces: 1.5 ms against 4.0 ms
per dispatch, exact under every pattern at `Cout` 32/64/128
(`stem_space_to_depth_4x4_matches_oracle`). fp16 admission for 4x4 s1 at
`Cin` <= 16 / `Cout` <= 128, 4x4 twins of the stride-1 plain and ReLU
matchers, and 4x4 s1 added to `RocketFuseConvRelu6Pass`'s fusable set so the
stem's bias and ReLU go to the BS/BN stages.

**That alone measured flat** (55.1 -> 55.5 ms): the CPU stem it replaces is
only ~1.5-2 ms, and the stem's output was compacted to dense and repacked
for the max pool (~0.9 + ~1.0 ms) because a CPU -inf `tensor.pad` sat
between them. So the fp16 pool's pad moved to the PPU as the int8 one did
(the fp16 max fill is inert, `fp16_max_pad_fill_probe`):
`rocket-fold-conv-pad` marks an f32 max pool over a symmetric -inf pad,
direct or through the rank-5 channels-last collapse, and rewrites the
importer's `pooling_nchw_max(transpose(...))` over such a pad into the NHWC
pool plus a transpose back (which cancels against the next conv's);
`@match_pooling_nhwc_max_s2_pad1` claims pad and pool into
`#rocket_pooling_max_pad1_target_s2`. Stem -> pool now chains: ResNet50 34 ->
35 packed NPU edges, CPU dispatch sites 24 -> 21.

ABAB on cpu 4-7, 0 timeouts: ResNet50-224 fp16 55.3/55.2/55.3 ->
52.1/52.4/52.3 ms; ResNeXt50 ~194 -> ~190 ms (noisier). Both match the f32
oracle (ResNeXt's top-5 is the same near-tie reorder its base build has);
vs the base build max|d| 0.006. Gates: lit `rocket_space_to_depth_stem.mlir`
and `rocket_fp16_max_pool_pad.mlir` (49/49), compiled e2e
`fp16_stem_space_to_depth` (NCHW stem -> padded pool, max|err| 0.0015; 52/52),
pooling e2e 20/20, `padded_max_pooling_matches_oracle` +fp16 112x112x64 pad 1.

**fp16 7x7 stride-2 stem stays on the CPU, re-measured at 600 MHz —
2026-11-24.** The 2026-11-24 survey found the fp16 stem refused in ResNeXt50
and ResNet50 ("no fp16 dense 7x7 stride-2"). Correctness was never the
question -- `stem_7x7_stride2_matches_oracle` has gated fp16 exact all along
-- and the refusal was a 200 MHz measurement with "revisit at 600 MHz"
attached. Revisited: with fp16 admission plus 7x7 twins of the plain,
ReLU and demoted-ReLU stride-2 matchers, the stem is claimed in both models
(ResNet50 then has every conv on the NPU), and both get slower -- ResNet50-224
fp16 55.2/55.5/55.3 -> 57.2/57.4/57.3 ms, ResNeXt50 191/192/192 ->
193/203/194 ms (ABAB, cpu 4-7, oracle-correct, 0 timeouts). `ROCKET_PROFILE`:
the stem is ~3.4 ms of NPU time and ~0.9 ms of compaction per inference; at
`Cin` 3 the CNA runs its dense image path and most of the array idles.
Reverted; the measurement lives in `admission.rs`'s comment. The lever was a
space-to-depth rewrite -- done, see the entry above.

**Patchify convolutions run as matmuls — 2026-11-24. vit_b_16 254 -> 202
ms, ConvNeXt-T 170 -> 112 ms, BLIP 951 -> 825 ms.** A convolution whose
stride equals its kernel tiles the image without overlap: ViT/BLIP's 16x16
s16 patch embedding, ConvNeXt's 4x4 s4 stem and its three 2x2 s2
downsamples. The planner refused every one as a convolution (kernel above
11; even kernels have capture backing only at stride 1), and the
2026-11-24 survey found them on the CPU in all three models. None needs a
convolution engine: `out[oh, ow, f]` reads its own `kh x kw x C` patch, so
it is a `[N*OH*OW, kh*kw*C] x [kh*kw*C, F]` matmul after a space-to-depth
transpose of the input (HWCF filters need no movement).

`rocket-patchify-conv-to-matmul` (`RocketPatchifyConvPass.cpp`) does that
rewrite on `linalg.conv_2d_nhwc_hwcf` with stride == kernel > 1x1, unit
dilation and static shapes, cropping the rows/columns a floor-mode
convolution never reads; it runs before record/demote/plan, so the matmul
is planned and claimed like any other (and gets the row-major input and
output). Placement: vit_b_16 49 -> 50 NPU sites, ConvNeXt 38 -> 42, BLIP
169 -> 170; no patchify refusal is left. ABAB on cpu 4-7, 0 timeouts:
254/253 -> 203/201 ms, 169/172 -> 113/112 ms, 952/950 -> 826/823 ms. All
three match the f32 oracle on argmax and top-5 (max|err| 0.0037, 0.0053,
0.029). **The win is ~10x what an isolated CPU benchmark of BLIP's patch
conv predicted (14 ms vs 126 ms)** -- in the model the conv is f32 x f16 and
fused with the channels-last transpose; measure in-model, not the op alone.
Gates: lit `rocket_patchify_conv.mlir` (rewrite, remainder crop, and the
overlapping/dilated/1x1 declines), compiled e2e `fp16_patchify_conv` (patch
embedding and odd-extent downsample, max|err| 0.0014), e2e 51/51, lit
47/47.

**Row-major matmul input: the CNA reads `[M, K]` in place — 2026-11-24.
BLIP fp16 ~970 -> ~947 ms, bit-identical.** The mirror of the row-major
output below. With the width-1 lowering a CNA line is one input row, so a
row-major input needs `line_stride = K * 2 / 16` atoms, `surf_stride = 0` and
`CNA_CONV_CON1.group_line_off` set (every write of it) -- the planner's
horizontal-tile rule `surface_pitch - input_width` at a one-atom surface and
a one-pixel line (`matmul_dense_input_probe`). The packed rule transcribed
(grouped fetch, `line = 4 * Kc`, `surf = 1 - 4 * Kc`) and two other
encodings hang the NPU; two more compute garbage. `K` must be whole atoms
(the CNA reads `datain_channel`, `K` rounded to 8); exact at K 32, 40, 88
(the fp16 coefficient bump), 768 and 3072, M 1 to 577
(`row_major_matmul_input_matches_cube`).

The driver uses it on every row-major plan whose input is not chained:
"packing" becomes one contiguous copy into scratch (the existing `Dense`
packing layout). `ROCKET_MATMUL_INPUT=packed` forces the NC1HWC2 packing.
It costs 1-8% NPU time per matmul (577x768x768: 1.37 -> 1.48 ms). BLIP per
inference: pack.input ~59 -> ~29 ms (the copy runs at 3.4 GB/s), NPU
~271 -> ~287 ms; 972/966/973 -> 949/945/948 ms ABAB on cpu 4-7, 0 timeouts,
output bit-identical; compiled e2e 49/49. **Left on the table:** the copy
itself -- reading the IREE binding directly (`stage_direct`) would drop it,
but every input handle gets a whole-BO `FINI_BO` before submit, so its cost
depends on how large IREE's transient BO is; unmeasured.

**Row-major matmul output: the DPU writes `[M, N]` itself — 2026-11-24.
BLIP fp16 1300 -> 968 ms, bit-identical.** BLIP's re-survey showed matmul
compaction (NC1HWC2 -> the dense IREE buffer) costing ~309 ms per inference,
as much as the NPU's own ~330 ms, and none of it avoidable by chaining: every
BLIP matmul feeds a CPU LayerNorm, GELU, softmax or add (0 NPU->NPU edges).

The DPU has no destination line stride, but `DPU_DATA_CUBE_NOTCH_ADDR` skips
atoms at the end of every output line. Lower the matmul as a width-1,
height-`M` 1x1 convolution (every line is one row), set the surface stride to
one atom, the notch to `N * 2 / 16 - 1` and `DPU_SURFACE_ADD` to 2, and
channel group `c1` of row `m` lands at byte `m * N * 2 + c1 * 16`: row-major.
`matmul_dense_output_probe_hw.rs` measured it: bit-identical to the width-`M`
lowering on all seven BLIP shapes, never slower on the NPU, and faster at
wide K (577x3072x768: 28 tasks/12.5 ms -> 19 tasks/8.9 ms). `SURFACE_ADD` 0,
1, 4 and the planner's whole-image value all misplace channel groups.
**Padded output channels must be empty:** the DPU writes every programmed
channel, so at N 8 (padded to 16) the last pad atom lands past `[M, N]` and
at N 24 each row's pad atom overwrites the next row.

`rocket_core::fc::Plan::try_new_row_major_output` (fp16, K >= 32, no padded
channels, notch <= 8191) and the HAL's `place_row_major_output` implement it;
the driver's matmul arm uses it whenever the compiler declares no packed
reader (`packed_readers == 0`), and compaction becomes a row copy (fanned-out
tiles copy their own rows). A result with packed readers keeps the cube.
`ROCKET_MATMUL_OUTPUT=cube` forces the old path for A/B. BLIP per inference:
compact ~309 -> ~30 ms, NPU ~330 -> ~269 ms; 1297/1301/1301 -> 966/970/968 ms
ABAB on cpu 4-7, output bit-identical, 0 timeouts. Gates:
`row_major_matmul_output_matches_cube` (six shapes incl. M 1, odd M,
multi-tile, nothing written past `[M, N]`), compiled e2e 49/49.

**Padded max and min: the PPU ignores the fill at both precisions —
2026-11-24.** The int8 max probe generalized to `pad_fill_probe` and run four
ways: int8 max (13 encodings), int8 min (10, incl. 0, -5 at 8/16/35 bits and
the 35-bit maximum), fp16 max and fp16 min (6 each: +/-inf, +/-1.0, 0,
+/-65504). Every candidate gives the clamp-to-image answer in every border
window, under a worst-case constant input and under `input_at`. The
fp16 max run was meant as the positive control (the vendor programs -inf
there) and was inert too, so `avg_pad_fill_control_probe` is the real one: an
average must add the fill into its sum, and an int8 fill of +9 moves the
3- and 5-padded-tap windows to exactly 3 and 5. The field is live; max and
min ignore it. (Incidentally, the average reads an int8 fill as an unsigned
byte that wraps rather than saturates, fp16 fills are not fp16 bits, and at
pad 2 only windows with two image rows take it -- irrelevant while averages
program 0.)

So `PoolingMethod::pad_fill_value` is now infallible -- each format's
identity (min `0x7C00`/`0x7F`), programmed for register dumps, not for
correctness -- `required_pad_fill` and the driver's padded-pool refusal are
gone, and pad < kernel (`PoolingShape::validate`) is the only rule a padded
pool needs. `min_pooling_matches_oracle` gains padded fp16/int8 cases (3x3 s2
pad 1 at 32x32 and the 112x112x64 stem shape, plus leading-pad), all exact;
the compiled pooling gate (`tools/e2e_pooling_regression.py`) passes, min and
max at atol 0, 0 timeouts. No padded min target exists: no model pads a min
pool.

**Padded int8 max pool: the fill is inert (S3) — 2026-11-24. ResNet50-224
int8 20.8 -> 20.2 ms, bit-identical.** `PoolingMethod::pad_fill_value` had
no answer for (Max, Int8), so the stem pool's padding stayed a CPU
`tensor.pad`. `int8_max_pad_fill_probe` (`pooling_oracle_hw.rs`) measured it:
thirteen encodings of the 35-bit `PPU_PADDING_VALUE` (0, +5, +127, 0x80, -5 at
8/16/32/35 bits, -128 at 35 bits, fp16 -inf, 0x8000, 0x80000000, the 35-bit
minimum) all give the clamp-to-image answer in every border window, under a
constant -128 input and under `input_at`, whose corner windows hold a single
-8 a fill of 0 or +127 would beat. **The int8 PPU max never lets a padded tap
win.** The HAL now programs 0x80 (the identity at the format's width).

Second finding: **pad >= kernel hangs the PPU** (3x3 pad 3: 13 of 13
dispatches killed by the watchdog; pad 2 exact). `PoolingShape::validate`
now refuses it on every axis, at every method and precision.

Compiler: `rocket-fold-conv-pad` also marks an int8 `pooling_nhwc_max` that
reads a symmetric -128 pad below the kernel (a -128 pad never wins a max
either, so the two agree exactly), and `@match_pooling_nhwc_max_s2_i8_pad1`
claims the pad and the pool together into
`#rocket_pooling_max_int8_pad1_target_s2`. A pad no target bakes (pad 2)
keeps the CPU pad and the unpadded matcher. ResNet50 (relu-fused, int8 skip):
CPU dispatch executables 6 -> 5, NPU edges 82/82 packed, 20.7/20.9/20.9 ->
20.1/20.6/20.0 ms ABAB on cpu 4-7, 0 timeouts, output bit-identical. Gates:
`padded_max_pooling_matches_oracle` gains the int8 stem shape (112x112x64 3x3
s2 pad 1) and an int8 leading-pad case, both exact; compiled e2e passes
(`int8_max_pool_stem` now on the pad1 executable, 0 mismatches at atol 0);
lit `rocket_int8_max_pool.mlir` gains `@pad2_stays_on_the_cpu`. (Min: see
the entry above.)

**ResNet's int8 stem on the requantized path (S3) — 2026-11-24. ResNet50-224
int8 24.6 -> 21.2 ms.** The stem (7x7 stride 2, `Cin` 3 -> 64) ran on the
int8 accumulator: the NPU wrote a 3.2 MB `i32` cube, the driver compacted it
(~2.8 ms per inference), and a CPU pass requantized it. The requantized 7x7
stride-2 target and matcher already existed (and the shape is gated at
requantized int8 by `stem_7x7_stride2_matches_oracle`); the stem never reached
them because `rocket-fuse-int8-requant-epilogue` required the zero-point
correction `acc - x_zp * sum_k(w)`, and the stem has none. Its input zero
point is 0 in the signed encoding (`ui8` 128, what an image input calibrated
on [-1, 1] gets), so `quantized-conv-to-conv` emits the convolution straight
into the dequantization. The pass now takes that form: no correction, the
bias (or zeros) as the folded bias.

ResNet50 (relu-fused, int8 skip, shared max-pool quantization): the stem's
CPU requantization gone, CPU dispatch executables 7 -> 6; 24.6/24.6 -> 21.3/
21.0 ms ABAB on cpu 4-7, 0 timeouts. Against its own `--no-offload` build
max|d| **0.20** (was 0.25), same top-5 in the same order -- the old 0.25 was
partly the stem's own requantization. The output differs from the previous
NPU build by the requantizer's tie rule (the NPU rounds ties away from zero).
MobileNetV2 int8 is bit-identical to the previous compiler's build. Compiled e2e 50/50; e2e `requant_int8_stem_zero_zp` (the
pre-fusion form, 802816 elements) 0 mismatches at atol 1; lit case
`@zero_input_zero_point_stem`. What is left between stem and pool is the int8
pad, which a padded int8 max pool needs a measured fill to take (since taken;
see the entry above).

**int8 max pool on the NPU (S3) — 2026-11-24. ResNet50-224 int8 26.7 ->
24.3 ms, bit-identical.** QOperator quantization leaves MaxPool in float, so
the stem's pool ran as: requantize to `ui8`, dequantize to f32, pad with
-inf, transpose and narrow to fp16, an fp16 NPU pool, then quantize f16 ->
`ui8` on the CPU -- four full-tensor CPU passes around a 0.6 ms pool.

- `tools/quantize_onnx_int8.py` now gives each MaxPool's QuantizeLinear its
  DequantizeLinear's own scale and zero point (ONNX Runtime's QDQ quantizer
  does the same). Every value a max pool outputs is already on its input's
  grid, so this only removes a rounding; on this model the calibrated scales
  were already equal (max|d| 0.0 in onnxruntime).
- `rocket-fuse-int8-max-pool` (in `RocketFuseInt8QdqPass.cpp`, which now holds
  both QDQ rewrites) turns `Q(max_pool(pad(DQ(x), -inf)))` with shared
  parameters into an int8 NHWC max pool on the codes, padded with -128. Exact:
  max commutes with a monotone dequantization, `Q(DQ(c)) == c`, and the -inf
  pad never wins because every window holds a real element (the pass checks
  pad < kernel). `@match_pooling_nhwc_max_s2_i8` claims it into
  `#rocket_pooling_max_int8_target_s2`; the pad stays a CPU `tensor.pad`
  because padded int8 max still has no measured fill.
- `rocket-fold-neutral-init` learned the integer neutrals (`addi` 0, `maxsi`
  the minimum, `minsi` the maximum), so the int8 shim's init fold disappears
  and the pool's two conv readers chain.

Hardware: `max_pooling_matches_oracle` gains ResNet's 114x114x64 3x3 stride 2
at int8, exact. ResNet50 (relu-fused, int8 skip): 81 NPU->NPU edges, all
packed (was 79; the pool feeds both stage-1 convs in place), CPU dispatch
executables 10 -> 7; output bit-identical to the fp16-pool build (whose pool
was already exact here), deterministic, 0 timeouts; 27.1/26.2 -> 24.2/24.4 ms
ABAB on cpu 4-7. e2e `int8_max_pool_stem` exact at atol 0; lit
`rocket_int8_max_pool.mlir`.

**int8 residual add on the NPU, with an int8 skip (S2) — 2026-11-24.
ResNet50-224 int8 50.6 -> 27.5 ms (1.84x), now faster than its fp16 build
(42.5 ms). Lossy by construction, and opt-in in the model.** After the conv
chaining every remaining int8 CPU cost was the residual tail
`relu(dequant(conv3) + skip)` with the skip an f32 tensor, read and rewritten
whole every block.

- **The model change.** `tools/quantize_onnx_int8.py --quantize-residual-skip`
  (off by default) points each Add's float skip at `DequantizeLinear` of the
  QuantizeLinear the skip already feeds, so both operands are int8 -- the
  form a fully quantized ResNet deploys. 12 of ResNet50's 16 Adds change (the
  four downsample blocks already were). onnxruntime: max|d| 0.22 on the
  logits against the model without it, same top-5 (synthetic calibration, so
  this is the only accuracy statement available).
- **The hardware, measured.** `build_add_regcmd`'s int8 branch had never run,
  and its capture-inferred encoding saturated nearly every element. Fitting
  the applied gains from the readback (`tests/ew_int8_add_hw.rs`) gave the
  real arithmetic: both operands go into a common unit with 2^14 of headroom,
  each scaled relative to the *larger* of the two scales -- the primary
  through `BS_MUL_CFG.bs_mul_operand` (the capture constant `0x4000` is that
  gain when the primary carries the larger scale), the second through
  `EW_CVT` -- and `OUT_CVT` divides the 2^14 back out. Fixing only the 2^14
  overflowed the second gain once `sb > 2 * sa`. `EwInt8Quant` encodes it;
  the gate is 0 wrong over 11 configurations (scale ratios 0.08..12, distinct
  zero points, ReLU on and off, ResNet50's three residual geometries up to
  802816 elements), every off-by-one at a real-valued tie.
- **Wire.** `ElementwiseBinaryDef` gains `precision`, `relu` and
  `runtime_quantization:[ElementwiseQuantParam]` (six push constants),
  appended compatibly (`docs/compatibility.md`).
- **Compiler.** `rocket-fuse-int8-residual-add` rewrites
  `Q(relu(DQ(a) + DQ(b)))` on the importer's NCHW `ui8` tensors into one
  signed NHWC generic with every scale, zero point and bound as an operand,
  wrapped in shifts and transposes that cancel against the convolutions' own;
  `@match_elementwise_add_int8_relu` claims it into
  `#rocket_elementwise_add_int8_relu_target`. A build that declines it (or
  `--no-offload`) computes the same arithmetic on the CPU.

ResNet50 (relu-fused, int8 skip): 15 of 16 residual adds on the NPU (the last
feeds the float average pool), **79 NPU->NPU edges, every one packed** (was
32), CPU dispatch executables 28 -> 10. Against its own `--no-offload` build:
max|d| 0.25 (the f16 stem's, as before), same top-5 set; deterministic, 0 NPU
timeouts. 50.4/50.8 -> 27.0/27.9 ms, ABAB on cpu 4-7 at 600 MHz.

Gates: compiled e2e 48/48 (new `int8_residual_add_relu`, whose second scale
is 4.5x the first -- the case the half-fixed encoding overflowed), lit 45/45
(new `rocket_int8_residual_add.mlir`), `ew_int8_add_hw` plus the fp16
`ew_binary_hw`/`conv_with_add_hw`/`conv_residual_add_hw` on the board, driver
decode tests for the int8 wire. MobileNetV2 int8, ResNet50-224 fp16 and int8
and the chained int8 build are bit-identical on the new runtime. One trap
cost a gate run: the fixture's first version returned `ui8` values in an i8
tensor, and a rounding tie at 127.5 (127 against 128) reads as an error of
255 there. It now returns the signed shift every consumer applies.

**Requantized int8 1x1 `Cin` 1344 -> 2048 (S3) — 2026-11-24. ResNet50-224
int8 chains all 32 conv -> conv edges; worth ~0.5 ms.** The last two
unchained edges (below) were layer4's 7x7 `Cin` 2048 -> 512 bottleneck
inputs, the model's last convolutions on the int8 accumulator, each with a
CPU requantization. `int8_requant_cin2048_matches_oracle` is exact at 7x7
`Cin` 1792 and 2048 -> 512 under `Counting` and `SelectorsAffine`, and the
admission ceiling went to 2048. The model, the relu-fused ResNet50, is
**bit-identical** to the build before (no accumulator tie landed on the
logits path), 32 of 32 edges packed, no accumulator executable left, CPU
dispatch executables 30 -> 28. Time is within noise: 50.9-52.8 against
51.4-52.0 ms, ABAB on cpu 4-7 -- the stage-4 tensors are 7x7, so there was
little to remove. Compiled e2e `requant_int8_1x1_cin2048`; the lit boundary
case moved to `Cin` 2064.

**int8 conv -> conv chaining (S2) — 2026-11-23. ResNet50-224 int8 had no
NPU->NPU edge at all; now 30 of 32 conv->conv edges chain, 64.8 -> ~52 ms.**
`rocket-assign-layout` declared `0 NPU->NPU edge(s) packed` on the int8
build, and the reason was not the driver. Two things sat on every edge:

- **Our quantizer left ReLU in float.** `tools/quantize_onnx_int8.py`
  quantized only `Conv`, so each edge was QLinearConv -> DequantizeLinear ->
  Relu -> QuantizeLinear -> QLinearConv: a CPU dequantize + ReLU + requantize
  to the ReLU's own scale (33 dispatches on ResNet50). That is two roundings,
  so no compiler fusion of it could be exact. Quantizing `Relu` as well (now
  the default) is ORT's own Conv+ReLU fold: the ReLU is removed and the conv
  takes its output scale with zero point 0. It changes the model, so compare
  against that model's own `--no-offload` arm: max|d| 0.26 on the logits (the
  f16 stem's, as before), same top-5. Alone: 16 edges (conv2 -> conv3),
  64.8 -> 57.6 ms.
- **Every 3x3's pad was three CPU dispatches.** A QLinearConv's "same"
  padding is an NCHW `tensor.pad` filled with the input zero point, and
  `rocket-transpose-quantized-conv-to-nhwc` put its transpose between that pad
  and the conv, so IREE emitted transpose -> `slow_memcpy` -> transpose in
  front of each one, and `rocket-fold-conv-pad` (zero fills only) could not
  see it. The pass now transposes the pad's *source* and pads in NHWC; the
  fold marks an i8 pad filled with exactly -128 (the signed encoding of a ui8
  zero point of 0, every ReLU output's) on a dense 3x3 pad-1 conv that feeds
  the requantization epilogue; and `#rocket_dynamic_int8_requant_pad1{,_s2}_target`
  bake `input_zero_point = -128`, which the driver already programs into
  `CNA_PAD_CON1.pad_value` (the encoding Mesa and rocket-userspace use,
  `(zp_u8 & 0xff) - 0x80`). No wire or driver change. 30 edges, CPU
  dispatch executables 58 -> 30.

The relu-fused ResNet50 with the CNA padding is **bit-identical** to the same
model with the pad on the CPU, which is the check that the fill is right; e2e
`requant_int8_3x3_pad1`, `_pad1_s2` and `requant_int8_1x1_then_pad1` are 0
mismatches at atol 1. Medians of 15 on cpu 4-7, 600 MHz, 0 NPU timeouts:
main 64.8-67.4 ms, ReLU fold alone 57.2-57.8, both 51.3-54.1; the CPU arm of
the same model is 1068 ms. The two edges left dense are in stage 4, where
conv1 (1x1 `Cin` 2048 -> 512) is still on the int8 accumulator with a CPU
requantization. Lit `rocket_int8_requant_pad1.mlir`; full compiled e2e
gate 46/46.

The padding on its own is worth little: the old model (ReLU in float) built
with this compiler takes the pad1 targets on all 16 3x3s too -- its pads are
also -128-filled -- and is bit-identical to main at 63.5-65.1 vs 64.9-65.1 ms.
Three CPU dispatches per 3x3 cost about 1 ms; what pays is the edge they were
blocking, 57.6 -> ~52 ms once the ReLU fold leaves nothing else on it.

**P9 (S2) — 2026-11-23. Every IREE transient was a fresh GEM object,
created and freed on every inference; reusing them makes ResNet50-224 int8
1.46x faster and MobileNetV2 fp16 1.63x.** Found from a C17 diagnostic: growing
every `allocate_buffer` GEM object by >= 4 KiB took ResNet50 int8 from ~94 to
~78 ms, bit-identically. That was a leak, not a fast path. `buffer::destroy`
munmapped `base.allocation_size` (IREE's size), so the slack's tail page stayed
mapped, the VMA held the GEM object, and no IREE buffer was ever freed. Slack
plus a munmap of the true length measured 94.6 ms, and under `ROCKET_PROFILE`
the leaking arm died in `CREATE_BO` with `ENOSPC`. (The C17 staging decision,
which the slack also flips for the stem input, was ruled out with an arm that
kept `mapped_bytes` unslacked: the same 77.5 ms.)

- **What the leak skipped.** ResNet50 int8 makes ~85 `queue_alloca`s per
  inference (~20 MB). A trace over 30 inferences: `CREATE_BO` 14.6 ms,
  `GEM_CLOSE` 18 ms (~0.78 us per KiB: 2.4 ms for a 3.2 MB tensor) and
  `munmap` 2 ms per inference, plus a first-touch fault per page. In the
  profile it is all `outside` (1.08 -> 0.76 ms per gap); `execute`,
  `wait.npu` and `compact` did not move. `replace_device_allocator` is a stub
  and `queue_alloca` calls the device allocator directly, so IREE's
  `--device_allocator=caching` could not reach it.
- **Fix.** `rocket-hal-driver/src/buffer_cache.rs`: a free list per allocator,
  keyed on the exact page-rounded size (no size classes: `fini_bo` walks every
  page an IREE buffer has, and those are synced far more often than scratch).
  `buffer::destroy` returns the GEM object to it. A buffer that outlives its
  allocator finds the cache closed and frees itself, now by the mapping's real
  length. Nothing a buffer held in a previous life is visible: IREE promises
  no zero fill, `weight_cache::forget` still runs in `destroy`, constant-sync
  state lives on the new `RocketBuffer`, and every job's output is
  `prep_bo`-synced after the job. `ROCKET_BUFFER_CACHE=0` restores
  allocate-and-free, `ROCKET_BUFFER_CACHE_MB` sets the budget (default 256),
  and `ROCKET_PROFILE` reports `buffer cache: N reused, M allocated`.
- **Checked.** All seven board models are bit-identical to their C17
  references on three back-to-back invocations in one process (a wrapper
  module that imports `module.main_graph` and calls it three times; one
  `iree-run-module` call reuses only 7 buffers), at one NPU context and at
  three, with 0 timeouts. Rocket CTS identical both ways: the same 8
  pre-existing queue failures (all 8 fixed since
  [#112](https://github.com/boydjohnson/iree-rocket/pull/112): queue is 41
  passed, 5 skipped, 0 failed). The `iree-rocket-hal` gate does not link the
  HAL driver, so it cannot see this change and was not re-run.
- **Measured.** 600 MHz, medians of 15 repetitions, ABBA (off on on off):

| model | cpu 4-7 off -> on (ms) | cpu 0-7 off -> on (ms) |
|---|---|---|
| ResNet50 int8 (stem) | 96.8 -> 64.8 | 84.6 -> 61.0 |
| ResNet50 int8 (pre-stem) | 179 -> 146 | 170.5 -> 160.5 |
| ResNet50 fp16 | 46.4 -> 42.5 | 49.6 -> 46.3 |
| ResNet50 fp16 (stem) | 46.9 -> 41.7 | 48.5 -> 45.7 |
| MobileNetV2 fp16 | 58.5 -> 36.0 | 53.1 -> 40.5 |
| MobileNetV2 int8 | 56.0 -> 41.1 | 52.8 -> 44.2 |
| Wide ResNet50-2 fp16 | 121 -> 107 | 116 -> 108.5 |

`run_after_wait` still spawns a thread per `queue_dealloca` (P8, "284 threads
per inference"); the free now costs a mutex on that thread instead of a
`GEM_CLOSE`.

**C17 (S1) — 2026-11-23. The dense (ARGB, `Cin <= 4`) feature DMA reads past
the end of its input; when the page there is unmapped the job hangs, and on
Armbian's stock reset path that can corrupt kernel memory.** Found validating
the 600 MHz clock patch: ResNet50-224 int8 with the 7x7 stem (the entry
below) hit the watchdog on its stem in 6 of 8 benchmark processes, at 200
and 600 MHz alike, while every single `iree-run-module` run was clean and
bit-identical. Once a process hit it, every later stem in that process
timed out. The 200 MHz session that admitted the stem had the same bursts
in its kernel log; nobody had checked.

- **Mechanism.** A dense tile fetches `CNA_CBUF_CON1.data_entries` pixels as
  one contiguous run from its feature address, and `data_entries` is
  `cbuf_input_width(in_cols) * in_rows`: the row rounded up to the CBUF's
  channel-atom width (230 -> 240 at int8). The last tile therefore reads
  `(240 - 230) * 69` pixels past its own rows, 2070 bytes, and past the end
  of the tensor. The driver hands a dense input to the hardware straight
  out of IREE's buffer (`stage_direct`), and IREE sizes that buffer exactly.
  Whether the next page is mapped depends on where the allocator put it,
  which is why the scratch pool decided it: `ROCKET_SCRATCH_POOL=0` was
  clean (0 of 12 processes), zero-filling reused buffers did nothing,
  a 1024-deep reuse quarantine did nothing, and the stem's program differed
  between hanging and clean iterations only in `CNA_FEATURE_DATA_ADDR` (and
  an unread `BS_BASE_ADDR`; `BRDMA` is off).
- **Measured, not inferred.** With the input moved to the top of the IOVA
  space (`stem_int8_loop_probe`, `ROCKET_STEM_TAIL`, behind
  `hardware-characterization`), the stem hangs 5 of 5 with 20 mapped bytes
  after the tensor and never with 4116. Bisected to 64 bytes at five shapes
  (7x7 at 230x230, 230x226, 230x232, 200x230; 3x3 at 226x226), the read ends
  at the last tile's offset plus `data_entries` dense pixels every time.
- **Fix.** `ConvPlan::dense_input_read_bytes` (`rocket-core`) returns that
  bound (and a line-by-line one, for column tiles nobody has measured).
  `RocketBuffer.mapped_bytes` records how much IOVA a GEM object really
  maps. `stage_direct` uses a binding directly only when the mapping covers
  the read, and otherwise stages it into a scratch buffer big enough; fan-out
  replica inputs are sized to the bound too. Register programs are
  unchanged. Gate `dense_input_overfetch_stays_inside_the_planned_bound`
  maps exactly the bound for int8 and fp16, `Cin` 1/3/4, at both kernels:
  12 of 12 exact, no timeouts. At fp16 the bound equals the tensor (an
  8-channel atom rounds 230 to 232 and the tiling ends short of it).
- **Result.** ResNet50-224 int8 (stem build), 600 MHz: 0 timeouts in 10
  benchmark processes, from 30-50 per 6, at 95 ms median on cpu 4-7 (the
  staging copy is ~1 ms). Seven board models (ResNet50 int8 two builds and
  fp16 two builds, MobileNetV2 fp16 and int8, Wide ResNet50-2 fp16)
  bit-identical to their pre-fix outputs. `iree-rocket-hal` gate 410/410.
- **The kernel half.** Armbian's `rocket_reset` detaches the IOMMU while the
  hung core is still mid-DMA, so every timeout logged `Enable stall request
  timed out` / `Disable paging request timed out` and an `iommu.c:157` WARN.
  One burst during this work was followed by page-table corruption in the
  submitting process (`free_pgtables` WARN, an `exit_mmap` Oops, "reboot is
  needed"). That arm freed every data buffer after each dispatch, so the
  probable route is in-flight DMA landing in freed pages. Patch `088`
  (reset, then detach) ported to that module
  (`~/projects/patches/rocket/088-rocket-drv-reset-before-iommu-detach-armbian-7.3.5.patch`
  at the time; the repo now carries it, carried to 7.3.6, as
  [`kernel-patches/7.3/088-rocket-drv-reset-before-iommu-detach-armbian-7.3.6.patch`](https://github.com/boydjohnson/iree-rocket/blob/v0.1.0-rc2/kernel-patches/7.3/088-rocket-drv-reset-before-iommu-detach-armbian-7.3.6.patch),
  #103, #108):
  dozens of deliberate hangs afterwards, every one recovered with a bare
  `NPU job timed out` and nothing else.
- C11 (VGG int8 aborting under a benchmark loop) was this bug: it no
  longer reproduces (closed 2026-11-29, above).

**ResNet's 7x7 stride-2 stem on the NPU at int8 (S2) — 2026-11-23.
ResNet50-224 int8 150 -> 126 ms, bit-identical.** After the downsample, `perf`
put ~62% of ResNet50 int8's remaining CPU-worker time in the stem
(`230x230 Cin 3 -> 64`, 7x7, stride 2). The planner refused every kernel
above 3x3 at stride 2 for want of a capture. Measured instead
(`dtype_boundary_probe`, new `ROCKET_DTYPE_SWEEP_PAD`): 30 of 30 exact at
fp16, requantized int8 and the int8 accumulator, `Cin` 1..=4 and `Cout`
32..=128 at padding 0, plus `Dense` repeats at fp16 and the accumulator.
(Requantized int8 fails `Dense` on *every* shape, a 16x16 1x1 included: the
pattern has no affine form, which is why the int8 suites use
`SelectorsAffine`. Not a stem result.)

- `conv::stride_two_dense_stem` admits exactly that grid; gate
  `stem_7x7_stride2_matches_oracle` (18 cases) and a unit test without any
  probing override.
- The int8 stem is **not** in the canonical requantized form -- its bias is
  folded into the convolution's init and its requantization ends in `divf`
  and `fptoui` -- so it takes a new stride-2 int8-accumulator path
  (`@match_dynamic_conv2d_7x7_int8_s2`, `#rocket_dynamic_int8_target_s2`),
  whose call adds the init back on the CPU. A requantized 7x7 stride-2 twin
  is in for a stem that does arrive canonical.
- **fp16 is left on the CPU on measurement**: offloaded, ResNet50-224 fp16
  went 105 -> 115 ms (~16 ms of NPU at 200 MHz against ~11 ms on four A76s),
  so admission has no fp16 entry at 7x7. Revisit at 600 MHz.
- `rocket-hal-driver/CMakeLists.txt` did not list `rocket-core`'s sources as
  dependencies of the driver's cargo step, so a planner change rebuilt
  nothing and the board kept refusing the plan the compiler now made. Fixed.

ResNet50-224 int8 against `main`, median of 15, ABBA, 200 MHz: 150/151 ->
125/128 ms on cpu 4-7, 127/129 -> 113/114 ms on all eight; CPU contraction
sites 1 -> 0; output bit-identical. Full `iree-rocket-hal` gate 409/409;
plugin lit 43/43.

**int8 downsample at `Cout` 2048 (S2) — 2026-11-23. ResNet50-224 int8 204 ->
150 ms.** After the stride-2 matchers, ResNet50 int8 was still 70% CPU, and
`perf` put ~46% of its CPU cycles in one dispatch: layer4's 14x14 `Cin` 1024
-> 2048 stride-2 downsample, past the requantized 1x1 `Cout` ceiling of 1792
(and the accumulator path has no dense stride-2 matcher). The same ceiling
sent layer4's three 7x7 `Cin` 512 -> 2048 expansions down the accumulator
path with a CPU requantization. The ceiling is policy, not hardware (the HAL
int8 constant is 4096): `int8_requant_cout2048_matches_oracle` runs both
shapes exact on the board, and `admission.rs` now admits requantized 1x1
`Cout` 2048 (`Cin` stays 1344; unit test
`requant_1x1_admits_cout_2048_at_both_strides`).

ResNet50-224 int8, built by a compiler from this change, against `main`'s
build, median of 15, ABBA, 200 MHz: **203/205 -> 150/149 ms on cpu 4-7,
203/201 -> 128/127 ms on all eight** (1.36x / 1.58x). CPU contraction
sites 2 -> 1 (the 7x7 stem is what is left), Rocket sites 54 -> 55, two
accumulator jobs left (the 7x7 2048 -> 512 projections, past the requantized
`Cin` 1344). **Output bit-identical to `main`'s build.** The compiler also
carried newer IREE sources; its `--no-offload` arm is bit-identical to the
old one and the same speed (1080 vs 1083 ms), so the gain is the offload.
Phase split at cpu 4-7: outside the driver 61% (~91 ms), NPU 25%, `compact`
7%, `pack.input` 5%.

**C16 (S2) — 2026-11-23. A pooling program with an unread trailing input row
poisoned the core for the next pool; the PPU's cube height is now the rows the
windows read.** ResNet50 int8 hung its pooling dispatches at ~510 ms (5 of 8
benchmark iterations), and with the int8 stride-2 matchers above, its final
avg pool hung on every single run. The int8-accumulator lead was a
coincidence of placement. Found on `planck` re-flashed to 7.3.5
(`ssh orangepi`):

- **Per core, cleared by a power cycle -- C8's signature.** A dwell of 100 ms
  or more before the pool (past the 50 ms autosuspend; driver knob
  `ROCKET_PRE_POOL_DWELL_MS`) cleared it, 30 ms did not, and
  `ROCKET_QUIESCE_ALL` and one NPU context did not. `ROCKET_DISPATCH_TIMES`
  now prints each job's core (from `/proc/interrupts`): jobs alternate c0/c1,
  and in the hanging build both pools landed on c0.
- **Not the address.** `pool_iova_probe` runs the hanging pool alone at IOVAs
  from 0 to 128 MiB: exact everywhere.
- **The poisoner is the first pool, and it is any 3x3 stride-2 pool.**
  `c8_precision_transition_hw::c16_pool_sequences` runs short sequences from a
  suspended domain so chosen jobs share a core: `max pool -> conv -> avg pool`
  hangs when the pools share a core and is clean when they do not;
  int8-accumulator, requantized stride-1 and stride-2 convolutions poison
  nothing; every 3x3/s2 pool poisons (max or avg, 16x16x8 to 114x114x64) and
  any later pool is a victim (down to an 8x8x8 2x2/s2 avg); 2x2/s2, 3x3/s1
  and 7x7/s1 pools poison nothing.
- **The mechanism.** `PoolingPlan` trims each tile's input *width* to the
  columns its windows read -- as RKNN does (`wide_plan_reproduces_the_
  unpadded_vendor_tiles`) -- but programmed `PPU_DATA_CUBE_IN_HEIGHT` and
  `PPU_RDMA_CUBE_IN_HEIGHT` at the full input height. A 3x3/s2 window on an
  even height never reads the last row; the PPU was told to take it anyway,
  and what it left behind hung the next pool on that core. Exactly the shapes
  that poisoned are the shapes with an unread trailing row.

Fix: both heights are `(out_h - 1) * stride_y + kernel_h - pad_top`, capped at
the input height (`pooling.rs`, unit test `cube_in_height_is_the_consumed_rows`).
Every C16 sequence is clean; `overlapping_stride2_pooling_matches_oracle` (new,
in the gate, ResNet50's own 114x114x64 stem pool among four even-extent 3x3/s2
cases) is exact; the full `iree-rocket-hal` gate passes 407/407; MobileNetV2
fp16/int8, ResNet50-224 fp16 and Wide ResNet50 fp16 are bit-identical before
and after; ResNet50-224 int8 runs 20-iteration loops without a hang in both
the old and the stride-2 build. `rocket-userspace`'s `gen_pool` programs both
dimensions at full extent and was never seen to poison, which fits: the
inconsistency was trimming one dimension and not the other.

**int8 stride-2 coverage (S2) — 2026-11-23, built and gated.** Every dense stride-2 int8 convolution in ResNet50-224 int8
ran on the CPU: the planner accepted them, but no int8 matcher claimed stride
2, and they were ~91% of that model's CPU-dispatch cycles (found by `perf`;
see memory `default-task-topology-trap` for the recipe). Added a stride-2
requantized target, executable and call, and 1x1 and 3x3 stride-2 twins of
the requantized matchers. Gated on hardware first by
`conv2d_oracle_hw::int8_requant_stride2_matches_oracle` -- ResNet50's own five
shapes inside the requantized envelope, `Counting` and `SelectorsAffine`, 10
of 10 exact -- and by two new `rocket_int8_requant_match.mlir` lit cases. The
14x14 `Cin` 1024 -> 2048 stride-2 1x1 is past the requantized `Cout`
ceiling (1792) and stays on the CPU with the 7x7 stem.

ResNet50-224 int8, both builds with the pooling matchers removed so C16
cannot fire, median of 10, ABBA, workers pinned, 200 MHz: **378/382 -> 200/196
ms on cpu 4-7, 442/434 -> 197/196 ms on all eight** (1.9-2.2x); `--no-offload`
is 1082 / 1983 ms. NPU dispatches 47 -> 52. Output against `--no-offload`:
mean |d| 0.076 (was 0.082) on logits of sd 1.8, argmax unchanged; not
bit-identical to the old build (max |d| 0.33), as expected when five more
layers switch from the CPU's round-half-even requantization to the NPU's
round-half-away (memory `int8-tie-rule-half-away`). With the pooling matchers
in, the model hung every run on C16 -- the pool fix below cleared it: with
both, ResNet50-224 int8 runs 54 NPU dispatches, 206 ms median over a
20-iteration loop with no hangs, mean |d| 0.052 against `--no-offload` (the
old build: 0.082, and 5 of 8 iterations hung).

**P3, constant half (S3) — 2026-11-23. A constant buffer is cache-synced
once per write, not once per dispatch.** COMPILER_ROADMAP 6.3 bound packed
weights straight out of the `.vmfb`, so `in_bo_handles` named IREE's whole
combined constant buffer and every dispatch's `FINI_BO` walked its page list:
0.84 ms per dispatch on ResNet50-224, 2.36 on Wide ResNet50, 41% of
ResNet50's wall. IREE gives every `Lifetime::Constant` resource
`IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE`, so `buffer::constant_sync_due`
skips the sync when the buffer's `generation` has not moved since this driver
last synced it for an NPU read. The sync is recorded only at that read, never
at `unmap_range`: the one write `generation` cannot see is a CPU dispatch
through `local-task`'s persistent mapping (`block_command_buffer.c` maps
PERSISTENT and never unmaps), and a constant is fully initialized before
anything reads it. Only context 0 qualifies -- the allocator `dup`s its file,
so the buffer's `fd` is a different number for the same open file, and other
contexts stage bindings into scratch whose handle numbers can collide.
`ROCKET_SYNC_CONSTANTS=1` restores the per-dispatch sync.

Measured on `planck` re-flashed to 7.3.5 (`ssh orangepi`), NPU at 200 MHz,
`ondemand`. Outputs bit-identical to `ROCKET_SYNC_CONSTANTS=1` on MobileNetV2
fp16/int8, ResNet50-224 fp16/int8 and Wide ResNet50 fp16, at one and at three
NPU contexts; Rocket CTS identical both ways (the same 8 pre-existing queue
failures, all fixed since
[#112](https://github.com/boydjohnson/iree-rocket/pull/112)).

| model | `sync.inputs` per dispatch | median ms, ABBA |
|---|---|---|
| ResNet50-224 fp16 | 0.835 -> 0.024 | 151, 152 -> 115, 114 |
| Wide ResNet50 fp16 | 2.355 -> 0.040 | 445, 454 -> 326, 329 |
| MobileNetV2 fp16 | 0.154 -> 0.009 | 104, 105 -> 97.1, 102 |
| MobileNetV2 int8 | 0.116 -> 0.006 | 86.3, 87.0 -> 83.2, 85.8 |
| ResNet50-224 int8 | 0.588 -> 0.015 | 703, 763 -> 696, 666 (noisy) |

1.32x on ResNet50 and 1.37x on Wide ResNet50, the size the 2026-09-10 sizing
predicted ("roughly 40 ms of a 104 ms inference"). It is host cost, so it does
not shrink at a higher NPU clock.

**C4 (S3) — 2026-11-23. Multi-task jobs work; the driver now uses them.**
`device.rs` had written them off ("task 0 completes correctly, but every later
split leaves its output rows untouched") and gave every tile its own job, while
the notes read the mainline source as handling them correctly. Measured on
`planck`'s board re-flashed to Armbian `7.3.5-edge-rockchip64` (`ssh orangepi`;
`rocket` is Armbian's RK3576 series plus the unconditional PPU patch):
`conv2d_oracle_hw::multi_task_job_matches_oracle` runs the 58 multi-program
cases of the gated matrices (fp16, fp16→fp32, bf16, int16, tf32, requantized
int8, int8 accumulator; up to 64 tasks, CBUF splits 1/11 to 11/1) each as ONE
job, exact six times back to back. `ROCKET_SUBMIT=one-job` puts all 20
hardware tests / 812 cases in that file through the same path, all exact.

`queue_execute` now submits a dispatch's tiles as one multi-task job per file
(`submit_groups`; fanned-out tiles live on other files, so one job each).
Wide ResNet50: 233 tasks → 54 jobs. Every model output is bit-identical to
`ROCKET_JOB_PER_TILE=1`, the per-tile A/B switch that was kept: MobileNetV2
fp16/int8, ResNet50-224 fp16/int8 and Wide ResNet50 fp16, plus MobileNetV2
and Wide ResNet50 at `ROCKET_NPU_CORES=3`. MobileNetV2 fp16 also matches the
September survey's NPU output exactly. Median ms, ABBA, NPU at 200 MHz,
`ondemand`:

| model | per tile | one job per file |
|---|---|---|
| ResNet50-224 fp16 | 158, 170 | 151, 151 |
| Wide ResNet50 fp16 | 462, 465 | 446, 426 |
| MobileNetV2 fp16 | 107, 99.8 | 104, 110 |
| MobileNetV2 int8 | 85.6, 86.2 | 89.3, 85.7 |

About 6-8% on the ResNets, noise on MobileNetV2 (few multi-tile dispatches).
Why v7.1 failed cannot be re-checked, since that kernel is gone from the board.
This kernel's completion path differs (Armbian's series takes the completion
writes under `job_lock`), and an incomplete per-task regcmd would also explain
it. Int4 has no multi-tile case in the gate. Unblocks P4's reuse bits, which
need an uninterrupted job.

**M2 (S3) — 2026-09-09. The NPU ran at 200 MHz; it now runs at 600, and the
lever was a driver patch that was already built.** `scmi_clk_npu` boots pinned
at 200 MHz (the vendor's idle `POWER_DOWN_FREQ`) because mainline `rocket` has
no NPU devfreq and the DT sets `assigned-clock-rates = <200000000>`. A patched
`rocket.ko` ([`kernel-patches/7.3/081-rocket-drv-npu-clk-armbian-7.3.6.patch`](https://github.com/boydjohnson/iree-rocket/blob/v0.1.0-rc2/kernel-patches/7.3/081-rocket-drv-npu-clk-armbian-7.3.6.patch)) — `clk_set_rate` plus a coupled `regulator_set_voltage` in
runtime-resume, exposed as the module parameters `rocket_npu_clk_hz` and
`rocket_npu_uv` — is installed on `planck` and the board now defaults to
600 MHz at 0.80 V. Measured, bit-identical output, zero faults:

| model | 200 MHz | 600 MHz | speedup | npu share @200 | `wait.npu` mean/dispatch |
|---|---:|---:|---|---:|---|
| ResNet50-224 fp16 | ~123 ms | ~59.6 ms | **2.06x** | 76.0% | 1.888 → 0.656 ms (2.88x) |
| MobileNetV2 fp16 | ~87.5 ms | ~78.2 ms | 1.12x | 34.0% | 0.674 → 0.417 ms (1.62x) |
| MobileNetV2 int8 | ~81.3 ms | ~72.8 ms | 1.12x | 26.9% | 0.445 → 0.287 ms (1.55x) |

This issue estimated ~1.43x and ranked itself sixth of seven on "low ceiling
for the risk". The ceiling was 2.06x on the model where the NPU is the
bottleneck, and the risk was zero: the two shortcuts it warned about (a DT
override, a standalone `clk_set_rate` module) are genuinely dangerous, but the
in-driver version is not. What the estimate missed is that the payoff is
Amdahl-bound per model — `wait.npu` scales with the clock almost exactly
(2.88x against a 3x ratio) when dispatches are large, and barely at all
(~1.6x) when they are small enough that fixed submission latency dominates.

**Three consequences for the rest of this file.** Every board number recorded
before 2026-09-09 is a 200 MHz number, and their host/NPU balance no longer
holds — ResNet50's NPU share is 60%, not 76%. ROADMAP's per-op bar ("a site is
worth offloading when the op does more work than the dispatch tax") moved in
the offload-favouring direction for every op at once. And it makes multicore
fan-out *less* attractive, not more: `MULTICORE.md` §12 found fan-out pays only
above ~1 ms of hardware time per dispatch, and raising the clock shrinks
exactly that term.

Two traps. The suspend-time park to `ROCKET_NPU_POWER_DOWN_HZ` is itself gated
on `rocket_npu_clk_hz != 0`, so writing `0` while raised strands the clock at
600 and the "stock" arm silently runs fast — use an explicit `200000000`
baseline, and to truly restore stock write `200000000`, wait for every core to
read `suspended`, then write `0`. And `updates/` only wins over
`kernel/drivers/` after `depmod -a` runs; a KO dropped there without it is
inert. Board script: `planck:~/clkab.sh`. Memory:
`npu-clock-lever-600mhz`.

**C13 (S1) — 2026-09-08. A dispatch that consumed another dispatch's output
in the same command buffer read it before it was written.** `apply_ops`
walked the whole recorded command buffer up front -- packing every
dispatch's input, then handing `queue_execute` the list of jobs to submit,
wait on and compact -- so the second of two chained dispatches packed the
transient before the first had compacted into it, and the hardware saw an
all-zero input. IREE emits exactly that command buffer whenever two Rocket
dispatches have nothing on the CPU between them: one `hal.command_buffer`,
two dispatches, an `execution_barrier` the driver records as a no-op.

This is what P8's `Cin` 1344 anomaly and the requantized path's "`Cout` 24
is wrong" rule both were. Those two convolutions -- `1344 -> 448` and
`48 -> 24` -- are MobileNetV2's only two projection layers whose output feeds
the next convolution alone; every other projection also feeds a residual
add, and every expansion or depthwise output passes through a CPU ReLU6.
With both convolutions on the requantized path, the producer's s8->u8 shift,
the consumer's u8->s8 shift and the transpose pair fold away and the two
dispatches touch. Nothing else in any measured model does: fp16 convolutions
keep a CPU bias or clamp between them, ViT's matmuls have adds between them,
and the accumulator path always leaves an `i32` epilogue on the CPU. So the
bug hid behind two channel bounds that happened to exclude exactly those
edges.

Found by elimination on the board. Every value-shaped hypothesis was refuted
first with a new `magnitude` oracle pattern (constant input, unit weights,
optional BS-plane bias): accumulators to 877,824, a cancelling bias of
either magnitude, 0x80 feature bytes and the exact 7x7 `Cin` 1344 `Cout`
448 shape are all exact on the requantized path, both signs. Then the
structural one reproduced at `Cin` 64: `requant_int8_chain`, two 1x1
convolutions with the first's output as the second's input, 4048/4096
wrong (max error 181), and its output is bit-for-bit `requant(0 + bias)` --
a zero input. `requant_int8_chain_cpu_between`, the same pair with one CPU
clamp between them, is exact.

Fixed in `rocket-hal-driver`: `apply_ops_until_dispatch` applies the
recorded ops in call order and stops at each dispatch, and `queue_execute`
runs that dispatch to completion before asking for the next. M2's batched
tile submission inside a dispatch is untouched. Gates: the full compiled
conv gate (28 cases, chain and control included), matmul and pooling e2e,
and MobileNetV2-static-int8 with the requant bounds widened to `Cin` 1344
and `Cout` >= 16 -- max|diff| **0.35** against the CPU arm, same argmax and
top-5, where the same build was 5.01 / 4.71 and a different class. The CPU
arm itself is bit-identical to onnxruntime. Both bounds ship widened.

Two things worth keeping. **A hazard that hides behind a shape bound looks
like a shape rule**: both "rules" were measurements of the same bug, taken
on the only two shapes that exercised it. **And the model was the only
instrument that could see it**, because every fixture in every gate ran one
dispatch per function; chaining is now in the gate.

**C12 (S1) — 2026-09-08. The "11/1 silent-zero" 3x3 hazard was a
watchdog-killed job on a planner that no longer exists.** LIMITS.md's
*Hazards inside the limits* carried, and DYNAMIC_SHAPES.md DS3 escalated,
a finding this file never tracked: `Cin`=256/`Cout`=256/3x3 at 26x26 through
48x48 deterministically all-zero on an 11/1 CBUF split, recorded in
`@match_dynamic_conv2d_3x3`'s comment against a `Cout<=256` rule since widened
to 1792, with both evidence files gone from the tree. Re-measured on `planck`,
one extent per process: the current planner grants the shape **7/5 at every
extent from 20 to 58** (the streamed working set is five banks), and every
one is exact -- fp16 under `selectors` and `dense`, int8 under
`selectors-affine`. Forcing the old split back with `ROCKET_CBUF_SPLIT` at
30x30 brackets the mechanism: **9/3 and 8/4 exact, 10/2 and 11/1 a device
timeout** with the output unwritten (`0xa5a5` sentinel, `tile_mismatches`
covering every element), and the device clean afterwards. So the fault was a
starved coefficient grant -- the same class as C9 -- and the "all-zero
output" was the pre-C3 harness zero-filling a killed job and reading it as a
shape result. `streamed_weight_bank_preference` has prevented the grant since
it landed; `dense_k3_plan_never_starves_the_streamed_coefficient_working_set`
now pins it across both precisions, `Cin` 64..512, `Cout` 64..512 and every
even extent 8..64; no wire field can force a split, so a compiled model can
only reach `ConvPlan::new`. No runtime refusal was needed. Spec comments (both
copies), LIMITS.md and DYNAMIC_SHAPES.md corrected. Not a fix, a closure --
which is the point: a hazard nothing tracked cost a doc a severity it had not
had for a month.

**C9 (S2) — 2026-09-07. Neither half was what it looked like.** The `Cin`
cliff above 3x3 — a watchdog kill at ~500 ms, read as a hardware ceiling — was
our own CBUF split. The above-3x3 policies are read off the fp16 capture sweep
and never consulted `streamed_weight_bank_preference`; 7x7's fallback
hardcoded `(8, 4)`, four coefficient banks regardless of the stream. Forcing
every partition at the first hanging shape settles it: 7x7 fp16 `Cin` 72 is
exact at 1/11 through 7/5 and hangs only from 8/4 down.
`unstarved_large_kernel_partition` raises the captured grant to the streamed
preference and never lowers it; ceilings roughly triple (7x7 64 -> **208** for
the 2-byte family and int8, 32 -> **96** tf32, 128 -> **224** int4; 9x9 64 ->
**128**; 11x11 unchanged at 64). Same fault as the tf32 k=3 hang: **a grant,
not a size, is what breaks.** What is left is real — at 7x7 `Cin` 224 no
partition works, and 11x11 above 64 hangs at 1/11, the maximum grant — so the
old "ceilings fit `Cin * element_bytes`" reading is withdrawn; it was a fit to
our starvation boundary.

The **int8 half is retracted outright**: there was never a fault there. The
probe had no `SelectorsAffine` branch that day, so int8 fell through to
`Selectors`, which is not the int8 ABI and fails identically at 1x1 and 3x3.
It looked kernel-specific only because 1x1/3x3 are gated by the ladders and
never went through the probe.

Gates: `large_kernel_ceiling_matrix_matches_oracle` (19 cases, every precision
at its old cliff width and its new ceiling), `int8_large_kernel_matrix_matches_oracle`
(36), `conv_kernel_size_hw` (27 shapes), `tools/e2e_conv_regression.py`. Table
and reasoning in `large_kernel_max_in_channels` and LIMITS.md; memory
[[large-kernels-above-3x3]]. Two method lessons, both cheap and both missed:
**run the instrument at a shape already known good** (int8 at 1x1 refutes the
coefficient story in two minutes), and **when a knob is suspected, turn it**
(`ROCKET_CBUF_SPLIT` existed the whole time; "not a CBUF-split artifact" was
inferred from the planner's choices, never measured by forcing one).

**P6 (S3) — 2026-09-07. The residual closed itself.** Items 1-3 (packed
coefficient caching, the classifier matmul's per-inference re-narrowing, and
the host transforms' core placement) took MobileNetV2 fp16 from 198 to 146 ms
and are in this ledger already. What P6 kept open was one thing: `record`'s
15 ms per inference, still on a little core, with "one guard held across a
whole command buffer's recording" named as the fix.

**Do not build that guard.** `record` is now **1.5 ms** per inference, not 15
(`ROCKET_PROFILE=1`, `taskset -c 4-7`, m2 driver, 2026-09-07). M2's
per-context scratch pool removed it as a side effect -- a dispatch no longer
pays `CREATE_BO` + `mmap` + first-touch faults per tile, and recording was
mostly those faults. `rocket-hal-driver/MULTICORE.md` §12 predicted exactly
this shape (`record` 1.4 -> 0.22 ms per ViT dispatch) without noticing it
also discharged this item.

The phase profile P6 carried is superseded; P7 has the current one.

**C2 (S2) — 2026-09-07. Measured, and the finding is the opposite of the
one this issue proposed: RK3588 rounds half *away from zero*, so the oracle
was right and the change C2 asked for would have introduced the bug.**
`tests/conv_requant_tie_rule_hw.rs` classifies the rule instead of assuming
it. A 1x1 convolution at `Cin` 1 makes each output pixel's accumulator that
pixel's input byte, so one 16x16 job sweeps every `i8` accumulator through
`DPU_OUT_CVT`; coefficients are 1 and the BS plane is `BsEntry::default()`,
whose `2^14` multiplier and `>> BS_MULTIPLIER_SHIFT` are exact, so the only
rounding in the datapath is the one under test. Off a tie all three candidate
rules agree, which the probe uses as its own validity gate.

| shift | non-tie exact | ties | half-up wrong | half-away wrong | half-even wrong |
|---|---|---|---|---|---|
| 1 | 128/128 | 128 | 64 | **0** | 64 |
| 2 | 192/192 | 64 | 32 | **0** | 32 |

Both signs, 192 ties, no exceptions. Three consequences:

- **`conv2d_oracle.rs`'s `rounded_shift` is correct as written** and now says
  so with the measurement behind it. C2's action 1 is withdrawn.
- **`../rockchip-npu-notes`' RK3588 prediction is falsified.** Its
  `encodings/out-cvt-converter.md` measured round-half-to-even on RK3576 over
  40 ties and explicitly scoped RK3588 as predicted, never probed — *"no probe
  run there has separated truncation from round-to-even."* It has now been
  probed and the two parts differ. This is the contribution back that C2
  wanted; it is just the other answer.
- **`DPU_OUT_CVT_SHIFT.cvt_round` does not select the tie rule on this path.**
  It documents `0 = odd-in-even-not (round-half-to-even)` and `1 = carry 1 no
  matter what`, and `conv.rs` has always left it 0 — which is why half-to-even
  looked like the safe reading. Setting it changes **nothing** about the ties
  (still 0/128 wrong for half-away) and moves exactly one non-tie value, the
  most negative input: `-128 >> 1` returns `-65` rather than `-64`. So the
  register documentation does not describe this silicon here, and the bit is
  worth leaving clear for that stray value alone.

C2's action 3 — adopting the QNNPACK `+1`/bit-14-forced derivation in
`Multiplier::from_ratio` so the shipped path never sits on a tie — is dropped
rather than done. Its entire motivation was "independent of which rounding
rule wins"; the rule is now known and the model matches it, so forcing every
multiplier odd would perturb every shipped scale to buy nothing. Ties stay
reachable and stay correctly modelled.

One real defect fell out of it. `conv_kernel_shape_hw.rs` attributed its
rounding model to `conv_int8_probe_hw`, which measured the BS *gain* and never
drove a tie; the attribution is now the probe above. The model itself was
never wrong there — that harness's accumulator is a `usize`, so half-up and
half-away-from-zero coincide, and its `Int8` tolerance of 1.0 is wide enough
that the site could not have told them apart either way.

**C5 (S2) — 2026-09-06. Neither LUT quirk reaches this stack; the one real
defect the sweep found was a doc comment.** C5 asked whether QUIRK 4 (a `q = 0`
table entry mis-decoding to a garbage `~4.0`) and QUIRK 2 (a discrete `+128`
mux spike within ~±0.0015 of `x = 0` on signed-output kinds) apply to this
crate's int8-output `build_lut_regcmd`, and noted the existing gates could not
have seen either: each drives 6-13 hand-picked *uniform* fills per kind, and
the notes say a sparse gate steps straight over QUIRK 2's band.
`tests/lut_zero_join_hw.rs` answers both, board-run on `planck`, all green.

The mechanism that makes it cheap: `push_lut_tables_and_config` sets
`LE_START=-16384, LE_END=0, LO_START=0, LO_END=16384`, so **`LE[512]` and
`LO[0]` are both fixed-domain index 0, i.e. real `x = 0`** — the LE/LO join.
Every `q = 0` entry C5 lists except `LOG_LO[128]` (`log 1 = 0`) sits exactly
there, so QUIRK 4's target and QUIRK 2's band are the same neighbourhood and
one dense probe tests both.

- **QUIRK 2 does not occur.** At `input_scale = 1/32768` all 256 int8 codes
  collapse into `x` in `[-0.0039, +0.0039]` — ~100 of them inside the quoted
  band, and *every* code within the single 32-wide table cell on each side of
  the join. `tanh`, `erf` (the signed-output kinds C5 names), `square`,
  `sigmoid` and `exp`: **0 spikes, worst error 1.08 LSB**, and `tanh`/`erf`
  return exactly byte 0 at `x = 0`. int8 input is also why this is *complete*
  rather than a denser-sample-please: the reachable inputs are a lattice of
  spacing `input_scale`, so exactly one of them is `x = 0` and there is
  nothing finer to probe.
- **QUIRK 4 does not occur.** The `square` near-zero probe drives nothing but
  the six `q = 0` entries (`SQUARE_LE[510..512]`, `SQUARE_LO[0..2]`) and
  returns byte 0 at every code, worst error 1.5e-5. Stronger still:
  `SQRT_LE`/`RSQRT_LE`/`LOG_LE` are all-zero *placeholder* tables — 513
  consecutive `q = 0` entries each — and a negative input to `sqrt` returns
  ~0, not garbage, for all 128 negative codes. Every saturation the sweep does
  observe is a documented in-table clamp (`RSQRT_LO`/`LOG_LO`/`RECIPROCAL_*`
  at their Q15 limits), never a `q = 0` decode.
- **Tails driven.** The full-code sweep runs all 256 codes per kind in **one
  NPU job** (the LUT is pointwise and both cubes share geometry, so element
  `i` out is `f(element i in)`), covering both saturating ends of all nine
  kinds. 9 of 10 sweeps pass at **≤ 1 LSB** first time.

**The one real finding: `LutTable::log`'s domain was documented an order of
magnitude too wide.** Both doc comments claimed accuracy for `x` in
`[0.02, e)` while the same paragraph said the ceiling is `log(e) = 1.0` — a
Q15 encoding that cannot hold `log x` past `+1` cannot hold it past `−1`
either, so the floor is `1/e`, not 0.02. Hardware agreed with the table: codes
2..23 returned a flat `−1.0`, the `−32768` clamp, exactly as `LOG_LO[0..47]`
holds it. The true window is `[1/e, e)`, entries `48..=347`, `x` in
`[0.375, 2.711]`. `lut_log_hw.rs` already said `[1/e, e)` and its fills
already started at code 24; only the two library doc comments were wrong, and
both are fixed. A caller trusting the old bound and feeding `x = 0.05` got a
silent `−1.0`.

Method note for anything that reuses the patterned harness:
`lut_ramp_agrees_with_uniform_fill` is not decoration. It asserts that a
monotone input ramp yields monotone output *and* that the ramp's answer at four
codes equals the established uniform-fill harness's answer at those same codes.
Without it, a DPU_RDMA/DPU_WDMA walk-order mismatch would have failed every
oracle in the file for a harness reason and read as a hardware hazard.

**C10 (S2) — 2026-09-05. A wide input row returned silently wrong data, and
the planner never split it.** Two faults, both in `conv.rs`, neither in the
CBUF capacity arithmetic the issue first blamed. (1) A surface-layout line is
held in the CBUF in 32-channel slabs (one 64-byte entry of four atoms per
pixel) laid slab-major, and each slab's base offset is **11 bits**:
`(ceil(atoms/4) - 1) * in_cols` past 2047 wraps to the front of the line, so
the last slab of every pixel is read from slab 0. Boundary exact at 2048 at
every depth tried (fp16 K 96..1792, K 72/40, bf16, int16, tf32, int8
accumulator), per line not per tile (90x2 fails like 90x1), and independent of
the bank grant (fails at 9/3 as at 5/7); the `onehot` read map decodes the wrap
exactly. `Shape::max_tile_input_width` now bounds `in_cols`, `plan_grid`
declines a wider column, and the emitter refuses one. (2)
`max_tile_input_rows_for_width_and_data_banks` ended in `.max(1)`, forcing a
row through a grant it did not fit — what a 3x3 at height one hit, because the
coefficient floor leaves it 3-4 data banks (86x1 K 768: 2064 entries against
2048, wrong; 85x1 exact; the same 86x1 at 6/6 exact). It returns zero now.
Both fixes engage the existing column tiling, which is now board-validated at
1x1 and 3x3: M 90, 128, 197, 296 and every 3x3 point above, plus two clean
read maps through the split path. The matmul `M <= 32` matcher bound is no
longer load-bearing for correctness; see D1 for the geometry question that
remains. Memory `cbuf-entry-slab-base-limit` has the rule and the three
harness traps found on the way.

**M4 (S2) — 2026-09-05. Every NPU-vs-CPU number before 2026-09-04 was measured
against the wrong CPU baseline.** The spec runs
`iree-preprocessing-convert-conv-to-channels-last` before its match loop, so a
rocket-pipeline build is NHWC whether or not anything offloads, while a plain
`iree-compile` build stays NCHW and is 2.8x slower on MobileNetV2. Isolated by
bisection (10.94 -> 3.94 items/s on deleting just those two
`apply_registered_pass` lines). `rocket-compiler --no-offload` now builds the
like-for-like arm and refuses to emit a spec that would offload anyway; its
output is bit-identical to the hand-edited builds it replaces. Commits
`411b7cc`, `df07d56`; developer-tools.md "The CPU-only baseline"; memory
`nhwc-cpu-baseline-trap`. The numbers it produced are in P8.

**C8 (S1) — 2026-09-05. An int8 dispatch hung the next fp16 one.** The cause
was `brdma_data_use` left set on the int32-accumulator path, which fetches
through a plane the BS stage bypasses. Not runtime-PM, which was the leading
hypothesis for a day and had a working mitigation, and not the regcmd, which
was exonerated end to end against `../rocket-userspace`. Commits `59eaec0`
(root cause), `dfd1410` (fix), `cd80179` (gating case); memory
`c8-runtime-pm-poisoning-lead`.

**P6 items 1-3 (S2) — 2026-09-04. MobileNetV2 fp16 spent 30% of its time
repacking constant weights.** Packed coefficients are now cached across
inferences (1.47x); the classifier matmul's operands are no longer re-narrowed
every inference; and the host-side layout transforms ask for the big cluster
(`rocket-hal-driver/src/cpu_affinity.rs`) after `layout_bench` showed identical
code running 13.8 ms on A76 and 52.4 ms on A55. Together 198 -> 146 ms. Commits
`021f0de`, `9f6426c`, `1bc3f62`. The residual P6 kept open after these
closed itself in turn -- see the 2026-09-07 entry above.

**P5 (S3) — 2026-09-04. A pool submit does not cost 507 ms on this board.** The
loaded module already unmasks the PPU_0/PPU_1 completion interrupts, and a pool
dispatch takes 2.6-3.9 ms. The section's other half is stale too: a pooling
matcher now exists and routes (`@match_pooling_nchw_sum_avg`). Memory
`planck-measurement-environment`. What it keeps: any *other* board running a
module without that patch still pays the 507 ms.

**M1 (S2) and M3 (S3) — applied 2026-09-03, measured not to bind.** The A76
governors are pinned to `performance` and the NPU IRQs are on cpu6; both are
free and are now the standing board configuration. But with them applied, both
fp16 arms land within noise of their pre-fix values -- the 3.2x the notes
measured needs idle gaps between invocations, which a benchmark loop never
provides. The confound that did bind was the baseline's conv layout (M4).
Memory `planck-measurement-environment`. **Residual:** the
`depthwise-channel-cap-960` A/B was taken under `ondemand` and has still not
been re-run pinned, so that lever is not actually closed.

**C3 (S1) — 2026-09-03. A watchdog-killed NPU job read as a shape result.** The
dispatch clock is now in both `run_hardware_case_matrix` and
`rocket-hal-driver`: any SUBMIT -> PREP_BO round trip over
`DISPATCH_TIMEOUT_FLOOR` is labelled a hung job rather than a wrong answer.
Commit `0dbbaae`; memory `npu-wedges-after-failed-job`.

**C1 (S1) — 2026-09-03. There is no coefficient-per-channel limit at any kernel
size.** The accumulator was writing the wrong output cube and the readback
modelled the wrong one to match, which looked like a channel cap. Both were
fixed, the caps were raised, and MobileNetV2 was re-audited: every int8
convolution in it now offloads. The retraction is recorded in memory
`accumulator-per-channel-coefficient-limit`; the method lesson it produced is
in **Method note** below.

---

---

## Suggested order, as of 2026-11-27

Revised 2026-09-09, after M2 (the 200 MHz clock) was resolved. **Read the
denominator warning first: every profile share below this line that predates
2026-09-09 was measured with the NPU at 200 MHz.** Raising it to 600 shrinks
`wait.npu` by 1.5-2.9x depending on dispatch size and leaves every host term
untouched, so host work is now a larger fraction of every model than the
numbers in this file say. ResNet50's NPU share is 60%, not 76%.

~~The 2026-09-09 re-measurement of P7 also produced the single most important
number in this list, and it is not about P7: **at four workers MobileNetV2
fp16's `--no-offload` arm is 54.5 ms against a best NPU arm of 73.1.**~~
**Overturned 2026-11-25** (see the note at the end of P7). The NPU arm is
**10.0 ms** against a `--no-offload` arm of **30.9 ms** on the f32 import
that the 2026-09-09 row also used, so the offload is **3.1x faster** rather
than 1.34x slower. The NPU arm itself fell 73.1 to 10.0, a factor of 7.3;
the CPU arm roughly halved over the same period, which is why the ratio
moves by less. (Against the fp16 export's `--no-offload` arm, 54.2 ms, it is
5.4x -- but IREE's CPU codegen is 1.76x worse at fp16 than f32 on an A76, so
that comparison flatters the offload and 3.1x is the one to quote.) The
2026-11-24 ten-model survey agrees on the direction -- every model beats its
own `--no-offload` arm, 2.6x to 35x -- so this is not one model's artefact.

**Rank work against that instead, and note what it does to the ranking.** The
old number said the per-dispatch tax dominated, so the first question about
any new offload was whether it added sites. It does not dominate any more:
the 10.0 ms build offloads **54** sites where the 73.1 ms one offloaded 37 to
44. More sites, and the NPU arm 7.3x faster. What displaced the tax was P2's
epilogue fusion
and residual adds, lazy compaction, P3's sized constant sync and the
depthwise pad fold -- each measured against its own baseline, none of which
came back to re-price this line.

So the bar for a new offload is the one ROADMAP's "Recommended order" already
states per-op -- *does this op do more work than its dispatch costs* -- and
not a blanket rule about site counts. That bar still refuses element-wise
offload, on its own evidence rather than this one: ViT with `--elementwise`
is 2.0x slower at eight cores (re-measured 2026-11-27 after P2, ROADMAP.md
Phase 1; 1.17x before it) and no matcher cut point rescues it.

1. ~~**P3's first half — the whole-BO cache sync, ∝ pages not bytes.**~~
   Done 2026-11-23 (see Resolved): a constant buffer is synced once per
   write. ResNet50-224 fp16 151 -> 114 ms, Wide ResNet50 450 -> 327 ms,
   bit-identical.
2. ~~**P8's allocation finding, made actionable.**~~ **Closed 2026-11-25 by
   the re-measurement above**, which is the one item on this list that
   changed without anyone working on it. It asked for the difference between
   "the NPU helps" and "the NPU helps only when the CPU is handicapped"; the
   answer is the former, on all ten surveyed models, at a fair allocation.
   P8's *mechanism* stands -- the tax is flat per dispatch and parallelises,
   and its 7.4 ms on two A76s against 1.6 on eight is still the best
   measurement of it -- but it is no longer the term that decides a model.
   What replaced it as the largest host term is the NC1HWC2 round trip:
   C15's marginal attribution puts `compact` first on a 338-site arm, ahead
   of `record`.
3. **P2's remaining matcher coverage** — f16 max pooling beyond the
   stride-2, pad-1 form that #173 matched (and f16 NHWC average and min; the
   f16 NCHW average landed in #49) and the classifier matmuls past the caps. P2 itself is closed; steps 2, 4 and 5 landed
   2026-09-08 and take ResNet50 169 -> 114 ms bit-identically.
4. **~~P7~~ — re-measured 2026-09-09 and closed as "not the deciding term".**
   The clock was worth the 8-10 points it was predicted to be worth, and flips
   the sign at the default allocation (1.080x faster at 600 MHz). It does not
   change the verdict, because the verdict is now set by item 2 rather than by
   anything about depthwise. **Since 2026-11-24 the demote is on by default**
   (`ROCKET_DEMOTE_DEPTHWISE=0` builds the old arm) and MobileNetV2 is 10.0 ms
   against a precision-matched four-worker `--no-offload` of 30.9, so there
   is nothing left to revisit here.
5. **P4 → P1** — the rest of the dispatch-path stack, in increasing
   order of work.
6. **C11** *(closed 2026-11-29: it did not reproduce, it was C17; see
   Resolved)* — VGG int8 aborts under a repeated benchmark loop. C16, its
   ResNet50 twin, is resolved as a pooling bug (see Resolved); VGG's main arm
   offloads no pooling, so that is not the cause. The entry's own later note
   says it is probably C17 (a `Cin` 3 input read past its buffer, fixed
   2026-11-23), not yet re-run: the first step is re-running VGG int8 under
   the benchmark loop, with `ROCKET_DISPATCH_TIMES` (which prints each job's
   core) if it still hangs.
7. **C6, C7, D1, D2** — limitations, hygiene and reconciliation.

Done and in **Resolved**: the requantized int8 path (2026-09-06), C2
(2026-09-07), P6 (2026-09-07), C9 (2026-09-07), C12 and C13 (2026-09-08),
M2 (2026-09-09); then C4, P3's constant half, C16, C17 and P9 (2026-11-23),
alongside the int8 stem, downsample and conv -> conv chaining (2026-11-23)
and the 2026-11-24 int8 max pool, int8 residual add, row-major matmul
operands, grouped and patchify convolutions, depthwise demotion and pad fold,
the retired quiescence dwell and MobileNetV2's residual adds.

**Naming hazard.** Two different things in this repo are called M2: this
file's M2 was the 200 MHz clock (now resolved), and `MULTICORE.md`'s M2 is the
scratch pool and tile fan-out. Several references above and below are to the
latter. Check which one a sentence means before acting on it.

---
