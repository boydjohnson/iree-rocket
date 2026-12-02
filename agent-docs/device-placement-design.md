# rocket-compiler's end goal: ONNX in, devices chosen, a deterministic vmfb out (2026-11-28)

Status: **Phases 0, 1, 2 and 3 done; Phase 4 done** (NPU + GPU, GPU + CPU and
NPU + GPU + CPU all run). Open: fp16 on the CPU and fp16 GPU sections (both
refused today), and the Phase 5 cost policy.
- [Phase 0](#phase-0-results-2026-11-28): the same model compiled from any
  path, working directory or thread count gives the same bytes, the module
  carries a build record, and the audit names ONNX nodes.
- [Phase 1](#phase-1-results-2026-11-28): `--npu`, `--cpu` and `--gpu`
  build the same bytes as the flags they replace; contract 3 refuses the
  rest.

- [Phase 2, step A](#phase-2-step-a-results-2026-11-28): `--place` rules
  resolve on the ONNX graph and the audit prints the rule behind every node.
- [Phase 2, step B](#phase-2-step-b-results-2026-11-28): rules move nodes
  between the NPU and the CPU. A rule that does not hold fails the compile,
  by node. mnv2 int8 with block 3 on the CPU is bit-identical on the board
  to the same split built by hand from three submodels.
- [Phase 2, step C](#phase-2-step-c-results-2026-11-28): `--cpu` (and
  `--no-offload`, `--gpu`) builds with the shipped spec and a `rocket.no_npu`
  module attribute instead of a rewritten spec. `spec::neutralize` was
  retired on 2026-11-29, once a nightly carried the plugin side.

- [`--strict`](#strict-results-2026-11-28): every node on its first-choice
  device, or the compile fails, listing the ones that fell back.
- [Phase 3](#phase-3-results-2026-11-29): a rule's numerics take effect.
  On a QDQ model, `fp16`/`f32` runs a section in float. An int8
  MobileNetV2 with an fp16 head is bit-identical on the board to the same
  mixed QDQ model compiled by hand, and agrees with ONNX Runtime.
- [Phase 3, int8 sections](#phase-3-int8-sections-results-2026-11-29):
  `int8` on a float model's section quantizes that section through
  `rocket-quantize`, from ranges `calibrate` wrote for the same rules. A
  float MobileNetV2 with an int8 backbone and its head left fp16 is
  bit-identical on the board, NPU and CPU, to the same split quantized by
  hand with the Python quantizer.
- [Phase 4, NPU + GPU](#phase-4-npu--gpu-results-2026-11-29): the Rocket HAL
  stages the Vulkan buffers IREE hands it, so `--npu --gpu` modules run on
  the board and match the NPU + CPU build.
- [Phase 4, GPU + CPU](#phase-4-gpu--cpu-results-2026-11-29): `--gpu --cpu
  --place 'gpu ...'` puts a section on the Mali and the rest on the CPU.
  On the board both mixed arms match ONNX Runtime and the CPU-only build,
  after runtime fixes in patches 0001 and 0004. NPU + GPU + CPU runs too:
  the NPU, the GPU and the CPU each take one node of one module.

A CI job gates Phases 0-2 on every pull request. Phase 5 is a plan. It
builds on [quantize-in-compiler-design.md](quantize-in-compiler-design.md) (#133).

The goal: a user runs

```bash
rocket-compiler compile model.onnx --npu --cpu [--gpu] [--place sections.txt] -o model.vmfb
```

and gets one of two results:

- **a vmfb whose bytes depend only on the model, the flags and the compiler
  build**, or
- **an error that names the ONNX nodes and says why**: a node the user
  assigned to a device that can't run it, or a device combination the
  runtime can't execute.

Three contracts have to be written down and enforced to get there:

1. **Ops ↔ devices**: which ONNX op, with which attributes and dtypes, each
   device can run.
2. **Devices ↔ numerics**: the precisions each device offers, and how a
   float or QDQ section is turned into one of them.
3. **Devices ↔ runtime**: which devices can share one module, meaning
   exchange buffers through IREE's HAL, and at what cost.

Each contract half-exists today. This note says what each one is, where it
is enforced, and in what order to build them.

## Where we were (measured or read 2026-11-28, before Phase 0)

> **This section is the starting point, not the current state.** Three bullets
> below are superseded: `--no-offload` no longer text-rewrites the spec
> (Phase 2 step C: the `rocket.no_npu` module attribute, `spec::neutralize`
> retired 2026-11-29); NPU + GPU modules run (Phase 4: the Rocket HAL stages
> foreign buffers); and ONNX node names survive import (Phase 0). The contract
> table under "Contract 3" is the current device-set status.

- **Two devices in the IR.** The transform spec stamps
  `stream.affinity = #hal.device.affinity<@rocket_device>` on every
  dispatch it claims (57 sites in the spec).
  `rocket-pin-unclaimed-dispatches` puts everything else on the default
  device. `--no-offload` text-rewrites the spec so every matcher declines
  (`spec::neutralize`; *since replaced by `rocket.no_npu`*).
  `--cpu-device-backend=vulkan` swaps the backend
  behind the leftover device for the Mali. `--strict-offload` fails a
  compile that leaves a conv or matmul candidate on the CPU.
- **NPU + CPU modules run.** That combination is behind every board result
  in this repository.
- **NPU + GPU modules compiled and crashed at run time** *(fixed in Phase
  4)*. IREE 3.14 allocates a
  cross-device buffer from one device's allocator and hands it to the other.
  Rocket segfaulted on a Vulkan buffer, and Vulkan refuses a Rocket buffer
  with `FAILED_PRECONDITION` (vulkan-panvk-spike.md §6); the Rocket HAL now
  stages the foreign buffer, and the GPU must be the lead device.
- **The GPU loses where it was measured.** On convs the NPU is 36-60x faster
  than the Mali. The softmax the NPU refuses takes ~1 ms on the CPU or the
  GPU, which is less than the cross-device copy a boundary would cost
  (§7). Caveat: IREE's `vulkan-spirv` conv lowering for Valhall is untuned
  (6.7 GFLOP/s on any shape), so this is a fact about today's codegen, not
  the hardware.
- **IREE drops a device silently.** Naming two target devices without
  affinities exits 0 and places everything on the first one.
- **ONNX node names don't survive import** (before Phase 0; now they do,
  see [Phase 0](#phase-0-results-2026-11-28)). The importer attaches
  `Location.name(node.name)` to every op (`onnx_importer.py:390`), but
  `iree-import-onnx` prints with `m.get_asm()` without debug info, so the
  `.mlir` file has no names.
- **Determinism, measured on the installed `.deb` (`7afc3cd`, mnv2 int8,
  aarch64):**
  - Two concurrent compiles from the same path are byte-identical
    (sha256 `909a4993…`). The temporary spec file each compile writes does
    not leak into the output.
  - **Moving the input file changes 4.8 MB of the 4.97 MB module.** The vmfb
    embeds the input path as written on the command line (an absolute path
    in one run, `deeper/renamed.mlir` in the other). It also names the
    module and every executable after the file's stem: `renamed_linked`,
    `renamed_linked_embedded_elf_arm_64.so`. A different name shifts every
    offset after it.
  - Today's guarantee is "same path, same bytes", not "same model, same
    bytes". (Phase 0 made it "same model, same bytes"; the leak was wider
    than this bullet says, see [Phase 0](#phase-0-results-2026-11-28).)
- **The C++ ONNX importer is in tree.** torch-mlir ships
  `projects/onnx_c_importer` in our `iree-src`. It isn't built and needs the
  ONNX/protobuf C++ libraries.

## The CLI

```bash
# The goal form. As built, `compile` takes MLIR from `tools/import_onnx.py`
# (`--input model.mlir --output model.vmfb`, not `<model.onnx>` and `-o`), and
# `--fallback` is not built (the fallback device is the CPU, or the GPU when
# it is the only fallback in the set).
rocket-compiler compile <model.onnx | model.mlir>
    --npu --gpu --cpu                  # the device set; at least one
    [--fallback cpu|gpu]               # NOT BUILT: where unplaced, unclaimed work goes when both exist (default cpu)
    [--place <file>] [--place '<device> <selector>']...
    [--strict]                         # every node must run on its first-choice device
    -o model.vmfb
```

- **The device set is exactly the flags given.** A vmfb never references a
  device that wasn't asked for. If no device flag is given, the default is
  `--npu --cpu`, which is today's behaviour.
- **The default policy for a node no rule places:** the NPU if it's in the
  set and Rocket claims the node, otherwise the fallback device. The
  fallback defaults to the CPU because that's what was measured, so `--gpu`
  only takes leftovers when it is the only fallback in the set or
  `--fallback gpu` is given. The policy is fixed, and nothing about it
  depends on timing or the host.
- **Placement rules are hard constraints.** If a rule puts a node on a
  device that can't run it, the compile fails with the node and the reason.
  The default policy is soft (it falls back) unless `--strict` is given,
  which generalizes today's `--strict-offload` from "convs and matmuls" to
  "every node".
- **Today's flags become cases of the new ones:**

  | today | new form |
  |---|---|
  | default | `--npu --cpu` |
  | `--no-offload` | `--cpu` |
  | `--cpu-device-backend=vulkan` | `--npu --gpu` (= `--cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3`) or `--gpu` (= `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3`) |
  | `--strict-offload` | `--strict` (wider) |

  The new form must produce the old form's **identical bytes**. That is the
  first gate, and it's checkable today.

### Section selectors

A placement file has one rule per line: a device, an optional numerics
choice, and a selector.

```text
# device [numerics]  selector
npu  int8   nodes: /features/*              # glob over ONNX node names
cpu         op: Softmax                     # every node of an op type
gpu  fp16   between: /blocks.3/Add_output_0 -> /head/Gemm_output_0
                                            # every node on a path between two tensors
```

- `between:` takes one or more start tensors and one or more end tensors.
  It selects every node on any path from a start to an end, which is how a
  user says "this subgraph" without listing node names.
- **Precedence: the last matching rule wins**, and the audit prints which
  rule placed each node. That keeps "everything on the NPU except Softmax"
  to two lines. The alternative, making overlap an error, is safer but
  verbose; it's listed as a decision below.
- A rule that matches nothing is an error, so a typo in a node name can't
  silently place nothing.

## Architecture: one placement record, three device profiles

### 1. Import with names

Placement, errors and the audit all speak ONNX node names, so names must
reach the compiler. Two routes:

- **(a) Keep `iree-import-onnx`, print with debug info.** Our import step
  calls the importer's API and prints with `enable_debug_info=True`, or
  writes bytecode. This is the smallest change. Batch pinning stays in the
  Python import step.
- **(b) rocket-compiler imports `.onnx` itself** through torch-mlir's
  `onnx_c_importer`. This takes Python out of compiling and lets the
  compiler own batch pinning and the ONNX side of
  `calibrate --onnx`. It adds ONNX and protobuf C++ to the build and the
  `.deb`.

Do (a) now. Reconsider (b) once the quantize note's `calibrate` has shown
whether we're reading protobuf in Rust anyway.

Names change the determinism question. `NameLoc`s are derived from the
model's content, so they're allowed in the bytes. File locations are not
(see "Determinism").

### 2. Sections: the first pass in the spec

`rocket-assign-sections` reads the rules and runs first in the transform
spec, at preprocessing. It goes where `rocket-defer-softmax-normalization`
goes, and for the same reason: later passes reshape the IR it reads. At
that point each ONNX node is still one or a few linalg ops carrying the
node's `NameLoc`. The pass does three things:

- tags each op with `rocket.section = {device, numerics, rule}`;
- inserts `flow.tensor.transfer` to the consumer's device wherever a tensor
  crosses between sections on different devices. This is IREE's own
  mechanism, and it also stops dispatch formation from fusing across the
  boundary;
- refuses to run if an op's location fuses names from sections on two
  devices. Folding has already merged them, which would make the placement
  ambiguous.

The section tag replaces two of today's mechanisms:

- **The NPU matchers.** `transform.rocket.match.admitted` gains one check: an
  op in a section that isn't on the NPU declines. "Rocket claims this
  node" then means: in an NPU section, in a matcher's form, and admitted by
  `rocket-core`.
- **`--no-offload`.** `--cpu` puts every op in a CPU section, so every
  matcher declines through the same check, with no text rewriting of the
  spec. Once `--cpu` is byte-identical to today's neutralized spec, retire
  `spec::neutralize`. Its own error, a matcher with neither `admitted` nor
  `dim_bounds`, becomes a lit test that every matcher calls `admitted`.

### 3. Devices: generalize the pin pass

`rocket-pin-unclaimed-dispatches` becomes `rocket-assign-devices`. Each
dispatch gets its section's device. Then:

- **NPU section, not claimed by Rocket** → error. It names the ONNX nodes in
  the dispatch's location and the planner's reason code, if it has one.
- **GPU section** → the Vulkan device.
- **CPU section** → the CPU device.
- **Unplaced** → the default policy, and an error under `--strict`.

### 4. Per-device verification after codegen

- **NPU**: refusals are known before codegen (`PlanError` reason codes:
  invalid op, unsupported lowering, capacity, unvalidated policy). Nothing
  new is needed.
- **GPU**: a `vulkan-spirv` codegen failure on a dispatch is reported
  against the ONNX nodes in its location, not as a raw MLIR diagnostic.
  The device profile also rules some things out up front (no f64).
- **CPU**: runs everything IREE lowers, so a failure there is a compiler
  bug, not a placement error.

### 5. Audit, keyed by ONNX node

One row per node: the rule that placed it (or "default"), the device, the
numerics, the dispatch it landed in, and the reason for any fallback. Plus
one row per boundary: the tensor, its byte size, and the two devices. This
extends `audit`/`--report-json`, which today reports per conv/matmul
candidate.

### Device profiles

Every capability decision reads a **compile-time profile**, never the host
running the compiler. That is what makes the result reproducible.

| device | IREE backend | profile is fixed by | capability source of truth |
|---|---|---|---|
| npu | `rocket` | RK3588, plugin ABI, spec matcher set (`--elementwise` and `--batch-matmul` become profile features) | `rocket-core` admission and planner |
| gpu | `vulkan-spirv` | `--iree-vulkan-target=valhall3` (G610 = G710 family) | IREE codegen, plus the target's feature list |
| cpu | `llvm-cpu` | triple, `target-cpu` (`generic` default; `cortex-a76` option), features (`+dotprod` on aarch64), `--int8-data-tiling` and `--float-data-tiling` | IREE codegen: everything |

The runtime checks the same facts at load time: the Rocket flatbuffer
format version, the Vulkan features the module needs, the CPU's ISA. A
mismatch fails with a message, not wrong numbers.

## Contract 1: ONNX ops ↔ devices (snapshot)

This is a snapshot for orientation, not the source of truth. The audit is,
and it reads the NPU column from `rocket-core`.

| ONNX op family | NPU | GPU (Mali, IREE vulkan-spirv) | CPU |
|---|---|---|---|
| Conv: dense, depthwise, grouped (block-diagonal), stride 1-4, symmetric pad | fp16; int8 requant (per-tensor and per-channel) | f32 / f16, untuned | all |
| Gemm / MatMul | fp16 (row-major output); QDQ int8 Gemm as a 1x1 conv; batched behind `--batch-matmul` | f32 / f16 | all |
| MaxPool / AveragePool | fp16; int8 max pool | yes | all |
| Add / Sub / Mul | fp16 behind `--elementwise`; int8 residual add | yes | all |
| Relu / Clip(0,6) | fused into conv epilogues (fp16 and int8) | yes | all |
| Softmax, LayerNorm, attention | no (attention offload measured 1.16x slower) | yes | all |
| everything else | no | whatever IREE lowers | all |

"Can run" isn't "should run". P7 depthwise is admitted and slower on the
NPU. `admission` has a `cost` limit class that nothing produces yet
(COMPILER_ROADMAP §3). The cost policy is phase 5, and it is static.

## Contract 2: devices ↔ numerics

| device | float section, default | float, other | quantized (QDQ) section |
|---|---|---|---|
| npu | fp16 (today's demotion) | fp16→fp32 accumulator, bf16, int16, int4, tf32 validated in the HAL; not yet reachable from the compiler | int8 requant, per-tensor or per-channel (BS lanes); int8 accumulator |
| gpu | f32 | f16 (`shaderFloat16` on Mesa 26.1.6) | **dequantized to f16 or f32**: GPU is float-only in scope |
| cpu | f32 | f16 | int8 through IREE's QDQ integer math, or dequantized to f32 |

Rules:

- **A section's numerics are its rule's `numerics` field**, or else the
  device default for the model's own dtype. The audit records the choice
  per node.
- **Quantization is per section.** The `rocket-quantize` pass from #133
  inserts QDQ only in sections whose device and numerics are int8. A float
  section next to an int8 section gets a DQ or Q at the boundary. The
  calibration ranges for the boundary tensor come from the same
  `ranges.json`. *Built 2026-11-29; see
  [int8 sections](#phase-3-int8-sections-results-2026-11-29).*
- **A conversion at a boundary runs on the consumer's device**, so the
  producer's output is always in the producer's own precision. A fixed rule
  is needed so the bytes don't depend on pass order.
- **Asking for numerics a device doesn't have** (e.g. `gpu int8`) is an
  error, not a silent dequantization. A QDQ *model* section placed on the
  GPU without a numerics field is dequantized, and the audit says so.
- **Today's demotion fixes stay correct by construction.** The f16 demote
  already hands unclaimed convs f32 back. Under sections, "unclaimed" means
  "not in an NPU section, or declined", and CPU sections never demote.

## Contract 3: devices ↔ runtime

The compiler carries this table in code, and refuses any device set the
table marks unsupported, naming the gap. It never emits a vmfb known to
crash. A row flips only when a board gate passes.

| device set | in one module | what's missing |
|---|---|---|
| npu + cpu | **works** | nothing |
| cpu, npu (alone) | works | nothing (npu alone fails at compile time for almost any model, which is the point of asking for it) |
| gpu (alone) | works (spike §5-7, with our Vulkan non-coherent patch) | the patch upstream, or carried in the build |
| gpu + cpu | **works** (Phase 4: GPU sections, `tools/gpu_cpu_section_gate.py`) | nothing for a section placed by rule; only rule-placed nodes reach the GPU (decision 2). Run with the GPU as the lead device (`--device=vulkan://... --device=local-task`); the module's inputs and outputs are on the GPU. Needs patches 0001 (as amended) and 0004 in the runtime |
| npu + gpu | **works** (Phase 4: the Rocket HAL stages foreign bindings, `tools/mixed_device_gate.py`) | a copy at every boundary, both ways. Run with the GPU as the lead device (`--device=vulkan://... --device=rocket`): Vulkan still refuses a Rocket buffer. Importing Rocket BOs into Vulkan would remove the copy, and needs IREE compiler work |
| npu + gpu + cpu | **works** (Phase 4, `tools/gpu_cpu_section_gate.py`'s `npu_gpu_cpu` arm) | nothing for sections placed by rule. Run as `--device=vulkan://... --device=rocket --device=local-task`. Needs patch 0004, which has local-task bind a Vulkan buffer late |

Boundaries are priced in the audit, by bytes per inference. Placing a
section on the GPU is a deliberate choice the user makes with the numbers in
front of them.

## Determinism contract

**The vmfb's bytes are a function of: the input's content, the flags, and
the compiler's identity** (rocket-compiler version, libIREECompiler build,
spec hash, plugin ABI). Not the input path, the working directory, the host
machine, the time or the thread count.

What has to change to make that true:

- **A fixed module name.** Today it comes from the input's file stem.
  Default it to `model`, with `--module-name` to override.
- **No file locations in the output.** Strip `FileLineColLoc` before
  serialization, keeping content-derived `NameLoc`s, or turn off the
  bytecode source map. Then check with `strings` that no path survives.
- **No host-dependent defaults.** The default triple is the host's today
  (`--llvmcpu-target-triple`). For a board compiler the default should be
  `aarch64-linux-gnu`, and the chosen value recorded either way.
  `target-cpu` already defaults to `generic`.
- **A build record inside the module.** Content hash of the input, flags,
  versions, and the `ranges.json` hash when quantized, as module metadata,
  with no timestamps. Then any vmfb can say how to reproduce it.

Gate (CI, every PR): compile a fixture twice, the second time from a copied
input in a different directory and working directory, with a different
`-j`/thread count. Compare sha256. The concurrent-compile result above says
the pipeline itself is already deterministic, so this gate should mostly
test the two leaks.

Bit-identical *outputs* are a separate property, and narrower. The NPU and
CPU results are exact against the oracle where the repo gates them. The
Mali's f16 differs from the CPU's by accumulation order (not a defect).
The audit should say which sections are exact and which are only close.

## Phases and gates

**Phase 0: determinism and names. Done 2026-11-28; see
[results](#phase-0-results-2026-11-28).**
- Module name, location stripping, explicit default triple, build record.
- Name-preserving import, route (a).
- Gates: the path-independence test above; `audit` prints ONNX node names
  for mnv2 and ResNet50.

**Phase 1: the device-set CLI over today's mechanisms. Done 2026-11-28; see
[results](#phase-1-results-2026-11-28).**
- `--npu --cpu`, `--cpu` and `--gpu` map onto today's flags; `--npu --gpu`
  is refused by contract 3.
- Gate: the new form's bytes equal the old form's for every row of the
  table, on mnv2 fp16, mnv2 int8 and ResNet50 fp16.

**Phase 2: sections on NPU + CPU** (the only mixed pair that runs today).
In three steps: A, rules and their resolution
([done](#phase-2-step-a-results-2026-11-28)); B, the sections themselves,
the matcher check and the board split
([done](#phase-2-step-b-results-2026-11-28), without a separate sections
pass or `rocket-assign-devices`; see there); C, `--cpu` through sections
byte-identical to `spec::neutralize`, then retire it.
- `rocket-assign-sections`, the section check in `admitted`,
  `rocket-assign-devices`, and strict errors by ONNX node.
- Gates:
  - lit tests for each selector, precedence, the fused-location refusal,
    and the boundary transfer;
  - mnv2 with one block forced to the CPU: exact on the board against the
    same split computed by hand, plus the audit's boundary byte count;
  - `--cpu` through sections byte-identical to `spec::neutralize`, then
    retire neutralize.

**Phase 3: numerics per section.** *Done 2026-11-29: QDQ sections run in
float ([results](#phase-3-results-2026-11-29)), and float sections are
quantized by `rocket-quantize`
([results](#phase-3-int8-sections-results-2026-11-29)). Still open: fp16 on
the CPU and fp16 GPU sections, both refused by `numerics.rs`.*
- The numerics field, per-section `rocket-quantize` (#133), and fp16 GPU
  sections.
- Gate: an int8 backbone with an fp16 head, exact on the board against ORT
  running the same mixed QDQ model.

**Phase 4: the GPU in mixed modules** (runtime work).
- Binding type-check and foreign-binding staging in the Rocket HAL. **Done
  2026-11-29; see [results](#phase-4-npu--gpu-results-2026-11-29).**
- A gpu + cpu board gate. **Done 2026-11-29; see
  [results](#phase-4-gpu--cpu-results-2026-11-29).**
- An npu + gpu + cpu board gate. **Done 2026-11-29; see
  [results](#npu--gpu--cpu).**
- Flip contract 3's rows only as each gate passes.

**Phase 5: static cost policy**, only if a measured case needs it.
- First case: P7 depthwise, admitted and slower on the NPU.
- A cost table in the NPU profile that the default policy reads.
  Deterministic by construction: a table, not a timing.

Phases 0 and 1 are small and each has a byte-exact gate. Phase 2 is the
core of the work. Phase 4 is the only one that needs runtime changes, and
it's the one with the least measured payoff (contract 3, spike §7). That's
why it comes after the parts that pay on NPU + CPU.

## Phase 0 results (2026-11-28)

What changed:

- **`--module-name`, default `module`** (the plan said `model`). Measured
  first: the VM module was *already* called `module`, because the bytecode
  writer falls back to that for an unnamed `builtin.module`. Only the CPU
  executables took the file stem, through IREE's `guessModuleName`
  (`renamed_linked_embedded_elf_arm_64.so`). `module.main_graph` is what the
  accuracy gate's `eval_classifier` and the rocket-runtime bindings call, so
  `model` would have broken every caller for nothing. The driver now sets
  `sym_name` right after parsing, so executables are `module_linked`.
  `--module-name` must be a plain identifier.
- **File positions are stripped, `NameLoc`s kept.** The leak was wider than
  "Where we are" says. Three paths reached the bytes: the input's, through
  every parser-assigned `FileLineColLoc`; the **transform spec's**, through
  the ops the spec builds; and the input's **directory**, which the CPU ELF's
  DWARF records as the compile directory. They landed in the VM source map
  and in the ELF's `.rodata` (IREE's export source table) and debug sections.
  The fix walks every op and block argument and rewrites each location with
  file positions replaced by `UnknownLoc`, keeping each `NameLoc`, `FusedLoc`
  and `CallSiteLoc` around what's left. It runs at the `flow` stop, after the
  decision record (preprocessing) and layout record (flow) are read and before
  codegen copies locations anywhere. So `audit`, and `--report-json` on a
  compile, still print `file:line:col` for an input with no names. The source
  map stays on: with a named import it maps each VM op to an ONNX node, which
  is content.
- **`--llvmcpu-target-triple` defaults to `aarch64-linux-gnu`.** `host` asks
  for IREE's host default instead. Both are recorded.
- **Build record**, as module metadata (`iree.reflection` on the module, so
  `iree-dump-module --output=metadata` prints it). Every value is a string,
  because that is all the bytecode writer keeps:

  | key (`rocket.build.`) | value |
  |---|---|
  | `format` | `1` |
  | `input` | sha256 of the input file |
  | `transform_spec` | sha256 of the spec *as this invocation rewrote it*, so `--no-offload`, `--elementwise`, `--batch-matmul` and device renames are all in it |
  | `iree_flags` | every IREE flag the driver set, in order, minus the spec path and with `iree-lld`'s path elided |
  | `driver_passes` | the passes the driver runs between phases (`rocket-pin-unclaimed-dispatches,rocket-assign-layout,rocket-pack-weights`) |
  | `rocket_compiler` | crate version |
  | `iree_compiler` | API version, `ireeCompilerGetRevision()` (empty for every build here, so `unknown`), and the sha256 of `libIREECompiler.so` itself |
  | `rocket_plan_abi` | `ROCKET_PLAN_ABI_VERSION` the driver was built against. The library checks its own plugin against its own planner; the library hash is what pins the pair |
  | `llvmcpu_target_triple`, `llvmcpu_target_cpu` | as given |
  | `llvmcpu_target_cpu_features` | the features added to the CPU's own: `+dotprod` for an aarch64 triple by default, `none` when nothing is added ([qdq-bert-profile.md](qdq-bert-profile.md), "Lever 1, measured") |
  | `int8_data_tiling` | `attention` (int8 batch matmuls on the `mmt4d` ukernel; the aarch64 default), `all` or `off` |
  | `ranges` | `none` (room for the calibration hash) |

  No timestamps, no paths. The record describes the resolved configuration,
  not the command line, which is what Phase 1's "new form = old form's bytes"
  gate needs.
- **Everything is in the Rust driver.** `libIREECompiler.so` exports the MLIR
  C API, so the driver exports the module from the invocation
  (`ireeCompilerInvocationExportStealModule`), edits it, and imports it back.
  No plugin change was needed. That is also what lets the CI gate run
  against the last nightly's library.
- **Name-preserving import, route (a).** `tools/import_onnx_named.py` runs
  the same steps as `iree-import-onnx`, using its own argument parser and
  model loader, and prints with `enable_debug_info=True`. `tools/import_onnx.py`
  calls it under whichever Python has `iree.compiler` (its own,
  `$IREE_IMPORT_PYTHON`, or the interpreter behind `iree-import-onnx` on
  `PATH`). With its locations removed, the named `.mlir` is byte-identical
  to `iree-import-onnx`'s for all three models. `bind_symbolic_dims` now
  strips the argument's `loc(...)` from the type it copies.
- **Thread count:** there is no `-j`. The gate runs the second compile under
  `taskset -c 0`, which caps LLVM's and MLIR's thread pools at one thread.

Gates, with a scratch `libIREECompiler.so` relinked from this tree's plugin
(all 29 objects, its TableGen output and `librocket_plan_ffi.a`), so its
plugin is exactly main's. "main" below is main's `rocket-compiler`, given
`--llvmcpu-target-triple aarch64-linux-gnu` so both default the same way.

- **Path independence.** `tools/check_determinism.sh`: the second compile
  uses a renamed copy in another directory, a relative path, another working
  directory, a copied spec at another path, and one CPU.

  | input | main | this branch |
  |---|---|---|
  | mnv2 int8, stock import | 4,747,568 of 4,887,871 bytes differ | identical |
  | mnv2 int8, named import, NPU and `--no-offload` | -- | identical |
  | mnv2 fp16, stock and named, both arms | -- | identical |
  | ResNet50 fp16, stock and named, both arms | -- | identical |
  | `tiny_cnn` fixture (3 NPU + 4 CPU sites) | 27,634 bytes differ, sizes 34,555 vs 34,363 | identical |
  | `rocket_conv_layout.mlir` (no locations) | -- | identical |

  `strings` finds no path in any output. CI runs the fixture and the lit
  input, both arms, on every pull request (`ci.yml`, `same model, same
  bytes`; [ci.md](ci.md)). The same four runs pass against the
  2026-11-28 nightly's library and spec.
- **Audit names.** Every candidate row names its node: ResNet50 fp16 54/54
  (`dense_conv2d at /layer1/layer1.0/conv1/Conv`), mnv2 fp16 53/53, mnv2 int8
  53/53 (`/features/features.0/features.0.0/Conv_quant`). `--report-json`
  carries the same in `location`. The existing formatter already read a
  `NameLoc`, so the audit needed only a test.
- **No regressions.**
  - Lit: 63/63.
  - `cargo test -p rocket-compiler`: 64 pass (57 before; one triple test rewritten, seven new).
  - `cargo fmt --check` is clean, and so is `cargo clippy -p rocket-compiler`.
  - Dispatch sites per op kind are identical on all six model/arm pairs, for
    main, this branch on the stock import, and this branch on the named
    import: mnv2 fp16 54 NPU + 4 CPU / 90 CPU, mnv2 int8 54 + 23 / 64,
    ResNet50 fp16 56 + 21 / 92.
- **What changed in the bytes against main, same input.** The Rocket
  executables and every constant/weight segment are byte-identical. What
  differs:
  1. the module's attributes: the build record is new;
  2. the debug database: file positions gone;
  3. the VM bytecode: one `vm.fail` message that names the CPU executable
     (`mnv2_int8_linked` -> `module_linked`), which shifts the function
     descriptors after it;
  4. the CPU ELF: its name, the input path in `.rodata` (192 B shorter, which
     moves `.text`; the code is the same apart from one `adr` into `.rodata`
     and branch targets printed at the shifted base), and the DWARF file and
     directory names (`.debug_line` halves).
- **Board** (orangepi, 7.3.6, 600 MHz, runtime unchanged by this work): main's
  build of each model against this branch's renamed, named build, NPU arm,
  same input. mnv2 int8, mnv2 fp16 and ResNet50 fp16 outputs are
  **bit-identical**.

Differently from the plan, or left open:

- **Layout-edge rows don't name nodes yet.** The audit's layout section
  prints `rocket_conv2d_transform_spec.mlir:6236:18` (stripped from the
  module, so it is no leak). *Corrected in Phase 2 step B:* the dispatch does
  carry its node. Inlining the spec's template leaves a call-site location
  whose callee is the template and whose caller is the matched op's NameLoc;
  all 54 Rocket dispatches of mnv2 int8 name theirs. *Fixed 2026-11-29:*
  `decisions::describe_location` parses MLIR's location syntax (aliases,
  nested aliases, call sites, fused locations, names with a child) and
  prefers a call site's caller. On mnv2 int8 the layout section went from
  36 spec positions to 36 node names, and all 53 layout edges in
  `--report-json` now carry one.
- **The CI gate covers the driver, not the plugin.** It borrows the last
  nightly's library and spec, so a plugin or spec change is only covered
  after it merges and a nightly builds it.
- **`rocket_compiler` is the crate version only**, not a commit. The library
  and spec hashes pin the rest. A driver change between versions isn't told
  apart.

## Phase 1 results (2026-11-28)

What changed:

- **`--npu`, `--cpu`, `--gpu`** on `compile` and `audit` (`rocket-compiler/src/devices.rs`).
  Each allowed set resolves, before anything else runs, to the arguments of
  the flag form it replaces:

  | device set | resolves to |
  |---|---|
  | none, or `--npu --cpu` | the default |
  | `--cpu` | `--no-offload` |
  | `--gpu` | `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device`, with `--iree-vulkan-target=valhall3` appended last among the pass-through flags (where the spike and `tools/mixed_device_gate.py` write it), unless one is passed through already |
  | `--npu` | the default, then a refusal (below) |
  | `--gpu --cpu` | refused: no board gate yet |
  | `--npu --gpu`, `--npu --gpu --cpu` | refused: crashes at run time (contract 3 names the HAL gap) |

  Contract 3 is one `match` in `DeviceSet::runtime_contract`, so a row flips
  in one place when its board gate passes.
- **"A vmfb never references a device that wasn't asked for" held already.**
  IREE drops a device nothing is placed on. A `--no-offload` module has no
  `rocket` reference left (0 in its disassembly, 9 in the NPU arm's), and it
  runs on the board with `--device=local-task` alone. So `--cpu` can both
  equal `--no-offload` byte for byte and keep that promise.
- **`--npu` alone is decision 4's recommendation.** It compiles like the
  default and, right after the pin, refuses with every dispatch the pin put
  on the CPU and the ONNX nodes in its location, read through the MLIR C API
  before locations are stripped. `audit --npu` prints its report first. On
  the fixture:

  ```text
  error: --npu: 4 dispatch(es) have no device in this set; the NPU does not run them and no CPU was asked for. Add --cpu to place them there.
    @tiny_cnn$async_dispatch_0_elementwise_transpose_16x1024_f32xf16: /stem/Conv
    @tiny_cnn$async_dispatch_1_reduction_64x1024_f32: /pool/GlobalAveragePool
    @tiny_cnn$async_dispatch_2_elementwise_1x10_f16xf32xf32: /head/Gemm
    @tiny_cnn$async_dispatch_3_softmax_10xf32_dispatch_tensor_store: /head/Softmax
  ```

  Even a lone f16 matmul leaves its f32 conversion on the CPU, so **no input
  compiles under `--npu` today**. Whether a module that did would still name
  the CPU device for host-side work (fills, transfers) is untested.
- **Old and new spellings can't be mixed.** `--npu --cpu --no-offload` or
  `--cpu --cpu-device-backend=vulkan` is an error that says which is which.
  The old flags on their own still work.
- **The build record says `none` for the llvm-cpu triple and CPU** when the
  backend isn't `local`, since nothing in such a module uses them.
- **Not in Phase 1:** `--fallback` only means something with GPU and CPU in
  one set, which is refused. `--strict` widens in Phase 2. `--place` is
  Phase 2.

Gates:

- **Byte equality, every allowed row, on all three models** (named
  imports). The default and `--cpu` rows used the main-exact scratch library
  from Phase 0. The `--gpu` row used the only `vulkan-spirv` build here, the
  panvk spike's scratch compiler: its plugin predates `rocket-fuse-qdq-conv`,
  so it ran with the spec from `4bb25b0`, the newest one whose passes it
  registers. Old and new forms always share a library and spec, so the
  comparison is of the driver only.

  | model | default = `--npu --cpu` | `--no-offload` = `--cpu` | GPU arm = `--gpu` |
  |---|---|---|---|
  | mnv2 fp16 | identical | identical | identical (11,147,277 B) |
  | mnv2 int8 | identical | identical | identical (8,078,079 B) |
  | ResNet50 fp16 | identical | identical | no module: both spellings fail with the same five errors (below) |

  ResNet50 on Valhall fails in IREE's `vulkan-spirv` codegen, after about
  27 minutes, identically under both spellings. Five dispatches need more
  than the Mali's 32 KB of workgroup shared memory: the `layer3` and
  `layer4` 3x3 convs use 147,520 and 294,976 bytes, and the `layer4`
  downsample's reduction uses 65,600. The error names the ONNX node
  (`loc("/layer4/layer4.0/conv2/Conv")`), thanks to Phase 0's named import.
  So the GPU row is checked on the two mnv2 models and the fixture, and a
  `--gpu` ResNet50 needs IREE's Valhall conv tiling fixed first. That is the
  same untuned lowering the spike measured at 6.7 GFLOP/s.

  The default and `--cpu` hashes also equal Phase 0's builds of the same
  imports, so Phase 1 changes no existing module's bytes.
- **Fixture, both locally and in CI:** `tools/check_device_forms.sh` on
  `tiny_cnn.mlir`. It checks the default and `--cpu` rows, the `--npu`
  refusal, and that `--gpu --cpu` and `--npu --gpu` are refused. `--gpu-row`
  adds the GPU row, which passes locally against the spike's compiler. The
  first try at that row diverged when other `--iree-flag`s were present: the
  Valhall target was being put first, the old spelling writes it last.
- **Tests:** `cargo test -p rocket-compiler` 71 pass (64 before). `fmt` and
  `clippy` are clean. Lit is unaffected: no plugin or spec change.

## Phase 2, step A results (2026-11-28)

What changed:

- **Selectors are resolved in the Rust driver, on the torch-level IR right
  after parsing, not in the spec pass the plan sketched** (decided with the
  user). By the spec's preprocessing an ONNX op type is gone (a Conv is
  `linalg`) and tensor names never reached the IR. Right after parsing, an
  import is still one `torch.operator "onnx.<Op>"` per node, named by its
  NameLoc, with the graph's edges as SSA uses. `rocket-compiler/src/placement.rs`
  reads that graph through the MLIR C API, and resolves and reports the
  rules. Step B hands the per-node result to the C++ pass, which only has to
  map ops to nodes by their NameLoc.
- **The importer records tensor names.** `tools/import_onnx_named.py` writes
  `rocket.onnx.node_outputs` on the module: node name -> its output tensor
  names, in result order. That is what `between:` needs. The driver reads it
  and removes it before any pass, so a module's bytes change only in the
  record's input hash: mnv2 int8 imported both ways differs in exactly
  `rocket.build.input`. A node with no name gets `<OpType>_<index>`. Plain
  `iree-opt` and `iree-compile` accept the attribute.
- **`--place RULE|FILE`**, repeatable, on `compile` and `audit`. A value with
  whitespace in it is a rule; anything else is a file, one rule per line,
  `#` comments. Rules are `DEVICE [NUMERICS] SELECTOR`:
  - `nodes: GLOB...`, where `*` crosses `/` and `?` is one character;
  - `op: TYPE...` (`Softmax` or `onnx.Softmax`);
  - `between: START[, ...] -> END[, ...]`: every node that is downstream
    of a start tensor and upstream of an end tensor (inclusive). A start
    tensor's producer is the boundary, outside; an end tensor's producer is
    inside.

  `onnx.Constant` ops (every initializer) are data, not placeable nodes.
  Numerics (`fp16`, `int8`, `f32`) are parsed and recorded; Phase 3 applies
  them.
- **Errors:** a rule that matches no node; a device outside the device set;
  an unknown tensor; `between:` on an import with no tensor names ("re-import
  it"); any rule on a module with no node names at all. Each names the rule
  by its file and line, or `--place #k`.
- **`audit --place`** prints every rule with its match count, then one row
  per node: name, ONNX op type, device, numerics, and the rule that placed it
  (or `default`). `--report-json` gains `node_placement`. **`compile
  --place`** resolves the rules, then refuses: nothing applies them yet, and
  compiling as if they weren't there would be the silent wrong answer.

Gates:

- `cargo test -p rocket-compiler`: 81 pass (71 before), 10 of them the
  selector language. They cover parsing and its errors, globs, last-wins,
  `between:` from a node output and from a graph input, nothing-matched, a
  device outside the set, missing names or tensors, rule files, and the report.
- On the board set: `npu nodes: *` then `cpu nodes: /features/features.3/*`
  on mnv2 int8 places 92 nodes, 6 of them in block 3 on the CPU.
- CI (`same model, same bytes` job): the fixture's audit with
  `npu nodes: *`, `cpu op: Softmax` and `cpu between: stem_relu -> proj`
  puts Softmax and `/proj/Conv` on the CPU and the rest on the NPU, and a
  typo rule fails. The determinism and device-form checks still pass on the
  regenerated fixture, against the nightly package.

Left for step B. These are things the resolution can't see:
- a fused location that spans two sections;
- whether a node in an NPU section is one Rocket claims;
- the boundary transfers and their byte counts.

ORT's QDQ naming also means a block glob (`/features/features.3/*`) leaves out
that block's own `..._DequantizeLinear` boundary nodes, which ORT names after
the tensor they convert. A rule writer will want `between:` for those.

## Phase 2, step B results (2026-11-28)

What changed:

- **No `rocket-assign-sections` pass, no `flow.tensor.transfer`, no
  `rocket-assign-devices`.** On NPU + CPU, a node goes to the CPU when no
  NPU matcher claims it. The existing pin then puts the dispatch on the CPU,
  and IREE's affinity analysis handles the crossing over the topology's
  unified-memory links, as it already did for every unclaimed op. So placing
  a node on the CPU means making the matchers decline it, and nothing else.
  A transfer op starts to matter when the GPU joins (Phase 4), not here.
- **Sections travel by location.** Right after parsing, the driver writes
  `rocket.sections` on the module: node name -> device, for every node a rule
  placed. The spec's rewrites rebuild ops but keep their locations (often as
  a fused or call-site location), so the check reads the op's location names.
  Attributes would have been lost. The driver removes the attribute after
  the pin.
- **The check, in C++:**
  - `transform.rocket.match.admitted` declines an op whose location names a
    node placed off the NPU (the 92 convolution and matmul matchers).
  - A new predicate, `transform.rocket.match.npu_section %root`, does the
    same for the 16 pooling and element-wise matchers, which carry no
    `admitted`. It was inserted into each one by a script, after its
    `operation_name` line.
  - A first try put the check in `match.dim_bounds` instead. Those matchers
    bound their *operands*, whose defining op is a pad or a collapse, not the
    pool, so the lit test caught it still claiming the pool.
  - Without `rocket.sections` every check passes, so builds without
    `--place` keep their bytes (below).
- **Verified after the pin, by node, in the driver**
  (`rocket-compiler/src/sections.rs`). Each `flow.dispatch`'s location names
  its nodes: a Rocket one through its call-site caller, an IREE-formed one
  through its fused location. The compile fails, listing every case, when:
  - a node placed on the CPU is in a Rocket dispatch, because a matcher
    without the check took it;
  - a node placed on the NPU is in no Rocket dispatch and in a CPU one. The
    message carries the planner's reason when the node is a convolution or
    matmul candidate (`... the planner refused it [status]: detail`), and
    otherwise says no Rocket matcher claimed it;
  - one dispatch names nodes that rules put on two devices;
  - a rule-placed node with no dispatch of its own was folded into one on
    the other device. This is an epilogue: `cpu nodes: /stem/Relu` alone
    leaves the ReLU inside its NPU conv, because the conv matchers check the
    conv, not the fused epilogue. It is decided only when all of the node's
    producers ran on one device, and never for shape-only ops (Reshape,
    Flatten, ...).

  With a plugin that predates the matcher check (the nightly's, today), a
  rule that moves a node fails here instead of building the wrong placement.
- **The audit**, with `--place`:
  - each node's row gains `runs on npu | cpu | npu (folded) | cpu? (folded)`;
  - a "Device boundaries" section lists every tensor crossing between the
    devices, with its size in bytes per inference (from the ONNX types, so an
    fp16-demoted tensor is counted at f32);
  - `--report-json` gains `ran_on` and `boundaries`;
  - conv/matmul candidates a rule placed read `-> CPU [placed]` with the
    rule, and count neither as accepted nor as declined.

  `--strict-offload` with a rule that places anything off the NPU is refused
  as contradictory, until `--strict` replaces it.
- **Build record:** `rocket.build.placement` is `none`, or the sha256 of the
  resolved (node, device, numerics) list.
- **Fixed on the way:** `audit --npu` (Phase 1) looked for leftover
  dispatches after the pipeline had passed `flow`, so it never refused. Both
  subcommands now read the dispatches right at the pin.

Gates, with a scratch library relinked from this tree:

- **Lit 64/64**, with `rocket_place_sections.mlir` new. It has the same
  classifier matmul three times: placed on the CPU it stays `linalg.matmul`;
  placed on the NPU, or by no rule, it becomes a Rocket dispatch. A max pool
  placed on the CPU is not claimed either, through `npu_section`.
- **`cargo test -p rocket-compiler`: 88** (81 before). They cover the
  checks, folded-node attribution, and boundaries.
- **No `--place`, no change.** main and this branch, both arms, on mnv2 fp16,
  mnv2 int8 and ResNet50 fp16:
  - dispatch sites are identical per op kind;
  - bytecode, source map, and every executable and weight segment are
    byte-identical;
  - only the build record differs: the library and spec hashes, and the new
    `placement: none`.
- **mnv2 int8, `cpu nodes: /features/features.3/*`:**
  - 51 Rocket sites (54 by default) and 27 CPU sites;
  - the three block-3 convs run on the CPU;
  - 3 boundary tensors, 526,848 bytes per inference, counting the input
    quantize, which is on the CPU by default too.
- **Board, bit-exact against the split by hand.** The ONNX was cut at block
  3's two boundary tensors into three submodels (`onnx.utils.extract_model`).
  Input -> block 2 and block 4 -> output were compiled by default, block 3
  `--cpu`, and they were chained on the board through raw uint8 tensors:

  | comparison | result |
  |---|---|
  | `--place` split vs the chain with block 3 on the CPU | **bit-identical** |
  | default NPU module vs the chain with block 3 on the NPU (the control) | bit-identical |
  | block 3's output, NPU vs CPU | 567 of 75,264 bytes differ |
  | NPU vs `--cpu` arms, logits | max \|diff\| 0.069 (all three have the same top-1) |

  The NPU and CPU int8 paths of this QOperator model are not bit-identical
  to each other, so "the split equals both arms" was never available. The
  hand split is the reference the plan asked for.
- **Determinism:** a `--place` build is byte-identical across paths, working
  directories and thread counts (`check_determinism.sh`, fixture and mnv2
  int8). The CI checks still pass against the nightly.

Left open:

- **Epilogue rules are refused, not honoured.** Putting a fused ReLU or
  quantize on another device than its op would need the epilogue-fusion
  rewrites to read sections too.
- **Folded-node attribution is a heuristic**: a node with producers on both
  devices shows its consumer's device with a `?`. The QDQ residual-add
  rewrite drops the `Add`'s location, so mnv2's residual adds always show as
  folded.
- ~~The CI job cannot test moving a node~~ *Closed by #156:* the CI job
  has a row that moves a node (`cpu nodes: /proj/*`), now that the nightly
  carries `npu_section`.
- `--strict` (every node on its first-choice device) is
  [below](#strict-results-2026-11-28), and so is step C
  ([results](#phase-2-step-c-results-2026-11-28)).

## Phase 2, step C results (2026-11-28)

What changed:

- **`--cpu` is a module attribute, not a rewritten spec.** The driver puts
  `rocket.no_npu` on the module right after parsing, and takes it off after
  the pin, alongside `rocket.sections`. `RocketSections.h` is the one reading
  of both, shared by three places:
  - the two matcher predicates (`admitted`, `npu_section`) decline every op;
  - `rocket-block-diagonal-grouped-conv` and `rocket-fold-constant-dequant`,
    the offload-only rewrites, stand down as for `offload = false`. That is
    the other half of what `neutralize` did, and the one that made the CPU
    arm 35% slower when it was missed (qdq-weight-fold, PR #122).

  The spec is no longer copied to a temporary file for `--no-offload`, `--cpu`
  or `--gpu`.
- **The spec is checked up front.** The driver checks the spec it is about
  to use, including one given with `--transform-spec`, and names every
  matcher that calls neither predicate.
  - Under `--cpu` (through `rocket.no_npu`) that is an error, the refusal
    `neutralize` made, now on the real path.
  - Under `--place` it is a warning, because the check after the pin decides
    node by node. A spec that predates `npu_section`, like the nightly's,
    still holds every rule whose nodes no unchecked matcher claims. The
    first CI run of this PR caught that: an error there refused the CI job's
    rules, which hold.
- **`neutralize`'s own safety check is now a test.** It refused to build a
  baseline from a spec with a matcher that carried no predicate it could
  defeat. Now `cargo test`, which runs in CI where lit does not, requires
  every matcher in every `foreach_match` list to call `admitted` or
  `npu_section`. It checks the shipped spec and its `--elementwise` and
  `--batch-matmul` variants. `assert_nothing_offloaded` (refuse a `--cpu`
  module with a Rocket executable) stays as the run-time guard.
- **Retired 2026-11-29** (the follow-up PR, after a nightly carried #151):
  - `spec::neutralize` and its tests are gone, and so is the fallback;
  - so is the `no_offload` attribute on `admitted`, which only the rewrite set.

  A library without `rocket.no_npu` is now refused for `--cpu`, with a
  message, rather than given a rewritten spec. `--cpu` output is unchanged
  apart from the build record's library hash, checked on mnv2 fp16/int8 and
  ResNet50 fp16. The CI job gained a row that moves a node
  (`cpu nodes: /proj/*`), which needs the nightly's `npu_section`.
- *(Superseded by the line above.)* **Not yet retired: `spec::neutralize` stays as a fallback** for a
  `libIREECompiler.so` that predates `rocket.no_npu`. The CI determinism job
  borrows the last nightly's library, which is a day behind any PR, so
  deleting it now would turn that job's `--no-offload` rows red until the
  next nightly. The driver tells the two apart in the pass that already
  hashes the library for the build record: the plugin's `rocket.no_npu`
  string is in it, or it is not. It says which path it took. Deleting the
  fallback, the `no_offload` attribute on `admitted` and `spec.rs`'s rewrite
  code is a follow-up for once a nightly carries this.

Gates:

All on named imports, with a scratch library relinked from this tree.

- **`--cpu` through `rocket.no_npu` against `spec::neutralize`** (this
  branch's library, against one without the marker, which takes the
  fallback):

  | model | bytecode, source map, every executable and weight segment | build record | CPU sites |
  |---|---|---|---|
  | mnv2 fp16 | identical | library and spec hashes differ | 90, unchanged |
  | mnv2 int8 | identical | library and spec hashes differ | 64, unchanged |
  | ResNet50 fp16 | identical | library and spec hashes differ | 92, unchanged |

  The spec hash differs because `--cpu` now records the shipped spec, not
  the neutralized copy; that is the point.
- **The fallback is today's baseline exactly:** this driver on a library
  without the marker against main's driver's `--no-offload` gives
  byte-identical modules on all three.
- **`--cpu` = `--no-offload`**, byte-identical on all three.
- **Default builds (NPU + CPU)** differ from main's only in the library hash.
- **Lit 65/65**, with `rocket_no_npu.mlir` new. Under `rocket.no_npu`:
  - the classifier matmul stays `linalg.matmul`;
  - the stem max pool goes unclaimed;
  - `rocket-block-diagonal-grouped-conv` leaves a grouped conv alone, even
    with its `offload` option on.
- **`cargo test -p rocket-compiler`: 91** (88 before). The new tests:
  - every matcher checks placement, on three variants of the shipped spec;
  - a matcher without a check is named;
  - the library scan finds the marker across a read boundary.
- **CI scripts:** `check_determinism.sh` and `check_device_forms.sh` pass
  against the nightly package, which takes the fallback, and against this
  branch's library, which takes `rocket.no_npu`.

## `--strict` results (2026-11-28)

What it does:

- **First choice:** a node's rule's device, or, for a node no rule places,
  the NPU when the NPU is in the set. `--strict` fails the compile when any
  node is elsewhere. So with it nothing falls back quietly, and a node meant
  for the CPU needs a rule. Rule-placed nodes were already held to their
  device by step B's checks; `--strict` adds every other node.
- **The failure** lists each node that fell back: its op type, the CPU
  dispatch it runs in, and the planner's reason for a conv/matmul. It gives a
  count by op type, and a rule to paste:

  ```text
  error: --strict: 2 node(s) fell back to the CPU instead of running on the NPU (GlobalAveragePool x1, Softmax x1). Place the ones meant for the CPU with a rule, e.g. --place 'cpu op: GlobalAveragePool Softmax':
    /pool/GlobalAveragePool (GlobalAveragePool) runs on the CPU in @tiny_cnn$async_dispatch_1_reduction_64x1024_f32
    /head/Softmax (Softmax) runs on the CPU in @tiny_cnn$async_dispatch_3_softmax_10xf32_dispatch_tensor_store
  ```
- **Exemptions:** shape-only ops (Reshape, Flatten, ...) run nowhere and are
  exempt. A device set without the NPU passes trivially. A module without
  node names fails with "import it with tools/import_onnx.py".
- **Alongside the older flag:** `--strict-offload` stays as it was
  (convolution and matmul candidates, no names needed). It is still refused
  together with an off-NPU `--place` rule, and the message now points at
  `--strict`.

What building it changed:

- **Nodes are read from inside CPU dispatches too.** IREE names a dispatch
  after its root op alone. mnv2 int8's residual `Add`s are fused into the
  *next* block's input relayout, so the dispatch named only that block's
  conv. The conv also has a Rocket dispatch, so every `Add` counted as NPU,
  and a first `--strict` run blamed only the input quantize. The driver now
  also reads the op locations in each CPU dispatch's outlined body (the
  `flow.executable` function its entry point names). Body names decide where
  a node ran. The "two devices in one dispatch" check still uses the
  dispatch's own location, because a CPU dispatch legitimately holds a CPU
  node and the relayout glue for the next NPU conv.
- That also corrects step B's boundary counts. The block-3 split of mnv2
  int8 now shows 27 crossing tensors (961,184 B per inference), not 3: the
  CPU residual adds, which the default build has as well, are now
  attributed. Its module bytes are unchanged apart from the build record's
  library hash.

Measured, default device set, named imports:

| model | `--strict` reports |
|---|---|
| mnv2 fp16 | 2 nodes: the input and output `Cast` (f32 <-> f16) |
| mnv2 int8 | 37: the 10 residual `Add`s with 16 `DequantizeLinear` and 10 `QuantizeLinear` around them (the int8 residual add is opt-in, so the default runs them on the CPU), plus the input `QuantizeLinear`. With `--place 'cpu op: Add QuantizeLinear DequantizeLinear'` it passes |
| ResNet50 fp16 | 26: 10 residual `Add`s, 14 `Relu`s, 2 `Cast`s |

Gates:
- `cargo test -p rocket-compiler`: 92. `fmt` and `clippy` are clean.
- No plugin or spec change.
- CI: on the fixture, `--strict` alone fails naming the pool and the
  softmax, and `--strict --place 'cpu op: GlobalAveragePool Softmax'`
  compiles. Checked against the nightly package; the existing CI steps still
  pass.

## Phase 3 results (2026-11-29)

Scope, decided with the user: `rocket-quantize`
([quantize-in-compiler-design.md](quantize-in-compiler-design.md)) is not
built, so nothing can quantize a float section. Phase 3 therefore starts
from a QDQ model and makes the other direction work: running a quantized
section in float. The fp16 GPU sections wait for Phase 4's mixed modules.

What a rule's numerics do now (`rocket-compiler/src/numerics.rs`):

| device | `fp16` | `int8` | `f32` |
|---|---|---|---|
| npu | float, or a QDQ section run in float | a QDQ section, int8 requant (the default for one) | refused: the NPU computes fp16 or int8 |
| cpu | refused: no CPU fp16 path yet | a QDQ section, IREE's integer math | float, or a QDQ section run in float |
| gpu | refused: not built | refused: float-only | float |

`int8` on a node that isn't quantized was refused here, naming
`rocket-quantize`. It now quantizes the section; see
[int8 sections](#phase-3-int8-sections-results-2026-11-29).

How a QDQ section runs in float:

- **On the torch IR, right after parsing**, every QuantizeLinear ->
  DequantizeLinear pair *inside* the section is removed, through the MLIR C
  API. A pair is inside when its Q reads a float-section node and every
  reader of its DQ is one. The tensor between two float nodes stays float.
  The section's boundary pairs stay, so it still reads the int8 codes the
  backbone wrote, and its output is quantized for whatever reads it.
- **`rocket.numerics`** (node -> numerics) goes on the module, read through
  `RocketSections.h`. Seven QDQ rewrites check it on their central op and
  leave a named node in float:
  - `rocket-fuse-qdq-conv`'s conv, depthwise conv and matmul;
  - `rocket-fuse-int8-requant-epilogue`;
  - the int8 residual add, max pool and global average pool.

  Without the check, a one-node section like a head `Gemm` sits between a
  DQ and a Q and would still be folded into an int8 conv. With it, the
  Gemm becomes an fp16 matmul.
- **`tools/dequantize_onnx_section.py`** applies the same pair rule to the
  ONNX, reading the float nodes from the compile's own `--report-json`. Its
  output is the "same mixed QDQ model" ONNX Runtime runs.

The gate: MobileNetV2 `ort_qdq` (stock ORT QDQ) with an fp16 head.
- **Rule:** `npu fp16 between:
  /features/features.18/features.18.2/Clip_output_0_DequantizeLinear_Output
  -> output_QuantizeLinear_Input`.
- **It selects** 7 nodes: GlobalAveragePool, Flatten and Gemm, plus the two
  Q/DQ pairs between them, both of which are removed.
- **The result:** the pool runs as an fp16 NPU pool and the Gemm as an fp16
  NPU matmul. The default build has 53 NPU sites, with the head as an int8
  1x1 conv; this one has 54.

| check | result |
|---|---|
| `--place` module vs the mixed ONNX compiled with no rules | bytecode, source map, every executable and weight segment identical; only the build record's input and placement hashes differ |
| the same, run on the board (first ImageNet eval image) | **bit-identical** |
| board vs ORT on the mixed model, whole network | same top-1 and top-5; max\|diff\| 0.337 = 5 output-quantization steps. The int8 default build vs ORT on the original model is also 5 steps: the backbone's int8 rounding dominates |
| head alone, identical int8 input (the codes from ORT's backbone), board fp16 vs ORT f32 | logits before the output Q: max\|diff\| 0.0063 on logits up to 8.2, about 8e-4 relative, as expected for an fp16 dot product over 1280 inputs. After the Q: 5 of 1000 logits differ, each by exactly one step; top-1 the same |

Also checked:
- **One-node section:** `npu fp16 nodes: /classifier/*` removes no pairs,
  and the rewrite check alone turns the Gemm from `dense_conv2d [int8_accumulator]`
  into `matmul [fp16]`.
- **CPU head:** `cpu f32 nodes: /classifier/*` puts it on the CPU.
- **Refusals:** `npu f32`, `cpu fp16` and `int8` on a float model are each
  refused with the reason.
- **Lit 66/66.** `rocket_place_numerics.mlir` is new: the same QDQ FC
  twice, with the one named in `rocket.numerics` left as a matmul. It fails
  against a library without the check.
- **`cargo test -p rocket-compiler`: 92** (89 before).
- **No `--place`, no change:** QDQ MobileNetV2, mnv2 int8 and ResNet50 fp16
  differ from main only in the build record's library hash.

Left open:
- Quantizing float sections (`rocket-quantize`): done, see the next
  section. fp16 on the CPU and fp16 GPU sections are still open.
- The CI job can't exercise the rewrite check until a nightly carries it,
  and there is no small QDQ fixture yet. Add both together.
- Removed Q/DQ nodes still appear in the audit table, as `(folded)`.

## Phase 3, int8 sections results (2026-11-29)

The other direction of Phase 3: `int8` on a section of a **float** model
quantizes that section with `rocket-quantize`
([quantize-in-compiler-design.md](quantize-in-compiler-design.md)), from a
ranges file `calibrate` wrote for the same rules.

```bash
rocket-compiler calibrate --input m.mlir --onnx m.onnx --calibration-inputs calib/ \
  --place 'npu int8 between: input -> /features/features.17/conv/conv.2/Conv_output_0' \
  --place 'cpu int8 op: Add' --output sec.ranges.json
rocket-compiler compile --input m.mlir --quantize-ranges sec.ranges.json \
  --place 'npu int8 between: input -> /features/features.17/conv/conv.2/Conv_output_0' \
  --place 'cpu int8 op: Add' --output m.vmfb
```

**Which nodes `--quantize-ranges` quantizes** (`numerics::QuantizeScope`):

| rules | quantized |
|---|---|
| none, or none with numerics | the whole model, exactly as before (no attribute is written) |
| some `int8` | only the nodes the `int8` rules place; the rest stay float |
| `fp16`/`f32` but no `int8` | the whole model minus those rules' nodes |

`int8` on a float node without `--quantize-ranges` is refused, naming
`calibrate`. `gpu int8` is still refused (contract 2). The third row
changes one combination: a float model compiled with `--quantize-ranges` and
an `fp16` rule. Before, the rule was silently ignored and its nodes were
quantized; now they stay float, and the old ranges file is refused by its
fingerprint.

**What landed:**

- **`rocket.quantize_sections`** (node -> `npu`, `cpu`, or `default` for an
  unplaced node) goes on the module right after parsing. It has to be that
  early: a shape set runs the pipeline to `abi`, which includes the input
  conversion where `rocket-quantize` runs, before `apply_placement`. Every
  node outside the scope goes into `rocket.numerics`, so the QDQ rewrites
  leave it float. Both attributes are removed with the others before codegen.
- **The planner** treats a node outside the scope exactly as
  `--quantize-exclude` treats it, with its own reason ("outside the int8
  sections"). So a section boundary is where an excluded node meets a
  quantized one, the case ORT's `nodes_to_exclude` already defines. A
  MaxPool outside the scope doesn't share its input's quantization, and an
  Add outside it doesn't read its skip operand through int8.
- **The fingerprint** mixes in the scope's node names, so a file calibrated
  for other sections is refused even where the taps agree. The devices are
  not in it: an NPU and a CPU build of one section share a file (the gate's
  two files are byte-identical).
- **Boundary conversions carry the consumer's location.** The QuantizeLinear
  of a float tensor an int8 op reads takes that reader's location when the
  two are in different sections. An int8 result read from another section is
  dequantized once per reading section, with that section's first reader's
  location. A section here is (device, int8 or float), from
  `rocket.quantize_sections` and `rocket.sections`. Without sections, the
  locations are the producer's, as before.
- **`calibrate --place RULE [--npu --cpu --gpu]`** resolves the rules on the
  import as `compile` does and writes the same attribute before listing taps.
- **The audit** prints, beside each node's placement, what `rocket-quantize`
  did with it: `[int8]`, `[int8: folded into its producer's quantization]`,
  `[int8: shares its input's scale and zero point]`, or `[float: <why>]`.
  The reasons are "outside the int8 sections (--place)", "rocket-quantize has
  no int8 form for Add", "its input is float", or the planner's own reason
  (`--quantize-exclude`, an unfoldable clamp). `--report-json`'s
  `node_placement` rows get a `"quantize"` field, only with sections. The
  pass writes this as `rocket.quantize_nodes`.

**The gate**: a float MobileNetV2 (Phase 0's prepared ONNX and its import)
with the backbone int8 and the head left fp16.

- **Rules:** `npu int8 between: input ->
  /features/features.17/conv/conv.2/Conv_output_0` and `cpu int8 op: Add`.
  - The section is 95 of the 100 nodes. The head is `features.18`'s conv and
    Clip, the pool, the Flatten and the Gemm, placed by the default policy.
  - The cut is after `features.17`'s projection conv, so the boundary has a
    real DequantizeLinear: an int8 result read by an fp16 conv.
  - The Add rule is needed. The ten residual Adds have no NPU matcher (the
    int8 residual add is opt-in), so with the NPU rule alone the compile
    fails, naming each one: "placed on the NPU ... runs on the cpu_device".
    That is Phase 2's hard constraint working. The CPU arm is `--cpu` with
    `cpu int8 between: ...`.
- **Ranges:** `calibrate --intra-op-threads 0` (to reproduce the Python
  script on this machine, as in Phase 1) over the accuracy gate's 500
  `calib.npy` images gives 62 taps. Python's whole-model `ours_pc` has 63.
  All 62 are equal to the Python dump, and the missing one is
  `features.18`'s Clip output.
- **The same split by hand:** `tools/quantize_onnx_int8.py --per-channel
  --exclude-node /features/features.18/features.18.0/Conv` on the f32 model,
  imported with `tools/import_onnx.py` and compiled with no rules. That gives
  51 QLinearConvs and 1 float conv, and its prepared ONNX has the same md5 as
  Phase 0's. ORT's own node exclusion is the reference. The Phase 3 QDQ-to-float
  rewrite cannot build this split: removing Q/DQ pairs leaves a conv's int8
  weights and drops its folded Clip.
- **Board:** `orangepi` at 600 MHz, Phase 1's runtime, Phase 0's 8 ImageNet
  images, one `iree-run-module` per run. The whole set was run twice, and the
  second run reproduced all 48 outputs byte for byte.

| check | result |
|---|---|
| section build vs by-hand build, NPU | **bit-identical, 8/8**; 23 CPU dispatches and 53 NPU candidates each |
| section build vs by-hand build, `--cpu` | **bit-identical, 8/8**; 64 dispatches each |
| `npu fp16 nodes: <head>` with no `int8` rule (the carve-out form, same ranges file: same scope, same fingerprint) vs by hand, NPU | bit-identical, 8/8 |
| the by-hand model plus Phase 3's `npu fp16 nodes: <head>` vs by hand, NPU | bit-identical, 8/8 |
| negative control: section build vs Phase 1's whole-model `ours_pc` (head conv int8) | differs on all 8, max\|diff\| 0.010-0.014; same top-1 |
| section build vs ONNX Runtime on the by-hand QDQ model, NPU | max\|diff\| 0.20-0.37; top-1 8/8 |
| the same, `--cpu` | max\|diff\| 0.10-0.16; top-1 8/8 |

The ORT gap is the same size as Phase 3's (0.337 there) and is the
backbone's int8 rounding. The NPU arm is further from ORT than the CPU
arm because its head is fp16.

**Unchanged without int8 sections.** Whole-model `--quantize-ranges` builds,
compiled by `main`'s driver and library and by this branch's, are
byte-identical except for the build record's library hash and the two zip
CRC32s that cover it. That holds for MobileNetV2 `ours_pc` and
`ours_cls_pc` and ResNet50 `ours_pc` and `ours_skip_cls_pc`, NPU and
`--cpu`: 8 of 8.

**Tests:**
- `rocket_quantize_sections.mlir` covers an int8 section in a float model:
  its taps, the per-node record, the boundary Q on the consumer's side, one
  DQ per reading section (in-section, default policy, CPU), and the lowering
  through iree-compile.
- `rocket_quantize_sections_fingerprint.mlir` covers a file refused when
  the sections widen without moving a tap, and when the attribute is dropped
  (the whole model). It also checks the plugin's own refusal of an int8
  section on the GPU, in both passes. Both tests fail against `main`'s
  library.
- Lit 84/84. `cargo test -p rocket-compiler` 132/132: the scope rules, the
  float-outside map, `int8` refused without ranges and on the GPU with them,
  and the audit record. `cargo fmt --check` is clean.

**What turned out differently:**

1. **"The conversion runs on the consumer's device" is a statement about
   locations, not about where the code executes.** The boundary Q and DQ
   carry the consumer's name, deterministically. But the NPU runs no
   standalone quantize or dequantize, so in the gate both still execute on
   the CPU:
   - each Q into an NPU conv runs inside the CPU dispatch of the Add that
     produces its input;
   - the DQ into the fp16 head conv runs in a CPU dispatch with the f16
     demotion (`elementwise_15680_i8xf16`).

   The by-hand build does the same, and `sections::check` accepts it. Where
   a conversion executes is decided by what the matchers claim, as for any
   op.
2. **An `npu int8` section must leave out what the NPU doesn't run.** Here
   that was the residual Adds, put in a `cpu int8` section of their own. The
   Adds stay float in either section, since `rocket-quantize` has no int8
   form for them without `--quantize-residual-skip`. They need a rule only
   because an `npu` rule is a hard constraint.

**Not covered:**
- **A shape set with int8 sections.** The attribute is written before the
  `abi` stop for that reason, but no set was compiled with one.
- **Other quantize options with sections:** `--quantize-per-tensor`,
  `--quantize-classifier` and `--quantize-residual-skip` weren't gated on the
  board. Lit covers the planner change, which is the same one for every
  option.
- **The CI job** can't exercise any of this until a nightly carries the
  plugin, as with Phase 3's rewrite check.

## Phase 4, NPU + GPU results (2026-11-29)

The Rocket HAL now takes another driver's buffers. Nothing changed in the
compiler except contract 3: the compile half of an NPU + GPU module already
worked (spike §6).

What a mixed module hands the Rocket HAL, and what it does with each:

- **A dispatch binding that is a Vulkan buffer.** Before, every binding was
  cast to `RocketBuffer` unchecked, and the first foreign one segfaulted.
  `buffer::is_rocket` compares the buffer's vtable with the driver's own,
  and `buffer::rocket_ref` resolves an IREE subspan of a Rocket buffer to the
  buffer it views. Anything else is staged by
  `command_buffer::stage_foreign_bindings`, at record time:
  - it allocates a `RocketBuffer` the binding's size from the device's
    allocator, and records a copy into it ahead of the dispatch;
  - the dispatch is recorded against that buffer instead;
  - if the dispatch writes it (its compaction target, or an output BO of its
    job), a copy back out is recorded after the dispatch.

  Doing it as a substitution keeps the rest of the dispatch path unchanged.
  Packing, staging onto other cores, chaining by DMA range and lazy
  compaction all see an ordinary Rocket buffer. The copy back counts as a
  dense read, so a staged output is always compacted.
- **A fill, update or copy naming a Vulkan buffer**, on a command buffer or
  as a queue operation. These were already done on the host, through IREE's
  generic `iree_hal_buffer_map_*`. What broke them is IREE's transient
  wrapper: Vulkan's `queue_alloca` returns one, and mapping it fails as soon
  as its `queue_dealloca` has been *queued* ("transient buffer has been
  queued for deallocation"). IREE queues that right after recording the
  buffer's last use, before the use runs. `buffer::host_view` maps the
  wrapper's staged backing instead, the way the Vulkan HAL resolves its own
  wrappers, and relies on the semaphores for ordering.
- **A DMA identity for a foreign buffer.** `dma_range` returns none, so a
  fill or copy into a Vulkan buffer is never mistaken for a cube a later
  dispatch could chain from. No dispatch names one directly any more.

One diagnostic came out of the debugging. A failed semaphore keeps only the
status code, so a failed Rocket queue operation reached `hal.fence.await` as
a bare `FAILED_PRECONDITION`. `device::fail_all` now prints the full status
first (`rocket: queue operation failed: ...`).

The gate, on the board (`tools/mixed_device_gate.py --skip-timing`). Each case
is a conv the NPU takes, followed by a softmax no Rocket matcher claims:

| case | `mixed` vs `cpu` | `mixed` vs `npu` | `npu` vs `cpu` |
|---|---|---|---|
| `conv_softmax_32` (32x32x512, 3x3) | max\|err\| 3.1e-4, 0 mismatches | 1.3e-7 | 3.1e-4 |
| `conv_softmax_56` (58x58x256, 3x3) | 2.1e-4 | 7.5e-8 | 2.2e-4 |

`mixed` is the NPU conv plus the GPU softmax; the residual against `npu` is
the GPU's softmax vs the CPU's. The gate now runs `mixed` as an ordinary arm
and fails if it does not run.

Rough, **unpinned** wall times, one process per run (the GPU devfreq could
not be pinned without sudo, so the gate's timed half did not run). They
include Vulkan device setup:

| case | `npu` (+ CPU softmax) | `mixed` (+ GPU softmax) | `gpu` |
|---|---|---|---|
| `conv_softmax_32` | 63-73 ms | 169-177 ms | 803-811 ms |
| `conv_softmax_56` | 49-53 ms | 152-163 ms | 732-750 ms |

So mixed runs, and loses to NPU + CPU here, as spike §7 predicted: the
softmax costs about 1 ms on either device, and the GPU adds its setup and a
copy at each boundary.

Also checked:
- **No change without a foreign buffer.** The rocket HAL CTS has 0 failures,
  the same skips as before, and is clean over `--gtest_repeat=50` on the
  queue suite. Five NPU modules give byte-identical outputs on the new
  runtime: the Phase 3 default, rule and mixed builds, MobileNetV2 f32 and
  MobileNetV2 `ort_qdq_pc`.
- **Contract 3:** `--npu --gpu` is allowed, and resolves to the flag form
  the gate's `mixed` arm uses. `tools/check_device_forms.sh --gpu-row` checks
  that the two build the same bytes; `--npu --gpu --cpu` and `--gpu --cpu`
  stay refused.
- **Device order.** With Rocket as the lead device, the Vulkan HAL refuses
  the Rocket-allocated inputs (`buffer is not backed by the Vulkan HAL`).
  That half is IREE's and is unchanged; run with the GPU first.

Left open:
- GPU + CPU sections and their board gate: done, see
  [below](#phase-4-gpu--cpu-results-2026-11-29). NPU + GPU + CPU is open.
- Importing Rocket BOs into Vulkan instead of copying (spike §6, option 2).
- `queue_read`/`queue_write` against a transient wrapper go through
  `iree_hal_file_*`, which does not resolve it. Nothing in a mixed module
  issues one today.

## Phase 4, GPU + CPU results (2026-11-29)

`--gpu --cpu` keeps the CPU as the fallback and makes the GPU a third target
device (`gpu_device=vulkan`), which only nodes a `--place 'gpu ...'` rule
names reach. Nothing in IREE does that by itself. A hand-built module (the
softmax pinned to `@gpu_device` at `flow`) showed three gaps, then the board
showed three more.

In the compiler:
- **The GPU device has to survive.** IREE creates a device global per
  `--iree-hal-target-device` and deletes, during global optimization, every
  one nothing references. Until the pin runs at `flow`, nothing references
  `@gpu_device`. The pin then names a global that is gone, and
  `MaterializeInterfaces` segfaults.
- **Stream has to know the devices share memory.** Without a topology link,
  an allocation both devices touch is placed `#hal.device.optimal<[@cpu_device,
  @gpu_device]>`, and `hal.allocator.resolve_memory_properties` on that fails
  to legalize.
- **Dispatch formation must not fuse across a section boundary.**

`rocket-assign-sections` (new, `RocketAssignSectionsPass.cpp`) does all
three right after preprocessing. The driver runs it by name, like the pin. It:
- puts a `flow.tensor.transfer` to the GPU on every tensor a GPU-section op
  reads from outside the section, and one to the CPU on every result read
  outside it;
- adds GPU <-> CPU links (`unified_memory`, `transparent_access`) to
  `stream.topology`, and GPU <-> NPU links when the spec has already linked
  an NPU.

With the topology saying the memory is shared, Stream elides the copies, so
the transfers cost nothing at run time. The pin takes a `gpu-device` option
and puts a dispatch on the GPU when every placed node its location names
is on the GPU. A lit test, `rocket_assign_sections.mlir`, runs both
passes. It has to declare two different devices: two identical `local`
devices are merged into one global by `iree-util-fold-globals`, and with
them the GPU section.

On the board:
- **Patch 0001 missed local-task.** local-task maps every dispatch binding
  with `IREE_HAL_MEMORY_ACCESS_ANY`, which carries neither READ nor WRITE.
  The patch invalidated only on READ and flushed only on WRITE. A CPU
  convolution reading a Vulkan buffer was off by 4.4, and the GPU never saw
  what the CPU wrote. The patch now treats ANY as both.
- **Direct bindings need a persistent mapping.** local-task maps a direct
  (non-binding-table) binding once, at record time, persistently. A Vulkan
  buffer refuses that (`MAPPING_PERSISTENT`), and a persistent map would
  skip the per-execution invalidate and flush anyway. The Rocket HAL needs
  direct bindings (`--iree-hal-indirect-command-buffers=false`, a global
  flag), so binding tables were no way out for NPU + GPU + CPU. Patch 0004
  binds such a buffer late instead, the way local-task already binds its
  own transients: mapped (scoped) only while the queue executes. A buffer
  that could be mapped persistently takes the old path, so nothing that ran
  before changes.
- **Vulkan's transient wrapper, again.** The trap the Rocket HAL hit in
  NPU + GPU: Vulkan marks a `queue_alloca` wrapper dealloca-queued as soon
  as it accepts the dealloca, before the CPU's use runs, and local-task's
  map of the wrapper then fails. Patch 0004
  (`0004-local-task-foreign-buffers.patch`) maps the staged
  backing of a wrapper whose dealloca is queued. local-task never marks its
  own transients that way, so they take the old path.
- **The outputs have to be the GPU's.** `iree-run-module` copies results to
  the host with its lead device, and Vulkan refuses to copy from a
  local-task allocation. That is what a CPU section's output was. The
  section pass also puts every `hal.tensor.import` and `hal.tensor.export`
  on the GPU, so the module's I/O is Vulkan memory that the CPU maps.

The audit had one fix too. A node's device is now the device of the dispatch
rooted at it; a dispatch that only fused the node into its body counts only
when no dispatch is rooted there. IREE moves a layout transpose (in the
producer's location) across a section boundary, so the GPU dispatch after a
section named its CPU producer too. For an NPU plus one other device this
is the old rule, since a Rocket dispatch has no body.

The gate, on the board (`tools/gpu_cpu_section_gate.py`), runs Conv 3x3 ->
Softmax -> Conv 1x1 in f32, 64 channels, 56x56. Each mixed arm's placement
is checked off the audit:

| arm | placement | vs ONNX Runtime | vs `cpu` |
|---|---|---|---|
| `cpu` (`--cpu`) | all CPU | 2.2e-7 | |
| `gpu` (`--gpu`) | all GPU | 2.2e-7 | |
| `gpu_softmax` (`--gpu --cpu --place 'gpu op: Softmax'`) | softmax on the GPU, both convs on the CPU | 2.2e-7 | 6.0e-8 |
| `gpu_tail` (`--gpu --cpu --place 'gpu nodes: /conv2/*'`) | the last conv (the graph output) on the GPU | 2.2e-7 | 0 (bit-identical) |

All mismatch counts are 0 at atol 1e-4, rtol 1e-3. The audit prices the
boundaries: `gpu_softmax` has two tensors crossing (the convolution's
output in, the softmax's out), 802816 bytes each; `gpu_tail` has one, the
softmax's output into the GPU, 802816 bytes. The gate prints these. No timing worth quoting:
the gate's wall times include an ssh round trip and were taken unpinned.
The spike already priced a device boundary against the ~1 ms these
sections cost (spike §7).

Also checked:
- **NPU + GPU on the new runtime:** `tools/mixed_device_gate.py
  --skip-timing` passes both cases, with the same max|err| as before
  (mixed vs `npu` 1.3e-7 and 7.5e-8).
- **No other set changes:** `tools/check_device_forms.sh --gpu-row` matches
  every row. `--gpu --cpu` and `--npu --gpu --cpu` have no older spelling, so
  neither is a row of its own, and the refused list is gone.

### NPU + GPU + CPU

`--npu --gpu --cpu` is the default compile plus GPU sections: the spec's
matchers claim what they claim, a `gpu` rule's nodes go to the GPU, and the
rest goes to the CPU. Nothing in the compiler was new beyond the GPU + CPU
work: `rocket-assign-sections` adds GPU <-> NPU links when the spec has
linked the NPU, and the command buffers stay direct for the Rocket HAL. The
runtime needed patch 0004's late binding (above). Run it with the GPU first:
`--device=vulkan://... --device=rocket --device=local-task`.

The gate's two NPU arms, on the same model:

| arm | placement | vs ONNX Runtime | vs `npu_cpu` |
|---|---|---|---|
| `npu_cpu` (`--npu --cpu --place 'cpu nodes: /conv2/*'`) | conv1 NPU, softmax CPU, conv2 CPU | 1.0e-4 | |
| `npu_gpu_cpu` (`--npu --gpu --cpu --place 'gpu op: Softmax' --place 'cpu nodes: /conv2/*'`) | conv1 NPU, softmax GPU, conv2 CPU | 1.0e-4 | 6.0e-8 |

The NPU arms are held to ONNX Runtime at the NPU's fp16 bound (atol 2e-3,
rtol 2e-2, as `tools/mixed_device_gate.py`), and to each other at the f32
one (atol 1e-4, rtol 1e-3): they share the NPU convolution and differ only
by the GPU's softmax. Both have 0 mismatches. The audit prices each
boundary: `npu_gpu_cpu` has two tensors crossing, the convolution's output
into the GPU and the softmax's out of it, 802816 bytes each.

## Decisions to make

1. **Selector precedence**: last rule wins, with the audit showing the rule
   per node (recommended: short files), or overlap is an error (safer, more
   verbose). **Built as last rule wins** in Phase 2 step A.
2. **Fallback default when both GPU and CPU are in the set**: CPU
   (recommended: measured), or GPU (what a user listing `--gpu` might
   expect). **Built as CPU** in Phase 4: with `--gpu --cpu` (and `--npu
   --gpu --cpu`) only the nodes a `gpu` rule names reach the GPU, and
   `--fallback gpu` is not built. The measurements agree: the spike's
   `vulkan-spirv` conv runs at a shape-insensitive 6.7 GFLOP/s and the NPU
   is 36-60x faster (spike §7), and on the Phase 4 gate the all-GPU arm is
   the slowest of the six. Nothing measured yet would pick the GPU for
   leftovers.
3. **Who imports ONNX**: `iree-import-onnx` with debug info (recommended
   now), or rocket-compiler through `onnx_c_importer` (Python-free compile,
   bigger build). **Settled for now as (a)**: Phase 0 built it as
   `tools/import_onnx_named.py`.
4. **Whether `--npu` alone is allowed.** *Phase 1 built the recommendation
   below; revisit it if it gets in the way.* It will fail for almost every model,
   since softmax and friends have nowhere to go. Recommended: allow it, as an
   explicit way to ask "what doesn't run on the NPU?"; the error lists every
   node.
