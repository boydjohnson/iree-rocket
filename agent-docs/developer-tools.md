# Developer tools

Everything needed to build this repository, compile a model with it, profile a
run on the board, and run the gates that keep it honest. Split out of
`README.md`, which now covers only what the repo is and what CI does.

All paths are relative to the repository root. The other documents this one
refers to live there too: [`LIMITS.md`](../LIMITS.md) is what the stack is
*measured* to do, [`ISSUES.md`](../ISSUES.md) is what is still open,
[`ROADMAP.md`](../ROADMAP.md) is which MLIR operations the hardware could run
but the compiler cannot yet reach, and [`COMPILER_ROADMAP.md`](../COMPILER_ROADMAP.md)
is the compiler-side plan those section numbers point into.

| Section | What it covers |
|---|---|
| [Building](#building) | The three CMake configurations and the Cargo workspace. |
| [Compiling a model](#compiling-a-model) | `rocket compile`, `audit`, and every flag that changes placement. |
| [Profiling a run](#profiling-a-run) | `ROCKET_PROFILE` and the runtime's environment knobs. |
| [Board convolution regression gate](#board-convolution-regression-gate) | The conv/matmul/pooling gates that run against real hardware. |
| [Whole-model survey](#whole-model-survey) | `tools/model_survey.py` and the pooled offload-reason histogram. |
| [Precision-transition probe](#precision-transition-probe) | The C8 int8-then-fp16 hang probe. |
| [Submodules](#submodules) | Initializing `iree-src`. |

## Repository layout

Every component and what it is responsible for. `README.md` has the short
version.

| Path | Role |
|---|---|
| [`rocket-schema`](../rocket-schema) | Canonical FlatBuffers schema for Rocket executables; shared by the compiler plugin (C++) and the runtime crates (Rust). |
| [`rocket-plan-ffi`](../rocket-plan-ffi) | Versioned C ABI (`include/rocket_plan.h`) over `rocket-core`'s planner, layout contract and weight packers, built as a host staticlib by the compiler plugin's CMake and linked into `libIREECompiler.so`; how the compiler asks the same planner -- and packs the same coefficient bytes -- the runtime does. |
| [`rocket-core`](../rocket-core) | Pure, dependency-free Rust crate: convolution/matmul descriptors, hardware limits, layout geometry, CBUF partitioning and tile planning, with fallible `try_*` APIs that return a `PlanError` code instead of panicking. Shared by the runtime and, eventually, the compiler. |
| [`iree-rocket-hal`](../iree-rocket-hal) | Low-level Rust crate: ioctl/mmap access to the RK3588 NPU and register command building. Consumes `rocket-core`'s plans and re-exports its planner under `rocket::conv`. |
| [`rocket-hal-driver`](../rocket-hal-driver) | Rust `staticlib` implementing IREE's HAL driver interface, statically linked into IREE via `iree_register_external_hal_driver()`. Depends on `iree-rocket-hal` and `rocket-schema`. Includes HAL CTS wiring under `cts/`. |
| [`rocket-compiler-plugin`](../rocket-compiler-plugin) | C++ IREE compiler target plugin ("Rocket"), loaded via `IREE_CMAKE_PLUGIN_PATHS`. Serializes executables using `rocket-schema`'s FlatBuffer format. |
| [`rocket-compiler`](../rocket-compiler) | Rust driver over `libIREECompiler.so`. Applies the Rocket transform spec and the device flags it expects, and can audit why each convolution and matmul is where it is. |
| [`rocket-runtime`](../rocket-runtime) | The runtime as one library, `libiree_rocket_runtime.so`/`.a`, with `rocket_runtime_session_create()` setting up the NPU + CPU device group every rocket-compiler module needs; built in `iree-build/host-aarch64`. [`rocket-runtime/rust`](../rocket-runtime/rust) holds the Rust bindings (`rocket-runtime-sys`, `rocket-runtime`) as a separate Cargo workspace. |
| [`debian`](../debian) | Packaging for the runtime: `libiree-rocket-runtime314`, `libiree-rocket-runtime-dev`, `iree-rocket-tools`. The compiler ships as the pip wheel ([`pip`](../pip)). |
| [`kernel-patches`](../kernel-patches) | The out-of-tree `accel/rocket` changes every measurement assumes (NPU devfreq with its devicetree overlay, PPU IRQ status checks, reset before IOMMU detach) and how to rebuild the module, one directory per kernel series; [`7.3/`](../kernel-patches/7.3/README.md) is the tracked one. |
| [`tools`](../tools) | Python harnesses: ONNX import/export, the board regression gates, the whole-model survey, the precision-transition probe. |
| `iree-build/iree-src` | `iree-org/iree` as a pinned git submodule. |
| `iree-build` | CMake configuration used to build IREE with the Rocket driver/plugin. |

## Building

Each of the three everyday artifacts has its own build directory under
`iree-build/` (a fourth, the Vulkan-capable compiler in `build-vulkan`, is
optional; see [the Mali GPU as a second backend](#the-mali-gpu-as-a-second-backend)),
since each configures a different CMake source root (the vendored `iree-src`
directly, vs. one of two small wrapper projects that register the Rocket HAL
driver before IREE's own `add_subdirectory` runs):

```sh
# iree-compile, with the Rocket compiler target registered. Needs `cargo` on
# PATH: the plugin links rocket-plan-ffi (the shared planner's C ABI), which
# the CMake build compiles with cargo into its own target directory.
./iree-build/configure-compiler-host.sh
cmake --build iree-build/build

# iree-run-module / iree-benchmark-module, host build, with HAL CTS
(cd iree-build/host && cmake --preset runtime-host && cmake --build --preset runtime-host)

# iree-run-module / iree-benchmark-module, cross-compiled for the RK3588 board.
# Build compiler-host first: this configuration points IREE_HOST_BIN_DIR at
# iree-build/build/tools for codegen tools (e.g. iree-c-embed-data) that
# IREE's build runs on the host even when cross-compiling the runtime.
./iree-build/configure-runtime-aarch64.sh
cmake --build iree-build/host-aarch64/build
```

`iree-build/host/CMakePresets.json` and `iree-build/host-aarch64/CMakePresets.json`
each live next to the wrapper `CMakeLists.txt` they configure (CMake presets
are always rooted at the directory containing the `CMakeLists.txt`, so a
single repo-root `CMakePresets.json` can't span these plus the vendored
`iree-src` tree). `configure-runtime-aarch64.sh` is the command-line equivalent
of the aarch64 configure preset, while `configure-compiler-host.sh` covers the
compiler case, which has no wrapper project at all.

The Rust crates (`rocket-core`, `rocket-plan-ffi`, `rocket-schema`,
`iree-rocket-hal`, `rocket-hal-driver`, `rocket-compiler`) form a single Cargo
workspace and can be built/checked independently of the CMake builds above
(`rocket-runtime/rust` is excluded: it needs the installed runtime package):

```sh
cargo build --workspace
cargo test --workspace
```

### Packages and the runtime library

The runtime library is the `rocket_runtime_package` target of the aarch64
build; [rocket-runtime/README.md](../rocket-runtime/README.md) has the install
command and the API. The runtime's Debian packages are built by
[`.github/scripts/build-debs.sh`](../.github/scripts/build-debs.sh) in CI,
and locally with `dpkg-buildpackage` as
[debian/README.source](../debian/README.source) describes, including a cross
build.

## Compiling a model

`rocket compile` wraps `libIREECompiler.so` with the Rocket transform spec
and the device flags that spec hardcodes, so a model does not have to be
compiled by hand. It is also the only way to compile a model correctly: it
runs the pipeline in two stages so it can pin placement in the middle (see
**Placement pinning** below), which a single `iree-compile` invocation cannot
do. The `rocket` command is Python (`pip/src/rocket_compiler`): it parses the
options, imports an `.onnx` model, and calls the `rocket-compiler` library's
typed `compile` / `audit` / `calibrate` through the PyO3 extension module
(`rocket-compiler-py`), in its own process. The library can be loaded once
per process, so each `rocket` run compiles once.

From a source checkout, `tools/rocket` runs `pip/src` with the extension
cargo built (the newest of `target/{release,debug}/lib_compiler.so`):

```sh
cargo build -p rocket-compiler-py --release
export IREE_COMPILER_LIB=iree-build/build/lib/libIREECompiler.so
tools/rocket compile model.mlir --output model.vmfb

# What actually ended up on the NPU:
tools/rocket audit model.mlir
```

`rocket` looks for `libIREECompiler.so` as `--iree-compiler-lib`, then
`IREE_COMPILER_LIB`, then the package directory's `lib/`; and for the spec as
`--transform-spec`, then the package directory's `share/rocket/`, then the
source checkout the extension was built from. The package directory is the
wheel's `_native/`, or in a source checkout `$ROCKET_PACKAGE_DIR` (an
unpacked nightly `iree-compile-x86_64`, below). `libIREECompiler.so` finds
`iree-lld` beside itself or in `../bin/` on its own.

### Prebuilt compiler (pip wheel, nightly)

The same compiler ships as a pip wheel (`pip install rocket-compiler`, the
`rocket` command; see [pip/README.md](../pip/README.md)), built from the
nightly artifact below. Both are built by [ci.md](ci.md). 0.1.0 also shipped
a `rocket-compiler` binary and its `.deb`; the wheel replaced both.

### Prebuilt compiler (nightly)

The `Nightly artifacts` workflow ships the compiler's library in the
`iree-compile-x86_64` artifact (x86_64 Linux; there is no nightly aarch64
compiler, see agent-docs/ci.md): `bin/iree-compile`, `bin/iree-lld`,
`lib/libIREECompiler.so` and the transform spec under `share/rocket/`. Every
nightly binary is built on ubuntu-24.04 and needs glibc 2.39 or newer (the
job fails if one needs more), which covers both an Ubuntu 24.04 host and the
board's Debian 13. A source checkout's `rocket` uses it as its package
directory:

```sh
gh run download --repo boydjohnson/iree-rocket -n iree-compile-x86_64
tar -xzf iree-compile-x86_64.tar.gz
cargo build -p rocket-compiler-py --release
ROCKET_PACKAGE_DIR=$PWD/iree-compile-x86_64 tools/rocket compile model.mlir \
  --output model.vmfb
```

The board-side `iree-run-module` is the `iree-runtime-aarch64` artifact of
the same run.

`audit` answers "why is this operation where it is". It prints one line per
convolution and matmul candidate -- source location, kind, layout, shape,
precision rung, the decision, and the decisive reason -- then the executable
and dispatch-site counts, then a reconciliation of the two:

```text
Placement decisions (2 candidate(s) at selection time):
  dense_conv2d at model.mlir:7:12 -> Rocket, direct [fp16]
      nhwc 14x14 Cin 88 Cout 528 k1x1 s1
      cbuf 2/10
  dense_conv2d at model.mlir:13:12 -> CPU [unvalidated_configuration] [fp16]
      nhwc 7x7 Cin 4097 Cout 64 k1x1 s1
      validation policy: register-representable, not measured
      input channels must be 1..=4096; beyond that the channel padding has no
      capture backing at this precision
  1 direct, 0 tiled, 1 cpu, 0 deferred; 1 hardware job(s) planned
Contraction-shaped ops that are not candidates (1): no matcher reads their op kind, so the planner was never asked and they run on the CPU:
  batch_matmul at model.mlir:21:9 -> CPU [no_matcher]
      12x197x64 x 12x64x197 -> 12x197x197
      the Rocket lowering does not express this operation
      no matcher reads linalg.batch_matmul; --batch-matmul splits a static batch into the matmuls the matmul path claims (ISSUES.md C15)
  ...
Reconciliation:
  1 accepted candidate(s) -> 1 Rocket dispatch site(s) running 1 hardware job(s)
  4 CPU dispatch site(s), 1 of them convolution- or matmul-shaped
    - main_dispatch_3 (1 site(s)): matmul_like
```

The second list is what the candidate list cannot show by construction:
every other contraction-shaped op -- a convolution of a rank or form no
matcher reads, a `batch_matmul`, a contraction written as a `linalg.generic`
-- recorded by `rocket-plan-candidates` as `rocket.plan_uncovered`. Without
it a report counts candidates only, and "24 candidates, 24 accepted" read as
full coverage on a Whisper encoder whose two Conv1d's were on the CPU
(ISSUES.md P12). A clean record says `none` rather than printing nothing.

Three counts, deliberately kept apart. **Candidates** are original
operations. **Dispatch sites** are what actually ran where -- the number that
answers "how much of the model ran on the NPU", because the transform spec
routes every matched convolution through a handful of fixed executables (so
an executable count understates the NPU badly) while IREE deduplicates
identical CPU dispatches (which overstates the CPU side). **Hardware jobs**
are standalone NPU jobs: one dispatch already runs several when the planner
tiled it.

The decisions come from the shared planner (`rocket-core`) at selection time,
recorded by `rocket-plan-candidates` before the match loop erases the
candidates it claims; the placement comes from the compiled module. Neither
alone explains anything. Together they separate the planner refusing, the
admission envelope having no evidence for the shape class, and *both* saying
yes while a matcher still declined -- which is a semantic or fusion gap in
the transform spec, and the only one of the three that closes without new
hardware measurements. Each refusal names its class: `shape`, `semantics`,
`hardware` (permanent), or `validation` (nobody has measured it yet).

`--report-json <path>`, on `audit` or `compile`, writes the same thing
machine-readably. `--strict-offload`, on either, fails the compile instead of
falling back: any candidate the planner, the envelope or the op's form ruled
out, any contraction that was never a candidate (unless a `--place` rule put
it on the CPU), any accepted candidate with no Rocket dispatch to account for it, and
any CPU dispatch whose export name says it is running a convolution or a
matmul. It cannot see an operation IREE fused into a larger element-wise
dispatch, so a pass means "nothing observably left on the CPU", not a proof.

Before all of that, `audit` prints the **node table**: every ONNX node, its
device, and under it each dispatch that runs it. This joins the model to the
module by name rather than by count. Every dispatch carries its ONNX node
names in its location: a Rocket dispatch carries the matched op's name, and an
IREE-formed dispatch carries its root op's name, plus the names of the ops
fused into its body.

```text
Nodes (8 ONNX node(s): 3 on the NPU, 2 on the CPU, 3 folded into a neighbour's dispatch; 0 constant-only node(s) not listed):
+-------------------------+-------------------+--------------+------------------------------------------------+------+----------------------------------------------------------------------------+----------------------------------------+
| Node                    | Op                | Runs on      | Decision                                       | On   | Dispatches                                                                 | Layout in                              |
+=========================+===================+==============+================================================+======+============================================================================+========================================+
| /stem/Conv              | Conv              | npu          | Rocket, direct [fp16]                          | cpu  | tiny_cnn$async_dispatch_0_elementwise_transpose_16x1024_f32xf16            | [0] from cpu: dense (the producer is a |
|                         |                   |              | dense_conv2d nhwc 34x34 Cin 16 Cout 32 k3x3 s1 | npu  | rocket_dynamic_pad1_relu_executable_packed::rocket_dynamic_conv2d          | CPU dispatch)                          |
|                         |                   |              | cbuf 2/10                                      |      |                                                                            |                                        |
+-------------------------+-------------------+--------------+------------------------------------------------+------+----------------------------------------------------------------------------+----------------------------------------+
| /stem/Relu              | Relu              | npu (folded) |                                                |      |                                                                            |                                        |
+-------------------------+-------------------+--------------+------------------------------------------------+------+----------------------------------------------------------------------------+----------------------------------------+
| /proj/Conv              | Conv              | npu          | Rocket, direct [fp16]                          | npu  | rocket_dynamic_relu_executable_packed::rocket_dynamic_conv2d               | [0] from npu: packed                   |
|                         |                   |              | dense_conv2d nhwc 32x32 Cin 32 Cout 64 k1x1 s1 | cpu  | tiny_cnn$async_dispatch_1_reduction_64x1024_f32  (fused in)                |                                        |
|                         |                   |              | cbuf 2/10                                      |      |                                                                            |                                        |
+-------------------------+-------------------+--------------+------------------------------------------------+------+----------------------------------------------------------------------------+----------------------------------------+
...
```

Each row also carries what the rest of the audit says about that node,
joined by the same names:
- **Decision.** The planner's verdict when the node was a convolution or
  matmul candidate: direct, tiled (with its job and column counts),
  deferred, or CPU with the refusal's status. Then its kind, layout and shape,
  and the reason or tile plan. A contraction no matcher reads says `not a
  candidate`.
- **Layout in.** Each input edge of the node's Rocket dispatches: its binding,
  where it comes from (`npu`, `cpu`, `argument`), and whether the dispatch
  reads the producer's cube in place (`packed`) or packs it first (`dense`,
  with the reason).
- **Microkernels.** Appears when some CPU dispatch calls one, with a `-` for a
  dispatch that calls none.

A column that no row fills is left out. Because the grid carries the
decisions, the layout edges and every dispatch, the sections below it shrink
to their totals: candidate and job counts, the `Precision:` line, each
backend's executable and dispatch-site counts, and the layout summary. They
also keep any candidate or edge whose location names no node (an import
without node names).

The grid is drawn with `tabulate`, a dependency of the wheel. Where it is not
installed (a source checkout's bare `python3`), the compiler prints the node
table as indented plain text, without the Decision and Layout in columns, and
keeps the full sections.

How to read the rows:
- **Device.** A node's device is `npu`, `cpu` or `gpu` when a dispatch names
  it.
- **Folded nodes.** A node with no dispatch was folded into a neighbour's,
  such as a ReLU into its convolution's epilogue, a Q/DQ pair, or a reshape.
  It is shown on its producers' device, or with a `?` when that had to be
  guessed from a consumer.
- **Constant-only nodes** (a weight's `Cast` in an fp16 export) are folded at
  compile time. They are counted, not listed.
- **Dispatch names.** A Rocket dispatch is shown as `executable::export`,
  because the export name is the same for every shape and the executable
  names the variant (epilogue, stride, packed weights). A CPU export name
  already says what it computes.
- **Annotations on a dispatch line:**
  - `(fused in)`: the node is inside a dispatch rooted at another node.
  - `(at load)`: the dispatch is in an initializer, so it runs once.
  - `xN`: N identical sites.
  - `ukernels: iree_uk_mmt4d`: the CPU executable calls IREE's hand-written
    microkernels, as against code IREE generated.
- **Dispatches that name no node** are listed after the table.
- **Shape sets** get one table per body.
- **Limits:**
  - The Rocket matchers keep only the matched op's location, so a node fused
    into an NPU dispatch (a ReLU6 `Clip`, a residual `Add`) shows as folded.
  - IREE deduplicates identical dispatches into one executable, whose body
    keeps the names of one site only. So a `(fused in)` line on a shared
    executable is listed once and names one site's node, while the other
    sites' fused nodes go unnamed.

`--report-json` carries the table as `nodes`: one entry per node, constant
ones included, with `body`, `device`, `folded`, `guessed`, `constant`, its
`dispatches`, its `decisions` (each with its index into `candidates` or
`uncovered`) and its `layout` edges (each with its index into
`layout.edges`). The dispatches that name no node are in
`unattributed_dispatches`.

For a quantized model the audit also says which candidates the model asked
to run at int8 and which do not (`Precision: N candidate(s) asked for int8;
M run at int8, K do not`, then one line per downgrade, and a line under each
downgraded candidate). A candidate asks for int8 when it is an integer ONNX
op (`QLinearConv`, `ConvInteger`, ...), when its activation is a
`DequantizeLinear` result (a QDQ model, or a QOperator one the importer
rewrote), or when `--quantize-ranges` quantized it; it runs at int8 when the
planner's rung is an int8 one. A QDQ or integer op is matched by ONNX node
name, or by file position in an import that kept none; our quantizer's
requests need names. `--report-json` gives each candidate a
`requested_precision` (`int8` or empty). `--strict-precision`, on either
command, fails instead of building any downgrade. It is a report, not a
fix: without the flag the module is byte-for-byte what it was.

### `--batch-matmul`: attention on the NPU, off by default

`linalg.batch_matmul` reaches no matcher -- the matmul path reads row-major
`linalg.matmul` -- so a transformer's attention core stays on the CPU.
`--batch-matmul` splices in `rocket-unbatch-matmul`, which splits a
static-batch contraction into one matmul per batch element. On ViT-B/16 that
takes the model from 73 NPU dispatch sites to 361 and leaves nothing
contraction-shaped on the CPU but the patch-embed stem, at max|diff| 0.0074
against an ONNX Runtime oracle.

It is off because it is **1.16x slower** (592 ms -> 687 ms on `planck` at
eight workers). Offloading the whole attention core bought 3 ms of CPU time
and cost 125 ms of `record`, `compact`, `pack.input` and NPU time -- the CPU
was spending almost nothing on it. ISSUES.md C15 has the phase tables. Like
`--elementwise`, the flag exists so both arms can be measured rather than
argued about.

### The CPU-only baseline: `--no-offload`

An NPU-vs-CPU comparison needs a CPU arm built by the *same* pipeline. A
module compiled with plain `iree-compile` is not one: `@__transform_main` runs
`iree-preprocessing-convert-conv-to-channels-last` and
`linalg-specialize-generic-ops` before its match loop, so anything through
`rocket-compiler` is NHWC whether or not a single convolution offloads, and
IREE's CPU backend is **2.8x slower** on NCHW MobileNetV2. Every NPU-vs-CPU
number this repo quoted before 2026-09-04 was measured against that slower
build; see ISSUES.md M4 for the bisection.

`--no-offload` (the same as `--cpu`, see the device-set flags below) builds
the baseline correctly. The module carries the `rocket.no_npu` attribute
(`NO_NPU_ATTR` in `rocket-compiler/src/sections.rs`), and every matcher in
the loop declines through `transform.rocket.match.admitted` or
`transform.rocket.match.npu_section`, which `cargo test` checks every matcher
calls. The offload-only rewrites stand down too. The spec text is not
rewritten: the older `no_offload` property and the `umin = umax = 999999`
bound (`spec::neutralize`) were retired with PR #151 (2026-11-28). The passes
around the loop, the device topology and the placement pin stay exactly as the
offload arm sees them. A module that still has a Rocket executable is refused
rather than written, and a `libIREECompiler.so` built before `rocket.no_npu`
existed is refused, since its plugin would offload regardless:

```sh
# The arm under test, and its like-for-like baseline.
tools/rocket compile mnv2.int8.mlir \
    --output mnv2.int8.npu.vmfb --llvmcpu-target-triple aarch64-linux-gnu
tools/rocket compile mnv2.int8.mlir --no-offload \
    --output mnv2.int8.cpu.vmfb --llvmcpu-target-triple aarch64-linux-gnu
```

On `mnv2.int8.mlir` under IREE 3.14 (the board set, 2026-11-25; see
[iree-3.14-bump.md](iree-3.14-bump.md#int8-not-in-the-survey-board-set-old-vs-new-compiler))
that is 54 Rocket dispatch sites against 0, and 91 CPU sites against 72 --
the offload's own overhead, visible in `audit` before anything runs. Confirm it with `audit --no-offload`, which must report
`0 dispatch site(s) -> rocket`.

The flag refuses to produce a module it cannot vouch for: a baseline that
still holds a Rocket executable is an error, not a quiet partial offload.

Two things this does not fix, both of which still invalidate a comparison:
run both arms at the same core allocation, and do not use `taskset -c 4,5` --
the offload deficit it reports is roughly double the one a full machine sees
(ISSUES.md P8).

### Opt-in coverage: `--elementwise`

The two-tensor element-wise matchers (add, mul and sub on a rank-3
`1 x tokens x channels` tensor) ship **disabled**. They match through
`transform.rocket.match.elementwise %x <{kind = "add"}>`, identity maps only:
LLVM removed every named element-wise linalg op in the 3.14 cycle, so
`linalg-specialize-generic-ops` now emits `linalg.elementwise <kind>` and a
matcher keyed on `linalg.add` would silently match nothing
([the bump record](iree-3.14-bump.md#what-broke-and-the-fix-for-each),
break 3). They are written into
`rocket_conv2d_transform_spec.mlir`'s `foreach_match` list but commented out
behind a `//@ROCKET_ELEMENTWISE@` marker, so anything that reads the spec
directly -- a bare `iree-compile` included -- gets the conservative list.
`--elementwise` uncomments exactly those lines.

They are off because they are measured to be slower, not because they are
provisional. On ViT at the full machine (2026-09-06, `performance` governor,
NPU IRQs on a big core, 7 repetitions):

| cpus | `--no-offload` | 12 matmul sites | 184 sites (`--elementwise`) |
|---|---|---|---|
| 0-7 | 3973 ms | 3709 ms (1.07x faster) | 4655 ms (**1.17x slower**) |

Correct either way -- `max|err|` 0.0060 on logits with a standard deviation of
0.90, same predicted class -- and `ROCKET_PROFILE=1` shows the NPU is only
**4.2%** of wall. The extra time is the per-dispatch NC1HWC2 round trip plus
the `truncf`/`extf` CPU dispatches the shims add around each offloaded op
(ViT's CPU sites go 260 to 553). No matcher bound fixes that; layout
propagation would. See ROADMAP.md's Phase 1 and ISSUES.md P2/P8.

Re-measured 2026-11-27 at `main`, after P2 gave every dispatch kind the
chain: still off, and by more. ViT-B/16 fp16 (the survey export) is 173 ms
by default and 354 ms with `--elementwise` at eight cores (2.05x slower),
191 against 359 ms at four (1.88x). Each element-wise dispatch spends about
1.5 ms of host work, mostly `compact` and `pack.input`, around 0.19 ms of
NPU time. ROADMAP.md Phase 1 has the table and the profile.

The flag composes with `--no-offload`, and only in one order: the entries are
enabled first and neutralized second, so the element-wise matchers are checked
for a defeatable predicate and disarmed along with the rest, and the baseline
arm runs the identical pipeline.

```sh
tools/rocket audit vit.mlir --elementwise
tools/rocket audit vit.mlir --elementwise --no-offload
```

### The pre-hoist configuration: `--no-pack-weights`

By default a constant filter is packed into the CNA's blocked coefficient
order at compile time and written into the `.vmfb`
(COMPILER_ROADMAP.md 6.3), so a hoisted module reaches the runtime packer not
at all -- `ROCKET_PROFILE=1` prints no `pack.weights` phase and no
weight-cache line. `--no-pack-weights` skips that pass: filters stay in
logical HWCF order and the driver packs them at dispatch, which is what every
build before the hoist did.

Like `--no-offload` and `--elementwise`, it exists so an arm can be measured
rather than argued about. It is the only configuration in which the runtime
packer is on a model's path, so it is the arm to use when pricing
`rocket_core::weights`, the weight cache, or anything else downstream of
`pack.weights`. Outputs are bit-identical to the hoisted module's.

```sh
tools/rocket compile mnv2.fp16.mlir \
    --llvmcpu-target-triple aarch64-linux-gnu \
    --no-pack-weights --output mnv2.unhoisted.vmfb
```

It costs cold-start time by construction: on `orangepi` at 600 MHz an
unhoisted MobileNetV2 fp16 starts in 79 ms against 67 hoisted, and an
unhoisted ResNet50-224 in 286 ms against 178.

### In-compiler int8: `--quantize-ranges`

`--quantize-ranges ranges.json` quantizes a float ONNX import inside the
compiler (`rocket-quantize`, at input conversion, so `--no-offload` compiles
the same quantized model). This is how to quantize a model:
[onnx-to-numbers.md step 9](onnx-to-numbers.md#9-int8-quantize-inside-the-compiler)
has the recipe.

- `tools/quantize_prepare.py` pins the batch, runs `quant_pre_process` and
  writes the calibration inputs as `.npy`; import its output as usual.
- `rocket calibrate` writes `ranges.json` from onnxruntime's own
  kernels, loaded from `libonnxruntime.so` (`--onnxruntime-lib` or
  `$ORT_DYLIB_PATH`). It runs one intra-op thread by default, so the file
  does not depend on the core count.
- `--quantize-residual-skip`, `--quantize-classifier`, `--quantize-exclude
  NODE` and `--quantize-per-tensor` choose what it quantizes. Pass the same
  first three to `calibrate`: a fingerprint ties each ranges file to one
  import and one set of options.
- The audit lists every tap with its scale and zero point.

`tools/quantize_onnx_int8.py` is frozen as the reference. The pass writes
the same QDQ form as its `--per-channel` output (and its `--no-per-channel`
QLinearConvs under `--quantize-per-tensor`). From the same ranges it is the
same model op for op, and the board outputs are bit-identical.
[quantize-in-compiler-design.md](quantize-in-compiler-design.md) has the
gates.

### Device sets, `--place` and `--strict`

The device set is exactly the `--npu`/`--cpu`/`--gpu` flags given, and a
module never references a device outside it. With none, it is `--npu --cpu`,
the default compile. `--cpu` is the same as `--no-offload`; `--gpu` puts
everything on the Mali through Vulkan (it needs a compiler built with
`vulkan-spirv`); `--npu` alone compiles only if the NPU claims every dispatch,
and otherwise fails naming each ONNX node left over, which makes it the way to
ask "what does not run on the NPU?". `--npu --gpu`, `--gpu --cpu` and
`--npu --gpu --cpu` put GPU sections on the Mali (run them with the GPU as the
lead device). The contract table of which sets one module can hold is in
[device-placement-design.md](device-placement-design.md), "Contract 3".

`--place 'DEVICE [NUMERICS] SELECTOR'` (repeatable, or a file of rules; the
last matching rule wins) moves nodes between devices and picks their numerics.
SELECTOR is `nodes: GLOB...` over ONNX node names, `op: TYPE...` over op types,
or `between: START -> END` over tensor names. NUMERICS is `fp16`, `int8` or
`f32`: on a QDQ model a float rule runs the section in float, and `int8` on a
float section quantizes it through `rocket-quantize` from the ranges
`calibrate` wrote. A rule is a hard constraint: the compile fails, naming the
node, if it did not hold. `--strict` fails the compile unless every node ran
on its first-choice device (the one a rule names, or the NPU), listing each
that fell back; a node meant for the CPU then needs a rule that says so.
`--place` and `--strict` read ONNX node names, so they need a module imported
with `tools/import_onnx.py`, which keeps them. `audit` prints the rule behind
every node and the tensors that cross between devices, with their sizes.

### Placement pinning

The Rocket backend has no code generator. `serializeExecutable` only knows how
to read the config dict that `rocket_conv2d_transform_spec.mlir` stamps onto
the hand-authored executables it splices in, so the NPU can only ever run
dispatches the spec itself created -- every one of which carries an explicit
`stream.affinity = #hal.device.affinity<@rocket_device>`.

Dispatches IREE forms on its own carry no affinity, and Stream's affinity
analysis places them by propagating through consumers. A dispatch whose result
is used *only* by a Rocket dispatch therefore gets pulled onto the NPU, and
serialization then fails on something that is not a convolution at all. The
observed case is the explicit padding for an int8 depthwise convolution, a
112x112x48 -> 114x114x48 copy dispatch that IREE names `..._slow_memcpy`;
nothing pulls it back toward the CPU, because its destination is a fresh
`flow.tensor.splat` and the Rocket consumer is the only constraint the analysis
can see. `--iree-hal-default-device` does not help: the module-level
`stream.affinity.default` it sets only applies where the analysis finds
nothing.

`rocket-pin-unclaimed-dispatches` (in the compiler plugin) makes the placement
explicit instead, stamping that default onto every `flow.dispatch` that has no
affinity of its own. It has to run between the `flow` and `stream` phases --
after dispatch regions are formed and outlined, before the affinities are
consumed -- and no plugin hook exists that late, so `rocket-compiler` drives it
by name: `--compile-to=flow`, the pass, then `--compile-from=flow`. Both
`compile` and `audit` do this, so the report matches what a `.vmfb` would get.

Compiling by hand with `iree-compile` in one shot skips the pass, and since
the transform spec's int8 epilogue became a fusible `linalg.generic` (see
ISSUES.md P8) that now breaks a **single convolution** too, not just a whole
model: the epilogue dispatch's only producer is the Rocket dispatch, so
Stream's affinity analysis places it on `@rocket_device` and serialization
fails on an op that is not a convolution. `tools/e2e_conv_regression.py` runs
the three-stage build for exactly this reason; use `rocket compile`, or
replicate its `--compile-to=flow` / `iree-opt
--pass-pipeline=builtin.module(rocket-pin-unclaimed-dispatches)` /
`--compile-from=flow` sequence.

### Stride-2 dense convolution

The stride-2 dense matchers are enabled, so MobileNetV2's stem convolution
runs on the NPU: one more offloaded convolution, 35 rather than 34 on
`mnv2.fp16.mlir`. They were
disabled for a long time behind a compile failure that
`rocket-pin-unclaimed-dispatches` now fixes; turning them on then exposed
three genuine defects, all since fixed and covered by hardware regressions.

What remains is a precision tradeoff worth knowing about. Rocket's ABI is
f16-in/f32-accumulate, so an offloaded convolution runs its inputs at half
precision. MobileNetV2's stem is f32 and feeds an int8 quantization step, so
f16-level noise there crosses quantization boundaries and propagates: the
model lands about 0.35-0.42 max|err| on its final logits against a plain f32
build, where keeping the stem on the CPU is exact (7e-07). Top-1 is stable
across inputs except on near-ties -- on one measured input whose top-2 gap was
0.07, well inside that perturbation, the top two classes swapped.

This is the cost of f16, not of the NPU being wrong: the isolated stem
convolution matches a CPU reference computing the same f16 arithmetic to f16
epsilon. To trade the dispatch back for exactness, drop
`@match_dynamic_conv2d_s2` and `@match_dynamic_conv2d_3x3_s2` from the
`foreach_match` list in the transform spec.

### Convolution shape integrity

`rocket-demote-conv-inputs-to-f16` (in the compiler plugin) demotes all-f32
named 2-D convolution inputs to f16 for Rocket's f16-in/f32-accumulate ABI. It
exists because the upstream pass the transform spec used to call for this,
`iree-global-opt-demote-contraction-inputs`, rebuilds the named op through
`linalg::getPrunedAttributeList`, which elides the op's own declared attribute
names -- including `strides` and `dilations`. Every strided or dilated
convolution it touched silently became a stride-1 one.

> Upstream rewrote that pass in the 3.14 cycle and it **keeps `strides`** now,
> so this pass's original reason no longer applies and it may be redundant;
> the tripwire test was flipped to assert the fix rather than the bug. Whether
> to drop it is an open follow-up
> ([the bump record](iree-3.14-bump.md#what-broke-and-the-fix-for-each),
> break 5). The `linalg.matmul` reason below is unaffected.

That is a correctness bug independent of Rocket: linalg drives a convolution's
iteration space from its output, so the rewritten op still verifies and still
lowers, it just computes a different convolution over a corner of its input.
On MobileNetV2 it turned the stride-2 stem conv into a nominal stride-1 conv,
which then also matched `@match_dynamic_conv2d_3x3` (which requires stride 1)
and was dispatched to the NPU with the wrong stride.

`linalg.matmul` is demoted by the same pass, for a different reason. The
transform spec's `@call_rocket_matmul` used to narrow its own operands, which
looks equivalent and is not: that function is never inlined, so the truncf is
invisible to const-expr hoisting and re-narrows the *constant* classifier
weights on every inference -- 1.79M elements of CPU work into a fresh
transient buffer, which then misses the runtime's packed-coefficient cache
every time as well. Demoted in the caller instead, const-eval folds it into an
initializer. Both passes carry `indexing_maps` and `cast` across the rebuild
alongside `strides`/`dilations`, since for a matmul the indexing maps are what
distinguishes a plain matmul from a transposed one.

Demotion has to precede the match loop, because the matchers require
f16/f16/f32 typing -- but it cannot know which operations the loop will
claim, and deciding that up front would mean re-implementing the matchers'
eligibility predicates in C++ and keeping the two in sync. So the spec demotes
every all-f32 named convolution and matmul, matches, and then
`rocket-promote-unclaimed-conv-inputs` restores f32 on whatever is left:
anything still holding a `linalg.conv_2d_*` or `linalg.matmul` after
`foreach_match` is by definition unclaimed. Without it an unclaimed convolution runs on the CPU in
half precision when f32 was free -- on MobileNetV2 that is the stride-2 stem,
worth 0.349 max|err| on the final logits. Only the plugin's own demotion is
reverted: both passes agree on a `rocket.f16_demoted` tag, so a model that
authored its own f16 convolution is untouched.

`rocket-record-conv-attrs` and `rocket-verify-conv-shapes` are the tripwire
for anything like it. Record, run right before the demotion, stamps every
named convolution and matmul with its `strides`, `dilations`,
`indexing_maps` and `cast`; verify, run right after, errors if any op's
attributes no longer agree with that record or if an op has lost the record
-- a check that holds on symbolic shapes too -- and, where the extents are
static, if a convolution's output spatial extent disagrees with its own
input, filter, stride and dilation. Both run immediately before the
match/rewrite loop, while padding is still explicit and nothing has been
tiled, so the relation is exact there. It should never fire.

### ONNX models

`tools/import_onnx.py` does the whole import, and the three things below are
why it exists rather than a bare `iree-import-onnx` call:

```sh
tools/import_onnx.py model.onnx --out-dir vit \
    --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224
```

Pin the symbolic dimensions before importing. (`import_onnx.py` also takes a
range, `--dim NAME=LO:HI`, and a comma list, `--dim NAME=V1,V2,...`, that makes
a *shape set*: one static specialization per value behind one entry point. See
[runtime-shapes-design.md](runtime-shapes-design.md). A symbolic *batch* still
offloads nothing; the pinning below is what a plain `--dim NAME=V` does.) `iree-import-onnx` will happily
import a model whose batch is a symbolic `dim_param`, but the Rocket ABI fixes
batch at one and every matcher in the transform spec requires it, so a
dynamic-batch model compiles cleanly and offloads **nothing**. Clear each
`dim_param` on the graph inputs and outputs, drop `graph.value_info`, and
re-run `shape_inference.infer_shapes` before `iree-import-onnx`. Not every
model leaves only batch symbolic -- ViT-B/16 leaves all four input dims that
way, so its channel count and spatial extents need pinning too, or the
patch-embed convolution is still symbolic after the batch is fixed.

`tools/import_onnx.py` also handles ONNX Runtime *optimized* exports -- the
`com.microsoft` contrib ops (`GroupQueryAttention`, `RotaryEmbedding`,
`SimplifiedLayerNormalization`, `SkipSimplifiedLayerNormalization`) that
`onnx-community/Qwen3-0.6B-ONNX` and models like it publish, often with no
plain-op variant. torch-mlir supports all four, but five rewrites are needed
around them and the script applies them when it sees such a node: pin
`value_info` rather than clearing it (the opposite of the plain path, because
`infer_shapes` cannot type a fused op), drop trailing empty optional node
inputs, split `SkipSimplifiedLayerNormalization`, route rank-3
`RotaryEmbedding` through the rank-4 entry point (torch-mlir's rank-3 path
reshapes where it must transpose, and the logits come out uncorrelated), and
pass `--large-model` so `onnx.checker` is skipped. Each is documented in the
script with the evidence behind it.

Build an ONNX Runtime oracle *before* importing. Without a reference from the
model's own runtime, a later difference cannot be attributed to the NPU rather
than to the import. ISSUES.md C14 was that case: a float16-converted ViT
that ONNX Runtime ran correctly and IREE got wrong on the host CPU, because
the converter's decomposed f16 LayerNorm overflows and ORT, lacking f16
kernels for those ops, had quietly run them in f32. `import_onnx.py` now does
the same (`widen_half_layernorm`). The lesson generalizes: when ORT is right
and IREE is not, save ORT's optimized graph
(`SessionOptions.optimized_model_filepath`) and look for
`InsertedPrecisionFreeCast_` tensors, the ops ORT ran in f32. Prefer the f32
file when a model ships both: the transform spec demotes convolutions and
matmuls to f16 itself and restores f32 on whatever the match loop leaves
behind, so the f32 import chooses precision per operation rather than for the
whole graph, and it is the arm measured exact against the oracle.

int8 models quantized with ONNX Runtime's `quantize_dynamic` are supported.
They import as `onnx.ConvInteger`, which upstream torch-mlir cannot lower at
all -- `RocketExpandOnnxConvIntegerPass` in the compiler plugin supplies the
expansion, so these models need this repository's `iree-compile`, not a stock
one. Their convolutions reach the NPU through the `int8_accumulator` precision
(int8 in, int32 accumulator out, requantization bypassed); the transform spec
folds the activation zero point into a CPU-side correction first, because that
hardware mode is only validated for zero zero-points.

## Profiling a run

The driver pays a host-side cost per dispatch that no per-job timer sees: the
input is repacked NHWC -> NC1HWC2, the weights are repacked into the CNA's
blocked coefficient order, and the DPU's atomic-slot output is compacted back
into IREE's dense buffer -- once per dispatch, on every inference.
`ROCKET_PROFILE` times each of those phases separately and prints a per-phase
table plus a per-op breakdown at exit:

```sh
ROCKET_PROFILE=1 ./iree-run-module --module=model.vmfb --function=main_graph \
  --device=rocket --device=local-task --input=1x3x224x224xf32=0.1
```

`ROCKET_PROFILE=trace` additionally prints a line per phase as it happens.
The `outside` row is time spent outside this driver entirely (the CPU
dispatches), so the two halves of a mixed model can be compared directly.
See ISSUES.md's P7 for the current MobileNetV2 fp16 numbers and what they
say; P6, which used to carry them, is resolved.

Packed coefficients are cached across inferences (once per weight binding and
geometry rather than once per dispatch), which is worth 1.47x on MobileNetV2
fp16 in `iree-benchmark-module`. The report's `weight cache` line says how well
it is working; `rocket-hal-driver/src/weight_cache.rs` documents why a reuse is
safe. Three knobs:

| Variable | Effect |
|---|---|
| `ROCKET_WEIGHT_CACHE=0` | Disable; pack on every dispatch, as before. |
| `ROCKET_WEIGHT_CACHE=verify` | Pack anyway on a hit and compare against the cached bytes the regcmd reads, failing loudly on any difference. |
| `ROCKET_WEIGHT_CACHE_MB=N` | Byte budget, default 256 MiB plus 512 MiB per sibling NPU context. With siblings it is also the cap on their coefficient windows: a channel split whose windows do not fit stays at home, and since 2026-11-30 an admitted window holds its room until it is published (ISSUES.md P1). |

Two more record-time constants are kept across inferences (ISSUES.md P14
lever 6). Each site's packed bias block -- fp16 bias widened to BRDMA's
32-bit operands, or the int8 BS plane with its per-channel multiplier and
shift lanes -- lives in the same cache, under the same budget, and is
flushed once rather than packed and flushed every dispatch; on a fan-out
each sibling context holds its own window of it. The report's `bias cache`
line counts hits. Each executable also memoizes its sites' plans and
unrelocated register programs by push-constant word, so a dispatch only
copies and relocates them (`plan memo` line;
`rocket-hal-driver/src/plan_memo.rs`).

| Variable | Effect |
|---|---|
| `ROCKET_BIAS_CACHE=0` | Pack each dispatch's bias block into scratch, as before. |
| `ROCKET_BIAS_CACHE=verify` | Pack anyway on a hit and compare against the cached block, failing loudly on any difference. |
| `ROCKET_PLAN_MEMO=0` | Re-resolve and re-plan every dispatch. |

The driver's host-side work is memory-bound, so on a big.LITTLE part it runs
several times slower on the little cluster -- 52.4 ms against 13.8 ms for
MobileNetV2 fp16's layout transforms on RK3588. The NPU worker thread that
runs every `queue_execute` therefore asks the scheduler for the
highest-`cpu_capacity` CPUs once, for its life; the profile's `host time by
cpu` line shows where it actually landed. On a machine whose cores are all the
same this finds nothing to prefer and does nothing.

| Variable | Effect |
|---|---|
| `ROCKET_HOST_CPUS=off` | Never change affinity. |
| `ROCKET_HOST_CPUS=0-3,7` | Use this CPU list instead of the highest-capacity one. |

`queue_execute` does not run the command buffer on the calling thread: it
queues it to a worker that owns one open of `/dev/accel/accel0` and runs
units in submission order, signalling IREE's semaphores when each is done
(`rocket-hal-driver/src/pool.rs`; the design and its measurements are in
`rocket-hal-driver/MULTICORE.md`). With `ROCKET_NPU_CORES=N` there are N
such workers, each on its own open of the device -- its own DRM scheduler
entity, so its own NPU core -- and N defaults to the NPU's core count (3 on
RK3588) since 2026-11-30. Each command buffer is placed when it is created:
on context 0 under the default `home` placement, so the siblings run only
what a dispatch fans out to them (below). Results are bit-identical at any
N.

A dispatch with several CBUF tiles spreads them over the sibling contexts
(each tile is an independent job): the siblings get a copy of the input
rows their tiles read, the bias, and the packed coefficients (cached per
context), the tiles are submitted to all files before any is waited for,
and the output is gathered from each context's scratch. A matmul split into
output-channel slices (ISSUES.md P11) fans out by slice instead: each
context runs a contiguous run of slices, keeps only those slices'
coefficients resident (in the weight cache, under that byte window), and
its output surfaces are copied home before compaction. At more than one
context the driver also splits a matmul *inside* one job's channels
(`fc::output_channel_fanout_jobs`, a policy, not a register limit) into one
slice run per context when its coefficients are large enough to repay the
fan-out and every sibling's window fits the weight cache: an LLM decode
step's GEMVs, for one. At one context nothing is split that was not before. Driver-private
scratch buffers are pooled across command buffers, which is worth ~1.2x on
its own at one context.

| Variable | Effect |
|---|---|
| `ROCKET_NPU_CORES=auto` | One worker context per NPU core (3 on RK3588). The default since 2026-11-30 (ISSUES.md P1): siblings cost memory and first-call time only on models that fan out to them. |
| `ROCKET_NPU_CORES=N` | Worker contexts, 1..=8. `1` is the old default: no sibling windows, no sibling scratch. |
| `ROCKET_FANOUT=0` | Keep every tile of a dispatch on its command buffer's own context. |
| `ROCKET_SLICE_FANOUT=0` | Keep a channel-split matmul's slices (P11, N past 4096) at home; other fan-out unchanged. Also turns off the policy splits below. |
| `ROCKET_SLICE_SPLIT=0` | Don't split a matmul inside one job's channels just to fan it out (`fc::output_channel_fanout_jobs`); only N past 4096 splits. |
| `ROCKET_SLICE_SPLIT_MIN_KB=N` | Override the policy's coefficient-size floor, default 1024. |
| `ROCKET_PLACEMENT=home` | Put every command buffer on context 0; siblings only run fanned-out work. The default since 2026-11-30 (ISSUES.md P11). |
| `ROCKET_PLACEMENT=round-robin` | M1's policy: command buffers to contexts in turn (`rr` also works). Slower on every compiled model: a sibling stages each dispatch's compiled weights every dispatch (Qwen3 decode 690 ms vs 83 at N = 3). For A/B only. |
| `ROCKET_FANOUT_DIRECT_WEIGHTS=1` | Let tile fan-out copy a compiled (`weights_packed`) coefficient binding to every replica per dispatch, as before P11's fan-out; off by default because it cost ~600 ms on Qwen3 prefill. |
| `ROCKET_PIN_WORKERS=0` | Let workers float over the big cluster instead of one core each. |
| `ROCKET_SCRATCH_POOL=0` | Allocate and free every scratch buffer instead of pooling. |
| `ROCKET_SCRATCH_POOL_MB=N` | Bytes the scratch free lists may hold, default 256 per context. |

IREE's own transient buffers (`queue_alloca`/`queue_dealloca`, ~85 a run on
ResNet50-224 int8) are recycled the same way: a freed buffer keeps its GEM
object, mapping and IOVA on a free list keyed on its exact page-rounded size,
so a static-shape program reuses its whole transient set after the first
invocation. `rocket-hal-driver/src/buffer_cache.rs` documents the cost it
removes (~15 ms of `CREATE_BO` and ~20 ms of frees per inference on that
model) and why a reused buffer leaks nothing through IREE.

| Variable | Effect |
|---|---|
| `ROCKET_BUFFER_CACHE=0` | Allocate and free every IREE buffer instead of caching it. |
| `ROCKET_BUFFER_CACHE_MB=N` | Bytes the buffer free lists may hold, default 256 per allocator. |

Two dispatches on one command buffer that share a tensor do not go through
the dense buffer between them. The consumer reads the producer's NC1HWC2
output cube in place instead of repacking (the *chain*), and the producer
skips writing the dense buffer at all when the compiler counted every reader
of its result as a Rocket dispatch and every one of them chained (*lazy
compaction*). Every dispatch kind takes part -- convolution, matmul, pooling
and element-wise -- with one geometric caveat: the PPU strides its surfaces
by the pixel count rounded up to four, so a pool only chains at a multiple
of four pixels. The count travels as the dispatch's last push constant
(`rocket-assign-layout`, run by `rocket-compiler` at the flow phase);
a reader on another command buffer, a CPU reader, or a consumer that could
not chain all keep the write. Two compiler details make the edges adjacent
in the first place: each shim widens its f16 result with a plain generic
whose accumulator-init term `rocket-fold-neutral-init` drops when the init
is a zero (or -inf) fill, and that pass also cancels the widen against the
consumer's narrow itself (`CancelWidenNarrow`) -- `arith` stopped folding
`truncf(extf(x))` for f16 in IREE 3.14, which cost MobileNetV2 9.6 -> 33.7 ms
and 50 extra CPU sites before the pass took the job over
([the bump record](iree-3.14-bump.md#what-broke-and-the-fix-for-each),
break 4). The
demote pass narrows an f32 import *through* its zero pads so the pad-folding
matchers still see `pad -> conv`. The profile's `compaction:` line counts
the writes skipped; `pack.input` and `compact` are the phases that shrink.

Which edges chain and which dense writes are skipped are the *compiler's*
declarations since COMPILER_ROADMAP.md 6.2 (`rocket-assign-layout`, the
trailing layout push constant): the driver chains only an input declared
packed, fails `INTERNAL` if the producer it finds does not match, and keeps
the dense write whenever a declared reader is not on the same command
buffer. `rocket audit` prints every NPU -> NPU edge with its
verdict, and `--strict-layout` fails a compile that leaves one dense. The
former `ROCKET_CHAIN` and `ROCKET_LAZY_COMPACT` switches are gone; a
`.vmfb` built without the declaration behaves as `ROCKET_CHAIN=0` did.

| Variable | Effect |
|---|---|
| `ROCKET_LAYOUT=debug` | Print what the runtime did with every declared edge (chained, or why it fell back to a repack) and every dispatch's kept/skipped dense-write decision with the counts behind it. |

`iree-rocket-hal`'s `layout_bench` and `gem_bandwidth` examples measure the
transforms and the GEM mapping directly, which is a much faster way to test a
hypothesis about either than a model run:

```sh
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
  cargo build -p iree-rocket-hal --release \
  --target aarch64-unknown-linux-gnu --example layout_bench
scp target/aarch64-unknown-linux-gnu/release/examples/layout_bench orangepi:/tmp/
ssh orangepi '/tmp/layout_bench 20 cold'
```

## Board convolution regression gate

The convolution regression command checks the low-level ConvPlan/NPU path and
dense plus depthwise compiler-to-VMFB-to-public-driver convolutions against
independently compiled CPU results. It cross-builds the Rust probe, stages
temporary files over SSH, runs them on the RK3588, and fails on any numerical
mismatch:

```sh
python3 tools/e2e_conv_regression.py --board "<board name>"
```

It requires Python with NumPy, `ssh`/`scp` access to the board, the aarch64
Rust target and cross-linker, and the host/aarch64 IREE builds described
above. It also requires a board set up as [`board-setup.md`](board-setup.md)
describes: on a stock kernel module the pooling gate fails on the module
rather than on this stack.
The compiled cases include the previously problematic VGG geometry (30x30,
Cin=512, Cout=512, 3x3) and a 40-channel 3x3 depthwise convolution that crosses
the driver's 32-channel weight-packing group boundary.

`tools/e2e_matmul_regression.py` is the same gate for matmul, with the same
flags:

```sh
python3 tools/e2e_matmul_regression.py --board "<board name>"
```

Its raw half runs the FC oracle tests from both `fc_hw` and `fc_phase3_hw`;
its compiled half covers the ViT projection shape, MobileNetV2's classifier,
the `K`/`N` channel ceilings at 3584 and at today's 4096, ViT-B/16's
`197x768x3072` MLP projection, `M` at the old 2047 and today's 4096 row
ceiling, `linalg.matvec` and `vecmat` through the GEMV raising, and two
matmuls sharing a command buffer. **Ten of its eleven cases are compared
exactly.** A contraction can be gated exactly if its
fixtures are ternary -- entries from `{-1, 0, 1}` are exact in f16, every
product is, and the sums stay far inside f16's integer-exact range (measured
|C|max 79 at `K` 768, 118 at 1792, against a ceiling of 2048; a ternary sum
grows as the square root of `K`, so `K` 4096 stays well under it). The
remaining case, `matmul_vit_dense`, is the ViT projection shape with realistic
magnitudes and a tolerance, since ternary data never rounds and so cannot see
a precision fault.

`tools/e2e_pooling_regression.py` is the same gate for pooling, with the same
flags:

```sh
python3 tools/e2e_pooling_regression.py --board "<board name>"
```

Its raw half runs the PPU oracle tests (max, padded max, min, average, tiled);
its compiled half covers the average pool in NCHW and max pooling in both
layouts at both strides, plus a tiled width and two pools sharing one command
buffer. **Max pools are compared exactly.** A max pool returns one of its
inputs unchanged, so fixtures generated in f16 and widened to f32 survive the
shim's demote-and-widen round trip bit for bit, and any difference at all is a
real fault. Averages cannot be exact -- the PPU's average is a multiply by
`fp16(65536/k)` that the shim multiplies back out -- and take the `--atol`
/`--rtol` defaults.

## The Mali GPU as a second backend

`--cpu-device-backend` changes which IREE target backend sits behind the
device every dispatch the Rocket matchers did *not* claim lands on. It
defaults to `local` (llvm-cpu), which is the only configuration anything in
this repository has measured a model in; `vulkan` puts that half on the
RK3588's Mali-G610 through panthor/panvk instead:

```sh
export IREE_COMPILER_LIB=iree-build/build-vulkan/lib/libIREECompiler.so
tools/rocket compile model.mlir --output model.vmfb \
  --cpu-device-name=gpu_device --cpu-device-backend=vulkan \
  --iree-flag=--iree-vulkan-target=valhall3
```

It needs a compiler built with both target backends registered --
`iree-build/configure-compiler-vulkan.sh`, a second full build, ~52 minutes --
and the `--cpu-device-name` rename is what keeps a GPU from being called
`@cpu_device` all through the IR. The rename works because
`resolve_transform_spec` rewrites the device symbols the transform spec
hardcodes (`spec::rename_device`); before that it was rejected, since the
spec's `#hal.device.affinity<@cpu_device>` would have dangled.

Such a module **compiles and runs** since Phase 4 of the placement work
(#165, #169): IREE 3.14 still allocates a cross-device buffer from one
device's allocator and hands it to the other unchanged, but the Rocket HAL now
stages a foreign buffer (`stage_foreign_bindings` in
`rocket-hal-driver/src/command_buffer.rs`), at the cost of a copy at every
boundary. Vulkan still refuses a Rocket buffer, so run it with the GPU as the
lead device (`--device=vulkan://... --device=rocket`).
`agent-docs/device-placement-design.md` has the full contract table. The
`--npu`/`--cpu`/`--gpu` flags and `--place` rules are the way to ask for a
device set today; `--cpu-device-backend=vulkan` is the older spelling of
"everything not claimed goes to the GPU".
`tools/mixed_device_gate.py` builds the mixed arm, asserts its placement and
checks it against the CPU and NPU arms, alongside the three single-device arms
-- the whole model on the NPU, on the Mali, and on the CPU:

```sh
python3 tools/mixed_device_gate.py --board orangepi
```

It pins the Mali devfreq (and the CPU governors) for the duration, confirms
from `trans_stat` that the clock stayed pinned, and refuses to report a
timing if it could not pin them. `agent-docs/vulkan-panvk-spike.md` sections
6 to 8 are the full account, the numbers, and what is missing.

## Whole-model survey

`tools/model_survey.py` runs one model end to end -- export, import, both
compile arms, correctness against an ONNX Runtime oracle, and a timing on the
board -- and writes a machine-readable `result.json` next to the artifacts.
`tools/export_onnx.py` is the registry of models it exports, so a re-export is
reproducible rather than remembered.

```sh
tools/model_survey.py run --model wide_resnet50_2 --board orangepi
tools/model_survey.py run --model vit_l_16 --board orangepi --repetitions 7
tools/model_survey.py summarize
```

Each stage is skipped when its output already exists, so an interrupted run
resumes and a re-timing costs only the timing. A model that is not in the
registry brings its own file and its own pinning:
`--onnx qwen3.onnx --dim batch_size=1 --dim sequence_length=128`.

**A shape set** (agent-docs/runtime-shapes-design.md, Phase 4) is surveyed
by exporting the varying axes as `dim_param`s and listing one value per
shape:

```sh
tools/model_survey.py run --model resnet50 --board orangepi \
  --dynamic-axis input:2=height --dynamic-axis input:3=width \
  --dim height=224,160 --dim width=224,192
tools/model_survey.py run --model bert_base --precision f32 --board orangepi \
  --dynamic-axis input_ids:1=sequence_length \
  --dynamic-axis attention_mask:1=sequence_length --dim sequence_length=128,384
```

- **Arms:** each arm is one module holding every shape.
- **Correctness and timing** are per shape. Each shape is scored against its
  own f32 oracle, taken from a dynamic-axis f32 export.
- **Output:** the table and `summarize` show one row per arm and shape
  (`npu@160x192`).
- **Artifacts** go in `<model>.set-<tags>/`, beside the static ones.

Every run and benchmark first waits for anyone else's `iree-*-module` on the
board to finish.

Three things it is careful about, each of which has cost this repository a
result before:

**The baseline is `--no-offload`, never a stock `iree-compile` build** -- see
"The CPU-only baseline" above. The survey builds both arms from the same MLIR
with the same device flags and reports the ratio between them.

**The core allocation is a column, not a footnote.** `--cpu-ids` takes one
`--task_topology_cpu_ids` value per timing column and defaults to `4,5,6,7`
(the A76 cluster) and all eight. `taskset` is *not* the knob: IREE builds its
task topology from the machine's cpuinfo rather than from the process affinity
mask, so a `taskset -c 4-7` run thinks it has eight cores and puts about two of
them to work. The governor, the NPU IRQ affinity and the NPU's runtime state
are read off the board and recorded in `result.json` next to the numbers.

**The first repetition is discarded.** An offloaded arm packs its weights on
the first invocation only, which on a ResNet-scale model is a 945 ms
first sample against a 124 ms steady state -- large enough to move a median
taken over three. `--benchmark_repetitions` is raised by one behind the scenes
so the requested count still survives.

`summarize` is why the survey is worth running on more than one model. It
pools every `result.json` and prints one histogram of *why* candidates stayed
on the CPU, across all of them, ranked by count and tagged with each reason's
class:

```text
Why candidates stayed on the CPU, every model pooled:

    24  unvalidated_configuration [validation] dense_conv2d
          in resnet50, vgg19, wide_resnet50_2
          e.g. wide_resnet50_2: 230x230 Cin 3 Cout 64 k7x7 s2 [fp16]
               automatic planning above 3x3 currently has capture backing only
               at stride 1
```

A wall-clock number says one model got faster. A pooled reason histogram says
which *compiler* lever is worth building next and roughly what it is worth --
`shape` and `semantics` close with compiler work, `validation` needs a board
measurement, `hardware` never closes.

## Precision-transition probe

`tools/c8_precision_transition_probe.py` isolates ISSUES.md's C8: an int8
dispatch makes a following fp16 dispatch hang, and this says which fp16 jobs
are affected. It builds one module per invocation holding only the selected
cases, each a `func.func` whose Rocket dispatches run in the order listed, and
runs each case in its own process on the board with a quiet gap and a canary.

```sh
python3 tools/c8_precision_transition_probe.py --board orangepi
python3 tools/c8_precision_transition_probe.py --board orangepi --repeat 3 \
    --only int8_then_k1 --only int8_then_k3
```

`--only` names cases from `CASES`; `--repeat` runs each several times, which is
what tells a real result from the device's order-dependent flake. Every
convolution is checked to reach a Rocket matcher before anything runs, so a
case that quietly fell through to the CPU fails loudly instead of reporting a
clean row. Outputs are compared against a CPU build unless
`--skip-differential`.

Adding a case is two lines: an entry in `INT8` or `F16` for the shape, and one
in `CASES` for the sequence. The MLIR, the fixtures and the argument plumbing
are generated from those.

## Submodules

After cloning, initialize `iree-src` (and its own third-party submodules):

```sh
git submodule update --init --recursive
```
