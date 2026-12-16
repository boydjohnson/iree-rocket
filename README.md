# iree-rocket

[![CI](https://github.com/boydjohnson/iree-rocket/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/boydjohnson/iree-rocket/actions/workflows/ci.yml)
[![Nightly artifacts](https://github.com/boydjohnson/iree-rocket/actions/workflows/nightly.yml/badge.svg?branch=main)](https://github.com/boydjohnson/iree-rocket/actions/workflows/nightly.yml)

An [IREE](https://github.com/iree-org/iree) backend for the RK3588 NPU, built
on the **mainline `accel/rocket` kernel driver** -- no RKNN SDK, no vendor
runtime, no closed blobs anywhere in the path. An ONNX or MLIR model is
compiled ahead of time into a `.vmfb` and executed by `iree-run-module` with
the NPU registered as an IREE HAL device, so a model's convolutions and
matmuls run on the accelerator while everything else runs on IREE's own CPU
backend in the same process.

Apache-2.0 with the LLVM exception, like IREE itself.

## Where the project stands

Ten ONNX models compile, offload and run correctly on an RK3588, each
measured against a CPU baseline built by the **same compiler pipeline** with
offload disabled. Medians on four Cortex-A76 cores, NPU at 1 GHz (the
[`kernel-patches/7.3/`](kernel-patches/7.3/README.md) DVFS patch set), measured on the
`v0.1.0-rc5` release candidate's own packages -- 0.1.0 changes nothing these
numbers depend on
([the release survey](agent-docs/release-survey-0.1.0.md), with the
eight-core column, the method and the accuracy runs):

| model | NPU | CPU baseline | |
|---|---|---|---|
| mobilenet_v2 fp16 | 8.8 ms | 39.4 ms | 4.5x |
| resnet50 fp16 | 40.1 ms | 765 ms | 19.1x |
| resnext50_32x4d fp16 | 43.3 ms | 372 ms | 8.6x |
| wide_resnet50_2 fp16 | 77.9 ms | 1987 ms | 25.5x |
| convnext_tiny fp16 | 78.4 ms | 201 ms | 2.6x |
| vit_b_16 fp16 | 159 ms | 652 ms | 4.1x |
| vit_l_16 fp16 | 460 ms | 2138 ms | 4.6x |
| blip fp16 | 647 ms | 2287 ms | 3.5x |
| bert_base f32 | 88.6 ms | 213 ms | 2.4x |
| bert_base_384 f32 | 355 ms | 697 ms | 2.0x |

All twenty arms agreed with an ONNX Runtime oracle on the predicted class,
with no NPU timeouts.

**int8**, quantized by the compiler itself from a float32 export
(`compile --data-type int8 --calibration-file`), scored on real data against
the same model's f32 ONNX Runtime run:

| model | data | f32 top-1 | int8 top-1 | int8 NPU | fp16 NPU |
|---|---|---|---|---|---|
| resnet50 | ImageNet, 10000 | 81.27% | 80.86% | 14.9 ms | 40.1 ms |
| mobilenet_v2 | ImageNet, 10000 | 72.03% | 71.79% | 9.3 ms | 8.8 ms |
| mobilenet_v1 | ImageNet, 10000 | 75.29% | 72.08% | 4.0 ms | 6.6 ms |
| vgg19 | ImageNet, 2000 | 72.15% | 72.05% | 59.6 ms | |
| vit_b_16 | ImageNet, 2000 | 80.80% | 80.45% | 72.5 ms | 159 ms |
| convnext_tiny | ImageNet, 2000 | 82.30% | 81.60% | 54.6 ms | 78.4 ms |
| bert_base (SST-2), seq 128 | SST-2, 872 | 92.43% | 91.97% | 38.4 ms | 88.6 ms (f32) |

### Beyond the models above: the onnx-community survey

The tables above cover models this project chose. To see how the toolchain
does on models it didn't choose, a survey in December 2026 started from the
1,000 most-downloaded repos in Hugging Face's
[onnx-community](https://huggingface.co/onnx-community) organization. It took
the top repo for each of their 166 architectures (`config.json`'s
`model_type`), plus the newest repo for the 25 architectures that have ten or
more. That came to 194 repos, 185 of which publish fp32 or fp16 graphs. It
included every graph in those repos: encoders, decoders, merged decoders,
vision towers and embedding graphs, in both fp32 and fp16 where a repo has
both. That made **583 graphs**. Only the graphs were downloaded: any tensor
over 64 KiB was replaced by zeros, while small constants such as Reshape
targets and Gather indices were kept, so each graph imports the way the real
model would. Each graph went through `rocket-import-onnx` and then IREE's
first lowering (`iree-compile --compile-to=input`).

The survey checks whether a graph lowers, nothing more. It doesn't check
numerics or NPU placement, and nothing in it ran on a board. Its main finding
was that most of the failures were in the import, not in a missing lowering:

- **Intermediates without a static type.** 69 of the 103 graphs that
  torch-mlir refused failed on a `value_info` with no shape, or none at all,
  which the importer reads as a scalar or `!torch.none`.
- **Old opsets.** 49 graphs in 25 repos are below the opset at which
  torch-mlir registers a lowering for one of their ops (`Erf`, `Softmax`,
  `Unsqueeze` at opset 11, for example), even though the op itself hasn't
  changed.
- **ONNX Runtime's attention ops.** `GroupQueryAttention` (36 repos) mostly
  uses forms torch-mlir doesn't lower: a sliding window, or the 11-input form.
  `MultiHeadAttention` (23 repos) has no lowering at all.
- **Interior dims no `--dim` can name.** ONNX Runtime's exports name dims
  like `unk__N` and `total_token_count`, and the import refused to pin them.
  That was 43 graphs in 24 repos.

The importer (`rocket import`; `rocket-import-onnx` at the time) now handles each of these itself
([#261](https://github.com/boydjohnson/iree-rocket/pull/261)): it completes
shapes, upgrades the opset, rewrites both attention ops into plain ONNX ops,
and derives the interior dims. Each step leaves the reference imports
byte-identical. Here is what each step did to the survey's results:

| `rocket-import-onnx` | graphs that lower | repos that lower completely |
|---|---|---|
| before | 262 / 583 | 60 / 185 |
| + shape completion and opset upgrade | 310 | 80 |
| + attention decomposition | 331 | 83 |
| + derived interior dims | **338** | **84** |

Gemma 4 E2B's decoder, which prompted the survey, now imports, compiles and
agrees with ONNX Runtime on the board, with the NPU running its matmuls. Its
weights pack into one NPU buffer larger than 2 GiB, which needs kernel patch
`0008` ([`kernel-patches/7.3/`](kernel-patches/7.3/README.md)). What
still blocks the remaining graphs is mostly not in the import:
`CausalConvWithState` and mixture-of-experts ops, `If` control flow in merged
decoders, a torch-mlir bug in `RotaryEmbedding`, `iree-compile` crashing on
Mamba-style hybrid models, and fp16 `Pow`, `GridSample` and `STFT` failing on
a few models.

## Try it on a board

The compiler and the board runtime both come as prebuilt packages, so nothing
below builds IREE. The full version, with the ONNX Runtime oracle and the
baseline arm, is in [`agent-docs/onnx-to-numbers.md`](agent-docs/onnx-to-numbers.md).

> **First, the board.** Every result above was measured on the mainline
> `rocket` module **plus out-of-tree patches**: NPU devfreq (Igor Paunovic's
> DVFS series, with a devicetree overlay), PPU completion, and
> reset-before-IOMMU-detach. On a stock module, pooling jobs are killed by the
> watchdog at ~500 ms, timings roughly double, and a job timeout can corrupt
> the submitting process. The approved set is in
> [`kernel-patches/7.3/`](kernel-patches/7.3/README.md) with instructions;
> [`agent-docs/board-setup.md`](agent-docs/board-setup.md) says what each
> does, what breaks without it, and how to check what your board has.

**The packages.** Each [release](https://github.com/boydjohnson/iree-rocket/releases)
publishes these:

| package | where | install on | what it is |
|---|---|---|---|
| `rocket-compiler` | PyPI | x86_64 Linux host | The compiler: the `rocket` command, which takes an ONNX model to a `.vmfb` (`rocket compile model.onnx`), with `onnx`, `onnxruntime` and the matching `iree-base-compiler`. (0.1.0 installed `rocket-compiler`, `rocket-import-onnx`, `rocket-quantize-prepare` and `rocket-qoperator-expand` instead.) |
| `libiree-rocket-runtime314` | `.deb` on the release page | the board (arm64) | The IREE runtime with the Rocket HAL driver, `libiree_rocket_runtime.so.314` (the number is the bundled IREE version) |
| `libiree-rocket-runtime-dev` | `.deb` on the release page | the board, or a cross build | Headers, pkg-config and CMake files for building against the runtime |
| `rocket-runtime`, `rocket-runtime-sys` | crates.io | | Rust bindings, which link the installed runtime package |

Install the compiler and the runtime from the same release: a `.vmfb` is only
guaranteed to run on the runtime built alongside the compiler that made it.
The release notes list the glibc each package needs.

Releases don't include a command-line runner yet, so step 5 runs the model
with `rocket-runtime`'s `run` example, built on the board against the
installed runtime ([`rocket-runtime/rust`](rocket-runtime/rust) has its
options). Check out the release tag that matches the runtime you installed:
the crates' build script refuses any other runtime.

```sh
# 1. On the host: the compiler, in a venv.
python3 -m venv ~/rocket && . ~/rocket/bin/activate
pip install rocket-compiler

# 2. An ONNX model. (tools/export_onnx.py is in this repository and needs
#    torchvision.)
tools/export_onnx.py mobilenet_v2 --out-dir models

# 3. Compile it for the board (the CPU half targets aarch64 by default). The
#    import, its reference input and ONNX Runtime's output on that input stay
#    in mnv2/. Then ask where each convolution and matmul went.
rocket compile models/mobilenet_v2.fp16.onnx --work-dir mnv2 \
    --output mnv2/mnv2.npu.vmfb
rocket audit mnv2/mobilenet_v2.fp16.mlir

# 4. Copy the module and its input to the board.
scp mnv2/mnv2.npu.vmfb mnv2/mobilenet_v2.fp16.input.bin board:~/

# 5. On the board: install the runtime and its development files, then build
#    the run example against them (needs cargo and pkg-config) and run the
#    model on the NPU, with the CPU half on the four Cortex-A76 cores.
sudo apt install ./libiree-rocket-runtime314_*_arm64.deb \
    ./libiree-rocket-runtime-dev_*_arm64.deb
git clone --branch <release tag> https://github.com/boydjohnson/iree-rocket
cd iree-rocket/rocket-runtime/rust
cargo run --release --example run -- --cpus=4,5,6,7 --output-dir=out \
    ~/mnv2.npu.vmfb module.main_graph \
    1x3x224x224xf16=@$HOME/mobilenet_v2.fp16.input.bin
```

**int8.** The compiler quantizes a float model itself, from ranges it
calibrates with onnxruntime: `rocket compile model.f32.onnx --data-type
int8 --calibration-file <.npy files or directory>` prepares the f32 model,
calibrates and compiles in one run (`rocket prepare --calibration-out` turns
images into `.npy`). The recipe is
[step 9 of the walkthrough](agent-docs/onnx-to-numbers.md#9-int8-quantize-inside-the-compiler),
and the ImageNet cost of each option is in the
[accuracy gate](agent-docs/accuracy-gate-imagenet.md). A model onnxruntime
already quantized imports and compiles like a float one.

`audit` is the command worth running first on any model of your own: it prints
one line per convolution and matmul -- shape, precision, where it went, and
the decisive reason -- then reconciles that against the dispatches the
compiled module actually contains. A refusal names its class, so `shape` and
`semantics` are compiler work, `validation` means nobody has measured that
configuration yet, and `hardware` never closes.

Every option of `rocket` is in [`docs/`](docs/README.md): an explanation of
each command and its full `--help`.

To run models from your own program instead of a command-line runner,
build against `libiree-rocket-runtime-dev` from C or C++
([`rocket-runtime`](rocket-runtime) has the API and a minimal example), or
depend on the `rocket-runtime` crate from Rust
([`rocket-runtime/rust`](rocket-runtime/rust)).

## Known limitations

- **The board needs a patched kernel module.** The eight patches, the
  devicetree overlay and the udev rule are in
  [`kernel-patches/7.3/`](kernel-patches/7.3/README.md), with what each fixes and
  how to apply it. None is upstream yet, so this remains the biggest obstacle to
  reproducing anything here.
- **There is no code generator for this target.** The NPU runs only the
  dispatches the transform spec creates, so an operation reaches it only if a
  matcher claims it; unclaimed work stays on the CPU and still runs correctly.
- **An offloaded convolution runs its inputs at f16** (the ABI is
  f16-in/f32-accumulate). Where an f32 stem feeds int8 quantization, as in
  MobileNetV2, that is ~0.35-0.42 max|err| on the final logits, with the
  predicted class stable except on near-ties.
- **No known-wrong case is open.** A float16-converted graph whose LayerNorm
  is left decomposed in f16 overflows as written; `tools/import_onnx.py` runs
  those statistics in f32, as ONNX Runtime does (ISSUES.md C14, closed). VGG
  int8 aborting under a repeated benchmark loop (ISSUES.md C11) was re-run on
  2026-11-29 and no longer reproduces.
- **glibc 2.39 or newer on both sides.** The compiler (wheel and tarball,
  x86_64) and the runtime (arm64) are built on Ubuntu 24.04 and need its
  glibc: an Ubuntu 24.04 host and a Debian 13 board (2.41) work, older
  distributions do not. CI fails any artifact that needs more.
- **[`LIMITS.md`](LIMITS.md) records measurements, not capability.** A shape
  outside it is untested rather than unsupported; the register fields are
  almost always wider than the constants.
- **Releases are the durable reference.** Nightly artifacts expire after 14
  days, so link a [release](https://github.com/boydjohnson/iree-rocket/releases)
  rather than a nightly run.

## How this fits upstream

Nothing here is a fork. The compiler side is an out-of-tree IREE target
plugin loaded through `IREE_CMAKE_PLUGIN_PATHS`, and the runtime side is an
external HAL driver registered through IREE's own
`iree_register_external_hal_driver()`. IREE itself is a pinned commit of
`iree-org/iree` as a submodule, with no patches applied by the build.

The kernel side is mainline `accel/rocket` plus eight patches that are not
upstream, carried in [`kernel-patches/7.3/`](kernel-patches/7.3/README.md) and
rebased onto Armbian 7.3.6: Igor Paunovic's NPU DVFS series (v2, posted to
linux-rockchip), this project's PPU change and large-buffer fix, and Greg
Tomko's reset fix from the external
[`gregordinary/patches`](https://github.com/gregordinary/patches) series. Getting them upstream is the useful next step for anyone working on
that driver. **NPU devfreq**: the SoC boots the NPU pinned at 200 MHz with no
devfreq; the DVFS series adds an OPP table, a governor and a cooling device.
**Unconditional PPU completion**: upstream arms only the DPU interrupts, so a
standalone PPU-flying pooling job never reaches the completion path and is
retired by the watchdog instead. **Reset before IOMMU detach** on a job
timeout, so in-flight DMA cannot land in pages userspace has already freed.

What would help most from the hardware side is evidence for the
configurations the admission policy currently refuses as *unmeasured* rather
than *impossible*: register documentation or vendor captures for the shape
classes listed in [`LIMITS.md`](LIMITS.md), since every bound there is the
extent of an actual measurement and the register encodings are wider.

## Repository layout

| Path | Role |
|---|---|
| [`docs`](docs/README.md) | User documentation: the workflow, and a reference page for each command the `rocket-compiler` wheel installs, with its `--help` (generated by `tools/cli_docs.py`). |
| [`rocket-core`](rocket-core) | The planner: convolution/matmul descriptors, hardware limits, layout geometry, CBUF partitioning and tiling. Pure Rust, no dependencies, shared by the compiler and the runtime. |
| [`rocket-plan-ffi`](rocket-plan-ffi) | A versioned C ABI over that planner, so the compiler asks the same planner -- and packs the same coefficient bytes -- the runtime does. |
| [`iree-rocket-hal`](iree-rocket-hal) | ioctl/mmap access to the NPU and register command building. |
| [`rocket-hal-driver`](rocket-hal-driver) | The IREE HAL driver, statically linked into IREE's tools. Includes HAL CTS wiring. |
| [`rocket-runtime`](rocket-runtime) | The runtime as a library for C, C++ and Rust programs: `rocket/runtime.h`, a session over the NPU+CPU device pair every module needs (IREE's own session API takes one device), packaged as `libiree_rocket_runtime.{so,a}` with pkg-config and CMake files, plus Rust bindings in [`rocket-runtime/rust`](rocket-runtime/rust). |
| [`rocket-compiler-plugin`](rocket-compiler-plugin) | The IREE compiler target plugin ("Rocket"), in C++, plus the transform spec that matches and rewrites operations. |
| [`rocket-compiler`](rocket-compiler) | The compiler driver, as a library with typed `compile`, `audit` and `calibrate` entry points: applies the transform spec and the device flags it expects, and audits where every convolution and matmul went. |
| [`rocket-compiler-py`](rocket-compiler-py) | That library as the wheel's Python extension module, which `rocket` calls in its own process. |
| [`pip`](pip) | The `rocket-compiler` wheel and its `rocket` command: the ONNX importer (`rocket_compiler.importer`) and a nightly compiler build behind the extension module, depending on `iree-base-compiler` (pinned to the same IREE release), `onnx` and `onnxruntime`. Built by `tools/build_wheel.py`. |
| [`rocket-schema`](rocket-schema) | The FlatBuffers executable format shared by both sides. |
| [`tools`](tools) | ONNX import/export, the board regression gates, the model survey, the precision probe. |
| [`kernel-patches`](kernel-patches) | The out-of-tree `accel/rocket` patches the measured configuration runs, one directory per kernel series: [`7.3/`](kernel-patches/7.3/README.md) is the tracked one, at Armbian 7.3.6, with the NPU DVFS set approved for v0.1.0. GPL-2.0, unlike the rest of this repository. |
| [`iree-build`](iree-build) | CMake configuration, and `iree-src`, IREE as a pinned submodule. |

Each component's detailed role is in
[`agent-docs/developer-tools.md`](agent-docs/developer-tools.md#repository-layout).

## Continuous integration

| Workflow | Status | What it gates |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | [![CI](https://github.com/boydjohnson/iree-rocket/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/boydjohnson/iree-rocket/actions/workflows/ci.yml) | Every push and pull request: `cargo check`, `build`, `test` and `fmt` over the Rust workspace, plus the determinism gate (the same model compiled from two paths must give the same bytes), which borrows the last nightly's compiler library. It does not build IREE. |
| [`nightly.yml`](.github/workflows/nightly.yml) | [![Nightly artifacts](https://github.com/boydjohnson/iree-rocket/actions/workflows/nightly.yml/badge.svg?branch=main)](https://github.com/boydjohnson/iree-rocket/actions/workflows/nightly.yml) | Nightly, and the reason the prebuilt binaries above exist: the compiler with the Rocket plugin, the board runtime with the Rocket driver, the embeddable runtime library, the HAL CTS binaries and the crates' board test binaries. |

The hardware tests are `#[ignore]`d in CI -- nothing in GitHub Actions has an
NPU -- so correctness on the device is gated by three end-to-end regression
suites (convolution, matmul, pooling) run by hand against a real board, each
comparing against independently compiled CPU results, most cases exactly
rather than within a tolerance. Job-by-job detail is in
[`agent-docs/ci.md`](agent-docs/ci.md).

## Documents

[`docs/`](docs/README.md) is the user documentation: the workflow, and a page per
command-line tool with its full `--help`. Everything below is written for
contributors.

[`LIMITS.md`](LIMITS.md) is what the stack is *measured* to do and which layer
enforces each bound. [`ISSUES.md`](ISSUES.md) is every open defect, ranked, with
the measurements behind it; closed ones are indexed there and kept in
[`agent-docs/issues-resolved.md`](agent-docs/issues-resolved.md). [`ROADMAP.md`](ROADMAP.md) is which operations the
hardware could reach and in what order; [`COMPILER_ROADMAP.md`](COMPILER_ROADMAP.md)
is the compiler-side plan, with [`DYNAMIC_SHAPES.md`](DYNAMIC_SHAPES.md) and
[`SOFTMAX.md`](SOFTMAX.md) as single-topic notes.

[`agent-docs/`](agent-docs) holds the detailed working documents --
[board setup](agent-docs/board-setup.md), the
[ONNX-to-board walkthrough](agent-docs/onnx-to-numbers.md),
[developer tools](agent-docs/developer-tools.md), [CI](agent-docs/ci.md), the
[IREE 3.14 bump record](agent-docs/iree-3.14-bump.md) behind the numbers
above, the [Mali/panvk Vulkan spike](agent-docs/vulkan-panvk-spike.md),
[bring-your-own quantization, measured](agent-docs/quantization-byo-measured.md),
[what to expect from ONNX models and quantization](agent-docs/onnx-quantization-dx.md),
the [ImageNet accuracy gate](agent-docs/accuracy-gate-imagenet.md),
open questions and dated survey results. They are written for
contributors rather than for a first read.

## Building from source

Clone with submodules (`git submodule update --init --recursive`), then
`cargo test --workspace` for the Rust side, which needs no IREE build. The
three CMake configurations -- the compiler, the host runtime and the aarch64
runtime -- are in
[`agent-docs/developer-tools.md`](agent-docs/developer-tools.md#building).
