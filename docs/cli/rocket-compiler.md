# `rocket-compiler`

Compiles a model imported with [`rocket-import-onnx`](rocket-import-onnx.md)
into a `.vmfb` for the RK3588. The convolutions, matmuls and pooling the NPU
can run go to the NPU; everything else runs on the CPU in the same module. It
runs on an x86_64 Linux host, and the module it writes is for the board.

It has three subcommands:

| Subcommand | What it does |
|---|---|
| `compile` | Builds the `.vmfb`. With `--data-type int8` it also quantizes the model, calibrating it with onnxruntime first. |
| `audit` | Prints one line per convolution and matmul: its shape, precision, where it ran, and why. Run it first on a model of your own. |
| `calibrate` | Writes a `ranges.json` for `compile --quantize-ranges`, for when you want calibration as a separate step. |

## Typical use

```sh
# fp16 (the default for a float model)
rocket-compiler compile --input model/model.mlir --output model.vmfb

# Where did each convolution and matmul go, and why?
rocket-compiler audit --input model/model.mlir

# int8: quantize a float32 import, calibrating on .npy/.npz samples
rocket-compiler compile --input model/model.mlir --output model.int8.vmfb \
    --data-type int8 --calibration-file samples/

# The CPU-only baseline to compare against: same pipeline, no NPU
rocket-compiler compile --input model/model.mlir --output model.cpu.vmfb --no-offload
```

The CPU half targets the board (`aarch64-linux-gnu`) by default, so no target
flag is needed. The compiler library and transform spec come with the
installed package.

For int8, import the float32 model with `rocket-import-onnx --for-int8`, and
make the samples with [`rocket-quantize-prepare`](rocket-quantize-prepare.md)
or your own preprocessing. The ranges are written next to the module
(`model.int8.ranges.json`) and reused when the next compile has the same
model, samples and options.

## Options you'll reach for

| Option | Use |
|---|---|
| `--data-type int8`, `--calibration-file FILE...` | Quantize in the compile. Files are `.npy` (one input, or a stack), `.npz` (one array per input, by name) or directories of them. |
| `--quantize-classifier`, `--quantize-residual-skip` | Quantize more of a CNN: the classifier tail, and the residual adds' skip path. Both are lossy; the release notes give each model's measured accuracy. |
| `--quantize-ranges FILE` | Quantize with a `ranges.json` from `calibrate`. A module built from the same file is byte-identical. |
| `--no-offload` | The CPU-only build of the same model: the fair baseline for a speedup. |
| `--report-json FILE` | Write the placement audit as JSON alongside the module. |
| `--strict-offload` | Fail if any convolution or matmul fell back to the CPU. |
| `--place RULE` | Pin parts of the model to a device or precision, by ONNX node name, op type or tensor path. |

## Names in the help text

The help below was written for this project's developers, so it refers to the
Python tools by their source paths. Installed from the wheel, they are
commands:

| The help says | You run |
|---|---|
| `tools/import_onnx.py` | `rocket-import-onnx` |
| `tools/quantize_prepare.py` | `rocket-quantize-prepare` |

Its references to `agent-docs/`, `ISSUES.md` and similar are documents in the
[repository](https://github.com/boydjohnson/iree-rocket); none of them is
needed to use the command.

## Full help

The `--help` output of the installed command, verbatim. `-h` prints a shorter
summary of the same options.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-compiler`

```text
Compile and audit Rocket placement for a model

Usage: rocket-compiler <COMMAND>

Commands:
  compile    Full compile to a .vmfb
  audit      Compile to executable-targets and print why each convolution and matmul candidate is where it is: the shared planner's decision for each, what ended up on Rocket vs CPU, and the reconciliation between them
  calibrate  Calibrate a float model for `--quantize-ranges`: run it with onnxruntime over `.npy` inputs and write the min and max of every tensor the `rocket-quantize` pass reads a range for, as `ranges.json`. `tools/quantize_prepare.py` prepares the model and writes the inputs; the recipe is in agent-docs/onnx-to-numbers.md, step 9
  help       Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help
```

### `rocket-compiler compile`

```text
Full compile to a .vmfb

Usage: rocket-compiler compile [OPTIONS] --input <INPUT> --output <OUTPUT>

Options:
      --iree-compiler-lib <IREE_COMPILER_LIB>
          Path to libIREECompiler.so. Falls back to the IREE_COMPILER_LIB env var, then to the copy installed with this executable: the distribution package's private library directory, else `../lib/libIREECompiler.so` beside it (the layout of the nightly `iree-compile-x86_64` tarball)

      --input <INPUT>
          Input MLIR file

      --transform-spec <TRANSFORM_SPEC>
          Rocket transform spec .mlir file. Defaults to the one installed with this executable: the distribution package's (/usr/share/rocket-compiler), else `../share/rocket/rocket_conv2d_transform_spec.mlir` beside it (the nightly tarball), else the one in the sibling rocket-compiler-plugin checkout

      --npu
          Put the NPU in the device set. The device set is exactly the `--npu`/`--cpu`/`--gpu` flags given, and a module never references a device outside it. With none of them the set is `--npu --cpu`, which is the default compile. Unplaced work the NPU does not claim goes to the CPU, which is the fallback device.
          
          The sets one module can hold (agent-docs/device-placement-design.md, contract 3): `--npu --cpu`; `--cpu` (the same as `--no-offload`); `--gpu` (everything on the Mali through Vulkan; the same as `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3`, and it needs a compiler built with `vulkan-spirv`); and `--npu` alone, which compiles only if the NPU claims every dispatch and otherwise fails naming each ONNX node left over. That makes it the way to ask "what does not run on the NPU?". `--npu --gpu` puts what the NPU does not claim on the GPU. `--gpu --cpu` runs on the CPU except what `--place 'gpu ...'` rules put on the GPU; run it with the GPU as the lead device (`--device=vulkan://... --device=local-task`). `--npu --gpu --cpu` is the default plus GPU sections; run it with `--device=vulkan://... --device=rocket --device=local-task`.

      --cpu
          Put the CPU in the device set; see `--npu`

      --gpu
          Put the GPU (the Mali-G610, through Vulkan) in the device set; see `--npu`

      --place <RULE|FILE>
          A placement rule, or a file of them (one per line, `#` comments). Repeatable; rules apply in order and the last one matching a node wins.
          
          A rule is `DEVICE [NUMERICS] SELECTOR`: DEVICE is `npu`, `cpu` or `gpu` and must be in the device set; NUMERICS is `fp16`, `int8` or `f32` (npu: fp16 or int8; cpu: f32 or int8; gpu: f32). On a QDQ model, float numerics run the section in float: the Q/DQ pairs inside it are removed and its nodes are not folded into int8. `int8` on a QDQ section keeps it int8; on a float section it quantizes the section with `--quantize-ranges`, a file `calibrate` wrote for the same rules (only the `int8` rules' nodes are quantized; without `int8` rules, float rules carve their nodes out of a whole-model `--quantize-ranges`). SELECTOR is `nodes: GLOB...` over ONNX node names (`*` crosses `/`), `op: TYPE...` over ONNX op types, or `between: START[, ...] -> END[, ...]` over ONNX tensor names: every node on a path from a start tensor to an end tensor. A rule that matches no node is an error. A value with whitespace in it is a rule; anything else is read as a file.
          
          Needs a module imported with `tools/import_onnx.py`, which keeps node names (and records the tensor names `between:` needs). agent-docs/device-placement-design.md, "Section selectors".
          
          A rule is a hard constraint. The spec's matchers decline every op whose node a rule put off the NPU, and after placement the compile fails, naming the node and the reason, if a rule did not hold: a node placed on the NPU that no Rocket matcher claimed (with the planner's reason, for a convolution or matmul), one placed on the CPU that the NPU claimed, a dispatch that fuses nodes from two devices, or an epilogue (a ReLU, a quantize) placed apart from the op it was fused into. `audit` prints the rule behind every node, where each one ran, and the tensors that cross between devices with their sizes.

      --no-offload
          Build the like-for-like CPU-only baseline; the same as `--cpu`. Same pipeline, same spec, same device topology, same placement pin, but the module carries `rocket.no_npu`: every matcher declines (through `transform.rocket.match.admitted` or `transform.rocket.match.npu_section`, which `cargo test` checks every matcher calls), the offload-only rewrites stand down, and nothing reaches the NPU. A module that still has a Rocket executable is refused rather than written.
          
          A `libIREECompiler.so` built before `rocket.no_npu` existed (PR #151, 2026-11-28) is refused: its plugin would offload regardless.
          
          This is the only correct CPU arm for an NPU-vs-CPU comparison. A module built with plain `iree-compile` never runs the spec's channels-last conversion and is 2.8x slower for that reason alone -- see ISSUES.md M4.

      --elementwise
          Enable the ROADMAP Phase 1 element-wise matchers, which are commented out in the shipped transform spec.
          
          Off by default because ISSUES.md P8 measured that at the current per-dispatch cost more offload sites make a model slower: an element-wise op does less arithmetic than its own dispatch tax. This exists so both arms can be measured, not because the default is provisional -- turn it on, measure against `--no-offload`, and let the number decide.
          
          Composes with `--no-offload`: the element-wise entries are enabled first and then declined with everything else, so the baseline arm runs the identical pipeline.

      --batch-matmul
          Enable ISSUES.md C15: split a static-batch `linalg.batch_matmul` into one `linalg.matmul` per batch element, so the existing matmul path claims them. ViT's attention core is twenty-four such dispatch sites on a twelve-layer model.
          
          Off by default for the reason `--elementwise` is: it multiplies dispatch count by the batch -- ViT-B/16's twenty-four sites become two hundred and eighty-eight -- against a per-dispatch cost ISSUES.md P8 measured as flat, and which the ViT profile puts at 1.6 ms of `record` alone. This exists so both arms can be measured. Turn it on, measure against `--no-offload`, and let the number decide.
          
          Composes with `--no-offload` the same way `--elementwise` does: the pass is spliced in first and every matcher declines afterwards, so the baseline runs the identical pipeline.

      --rocket-device-name <ROCKET_DEVICE_NAME>
          Name of the `!hal.device` global the NPU half of the module is placed on, and of the CPU (or GPU -- see `--cpu-device-backend`) half.
          
          The shipped transform spec hardcodes `@rocket_device` and `@cpu_device` in its `#hal.device.affinity` and `#hal.device.topology` attributes, so renaming either one has to reach the spec as well; `resolve_transform_spec` rewrites a copy of it (`spec::rename_device`) and says how many references it moved. A spec given with `--transform-spec` that names some *third* device is still rejected up front, because those references live in attributes, attributes are not symbol-verified, and a dangling one segfaults the compiler much later instead of reporting an error.
          
          [default: rocket_device]

      --cpu-device-name <CPU_DEVICE_NAME>
          [default: cpu_device]

      --cpu-device-backend <CPU_DEVICE_BACKEND>
          The IREE target-device backend behind `--cpu-device-name`: the device every dispatch the Rocket matchers did *not* claim is placed on.
          
          `local` (the default) is IREE's llvm-cpu backend and is the only configuration anything in this repository has measured. `vulkan` puts that half of the module on a Vulkan device instead -- on the RK3588 that is the Mali-G610 through panthor/panvk (agent-docs/vulkan-panvk-spike.md) -- and needs an `iree-compile` built with the `vulkan-spirv` target registered alongside `rocket`, plus `--iree-flag=--iree-vulkan-target=valhall3`.
          
          Anything other than `local` drops the llvm-cpu flags this CLI would otherwise set, since no llvm-cpu executable is produced; rename the device with `--cpu-device-name` so the IR does not call a GPU `@cpu_device`.
          
          [default: local]

      --llvmcpu-target-cpu <LLVMCPU_TARGET_CPU>
          LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`). `generic` is the board default. `cortex-a76` changes every model's CPU code (and fp16 rounding, through `+fullfp16`) and measured between 5% faster and 5% slower across the survey, while the one feature the int8 ukernel needs comes from `--llvmcpu-target-cpu-features` (agent-docs/qdq-bert-profile.md, "Lever 1, measured")
          
          [default: generic]

      --llvmcpu-target-cpu-features <LLVMCPU_TARGET_CPU_FEATURES>
          LLVM features added to the CPU's own (`--iree-llvmcpu-target-cpu-features`). `auto`, the default, is `+dotprod` on an aarch64 triple and nothing on any other; an empty value adds nothing. The RK3588's A76 and A55 cores both have `+dotprod`, and it is what lets `--int8-data-tiling` pick the `sdot` tile. Recorded in the build record
          
          [default: auto]

      --int8-data-tiling <INT8_DATA_TILING>
          Which CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`, the default, is `attention` on an aarch64 triple and `off` otherwise. `attention` is the integer matmuls with a batch dimension (QDQ BERT's `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` adds the weight-bearing integer matmuls, which a `--no-offload` QDQ BERT runs 9.5x faster but ResNet50 int8's `--no-offload` arm fails to compile; `off` is IREE's default. Needs IREE patch 0005 in the library. Recorded in the build record

          Possible values:
          - auto:      `attention` on an aarch64 triple, `off` on any other: an x86 host has no `+dotprod` tile, so data tiling would only add pack dispatches
          - attention: Integer contractions with a batch dimension: the attention matmuls
          - all:       Every integer contraction, the weight-bearing ones too. It makes QDQ BERT's `--no-offload` arm 9.5x faster, bit-identical, but fails to compile ResNet50 int8's `--no-offload` arm; for measurements
          - off:       No data tiling: IREE's default
          
          [default: auto]

      --strict-offload
          Fail the compile if any convolution or matmul candidate did not reach the NPU, instead of letting it fall back to the CPU.
          
          Scope, which is narrower than "everything ran on the NPU". It fails on a candidate the shared planner refused, one the admission envelope has no evidence for, one whose form the Rocket lowering cannot express, an accepted candidate with no Rocket dispatch site to account for it, and any CPU dispatch whose export name says it is running a convolution or a matmul. It cannot see an operation IREE fused into a larger element-wise dispatch, which leaves no named evidence in the module -- so a pass means "nothing observably left on the CPU", not a proof.
          
          Pointless with `--no-offload`, which exists to put everything on the CPU; the two together are rejected rather than made to contradict each other.

      --strict-precision
          Fail unless every convolution and matmul candidate the model asks to run at int8 is planned at an int8 rung. The model asks where a QDQ graph feeds the candidate a `DequantizeLinear` (a model quantized elsewhere, QOperator included), and wherever `--quantize-ranges` quantized it. Without the flag, the audit lists each such downgrade (`Precision: ...`) and the build goes on at fp16 or f32

      --strict
          Fail the compile unless every ONNX node runs on its first-choice device: the one its `--place` rule names, or, for a node no rule places, the NPU when the NPU is in the device set. The default policy falls back to the CPU quietly; with `--strict` nothing does, so a node meant for the CPU needs a rule that says so (`cpu op: Softmax`).
          
          The failure lists every node that fell back, with the planner's reason for a convolution or matmul, and a count by op type. Shape-only ops (Reshape, Flatten, ...) run nowhere and are exempt; a node that has no dispatch of its own counts on the device it was folded into.
          
          This widens `--strict-offload` (convolution and matmul candidates only) to every node (device-placement-design.md, "The CLI"). It reads node names, so it needs a module imported with `tools/import_onnx.py`. A device set without the NPU (`--cpu`, `--gpu`) passes trivially.

      --strict-layout
          Fail the compile if any edge between two Rocket dispatches was left dense by `rocket-assign-layout`: the consumer would repack what the producer's cube already holds, because the two geometries differ (a pool's four-rounded surface stride, a channel count the consumer pads) or the producer publishes no cube. The audit names each such edge and the failing condition. COMPILER_ROADMAP.md 6.2

      --report-json <REPORT_JSON>
          Also write the placement audit as JSON to this path: one record per candidate with its location, kind, shape, precision, decision, reason code and message, tile summary and limit class, plus the dispatch-site and hardware-job counts and the reconciliation between them

      --llvmcpu-target-triple <LLVMCPU_TARGET_TRIPLE>
          LLVM target triple for the CPU half of the compile. Only affects the `llvm-cpu` executables; Rocket executables are serialized by the plugin and are target-independent.
          
          Defaults to the board's, `aarch64-linux-gnu`, rather than the host's: a `.vmfb` from this compiler is for an RK3588, and a default that followed the machine running the compiler would make the same command produce different bytes on a laptop and on the board (agent-docs/device-placement-design.md, "Determinism contract"). `host` asks for IREE's own host-triple default instead, for a module meant to run where it was built; the build record says `host` then, since the triple it stands for is not known here. Either way the value is recorded in the module.
          
          [default: aarch64-linux-gnu]

      --module-name <MODULE_NAME>
          Name of the compiled module: the `module` in `module.main_graph`, and the stem of every linked CPU executable (`module_linked_...`).
          
          IREE would otherwise name the executables after the input file's stem, so the same model compiled from two file names gave two different `.vmfb`s. The default, `module`, is what IREE calls an unnamed module and what every caller in this repository already resolves functions against.
          
          [default: module]

      --no-pack-weights
          Skip `rocket-pack-weights`, leaving every constant filter in its logical HWCF order for the driver to pack at dispatch time.
          
          This exists to measure the runtime packer, which a hoisted module never reaches: COMPILER_ROADMAP.md 6.3 moved constant-filter packing to compile time, so a current `.vmfb` prints no `pack.weights` phase at all and the driver's packer and `weight_cache` are only on the path for a filter the hoist cannot reach. A module built with this flag is the pre-6.3 configuration, which is the one `weight_cache.rs`'s 99 ms and 6.3's own cold-start numbers were measured in. It is slower by construction and is not a shipping configuration.

      --iree-flag <IREE_FLAGS>
          An extra IREE compiler flag, passed through verbatim after the ones this CLI sets, so it wins where they overlap. Repeatable. For diagnostic builds the CLI has no option for, e.g. a CPU profile: `--iree-flag=--iree-llvmcpu-link-embedded=false --iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU dispatch a system shared library that `perf` can name (run it with `IREE_PRESERVE_DYLIB_TEMP_FILES=1`)

      --quantize-ranges <RANGES>
          Quantize this float model to int8 with the calibrated ranges in this `ranges.json`: uint8 asymmetric activations, int8 symmetric per-channel weights, int32 biases, Relu and Clip(0, 6) folded into the convolution in front of them, written as QuantizeLinear / DequantizeLinear (the form the frozen reference, `tools/quantize_onnx_int8.py --per-channel`, writes). The file is tied to one import of one model and one set of these options by a fingerprint of its tap list, and the compile is refused when they do not match. `rocket-compiler calibrate` writes it, with the same options. The file's hash is recorded in the module's build record. A shape set is quantized body by body from the one file, made for one of its shapes

      --quantize-residual-skip
          With `--quantize-ranges`: read each residual Add's float skip operand back through its int8 quantization, so the NPU's int8 add can run it. Lossy, and a model change

      --quantize-classifier
          With `--quantize-ranges`: quantize the classifier tail too -- the residual Add whose ReLU only the global pool reads, the pool, the Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float bias Add. Lossy, and a model change

      --quantize-per-tensor
          With `--quantize-ranges`: one int8 weight scale per convolution instead of one per output channel, each conv written as the `QLinearConv` `tools/quantize_onnx_int8.py --no-per-channel` writes. Costs ImageNet top-1 (agent-docs/accuracy-gate-imagenet.md); the same ranges file serves both, since it changes no tap

      --quantize-matmul
          With `--quantize-ranges` or `--calibration-file`: also quantize MatMul and Gemm the way ONNX Runtime's `quantize_static` does for a transformer (QDQ, int8 activations and weights, per-channel weights, op types MatMul and Gemm): an int8 Q/DQ pair on every activation input and output, a constant weight per channel, a Gemm bias int32 (agent-docs/int8-matmul-plan.md). Convolutions keep uint8. Changes the tap list, so `calibrate` takes it too.
          
          With `--data-type int8` it is on by default when the model has a MatMul or more than one Gemm (a transformer, or a CNN with MLP blocks such as ConvNeXt; not a CNN whose one Gemm is its classifier), and with `--quantize-ranges` it follows what the ranges file was calibrated for. `--no-quantize-matmul` turns it off.

      --no-quantize-matmul
          Leave MatMul and Gemm float under `--data-type int8`, where `--quantize-matmul` would otherwise be on by default

      --quantize-exclude <NODE>
          With `--quantize-ranges`: leave this node float. `Op:ordinal` (`Conv:0` is the first Conv in the model) or the ONNX node name a `tools/import_onnx.py` import keeps. Repeatable

      --data-type <TYPE>
          The precision a float import runs at. `fp16` is what a float import gets without this flag: the transform spec demotes each convolution and matmul it offloads. `int8` quantizes the model, from ranges `--calibration-file` calibrates in this run or from `--quantize-ranges` (agent-docs/compile-issues.md). `--quantize-ranges` alone still implies `int8`
          
          [possible values: fp16, int8]

      --calibration-file <FILE>...
          With `--data-type int8`: calibrate here instead of with `rocket-compiler calibrate`. Each FILE is a `.npy` holding one input of the model's input shape or a stack of them along a leading batch dimension, an `.npz` (`numpy.savez`) holding one such array per model input by name (required for a model with several inputs, a transformer's `input_ids` and `attention_mask`), or a directory of them read in name order; files are read in the order given. onnxruntime runs the ONNX model the import was made from (`rocket.source_onnx`, which `tools/import_onnx.py` records, or `--onnx`), with the same `--quantize-*` and `--place` options as this compile, so the two cannot disagree. Loads onnxruntime; nothing else in `compile` does

      --onnx <ONNX>
          With `--calibration-file`: the ONNX model the import was made from, for an import with no `rocket.source_onnx`. Checked against the recorded hash when the import has one

      --onnxruntime-lib <LIB>
          With `--calibration-file`: libonnxruntime.so, 1.23 or later; see `calibrate --onnxruntime-lib`

      --calibration-threads <N>
          With `--calibration-file`: onnxruntime's intra-op thread count (default 1). It changes the ranges; see `calibrate --intra-op-threads`

      --ranges-out <PATH>
          With `--calibration-file`: where to write the ranges, and where a previous run's ranges are reused from (see `--recalibrate`). `compile` defaults to the output's name with `.ranges.json` for its extension; `audit` defaults to a temporary file it removes. The module's build record holds the file's hash, as with `--quantize-ranges`, so a module built from it again with `--quantize-ranges` is identical

      --recalibrate
          With `--calibration-file`: calibrate even when the ranges file is already there and matches. Without it, `compile` reuses a ranges file recording the same tap list, options, ONNX model (sha256), inputs (sha256 of each, in order), onnxruntime version, machine and thread count, and says why when it recalibrates instead

      --output <OUTPUT>
          Output .vmfb path

  -h, --help
          Print help (see a summary with '-h')
```

### `rocket-compiler audit`

```text
Compile to executable-targets and print why each convolution and matmul candidate is where it is: the shared planner's decision for each, what ended up on Rocket vs CPU, and the reconciliation between them

Usage: rocket-compiler audit [OPTIONS] --input <INPUT>

Options:
      --iree-compiler-lib <IREE_COMPILER_LIB>
          Path to libIREECompiler.so. Falls back to the IREE_COMPILER_LIB env var, then to the copy installed with this executable: the distribution package's private library directory, else `../lib/libIREECompiler.so` beside it (the layout of the nightly `iree-compile-x86_64` tarball)

      --input <INPUT>
          Input MLIR file

      --transform-spec <TRANSFORM_SPEC>
          Rocket transform spec .mlir file. Defaults to the one installed with this executable: the distribution package's (/usr/share/rocket-compiler), else `../share/rocket/rocket_conv2d_transform_spec.mlir` beside it (the nightly tarball), else the one in the sibling rocket-compiler-plugin checkout

      --npu
          Put the NPU in the device set. The device set is exactly the `--npu`/`--cpu`/`--gpu` flags given, and a module never references a device outside it. With none of them the set is `--npu --cpu`, which is the default compile. Unplaced work the NPU does not claim goes to the CPU, which is the fallback device.
          
          The sets one module can hold (agent-docs/device-placement-design.md, contract 3): `--npu --cpu`; `--cpu` (the same as `--no-offload`); `--gpu` (everything on the Mali through Vulkan; the same as `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3`, and it needs a compiler built with `vulkan-spirv`); and `--npu` alone, which compiles only if the NPU claims every dispatch and otherwise fails naming each ONNX node left over. That makes it the way to ask "what does not run on the NPU?". `--npu --gpu` puts what the NPU does not claim on the GPU. `--gpu --cpu` runs on the CPU except what `--place 'gpu ...'` rules put on the GPU; run it with the GPU as the lead device (`--device=vulkan://... --device=local-task`). `--npu --gpu --cpu` is the default plus GPU sections; run it with `--device=vulkan://... --device=rocket --device=local-task`.

      --cpu
          Put the CPU in the device set; see `--npu`

      --gpu
          Put the GPU (the Mali-G610, through Vulkan) in the device set; see `--npu`

      --place <RULE|FILE>
          A placement rule, or a file of them (one per line, `#` comments). Repeatable; rules apply in order and the last one matching a node wins.
          
          A rule is `DEVICE [NUMERICS] SELECTOR`: DEVICE is `npu`, `cpu` or `gpu` and must be in the device set; NUMERICS is `fp16`, `int8` or `f32` (npu: fp16 or int8; cpu: f32 or int8; gpu: f32). On a QDQ model, float numerics run the section in float: the Q/DQ pairs inside it are removed and its nodes are not folded into int8. `int8` on a QDQ section keeps it int8; on a float section it quantizes the section with `--quantize-ranges`, a file `calibrate` wrote for the same rules (only the `int8` rules' nodes are quantized; without `int8` rules, float rules carve their nodes out of a whole-model `--quantize-ranges`). SELECTOR is `nodes: GLOB...` over ONNX node names (`*` crosses `/`), `op: TYPE...` over ONNX op types, or `between: START[, ...] -> END[, ...]` over ONNX tensor names: every node on a path from a start tensor to an end tensor. A rule that matches no node is an error. A value with whitespace in it is a rule; anything else is read as a file.
          
          Needs a module imported with `tools/import_onnx.py`, which keeps node names (and records the tensor names `between:` needs). agent-docs/device-placement-design.md, "Section selectors".
          
          A rule is a hard constraint. The spec's matchers decline every op whose node a rule put off the NPU, and after placement the compile fails, naming the node and the reason, if a rule did not hold: a node placed on the NPU that no Rocket matcher claimed (with the planner's reason, for a convolution or matmul), one placed on the CPU that the NPU claimed, a dispatch that fuses nodes from two devices, or an epilogue (a ReLU, a quantize) placed apart from the op it was fused into. `audit` prints the rule behind every node, where each one ran, and the tensors that cross between devices with their sizes.

      --no-offload
          Build the like-for-like CPU-only baseline; the same as `--cpu`. Same pipeline, same spec, same device topology, same placement pin, but the module carries `rocket.no_npu`: every matcher declines (through `transform.rocket.match.admitted` or `transform.rocket.match.npu_section`, which `cargo test` checks every matcher calls), the offload-only rewrites stand down, and nothing reaches the NPU. A module that still has a Rocket executable is refused rather than written.
          
          A `libIREECompiler.so` built before `rocket.no_npu` existed (PR #151, 2026-11-28) is refused: its plugin would offload regardless.
          
          This is the only correct CPU arm for an NPU-vs-CPU comparison. A module built with plain `iree-compile` never runs the spec's channels-last conversion and is 2.8x slower for that reason alone -- see ISSUES.md M4.

      --elementwise
          Enable the ROADMAP Phase 1 element-wise matchers, which are commented out in the shipped transform spec.
          
          Off by default because ISSUES.md P8 measured that at the current per-dispatch cost more offload sites make a model slower: an element-wise op does less arithmetic than its own dispatch tax. This exists so both arms can be measured, not because the default is provisional -- turn it on, measure against `--no-offload`, and let the number decide.
          
          Composes with `--no-offload`: the element-wise entries are enabled first and then declined with everything else, so the baseline arm runs the identical pipeline.

      --batch-matmul
          Enable ISSUES.md C15: split a static-batch `linalg.batch_matmul` into one `linalg.matmul` per batch element, so the existing matmul path claims them. ViT's attention core is twenty-four such dispatch sites on a twelve-layer model.
          
          Off by default for the reason `--elementwise` is: it multiplies dispatch count by the batch -- ViT-B/16's twenty-four sites become two hundred and eighty-eight -- against a per-dispatch cost ISSUES.md P8 measured as flat, and which the ViT profile puts at 1.6 ms of `record` alone. This exists so both arms can be measured. Turn it on, measure against `--no-offload`, and let the number decide.
          
          Composes with `--no-offload` the same way `--elementwise` does: the pass is spliced in first and every matcher declines afterwards, so the baseline runs the identical pipeline.

      --rocket-device-name <ROCKET_DEVICE_NAME>
          Name of the `!hal.device` global the NPU half of the module is placed on, and of the CPU (or GPU -- see `--cpu-device-backend`) half.
          
          The shipped transform spec hardcodes `@rocket_device` and `@cpu_device` in its `#hal.device.affinity` and `#hal.device.topology` attributes, so renaming either one has to reach the spec as well; `resolve_transform_spec` rewrites a copy of it (`spec::rename_device`) and says how many references it moved. A spec given with `--transform-spec` that names some *third* device is still rejected up front, because those references live in attributes, attributes are not symbol-verified, and a dangling one segfaults the compiler much later instead of reporting an error.
          
          [default: rocket_device]

      --cpu-device-name <CPU_DEVICE_NAME>
          [default: cpu_device]

      --cpu-device-backend <CPU_DEVICE_BACKEND>
          The IREE target-device backend behind `--cpu-device-name`: the device every dispatch the Rocket matchers did *not* claim is placed on.
          
          `local` (the default) is IREE's llvm-cpu backend and is the only configuration anything in this repository has measured. `vulkan` puts that half of the module on a Vulkan device instead -- on the RK3588 that is the Mali-G610 through panthor/panvk (agent-docs/vulkan-panvk-spike.md) -- and needs an `iree-compile` built with the `vulkan-spirv` target registered alongside `rocket`, plus `--iree-flag=--iree-vulkan-target=valhall3`.
          
          Anything other than `local` drops the llvm-cpu flags this CLI would otherwise set, since no llvm-cpu executable is produced; rename the device with `--cpu-device-name` so the IR does not call a GPU `@cpu_device`.
          
          [default: local]

      --llvmcpu-target-cpu <LLVMCPU_TARGET_CPU>
          LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`). `generic` is the board default. `cortex-a76` changes every model's CPU code (and fp16 rounding, through `+fullfp16`) and measured between 5% faster and 5% slower across the survey, while the one feature the int8 ukernel needs comes from `--llvmcpu-target-cpu-features` (agent-docs/qdq-bert-profile.md, "Lever 1, measured")
          
          [default: generic]

      --llvmcpu-target-cpu-features <LLVMCPU_TARGET_CPU_FEATURES>
          LLVM features added to the CPU's own (`--iree-llvmcpu-target-cpu-features`). `auto`, the default, is `+dotprod` on an aarch64 triple and nothing on any other; an empty value adds nothing. The RK3588's A76 and A55 cores both have `+dotprod`, and it is what lets `--int8-data-tiling` pick the `sdot` tile. Recorded in the build record
          
          [default: auto]

      --int8-data-tiling <INT8_DATA_TILING>
          Which CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`, the default, is `attention` on an aarch64 triple and `off` otherwise. `attention` is the integer matmuls with a batch dimension (QDQ BERT's `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` adds the weight-bearing integer matmuls, which a `--no-offload` QDQ BERT runs 9.5x faster but ResNet50 int8's `--no-offload` arm fails to compile; `off` is IREE's default. Needs IREE patch 0005 in the library. Recorded in the build record

          Possible values:
          - auto:      `attention` on an aarch64 triple, `off` on any other: an x86 host has no `+dotprod` tile, so data tiling would only add pack dispatches
          - attention: Integer contractions with a batch dimension: the attention matmuls
          - all:       Every integer contraction, the weight-bearing ones too. It makes QDQ BERT's `--no-offload` arm 9.5x faster, bit-identical, but fails to compile ResNet50 int8's `--no-offload` arm; for measurements
          - off:       No data tiling: IREE's default
          
          [default: auto]

      --strict-offload
          Fail the compile if any convolution or matmul candidate did not reach the NPU, instead of letting it fall back to the CPU.
          
          Scope, which is narrower than "everything ran on the NPU". It fails on a candidate the shared planner refused, one the admission envelope has no evidence for, one whose form the Rocket lowering cannot express, an accepted candidate with no Rocket dispatch site to account for it, and any CPU dispatch whose export name says it is running a convolution or a matmul. It cannot see an operation IREE fused into a larger element-wise dispatch, which leaves no named evidence in the module -- so a pass means "nothing observably left on the CPU", not a proof.
          
          Pointless with `--no-offload`, which exists to put everything on the CPU; the two together are rejected rather than made to contradict each other.

      --strict-precision
          Fail unless every convolution and matmul candidate the model asks to run at int8 is planned at an int8 rung. The model asks where a QDQ graph feeds the candidate a `DequantizeLinear` (a model quantized elsewhere, QOperator included), and wherever `--quantize-ranges` quantized it. Without the flag, the audit lists each such downgrade (`Precision: ...`) and the build goes on at fp16 or f32

      --strict
          Fail the compile unless every ONNX node runs on its first-choice device: the one its `--place` rule names, or, for a node no rule places, the NPU when the NPU is in the device set. The default policy falls back to the CPU quietly; with `--strict` nothing does, so a node meant for the CPU needs a rule that says so (`cpu op: Softmax`).
          
          The failure lists every node that fell back, with the planner's reason for a convolution or matmul, and a count by op type. Shape-only ops (Reshape, Flatten, ...) run nowhere and are exempt; a node that has no dispatch of its own counts on the device it was folded into.
          
          This widens `--strict-offload` (convolution and matmul candidates only) to every node (device-placement-design.md, "The CLI"). It reads node names, so it needs a module imported with `tools/import_onnx.py`. A device set without the NPU (`--cpu`, `--gpu`) passes trivially.

      --strict-layout
          Fail the compile if any edge between two Rocket dispatches was left dense by `rocket-assign-layout`: the consumer would repack what the producer's cube already holds, because the two geometries differ (a pool's four-rounded surface stride, a channel count the consumer pads) or the producer publishes no cube. The audit names each such edge and the failing condition. COMPILER_ROADMAP.md 6.2

      --report-json <REPORT_JSON>
          Also write the placement audit as JSON to this path: one record per candidate with its location, kind, shape, precision, decision, reason code and message, tile summary and limit class, plus the dispatch-site and hardware-job counts and the reconciliation between them

      --llvmcpu-target-triple <LLVMCPU_TARGET_TRIPLE>
          LLVM target triple for the CPU half of the compile. Only affects the `llvm-cpu` executables; Rocket executables are serialized by the plugin and are target-independent.
          
          Defaults to the board's, `aarch64-linux-gnu`, rather than the host's: a `.vmfb` from this compiler is for an RK3588, and a default that followed the machine running the compiler would make the same command produce different bytes on a laptop and on the board (agent-docs/device-placement-design.md, "Determinism contract"). `host` asks for IREE's own host-triple default instead, for a module meant to run where it was built; the build record says `host` then, since the triple it stands for is not known here. Either way the value is recorded in the module.
          
          [default: aarch64-linux-gnu]

      --module-name <MODULE_NAME>
          Name of the compiled module: the `module` in `module.main_graph`, and the stem of every linked CPU executable (`module_linked_...`).
          
          IREE would otherwise name the executables after the input file's stem, so the same model compiled from two file names gave two different `.vmfb`s. The default, `module`, is what IREE calls an unnamed module and what every caller in this repository already resolves functions against.
          
          [default: module]

      --no-pack-weights
          Skip `rocket-pack-weights`, leaving every constant filter in its logical HWCF order for the driver to pack at dispatch time.
          
          This exists to measure the runtime packer, which a hoisted module never reaches: COMPILER_ROADMAP.md 6.3 moved constant-filter packing to compile time, so a current `.vmfb` prints no `pack.weights` phase at all and the driver's packer and `weight_cache` are only on the path for a filter the hoist cannot reach. A module built with this flag is the pre-6.3 configuration, which is the one `weight_cache.rs`'s 99 ms and 6.3's own cold-start numbers were measured in. It is slower by construction and is not a shipping configuration.

      --iree-flag <IREE_FLAGS>
          An extra IREE compiler flag, passed through verbatim after the ones this CLI sets, so it wins where they overlap. Repeatable. For diagnostic builds the CLI has no option for, e.g. a CPU profile: `--iree-flag=--iree-llvmcpu-link-embedded=false --iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU dispatch a system shared library that `perf` can name (run it with `IREE_PRESERVE_DYLIB_TEMP_FILES=1`)

      --quantize-ranges <RANGES>
          Quantize this float model to int8 with the calibrated ranges in this `ranges.json`: uint8 asymmetric activations, int8 symmetric per-channel weights, int32 biases, Relu and Clip(0, 6) folded into the convolution in front of them, written as QuantizeLinear / DequantizeLinear (the form the frozen reference, `tools/quantize_onnx_int8.py --per-channel`, writes). The file is tied to one import of one model and one set of these options by a fingerprint of its tap list, and the compile is refused when they do not match. `rocket-compiler calibrate` writes it, with the same options. The file's hash is recorded in the module's build record. A shape set is quantized body by body from the one file, made for one of its shapes

      --quantize-residual-skip
          With `--quantize-ranges`: read each residual Add's float skip operand back through its int8 quantization, so the NPU's int8 add can run it. Lossy, and a model change

      --quantize-classifier
          With `--quantize-ranges`: quantize the classifier tail too -- the residual Add whose ReLU only the global pool reads, the pool, the Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float bias Add. Lossy, and a model change

      --quantize-per-tensor
          With `--quantize-ranges`: one int8 weight scale per convolution instead of one per output channel, each conv written as the `QLinearConv` `tools/quantize_onnx_int8.py --no-per-channel` writes. Costs ImageNet top-1 (agent-docs/accuracy-gate-imagenet.md); the same ranges file serves both, since it changes no tap

      --quantize-matmul
          With `--quantize-ranges` or `--calibration-file`: also quantize MatMul and Gemm the way ONNX Runtime's `quantize_static` does for a transformer (QDQ, int8 activations and weights, per-channel weights, op types MatMul and Gemm): an int8 Q/DQ pair on every activation input and output, a constant weight per channel, a Gemm bias int32 (agent-docs/int8-matmul-plan.md). Convolutions keep uint8. Changes the tap list, so `calibrate` takes it too.
          
          With `--data-type int8` it is on by default when the model has a MatMul or more than one Gemm (a transformer, or a CNN with MLP blocks such as ConvNeXt; not a CNN whose one Gemm is its classifier), and with `--quantize-ranges` it follows what the ranges file was calibrated for. `--no-quantize-matmul` turns it off.

      --no-quantize-matmul
          Leave MatMul and Gemm float under `--data-type int8`, where `--quantize-matmul` would otherwise be on by default

      --quantize-exclude <NODE>
          With `--quantize-ranges`: leave this node float. `Op:ordinal` (`Conv:0` is the first Conv in the model) or the ONNX node name a `tools/import_onnx.py` import keeps. Repeatable

      --data-type <TYPE>
          The precision a float import runs at. `fp16` is what a float import gets without this flag: the transform spec demotes each convolution and matmul it offloads. `int8` quantizes the model, from ranges `--calibration-file` calibrates in this run or from `--quantize-ranges` (agent-docs/compile-issues.md). `--quantize-ranges` alone still implies `int8`
          
          [possible values: fp16, int8]

      --calibration-file <FILE>...
          With `--data-type int8`: calibrate here instead of with `rocket-compiler calibrate`. Each FILE is a `.npy` holding one input of the model's input shape or a stack of them along a leading batch dimension, an `.npz` (`numpy.savez`) holding one such array per model input by name (required for a model with several inputs, a transformer's `input_ids` and `attention_mask`), or a directory of them read in name order; files are read in the order given. onnxruntime runs the ONNX model the import was made from (`rocket.source_onnx`, which `tools/import_onnx.py` records, or `--onnx`), with the same `--quantize-*` and `--place` options as this compile, so the two cannot disagree. Loads onnxruntime; nothing else in `compile` does

      --onnx <ONNX>
          With `--calibration-file`: the ONNX model the import was made from, for an import with no `rocket.source_onnx`. Checked against the recorded hash when the import has one

      --onnxruntime-lib <LIB>
          With `--calibration-file`: libonnxruntime.so, 1.23 or later; see `calibrate --onnxruntime-lib`

      --calibration-threads <N>
          With `--calibration-file`: onnxruntime's intra-op thread count (default 1). It changes the ranges; see `calibrate --intra-op-threads`

      --ranges-out <PATH>
          With `--calibration-file`: where to write the ranges, and where a previous run's ranges are reused from (see `--recalibrate`). `compile` defaults to the output's name with `.ranges.json` for its extension; `audit` defaults to a temporary file it removes. The module's build record holds the file's hash, as with `--quantize-ranges`, so a module built from it again with `--quantize-ranges` is identical

      --recalibrate
          With `--calibration-file`: calibrate even when the ranges file is already there and matches. Without it, `compile` reuses a ranges file recording the same tap list, options, ONNX model (sha256), inputs (sha256 of each, in order), onnxruntime version, machine and thread count, and says why when it recalibrates instead

      --emit-ir <EMIT_IR>
          Optional path to also write the annotated textual IR to

  -h, --help
          Print help (see a summary with '-h')
```

### `rocket-compiler calibrate`

```text
Calibrate a float model for `--quantize-ranges`: run it with onnxruntime over `.npy` inputs and write the min and max of every tensor the `rocket-quantize` pass reads a range for, as `ranges.json`. `tools/quantize_prepare.py` prepares the model and writes the inputs; the recipe is in agent-docs/onnx-to-numbers.md, step 9

Usage: rocket-compiler calibrate [OPTIONS] --input <INPUT> --onnx <ONNX> --calibration-inputs <DIR> --output <OUTPUT>

Options:
      --iree-compiler-lib <IREE_COMPILER_LIB>
          Path to libIREECompiler.so, for the `rocket-quantize-taps` pass; see `compile --iree-compiler-lib`
      --input <INPUT>
          The float model's import (`tools/import_onnx.py` of the `--onnx` model): the MLIR `compile --quantize-ranges` will quantize
      --onnx <ONNX>
          The ONNX model the import was made from: the prepared model `tools/quantize_prepare.py` writes (batch pinned, onnxruntime's `quant_pre_process` applied). Taps map to its tensors by op ordinal, checked by op type, node name and shape
      --calibration-inputs <DIR>
          A directory of `.npy` or `.npz` files, read in name order. An `.npy` holds one input of a single-input model's input shape, or a stack of them along a leading batch dimension when the model's batch is 1; an `.npz` (`numpy.savez`, not `savez_compressed`) holds one such array per model input, by name, and arrays no input names are ignored. The data types must be the inputs'
      --output <OUTPUT>
          Where to write `ranges.json` for these options
      --quantize-residual-skip
          Calibrate for `compile --quantize-residual-skip`. The tap list, and so the file, depends on the options: use the same ones to compile
      --quantize-classifier
          Calibrate for `compile --quantize-classifier`
      --quantize-matmul
          Calibrate for `compile --quantize-matmul`
      --quantize-exclude <NODE>
          Calibrate for `compile --quantize-exclude=NODE`. Repeatable
      --place <RULE|FILE>
          The `compile --place` rules the ranges are for. With `int8` rules, or float rules carving sections out of the model, only the nodes the compile will quantize get taps, and the sections are in the file's fingerprint: a compile with other rules refuses it (agent-docs/device-placement-design.md, Phase 3). Repeatable, as in `compile`
      --npu
          The `compile` device flags `--place` resolves against (`compile --npu`); none means `--npu --cpu`. They decide which rules are legal, not the taps: an NPU and a CPU build of one section share a file
      --cpu
          See `--npu`
      --gpu
          See `--npu`
      --also-output <OPTIONS=PATH>
          Also write the ranges for another option set from the same run: `OPTIONS=PATH`, OPTIONS being `none` or a comma list of `residual-skip`, `classifier` and `exclude:NODE`. The model runs once over the union of every set's tensors. Repeatable
      --onnxruntime-lib <LIB>
          libonnxruntime.so, 1.23 or later. Falls back to $ORT_DYLIB_PATH, then to the dynamic loader's search path. The pip wheel's `onnxruntime/capi/libonnxruntime.so.<version>` works as is
      --intra-op-threads <INTRA_OP_THREADS>
          onnxruntime's intra-op thread count. It changes the ranges: ORT's conv kernels split the work by thread, and MobileNetV2 calibrated on 1, 2, 4 and 8 threads gives four different sets of ranges (up to 9 ulp apart). So the default is 1, which gives the same file on any machine with the same ORT build and CPU features. 0 is ORT's own default, one thread per physical core, which is what `tools/quantize_onnx_int8.py` calibrates with: use it to reproduce that script's ranges on the same machine [default: 1]
      --save-augmented <PATH>
          Also write the augmented ONNX model (the model plus its ReduceMin and ReduceMax outputs) here, to compare with ORT's own
  -h, --help
          Print help
```

<!-- END GENERATED HELP -->
