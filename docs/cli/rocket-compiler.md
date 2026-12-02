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

## Full help

`compile` and `audit` take the same options. Their help groups them by what
they control: devices and placement, int8 quantization, checks that fail the
compile, CPU code generation, and advanced options most builds never need.

The `--help` output of the installed command, verbatim. `-h` prints a shorter
summary of the same options.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-compiler`

```text
Compile an imported model for the RK3588 NPU, and explain where each op runs

Usage: rocket-compiler <COMMAND>

Commands:
  compile    Compile an imported model to a .vmfb for the board
  audit      Print where each convolution and matmul runs, and why
  calibrate  Calibrate a float model for int8 as its own step
  help       Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help

Import an ONNX model with rocket-import-onnx first; `rocket-compiler <COMMAND> --help` describes each command.
```

### `rocket-compiler compile`

```text
Compile an imported model to a .vmfb for the board.

Convolutions, matmuls and the work around them go to the NPU where it can run them, and everything else to the CPU. Float models run on the NPU at fp16 unless `--data-type int8` quantizes them.

Usage: rocket-compiler compile [OPTIONS] --output <OUTPUT> --input <INPUT>

Options:
      --output <OUTPUT>
          Where to write the .vmfb

      --input <INPUT>
          The model's MLIR, as rocket-import-onnx wrote it

      --report-json <REPORT_JSON>
          Also write the placement audit as JSON to this path: one record per candidate with its location, kind, shape, precision, decision, reason code and message, tile summary and limit class, plus the dispatch-site and hardware-job counts and the reconciliation between them

      --module-name <MODULE_NAME>
          Name of the compiled module: the `module` in `module.main_graph`, which is how a program calls the model
          
          [default: module]

  -h, --help
          Print help (see a summary with '-h')

Devices and placement:
      --npu
          Put the NPU in the device set. The device set is exactly the `--npu`/`--cpu`/`--gpu` flags given, and a module never references a device outside it. With none of them the set is `--npu --cpu`, which is the default compile. Unplaced work the NPU does not claim goes to the CPU, which is the fallback device.
          
          The sets one module can hold: `--npu --cpu`; `--cpu` (the same as `--no-offload`); `--gpu` (everything on the Mali through Vulkan; the same as `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3`, and it needs a compiler built with `vulkan-spirv`); and `--npu` alone, which compiles only if the NPU claims every dispatch and otherwise fails naming each ONNX node left over. That makes it the way to ask "what does not run on the NPU?". `--npu --gpu` puts what the NPU does not claim on the GPU. `--gpu --cpu` runs on the CPU except what `--place 'gpu ...'` rules put on the GPU; run it with the GPU as the lead device (`--device=vulkan://... --device=local-task`). `--npu --gpu --cpu` is the default plus GPU sections; run it with `--device=vulkan://... --device=rocket --device=local-task`.

      --cpu
          Put the CPU in the device set; see `--npu`

      --gpu
          Put the GPU (the Mali-G610, through Vulkan) in the device set; see `--npu`

      --place <RULE|FILE>
          A placement rule, or a file of them (one per line, `#` comments). Repeatable; rules apply in order and the last one matching a node wins.
          
          A rule is `DEVICE [NUMERICS] SELECTOR`: DEVICE is `npu`, `cpu` or `gpu` and must be in the device set; NUMERICS is `fp16`, `int8` or `f32` (npu: fp16 or int8; cpu: f32 or int8; gpu: f32). On a QDQ model, float numerics run the section in float: the Q/DQ pairs inside it are removed and its nodes are not folded into int8. `int8` on a QDQ section keeps it int8; on a float section it quantizes the section with `--quantize-ranges`, a file `calibrate` wrote for the same rules (only the `int8` rules' nodes are quantized; without `int8` rules, float rules carve their nodes out of a whole-model `--quantize-ranges`). SELECTOR is `nodes: GLOB...` over ONNX node names (`*` crosses `/`), `op: TYPE...` over ONNX op types, or `between: START[, ...] -> END[, ...]` over ONNX tensor names: every node on a path from a start tensor to an end tensor. A rule that matches no node is an error. A value with whitespace in it is a rule; anything else is read as a file.
          
          Needs a module imported with rocket-import-onnx, which keeps node names (and records the tensor names `between:` needs).
          
          A rule is a hard constraint. The spec's matchers decline every op whose node a rule put off the NPU, and after placement the compile fails, naming the node and the reason, if a rule did not hold: a node placed on the NPU that no Rocket matcher claimed (with the planner's reason, for a convolution or matmul), one placed on the CPU that the NPU claimed, a dispatch that fuses nodes from two devices, or an epilogue (a ReLU, a quantize) placed apart from the op it was fused into. `audit` prints the rule behind every node, where each one ran, and the tensors that cross between devices with their sizes.

      --no-offload
          Build the CPU-only baseline; the same as `--cpu`. Everything runs on the CPU, through the same pipeline as an NPU build, and a module that would still reach the NPU is refused rather than written.
          
          Compare an NPU build against this, not against plain `iree-compile`: that skips this pipeline's channels-last conversion, which alone makes it several times slower.

      --elementwise
          Also offload element-wise ops (adds, multiplies, activations) on their own. Off by default because each costs more as an NPU dispatch than it saves on most models: compare against `--no-offload` to see whether it helps yours

      --batch-matmul
          Split each batched matmul (an attention core's) into one matmul per batch element, so the NPU can run them. Off by default for the reason `--elementwise` is: it multiplies the dispatch count

int8 quantization:
      --quantize-ranges <RANGES>
          Quantize this float model to int8 with the calibrated ranges in this `ranges.json`: uint8 asymmetric activations, int8 symmetric per-channel weights, int32 biases, Relu and Clip(0, 6) folded into the convolution in front of them. The file is tied to one import of one model and one set of these options, and the compile is refused when they do not match. `rocket-compiler calibrate` writes it, with the same options. The file's hash is recorded in the module's build record. A shape set is quantized body by body from the one file, made for one of its shapes

      --quantize-residual-skip
          With `--quantize-ranges`: read each residual Add's float skip operand back through its int8 quantization, so the NPU's int8 add can run it. Lossy, and a model change

      --quantize-classifier
          With `--quantize-ranges`: quantize the classifier tail too -- the residual Add whose ReLU only the global pool reads, the pool, the Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float bias Add. Lossy, and a model change

      --quantize-per-tensor
          With `--quantize-ranges`: one int8 weight scale per convolution instead of one per output channel. Costs accuracy (2 to 5 points of ImageNet top-1 on the models we measured); the same ranges file serves both

      --quantize-matmul
          With `--quantize-ranges` or `--calibration-file`: also quantize MatMul and Gemm the way ONNX Runtime's `quantize_static` does for a transformer (QDQ, int8 activations and weights, per-channel weights, op types MatMul and Gemm): an int8 Q/DQ pair on every activation input and output, a constant weight per channel, a Gemm bias int32. Convolutions keep uint8. Changes what is calibrated, so `calibrate` takes it too.
          
          With `--data-type int8` it is on by default when the model has a MatMul or more than one Gemm (a transformer, or a CNN with MLP blocks such as ConvNeXt; not a CNN whose one Gemm is its classifier), and with `--quantize-ranges` it follows what the ranges file was calibrated for. `--no-quantize-matmul` turns it off.

      --no-quantize-matmul
          Leave MatMul and Gemm float under `--data-type int8`, where `--quantize-matmul` would otherwise be on by default

      --quantize-exclude <NODE>
          With `--quantize-ranges`: leave this node float. `Op:ordinal` (`Conv:0` is the first Conv in the model) or the ONNX node name a rocket-import-onnx import keeps. Repeatable

      --data-type <TYPE>
          The precision a float import runs at. `fp16` is what a float import gets without this flag: each convolution and matmul the NPU runs is demoted to fp16. `int8` quantizes the model, from ranges `--calibration-file` calibrates in this run or from `--quantize-ranges`. `--quantize-ranges` alone still implies `int8`. A model quantized before import (QDQ or QOperator) runs at int8 without this flag
          
          [possible values: fp16, int8]

      --calibration-file <FILE>...
          With `--data-type int8`: calibrate here instead of with `rocket-compiler calibrate`. Each FILE is a `.npy` holding one input of the model's input shape or a stack of them along a leading batch dimension, an `.npz` (`numpy.savez`) holding one such array per model input by name (required for a model with several inputs, a transformer's `input_ids` and `attention_mask`), or a directory of them read in name order; files are read in the order given. rocket-quantize-prepare writes them. onnxruntime runs the ONNX model the import was made from (which rocket-import-onnx records in the MLIR, or `--onnx`), with the same `--quantize-*` and `--place` options as this compile, so the two cannot disagree. Loads onnxruntime; nothing else in `compile` does

      --onnx <ONNX>
          With `--calibration-file`: the ONNX model the import was made from, for an import that doesn't record one. Checked against the recorded hash when the import has one

      --onnxruntime-lib <LIB>
          With `--calibration-file`: libonnxruntime.so, 1.23 or later; see `calibrate --onnxruntime-lib`

      --calibration-threads <N>
          With `--calibration-file`: onnxruntime's intra-op thread count (default 1). It changes the ranges; see `calibrate --intra-op-threads`

      --ranges-out <PATH>
          With `--calibration-file`: where to write the ranges, and where a previous run's ranges are reused from (see `--recalibrate`). `compile` defaults to the output's name with `.ranges.json` for its extension; `audit` defaults to a temporary file it removes. The module's build record holds the file's hash, as with `--quantize-ranges`, so a module built from it again with `--quantize-ranges` is identical

      --recalibrate
          With `--calibration-file`: calibrate even when the ranges file is already there and matches. Without it, `compile` reuses a ranges file recording the same model import, options, ONNX model (sha256), inputs (sha256 of each, in order), onnxruntime version, machine and thread count, and says why when it recalibrates instead

Checks:
      --strict-offload
          Fail the compile if any convolution or matmul candidate did not reach the NPU, instead of letting it fall back to the CPU.
          
          Scope, which is narrower than "everything ran on the NPU". It fails on a candidate the shared planner refused, one the admission envelope has no evidence for, one whose form the Rocket lowering cannot express, an accepted candidate with no Rocket dispatch site to account for it, and any CPU dispatch whose export name says it is running a convolution or a matmul. It cannot see an operation IREE fused into a larger element-wise dispatch, which leaves no named evidence in the module -- so a pass means "nothing observably left on the CPU", not a proof.
          
          Pointless with `--no-offload`, which exists to put everything on the CPU; the two together are rejected rather than made to contradict each other.

      --strict-precision
          Fail unless every convolution and matmul candidate the model asks to run at int8 is planned at an int8 rung. The model asks where a QDQ graph feeds the candidate a `DequantizeLinear` (a model quantized elsewhere, QOperator included), and wherever `--quantize-ranges` quantized it. Without the flag, the audit lists each such downgrade (`Precision: ...`) and the build goes on at fp16 or f32

      --strict
          Fail the compile unless every ONNX node runs on its first-choice device: the one its `--place` rule names, or, for a node no rule places, the NPU when the NPU is in the device set. The default policy falls back to the CPU quietly; with `--strict` nothing does, so a node meant for the CPU needs a rule that says so (`cpu op: Softmax`).
          
          The failure lists every node that fell back, with the planner's reason for a convolution or matmul, and a count by op type. Shape-only ops (Reshape, Flatten, ...) run nowhere and are exempt; a node that has no dispatch of its own counts on the device it was folded into.
          
          This widens `--strict-offload` (convolution and matmul candidates only) to every node. It reads node names, so it needs a module imported with rocket-import-onnx. A device set without the NPU (`--cpu`, `--gpu`) passes trivially.

      --strict-layout
          Fail the compile if the output of one NPU op has to be repacked before the next NPU op can read it, because the two disagree on the NPU's memory layout. The audit names each such edge and why

CPU code generation:
      --llvmcpu-target-triple <LLVMCPU_TARGET_TRIPLE>
          LLVM target triple for the CPU half of the compile. Defaults to the board's, `aarch64-linux-gnu`, wherever the compiler runs. `host` asks for IREE's own host-triple default instead, for a module meant to run where it was built. Recorded in the module
          
          [default: aarch64-linux-gnu]

      --llvmcpu-target-cpu <LLVMCPU_TARGET_CPU>
          LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`). `generic` is the board default. `cortex-a76` changes every model's CPU code (and fp16 rounding, through `+fullfp16`) and measured between 5% faster and 5% slower across the models we tested; the one feature int8 needs comes from `--llvmcpu-target-cpu-features`
          
          [default: generic]

      --llvmcpu-target-cpu-features <LLVMCPU_TARGET_CPU_FEATURES>
          LLVM features added to the CPU's own (`--iree-llvmcpu-target-cpu-features`). `auto`, the default, is `+dotprod` on an aarch64 triple and nothing on any other; an empty value adds nothing. The RK3588's A76 and A55 cores both have `+dotprod`, and it is what lets `--int8-data-tiling` pick the `sdot` tile. Recorded in the build record
          
          [default: auto]

      --int8-data-tiling <INT8_DATA_TILING>
          Which int8 CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`, the default, is `attention` on an aarch64 triple and `off` otherwise. `attention` is the integer matmuls with a batch dimension (QDQ BERT's `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` adds the weight-bearing integer matmuls, which a `--no-offload` QDQ BERT runs 9.5x faster but ResNet50 int8's `--no-offload` arm fails to compile; `off` is IREE's default. Recorded in the build record

          Possible values:
          - auto:      `attention` on an aarch64 triple, `off` on any other: an x86 host has no `+dotprod` tile, so data tiling would only add pack dispatches
          - attention: Integer contractions with a batch dimension: the attention matmuls
          - all:       Every integer contraction, the weight-bearing ones too. It makes QDQ BERT's `--no-offload` arm 9.5x faster, bit-identical, but fails to compile ResNet50 int8's `--no-offload` arm; for measurements
          - off:       No data tiling: IREE's default
          
          [default: auto]

      --float-data-tiling <FLOAT_DATA_TILING>
          Which float CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`, the default, is `matmul` on an aarch64 triple and `off` otherwise. `matmul` is the float matmuls without a batch dimension: the weight-bearing projections and matvecs. An fp16 matvec runs about 10x faster (Gemma 4 E2B's decode step: 2.8 s -> 204 ms on `--no-offload`), while attention's batch matmuls keep IREE's default path. It also lifts two llvm-cpu limits that a data-tiled projection with a fused epilogue can exceed (the stack to 64 KiB, and the large-vector check). `off` is IREE's default. Recorded in the build record

          Possible values:
          - auto:   `matmul` on an aarch64 triple, `off` on any other: the measurements are the RK3588's, and a host build keeps IREE's default
          - matmul: Floating-point contractions without a batch dimension: the weight-bearing projections and matvecs. Batch matmuls (attention) stay on IREE's default path
          - off:    No float data tiling: IREE's default
          
          [default: auto]

Advanced:
      --iree-compiler-lib <IREE_COMPILER_LIB>
          Path to libIREECompiler.so. Falls back to $IREE_COMPILER_LIB, then to the copy installed with this executable. Only for a compiler library built separately

      --transform-spec <TRANSFORM_SPEC>
          The transform spec that decides what the NPU claims. Defaults to the one installed with this executable; only for an edited spec

      --rocket-device-name <ROCKET_DEVICE_NAME>
          Name of the module's NPU device global. Only matters to a program that looks the device up by name
          
          [default: rocket_device]

      --cpu-device-name <CPU_DEVICE_NAME>
          Name of the module's CPU (or, with `--cpu-device-backend vulkan`, GPU) device global
          
          [default: cpu_device]

      --cpu-device-backend <CPU_DEVICE_BACKEND>
          The IREE backend for the work the NPU does not claim. `local` (the default) is the CPU. `vulkan` puts it on the Mali GPU instead, and needs `--iree-flag=--iree-vulkan-target=valhall3` and a compiler built with IREE's `vulkan-spirv` target, which the wheel's is not; rename the device with `--cpu-device-name` too. Prefer `--gpu`
          
          [default: local]

      --no-pack-weights
          Leave constant weights unpacked, for the runtime to pack on first use instead of at compile time. Slower; for measuring the runtime packer, not for shipping

      --iree-flag <IREE_FLAGS>
          An extra IREE compiler flag, passed through verbatim after the ones this CLI sets, so it wins where they overlap. Repeatable. For diagnostic builds the CLI has no option for, e.g. a CPU profile: `--iree-flag=--iree-llvmcpu-link-embedded=false --iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU dispatch a system shared library that `perf` can name (run it with `IREE_PRESERVE_DYLIB_TEMP_FILES=1`)
```

### `rocket-compiler audit`

```text
Print where each convolution and matmul runs, and why.

Compiles as `compile` would, without writing a .vmfb, and prints each candidate's decision (NPU or CPU, the reason, its tiling), how many NPU dispatches and hardware jobs it became, and the placement of every ONNX node. Takes the same options as `compile`.

Usage: rocket-compiler audit [OPTIONS] --input <INPUT>

Options:
      --input <INPUT>
          The model's MLIR, as rocket-import-onnx wrote it

      --report-json <REPORT_JSON>
          Also write the placement audit as JSON to this path: one record per candidate with its location, kind, shape, precision, decision, reason code and message, tile summary and limit class, plus the dispatch-site and hardware-job counts and the reconciliation between them

      --module-name <MODULE_NAME>
          Name of the compiled module: the `module` in `module.main_graph`, which is how a program calls the model
          
          [default: module]

      --emit-ir <EMIT_IR>
          Also write the compiled IR, annotated with each candidate's decision, to this path

  -h, --help
          Print help (see a summary with '-h')

Devices and placement:
      --npu
          Put the NPU in the device set. The device set is exactly the `--npu`/`--cpu`/`--gpu` flags given, and a module never references a device outside it. With none of them the set is `--npu --cpu`, which is the default compile. Unplaced work the NPU does not claim goes to the CPU, which is the fallback device.
          
          The sets one module can hold: `--npu --cpu`; `--cpu` (the same as `--no-offload`); `--gpu` (everything on the Mali through Vulkan; the same as `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3`, and it needs a compiler built with `vulkan-spirv`); and `--npu` alone, which compiles only if the NPU claims every dispatch and otherwise fails naming each ONNX node left over. That makes it the way to ask "what does not run on the NPU?". `--npu --gpu` puts what the NPU does not claim on the GPU. `--gpu --cpu` runs on the CPU except what `--place 'gpu ...'` rules put on the GPU; run it with the GPU as the lead device (`--device=vulkan://... --device=local-task`). `--npu --gpu --cpu` is the default plus GPU sections; run it with `--device=vulkan://... --device=rocket --device=local-task`.

      --cpu
          Put the CPU in the device set; see `--npu`

      --gpu
          Put the GPU (the Mali-G610, through Vulkan) in the device set; see `--npu`

      --place <RULE|FILE>
          A placement rule, or a file of them (one per line, `#` comments). Repeatable; rules apply in order and the last one matching a node wins.
          
          A rule is `DEVICE [NUMERICS] SELECTOR`: DEVICE is `npu`, `cpu` or `gpu` and must be in the device set; NUMERICS is `fp16`, `int8` or `f32` (npu: fp16 or int8; cpu: f32 or int8; gpu: f32). On a QDQ model, float numerics run the section in float: the Q/DQ pairs inside it are removed and its nodes are not folded into int8. `int8` on a QDQ section keeps it int8; on a float section it quantizes the section with `--quantize-ranges`, a file `calibrate` wrote for the same rules (only the `int8` rules' nodes are quantized; without `int8` rules, float rules carve their nodes out of a whole-model `--quantize-ranges`). SELECTOR is `nodes: GLOB...` over ONNX node names (`*` crosses `/`), `op: TYPE...` over ONNX op types, or `between: START[, ...] -> END[, ...]` over ONNX tensor names: every node on a path from a start tensor to an end tensor. A rule that matches no node is an error. A value with whitespace in it is a rule; anything else is read as a file.
          
          Needs a module imported with rocket-import-onnx, which keeps node names (and records the tensor names `between:` needs).
          
          A rule is a hard constraint. The spec's matchers decline every op whose node a rule put off the NPU, and after placement the compile fails, naming the node and the reason, if a rule did not hold: a node placed on the NPU that no Rocket matcher claimed (with the planner's reason, for a convolution or matmul), one placed on the CPU that the NPU claimed, a dispatch that fuses nodes from two devices, or an epilogue (a ReLU, a quantize) placed apart from the op it was fused into. `audit` prints the rule behind every node, where each one ran, and the tensors that cross between devices with their sizes.

      --no-offload
          Build the CPU-only baseline; the same as `--cpu`. Everything runs on the CPU, through the same pipeline as an NPU build, and a module that would still reach the NPU is refused rather than written.
          
          Compare an NPU build against this, not against plain `iree-compile`: that skips this pipeline's channels-last conversion, which alone makes it several times slower.

      --elementwise
          Also offload element-wise ops (adds, multiplies, activations) on their own. Off by default because each costs more as an NPU dispatch than it saves on most models: compare against `--no-offload` to see whether it helps yours

      --batch-matmul
          Split each batched matmul (an attention core's) into one matmul per batch element, so the NPU can run them. Off by default for the reason `--elementwise` is: it multiplies the dispatch count

int8 quantization:
      --quantize-ranges <RANGES>
          Quantize this float model to int8 with the calibrated ranges in this `ranges.json`: uint8 asymmetric activations, int8 symmetric per-channel weights, int32 biases, Relu and Clip(0, 6) folded into the convolution in front of them. The file is tied to one import of one model and one set of these options, and the compile is refused when they do not match. `rocket-compiler calibrate` writes it, with the same options. The file's hash is recorded in the module's build record. A shape set is quantized body by body from the one file, made for one of its shapes

      --quantize-residual-skip
          With `--quantize-ranges`: read each residual Add's float skip operand back through its int8 quantization, so the NPU's int8 add can run it. Lossy, and a model change

      --quantize-classifier
          With `--quantize-ranges`: quantize the classifier tail too -- the residual Add whose ReLU only the global pool reads, the pool, the Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float bias Add. Lossy, and a model change

      --quantize-per-tensor
          With `--quantize-ranges`: one int8 weight scale per convolution instead of one per output channel. Costs accuracy (2 to 5 points of ImageNet top-1 on the models we measured); the same ranges file serves both

      --quantize-matmul
          With `--quantize-ranges` or `--calibration-file`: also quantize MatMul and Gemm the way ONNX Runtime's `quantize_static` does for a transformer (QDQ, int8 activations and weights, per-channel weights, op types MatMul and Gemm): an int8 Q/DQ pair on every activation input and output, a constant weight per channel, a Gemm bias int32. Convolutions keep uint8. Changes what is calibrated, so `calibrate` takes it too.
          
          With `--data-type int8` it is on by default when the model has a MatMul or more than one Gemm (a transformer, or a CNN with MLP blocks such as ConvNeXt; not a CNN whose one Gemm is its classifier), and with `--quantize-ranges` it follows what the ranges file was calibrated for. `--no-quantize-matmul` turns it off.

      --no-quantize-matmul
          Leave MatMul and Gemm float under `--data-type int8`, where `--quantize-matmul` would otherwise be on by default

      --quantize-exclude <NODE>
          With `--quantize-ranges`: leave this node float. `Op:ordinal` (`Conv:0` is the first Conv in the model) or the ONNX node name a rocket-import-onnx import keeps. Repeatable

      --data-type <TYPE>
          The precision a float import runs at. `fp16` is what a float import gets without this flag: each convolution and matmul the NPU runs is demoted to fp16. `int8` quantizes the model, from ranges `--calibration-file` calibrates in this run or from `--quantize-ranges`. `--quantize-ranges` alone still implies `int8`. A model quantized before import (QDQ or QOperator) runs at int8 without this flag
          
          [possible values: fp16, int8]

      --calibration-file <FILE>...
          With `--data-type int8`: calibrate here instead of with `rocket-compiler calibrate`. Each FILE is a `.npy` holding one input of the model's input shape or a stack of them along a leading batch dimension, an `.npz` (`numpy.savez`) holding one such array per model input by name (required for a model with several inputs, a transformer's `input_ids` and `attention_mask`), or a directory of them read in name order; files are read in the order given. rocket-quantize-prepare writes them. onnxruntime runs the ONNX model the import was made from (which rocket-import-onnx records in the MLIR, or `--onnx`), with the same `--quantize-*` and `--place` options as this compile, so the two cannot disagree. Loads onnxruntime; nothing else in `compile` does

      --onnx <ONNX>
          With `--calibration-file`: the ONNX model the import was made from, for an import that doesn't record one. Checked against the recorded hash when the import has one

      --onnxruntime-lib <LIB>
          With `--calibration-file`: libonnxruntime.so, 1.23 or later; see `calibrate --onnxruntime-lib`

      --calibration-threads <N>
          With `--calibration-file`: onnxruntime's intra-op thread count (default 1). It changes the ranges; see `calibrate --intra-op-threads`

      --ranges-out <PATH>
          With `--calibration-file`: where to write the ranges, and where a previous run's ranges are reused from (see `--recalibrate`). `compile` defaults to the output's name with `.ranges.json` for its extension; `audit` defaults to a temporary file it removes. The module's build record holds the file's hash, as with `--quantize-ranges`, so a module built from it again with `--quantize-ranges` is identical

      --recalibrate
          With `--calibration-file`: calibrate even when the ranges file is already there and matches. Without it, `compile` reuses a ranges file recording the same model import, options, ONNX model (sha256), inputs (sha256 of each, in order), onnxruntime version, machine and thread count, and says why when it recalibrates instead

Checks:
      --strict-offload
          Fail the compile if any convolution or matmul candidate did not reach the NPU, instead of letting it fall back to the CPU.
          
          Scope, which is narrower than "everything ran on the NPU". It fails on a candidate the shared planner refused, one the admission envelope has no evidence for, one whose form the Rocket lowering cannot express, an accepted candidate with no Rocket dispatch site to account for it, and any CPU dispatch whose export name says it is running a convolution or a matmul. It cannot see an operation IREE fused into a larger element-wise dispatch, which leaves no named evidence in the module -- so a pass means "nothing observably left on the CPU", not a proof.
          
          Pointless with `--no-offload`, which exists to put everything on the CPU; the two together are rejected rather than made to contradict each other.

      --strict-precision
          Fail unless every convolution and matmul candidate the model asks to run at int8 is planned at an int8 rung. The model asks where a QDQ graph feeds the candidate a `DequantizeLinear` (a model quantized elsewhere, QOperator included), and wherever `--quantize-ranges` quantized it. Without the flag, the audit lists each such downgrade (`Precision: ...`) and the build goes on at fp16 or f32

      --strict
          Fail the compile unless every ONNX node runs on its first-choice device: the one its `--place` rule names, or, for a node no rule places, the NPU when the NPU is in the device set. The default policy falls back to the CPU quietly; with `--strict` nothing does, so a node meant for the CPU needs a rule that says so (`cpu op: Softmax`).
          
          The failure lists every node that fell back, with the planner's reason for a convolution or matmul, and a count by op type. Shape-only ops (Reshape, Flatten, ...) run nowhere and are exempt; a node that has no dispatch of its own counts on the device it was folded into.
          
          This widens `--strict-offload` (convolution and matmul candidates only) to every node. It reads node names, so it needs a module imported with rocket-import-onnx. A device set without the NPU (`--cpu`, `--gpu`) passes trivially.

      --strict-layout
          Fail the compile if the output of one NPU op has to be repacked before the next NPU op can read it, because the two disagree on the NPU's memory layout. The audit names each such edge and why

CPU code generation:
      --llvmcpu-target-triple <LLVMCPU_TARGET_TRIPLE>
          LLVM target triple for the CPU half of the compile. Defaults to the board's, `aarch64-linux-gnu`, wherever the compiler runs. `host` asks for IREE's own host-triple default instead, for a module meant to run where it was built. Recorded in the module
          
          [default: aarch64-linux-gnu]

      --llvmcpu-target-cpu <LLVMCPU_TARGET_CPU>
          LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`). `generic` is the board default. `cortex-a76` changes every model's CPU code (and fp16 rounding, through `+fullfp16`) and measured between 5% faster and 5% slower across the models we tested; the one feature int8 needs comes from `--llvmcpu-target-cpu-features`
          
          [default: generic]

      --llvmcpu-target-cpu-features <LLVMCPU_TARGET_CPU_FEATURES>
          LLVM features added to the CPU's own (`--iree-llvmcpu-target-cpu-features`). `auto`, the default, is `+dotprod` on an aarch64 triple and nothing on any other; an empty value adds nothing. The RK3588's A76 and A55 cores both have `+dotprod`, and it is what lets `--int8-data-tiling` pick the `sdot` tile. Recorded in the build record
          
          [default: auto]

      --int8-data-tiling <INT8_DATA_TILING>
          Which int8 CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`, the default, is `attention` on an aarch64 triple and `off` otherwise. `attention` is the integer matmuls with a batch dimension (QDQ BERT's `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` adds the weight-bearing integer matmuls, which a `--no-offload` QDQ BERT runs 9.5x faster but ResNet50 int8's `--no-offload` arm fails to compile; `off` is IREE's default. Recorded in the build record

          Possible values:
          - auto:      `attention` on an aarch64 triple, `off` on any other: an x86 host has no `+dotprod` tile, so data tiling would only add pack dispatches
          - attention: Integer contractions with a batch dimension: the attention matmuls
          - all:       Every integer contraction, the weight-bearing ones too. It makes QDQ BERT's `--no-offload` arm 9.5x faster, bit-identical, but fails to compile ResNet50 int8's `--no-offload` arm; for measurements
          - off:       No data tiling: IREE's default
          
          [default: auto]

      --float-data-tiling <FLOAT_DATA_TILING>
          Which float CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`, the default, is `matmul` on an aarch64 triple and `off` otherwise. `matmul` is the float matmuls without a batch dimension: the weight-bearing projections and matvecs. An fp16 matvec runs about 10x faster (Gemma 4 E2B's decode step: 2.8 s -> 204 ms on `--no-offload`), while attention's batch matmuls keep IREE's default path. It also lifts two llvm-cpu limits that a data-tiled projection with a fused epilogue can exceed (the stack to 64 KiB, and the large-vector check). `off` is IREE's default. Recorded in the build record

          Possible values:
          - auto:   `matmul` on an aarch64 triple, `off` on any other: the measurements are the RK3588's, and a host build keeps IREE's default
          - matmul: Floating-point contractions without a batch dimension: the weight-bearing projections and matvecs. Batch matmuls (attention) stay on IREE's default path
          - off:    No float data tiling: IREE's default
          
          [default: auto]

Advanced:
      --iree-compiler-lib <IREE_COMPILER_LIB>
          Path to libIREECompiler.so. Falls back to $IREE_COMPILER_LIB, then to the copy installed with this executable. Only for a compiler library built separately

      --transform-spec <TRANSFORM_SPEC>
          The transform spec that decides what the NPU claims. Defaults to the one installed with this executable; only for an edited spec

      --rocket-device-name <ROCKET_DEVICE_NAME>
          Name of the module's NPU device global. Only matters to a program that looks the device up by name
          
          [default: rocket_device]

      --cpu-device-name <CPU_DEVICE_NAME>
          Name of the module's CPU (or, with `--cpu-device-backend vulkan`, GPU) device global
          
          [default: cpu_device]

      --cpu-device-backend <CPU_DEVICE_BACKEND>
          The IREE backend for the work the NPU does not claim. `local` (the default) is the CPU. `vulkan` puts it on the Mali GPU instead, and needs `--iree-flag=--iree-vulkan-target=valhall3` and a compiler built with IREE's `vulkan-spirv` target, which the wheel's is not; rename the device with `--cpu-device-name` too. Prefer `--gpu`
          
          [default: local]

      --no-pack-weights
          Leave constant weights unpacked, for the runtime to pack on first use instead of at compile time. Slower; for measuring the runtime packer, not for shipping

      --iree-flag <IREE_FLAGS>
          An extra IREE compiler flag, passed through verbatim after the ones this CLI sets, so it wins where they overlap. Repeatable. For diagnostic builds the CLI has no option for, e.g. a CPU profile: `--iree-flag=--iree-llvmcpu-link-embedded=false --iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU dispatch a system shared library that `perf` can name (run it with `IREE_PRESERVE_DYLIB_TEMP_FILES=1`)
```

### `rocket-compiler calibrate`

```text
Calibrate a float model for int8 as its own step.

Runs the model with onnxruntime over calibration inputs and writes the range of every tensor int8 quantization needs, as a `ranges.json` for `compile --quantize-ranges`. `compile --data-type int8 --calibration-file` does the same inside the compile, which is the usual way; `rocket-quantize-prepare` writes the inputs either way.

Usage: rocket-compiler calibrate [OPTIONS] --input <INPUT> --onnx <ONNX> --calibration-inputs <DIR> --output <OUTPUT>

Options:
      --iree-compiler-lib <IREE_COMPILER_LIB>
          Path to libIREECompiler.so; see `compile --iree-compiler-lib`

      --input <INPUT>
          The float model's import (rocket-import-onnx of the `--onnx` model): the MLIR `compile --quantize-ranges` will quantize

      --onnx <ONNX>
          The ONNX model the import was made from: the prepared model `rocket-quantize-prepare --output` writes (batch pinned, onnxruntime's `quant_pre_process` applied). Its tensors are matched to the import's by op order, checked by op type, node name and shape

      --calibration-inputs <DIR>
          A directory of `.npy` or `.npz` files, read in name order. An `.npy` holds one input of a single-input model's input shape, or a stack of them along a leading batch dimension when the model's batch is 1; an `.npz` (`numpy.savez`, not `savez_compressed`) holds one such array per model input, by name, and arrays no input names are ignored. The data types must be the inputs'

      --output <OUTPUT>
          Where to write `ranges.json` for these options

  -h, --help
          Print help (see a summary with '-h')

Options the compile will use:
      --quantize-residual-skip
          Calibrate for `compile --quantize-residual-skip`. What is calibrated, and so the file, depends on the options: use the same ones to compile

      --quantize-classifier
          Calibrate for `compile --quantize-classifier`

      --quantize-matmul
          Calibrate for `compile --quantize-matmul`

      --quantize-exclude <NODE>
          Calibrate for `compile --quantize-exclude=NODE`. Repeatable

      --place <RULE|FILE>
          The `compile --place` rules the ranges are for. With `int8` rules, or float rules carving sections out of the model, only the nodes the compile will quantize are calibrated, and the file records the sections: a compile with other rules refuses it. Repeatable, as in `compile`

      --npu
          The `compile` device flags `--place` resolves against (`compile --npu`); none means `--npu --cpu`. They decide which rules are legal, not what is calibrated: an NPU and a CPU build of one section share a file

      --cpu
          See `--npu`

      --gpu
          See `--npu`

      --also-output <OPTIONS=PATH>
          Also write the ranges for another option set from the same run: `OPTIONS=PATH`, OPTIONS being `none` or a comma list of `residual-skip`, `classifier` and `exclude:NODE`. The model runs once over the union of every set's tensors. Repeatable

onnxruntime:
      --onnxruntime-lib <LIB>
          libonnxruntime.so, 1.23 or later. Falls back to $ORT_DYLIB_PATH, then to the dynamic loader's search path. The pip wheel's `onnxruntime/capi/libonnxruntime.so.<version>` works as is

      --intra-op-threads <INTRA_OP_THREADS>
          onnxruntime's intra-op thread count. It changes the ranges: ORT's conv kernels split the work by thread, and MobileNetV2 calibrated on 1, 2, 4 and 8 threads gives four different sets of ranges (up to 9 ulp apart). So the default is 1, which gives the same file on any machine with the same ORT build and CPU features. 0 is ORT's own default, one thread per physical core: faster, but the ranges then depend on the machine
          
          [default: 1]

      --save-augmented <PATH>
          Also write the augmented ONNX model (the model plus its ReduceMin and ReduceMax outputs) here, to compare with ORT's own
```

<!-- END GENERATED HELP -->
