use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// The board's triple; see `--llvmcpu-target-triple`.
pub const DEFAULT_TARGET_TRIPLE: &str = "aarch64-linux-gnu";

/// The `--llvmcpu-target-triple` value that leaves IREE's host default alone.
pub const HOST_TARGET_TRIPLE: &str = "host";

#[derive(Parser)]
#[command(
    name = "rocket-compiler",
    about = "Compile and audit Rocket placement for a model"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Full compile to a .vmfb.
    Compile(CompileArgs),
    /// Compile to executable-targets and print why each convolution and
    /// matmul candidate is where it is: the shared planner's decision for
    /// each, what ended up on Rocket vs CPU, and the reconciliation between
    /// them.
    Audit(AuditArgs),
    /// Calibrate a float model for `--quantize-ranges`: run it with
    /// onnxruntime over `.npy` inputs and write the min and max of every
    /// tensor the `rocket-quantize` pass reads a range for, as
    /// `ranges.json`. `tools/quantize_prepare.py` prepares the model and
    /// writes the inputs; the recipe is in agent-docs/onnx-to-numbers.md,
    /// step 9.
    Calibrate(CalibrateArgs),
}

#[derive(Args, Clone)]
pub struct CommonArgs {
    /// Path to libIREECompiler.so. Falls back to the IREE_COMPILER_LIB env var,
    /// then to the copy installed with this executable: the distribution
    /// package's private library directory, else `../lib/libIREECompiler.so`
    /// beside it (the layout of the nightly `iree-compile-x86_64` tarball).
    #[arg(long)]
    pub iree_compiler_lib: Option<PathBuf>,

    /// Input MLIR file.
    #[arg(long)]
    pub input: PathBuf,

    /// Rocket transform spec .mlir file. Defaults to the one installed with
    /// this executable: the distribution package's (/usr/share/rocket-compiler),
    /// else `../share/rocket/rocket_conv2d_transform_spec.mlir` beside it (the
    /// nightly tarball), else the one in the sibling rocket-compiler-plugin
    /// checkout.
    #[arg(long)]
    pub transform_spec: Option<PathBuf>,

    /// Put the NPU in the device set. The device set is exactly the
    /// `--npu`/`--cpu`/`--gpu` flags given, and a module never references a
    /// device outside it. With none of them the set is `--npu --cpu`, which
    /// is the default compile. Unplaced work the NPU does not claim goes to
    /// the CPU, which is the fallback device.
    ///
    /// The sets one module can hold (agent-docs/device-placement-design.md,
    /// contract 3): `--npu --cpu`; `--cpu` (the same as `--no-offload`);
    /// `--gpu` (everything on the Mali through Vulkan; the same as
    /// `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device
    /// --iree-flag=--iree-vulkan-target=valhall3`, and it needs a compiler
    /// built with `vulkan-spirv`); and `--npu` alone, which compiles only if
    /// the NPU claims every dispatch and otherwise fails naming each ONNX node
    /// left over. That makes it the way to ask "what does not run on the
    /// NPU?". `--npu --gpu` puts what the NPU does not claim on the GPU.
    /// `--gpu --cpu` runs on the CPU except what `--place 'gpu ...'` rules
    /// put on the GPU; run it with the GPU as the lead device
    /// (`--device=vulkan://... --device=local-task`). `--npu --gpu --cpu` is
    /// the default plus GPU sections; run it with `--device=vulkan://...
    /// --device=rocket --device=local-task`.
    #[arg(long)]
    pub npu: bool,

    /// Put the CPU in the device set; see `--npu`.
    #[arg(long)]
    pub cpu: bool,

    /// Put the GPU (the Mali-G610, through Vulkan) in the device set; see
    /// `--npu`.
    #[arg(long)]
    pub gpu: bool,

    /// A placement rule, or a file of them (one per line, `#` comments).
    /// Repeatable; rules apply in order and the last one matching a node wins.
    ///
    /// A rule is `DEVICE [NUMERICS] SELECTOR`: DEVICE is `npu`, `cpu` or `gpu`
    /// and must be in the device set; NUMERICS is `fp16`, `int8` or `f32`
    /// (npu: fp16 or int8; cpu: f32 or int8; gpu: f32). On a QDQ model,
    /// float numerics run the section in float: the Q/DQ pairs inside it are
    /// removed and its nodes are not folded into int8. `int8` on a QDQ
    /// section keeps it int8; on a float section it quantizes the section with
    /// `--quantize-ranges`, a file `calibrate` wrote for the same rules (only
    /// the `int8` rules' nodes are quantized; without `int8` rules, float
    /// rules carve their nodes out of a whole-model `--quantize-ranges`).
    /// SELECTOR is `nodes: GLOB...` over ONNX
    /// node names (`*` crosses `/`), `op: TYPE...` over ONNX op types, or
    /// `between: START[, ...] -> END[, ...]` over ONNX tensor names: every
    /// node on a path from a start tensor to an end tensor. A rule that
    /// matches no node is an error. A value with whitespace in it is a rule;
    /// anything else is read as a file.
    ///
    /// Needs a module imported with `tools/import_onnx.py`, which keeps node
    /// names (and records the tensor names `between:` needs).
    /// agent-docs/device-placement-design.md, "Section selectors".
    ///
    /// A rule is a hard constraint. The spec's matchers decline every op
    /// whose node a rule put off the NPU, and after placement the compile
    /// fails, naming the node and the reason, if a rule did not hold: a node
    /// placed on the NPU that no Rocket matcher claimed (with the planner's
    /// reason, for a convolution or matmul), one placed on the CPU that the
    /// NPU claimed, a dispatch that fuses nodes from two devices, or an
    /// epilogue (a ReLU, a quantize) placed apart from the op it was fused
    /// into. `audit` prints the rule behind every node, where each one ran,
    /// and the tensors that cross between devices with their sizes.
    #[arg(long = "place", value_name = "RULE|FILE")]
    pub place: Vec<String>,

    /// Build the like-for-like CPU-only baseline; the same as `--cpu`. Same
    /// pipeline, same spec, same device topology, same placement pin, but the
    /// module carries `rocket.no_npu`: every matcher declines (through
    /// `transform.rocket.match.admitted` or `transform.rocket.match.npu_section`,
    /// which `cargo test` checks every matcher calls), the offload-only
    /// rewrites stand down, and nothing reaches the NPU. A module that still
    /// has a Rocket executable is refused rather than written.
    ///
    /// A `libIREECompiler.so` built before `rocket.no_npu` existed (PR #151,
    /// 2026-11-28) is refused: its plugin would offload regardless.
    ///
    /// This is the only correct CPU arm for an NPU-vs-CPU comparison. A module
    /// built with plain `iree-compile` never runs the spec's channels-last
    /// conversion and is 2.8x slower for that reason alone -- see ISSUES.md M4.
    #[arg(long)]
    pub no_offload: bool,

    /// Enable the ROADMAP Phase 1 element-wise matchers, which are commented
    /// out in the shipped transform spec.
    ///
    /// Off by default because ISSUES.md P8 measured that at the current
    /// per-dispatch cost more offload sites make a model slower: an
    /// element-wise op does less arithmetic than its own dispatch tax. This
    /// exists so both arms can be measured, not because the default is
    /// provisional -- turn it on, measure against `--no-offload`, and let the
    /// number decide.
    ///
    /// Composes with `--no-offload`: the element-wise entries are enabled
    /// first and then declined with everything else, so the baseline arm
    /// runs the identical pipeline.
    #[arg(long)]
    pub elementwise: bool,

    /// Enable ISSUES.md C15: split a static-batch `linalg.batch_matmul` into
    /// one `linalg.matmul` per batch element, so the existing matmul path
    /// claims them. ViT's attention core is twenty-four such dispatch sites
    /// on a twelve-layer model.
    ///
    /// Off by default for the reason `--elementwise` is: it multiplies
    /// dispatch count by the batch -- ViT-B/16's twenty-four sites become
    /// two hundred and eighty-eight -- against a per-dispatch cost ISSUES.md
    /// P8 measured as flat, and which the ViT profile puts at 1.6 ms of
    /// `record` alone. This exists so both arms can be measured. Turn it on,
    /// measure against `--no-offload`, and let the number decide.
    ///
    /// Composes with `--no-offload` the same way `--elementwise` does: the
    /// pass is spliced in first and every matcher declines afterwards, so
    /// the baseline runs the identical pipeline.
    #[arg(long)]
    pub batch_matmul: bool,

    /// Name of the `!hal.device` global the NPU half of the module is placed
    /// on, and of the CPU (or GPU -- see `--cpu-device-backend`) half.
    ///
    /// The shipped transform spec hardcodes `@rocket_device` and
    /// `@cpu_device` in its `#hal.device.affinity` and
    /// `#hal.device.topology` attributes, so renaming either one has to reach
    /// the spec as well; `resolve_transform_spec` rewrites a copy of it
    /// (`spec::rename_device`) and says how many references it moved. A
    /// spec given with `--transform-spec` that names some *third* device is
    /// still rejected up front, because those references live in attributes,
    /// attributes are not symbol-verified, and a dangling one segfaults the
    /// compiler much later instead of reporting an error.
    #[arg(long, default_value = "rocket_device")]
    pub rocket_device_name: String,

    #[arg(long, default_value = "cpu_device")]
    pub cpu_device_name: String,

    /// The IREE target-device backend behind `--cpu-device-name`: the device
    /// every dispatch the Rocket matchers did *not* claim is placed on.
    ///
    /// `local` (the default) is IREE's llvm-cpu backend and is the only
    /// configuration anything in this repository has measured. `vulkan`
    /// puts that half of the module on a Vulkan device instead -- on the
    /// RK3588 that is the Mali-G610 through panthor/panvk
    /// (agent-docs/vulkan-panvk-spike.md) -- and needs an `iree-compile`
    /// built with the `vulkan-spirv` target registered alongside `rocket`,
    /// plus `--iree-flag=--iree-vulkan-target=valhall3`.
    ///
    /// Anything other than `local` drops the llvm-cpu flags this CLI would
    /// otherwise set, since no llvm-cpu executable is produced; rename the
    /// device with `--cpu-device-name` so the IR does not call a GPU
    /// `@cpu_device`.
    #[arg(long, default_value = "local")]
    pub cpu_device_backend: String,

    /// LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`).
    /// `generic` is the board default. `cortex-a76` changes every model's
    /// CPU code (and fp16 rounding, through `+fullfp16`) and measured
    /// between 5% faster and 5% slower across the survey, while the one
    /// feature the int8 ukernel needs comes from `--llvmcpu-target-cpu-features`
    /// (agent-docs/qdq-bert-profile.md, "Lever 1, measured").
    #[arg(long, default_value = "generic")]
    pub llvmcpu_target_cpu: String,

    /// LLVM features added to the CPU's own (`--iree-llvmcpu-target-cpu-features`).
    /// `auto`, the default, is `+dotprod` on an aarch64 triple and nothing on
    /// any other; an empty value adds nothing. The RK3588's A76 and A55 cores
    /// both have `+dotprod`, and it is what lets `--int8-data-tiling` pick
    /// the `sdot` tile. Recorded in the build record.
    #[arg(long, default_value = crate::cpu_target::AUTO_FEATURES)]
    pub llvmcpu_target_cpu_features: String,

    /// Which CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`,
    /// the default, is `attention` on an aarch64 triple and `off` otherwise.
    /// `attention` is the integer matmuls with a batch dimension (QDQ BERT's
    /// `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` adds the
    /// weight-bearing integer matmuls, which a `--no-offload` QDQ BERT runs
    /// 9.5x faster but ResNet50 int8's `--no-offload` arm fails to compile;
    /// `off` is IREE's default. Needs IREE patch 0005 in the library.
    /// Recorded in the build record.
    #[arg(long, value_enum, default_value_t = crate::cpu_target::Int8DataTiling::Auto)]
    pub int8_data_tiling: crate::cpu_target::Int8DataTiling,

    /// Fail the compile if any convolution or matmul candidate did not reach
    /// the NPU, instead of letting it fall back to the CPU.
    ///
    /// Scope, which is narrower than "everything ran on the NPU". It fails on
    /// a candidate the shared planner refused, one the admission envelope has
    /// no evidence for, one whose form the Rocket lowering cannot express, an
    /// accepted candidate with no Rocket dispatch site to account for it, and
    /// any CPU dispatch whose export name says it is running a convolution or
    /// a matmul. It cannot see an operation IREE fused into a larger
    /// element-wise dispatch, which leaves no named evidence in the module --
    /// so a pass means "nothing observably left on the CPU", not a proof.
    ///
    /// Pointless with `--no-offload`, which exists to put everything on the
    /// CPU; the two together are rejected rather than made to contradict each
    /// other.
    #[arg(long)]
    pub strict_offload: bool,

    /// Fail unless every convolution and matmul candidate the model asks to
    /// run at int8 is planned at an int8 rung. The model asks where a QDQ
    /// graph feeds the candidate a `DequantizeLinear` (a model quantized
    /// elsewhere, QOperator included), and wherever `--quantize-ranges`
    /// quantized it. Without the flag, the audit lists each such downgrade
    /// (`Precision: ...`) and the build goes on at fp16 or f32.
    #[arg(long)]
    pub strict_precision: bool,

    /// Fail the compile unless every ONNX node runs on its first-choice
    /// device: the one its `--place` rule names, or, for a node no rule
    /// places, the NPU when the NPU is in the device set. The default policy
    /// falls back to the CPU quietly; with `--strict` nothing does, so a node
    /// meant for the CPU needs a rule that says so (`cpu op: Softmax`).
    ///
    /// The failure lists every node that fell back, with the planner's reason
    /// for a convolution or matmul, and a count by op type. Shape-only ops
    /// (Reshape, Flatten, ...) run nowhere and are exempt; a node that has no
    /// dispatch of its own counts on the device it was folded into.
    ///
    /// This widens `--strict-offload` (convolution and matmul candidates
    /// only) to every node (device-placement-design.md, "The CLI"). It reads
    /// node names, so it needs a module imported with `tools/import_onnx.py`.
    /// A device set without the NPU (`--cpu`, `--gpu`) passes trivially.
    #[arg(long)]
    pub strict: bool,

    /// Fail the compile if any edge between two Rocket dispatches was left
    /// dense by `rocket-assign-layout`: the consumer would repack what the
    /// producer's cube already holds, because the two geometries differ (a
    /// pool's four-rounded surface stride, a channel count the consumer pads)
    /// or the producer publishes no cube. The audit names each such edge and
    /// the failing condition. COMPILER_ROADMAP.md 6.2.
    #[arg(long)]
    pub strict_layout: bool,

    /// Also write the placement audit as JSON to this path: one record per
    /// candidate with its location, kind, shape, precision, decision, reason
    /// code and message, tile summary and limit class, plus the dispatch-site
    /// and hardware-job counts and the reconciliation between them.
    #[arg(long)]
    pub report_json: Option<PathBuf>,

    /// LLVM target triple for the CPU half of the compile. Only affects the
    /// `llvm-cpu` executables; Rocket executables are serialized by the
    /// plugin and are target-independent.
    ///
    /// Defaults to the board's, `aarch64-linux-gnu`, rather than the host's:
    /// a `.vmfb` from this compiler is for an RK3588, and a default that
    /// followed the machine running the compiler would make the same command
    /// produce different bytes on a laptop and on the board
    /// (agent-docs/device-placement-design.md, "Determinism contract").
    /// `host` asks for IREE's own host-triple default instead, for a module
    /// meant to run where it was built; the build record says `host` then,
    /// since the triple it stands for is not known here. Either way the value
    /// is recorded in the module.
    #[arg(long, default_value = DEFAULT_TARGET_TRIPLE)]
    pub llvmcpu_target_triple: String,

    /// Name of the compiled module: the `module` in `module.main_graph`, and
    /// the stem of every linked CPU executable (`module_linked_...`).
    ///
    /// IREE would otherwise name the executables after the input file's
    /// stem, so the same model compiled from two file names gave two
    /// different `.vmfb`s. The default, `module`, is what IREE calls an
    /// unnamed module and what every caller in this repository already
    /// resolves functions against.
    #[arg(long, default_value = crate::identity::DEFAULT_MODULE_NAME)]
    pub module_name: String,

    /// Skip `rocket-pack-weights`, leaving every constant filter in its
    /// logical HWCF order for the driver to pack at dispatch time.
    ///
    /// This exists to measure the runtime packer, which a hoisted module
    /// never reaches: COMPILER_ROADMAP.md 6.3 moved constant-filter packing
    /// to compile time, so a current `.vmfb` prints no `pack.weights` phase
    /// at all and the driver's packer and `weight_cache` are only on the path
    /// for a filter the hoist cannot reach. A module built with this flag is
    /// the pre-6.3 configuration, which is the one `weight_cache.rs`'s 99 ms
    /// and 6.3's own cold-start numbers were measured in. It is slower by
    /// construction and is not a shipping configuration.
    #[arg(long)]
    pub no_pack_weights: bool,

    /// An extra IREE compiler flag, passed through verbatim after the ones
    /// this CLI sets, so it wins where they overlap. Repeatable. For
    /// diagnostic builds the CLI has no option for, e.g. a CPU profile:
    /// `--iree-flag=--iree-llvmcpu-link-embedded=false
    /// --iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU
    /// dispatch a system shared library that `perf` can name (run it with
    /// `IREE_PRESERVE_DYLIB_TEMP_FILES=1`).
    #[arg(long = "iree-flag", allow_hyphen_values = true)]
    pub iree_flags: Vec<String>,

    /// The GPU's device global when the GPU is a *section* device: in the
    /// set beside a CPU fallback (`--gpu --cpu`), so only the nodes a
    /// `--place 'gpu ...'` rule names run on it. Not a flag: `devices::resolve`
    /// sets it. `None` when the GPU is absent, or is itself the fallback
    /// (`--gpu`, `--npu --gpu`), where it is `--cpu-device-name` renamed.
    #[arg(skip)]
    pub gpu_section_device: Option<String>,

    #[command(flatten)]
    pub quantize: QuantizeArgs,
}

/// Static int8 quantization inside the compiler
/// (agent-docs/quantize-in-compiler-design.md). The `rocket-quantize` pass
/// runs at input conversion, on the `onnx.*` ops of a float model's import,
/// so the `--no-offload` baseline compiles the same quantized model the NPU
/// arm does.
#[derive(Args, Clone, Debug, Default)]
pub struct QuantizeArgs {
    /// Quantize this float model to int8 with the calibrated ranges in this
    /// `ranges.json`: uint8 asymmetric activations, int8 symmetric
    /// per-channel weights, int32 biases, Relu and Clip(0, 6) folded into the
    /// convolution in front of them, written as QuantizeLinear /
    /// DequantizeLinear (the form the frozen reference,
    /// `tools/quantize_onnx_int8.py --per-channel`, writes). The file is tied
    /// to one import of one model and one set of these options by a
    /// fingerprint of its tap list, and the compile is refused when they do
    /// not match. `rocket-compiler calibrate` writes it, with the same
    /// options. The file's hash is recorded in the module's build record. A
    /// shape set is quantized body by body from the one file, made for one
    /// of its shapes.
    #[arg(long, value_name = "RANGES")]
    pub quantize_ranges: Option<PathBuf>,

    /// With `--quantize-ranges`: read each residual Add's float skip operand
    /// back through its int8 quantization, so the NPU's int8 add can run it.
    /// Lossy, and a model change.
    #[arg(long)]
    pub quantize_residual_skip: bool,

    /// With `--quantize-ranges`: quantize the classifier tail too -- the
    /// residual Add whose ReLU only the global pool reads, the pool, the
    /// Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float bias
    /// Add. Lossy, and a model change.
    #[arg(long)]
    pub quantize_classifier: bool,

    /// With `--quantize-ranges`: one int8 weight scale per convolution
    /// instead of one per output channel, each conv written as the
    /// `QLinearConv` `tools/quantize_onnx_int8.py --no-per-channel` writes.
    /// Costs ImageNet top-1 (agent-docs/accuracy-gate-imagenet.md); the same
    /// ranges file serves both, since it changes no tap.
    #[arg(long)]
    pub quantize_per_tensor: bool,

    /// With `--quantize-ranges` or `--calibration-file`: also quantize MatMul
    /// and Gemm the way ONNX Runtime's `quantize_static` does for a
    /// transformer (QDQ, int8 activations and weights, per-channel weights,
    /// op types MatMul and Gemm): an int8 Q/DQ pair on every activation input
    /// and output, a constant weight per channel, a Gemm bias int32
    /// (agent-docs/int8-matmul-plan.md). Convolutions keep uint8. Changes the
    /// tap list, so `calibrate` takes it too.
    ///
    /// With `--data-type int8` it is on by default when the model has a MatMul
    /// or more than one Gemm (a transformer, or a CNN with MLP blocks such as
    /// ConvNeXt; not a CNN whose one Gemm is its classifier), and with
    /// `--quantize-ranges` it follows what the ranges file was calibrated
    /// for. `--no-quantize-matmul` turns it off.
    #[arg(long, conflicts_with = "no_quantize_matmul")]
    pub quantize_matmul: bool,

    /// Leave MatMul and Gemm float under `--data-type int8`, where
    /// `--quantize-matmul` would otherwise be on by default.
    #[arg(long)]
    pub no_quantize_matmul: bool,

    /// With `--quantize-ranges`: leave this node float. `Op:ordinal` (`Conv:0`
    /// is the first Conv in the model) or the ONNX node name a
    /// `tools/import_onnx.py` import keeps. Repeatable.
    #[arg(long, value_name = "NODE")]
    pub quantize_exclude: Vec<String>,

    /// The precision a float import runs at. `fp16` is what a float import
    /// gets without this flag: the transform spec demotes each convolution
    /// and matmul it offloads. `int8` quantizes the model, from ranges
    /// `--calibration-file` calibrates in this run or from `--quantize-ranges`
    /// (agent-docs/compile-issues.md). `--quantize-ranges` alone still
    /// implies `int8`.
    #[arg(long, value_enum, value_name = "TYPE")]
    pub data_type: Option<DataType>,

    /// With `--data-type int8`: calibrate here instead of with `rocket-compiler
    /// calibrate`. Each FILE is a `.npy` holding one input of the model's
    /// input shape or a stack of them along a leading batch dimension, an
    /// `.npz` (`numpy.savez`) holding one such array per model input by name
    /// (required for a model with several inputs, a transformer's
    /// `input_ids` and `attention_mask`), or a directory of them read in name
    /// order; files are read in the order given. onnxruntime runs the ONNX model the import was made from
    /// (`rocket.source_onnx`, which `tools/import_onnx.py` records, or
    /// `--onnx`), with the same `--quantize-*` and `--place` options as this
    /// compile, so the two cannot disagree. Loads onnxruntime; nothing else in
    /// `compile` does.
    #[arg(long, value_name = "FILE", num_args = 1..)]
    pub calibration_file: Vec<PathBuf>,

    /// With `--calibration-file`: the ONNX model the import was made from,
    /// for an import with no `rocket.source_onnx`. Checked against the
    /// recorded hash when the import has one.
    #[arg(long, value_name = "ONNX")]
    pub onnx: Option<PathBuf>,

    /// With `--calibration-file`: libonnxruntime.so, 1.23 or later; see
    /// `calibrate --onnxruntime-lib`.
    #[arg(long, value_name = "LIB")]
    pub onnxruntime_lib: Option<PathBuf>,

    /// With `--calibration-file`: onnxruntime's intra-op thread count
    /// (default 1). It changes the ranges; see `calibrate --intra-op-threads`.
    #[arg(long, value_name = "N")]
    pub calibration_threads: Option<usize>,

    /// With `--calibration-file`: where to write the ranges, and where a
    /// previous run's ranges are reused from (see `--recalibrate`). `compile`
    /// defaults to the output's name with `.ranges.json` for its extension;
    /// `audit` defaults to a temporary file it removes. The module's build
    /// record holds the file's hash, as with `--quantize-ranges`, so a
    /// module built from it again with `--quantize-ranges` is identical.
    #[arg(long, value_name = "PATH")]
    pub ranges_out: Option<PathBuf>,

    /// With `--calibration-file`: calibrate even when the ranges file is
    /// already there and matches. Without it, `compile` reuses a ranges file
    /// recording the same tap list, options, ONNX model (sha256), inputs
    /// (sha256 of each, in order), onnxruntime version, machine and thread
    /// count, and says why when it recalibrates instead.
    #[arg(long)]
    pub recalibrate: bool,
}

/// `--data-type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum DataType {
    Fp16,
    Int8,
}

/// `rocket-compiler calibrate`. The only subcommand that loads onnxruntime;
/// compiling never does.
#[derive(Args, Clone, Debug)]
pub struct CalibrateArgs {
    /// Path to libIREECompiler.so, for the `rocket-quantize-taps` pass; see
    /// `compile --iree-compiler-lib`.
    #[arg(long)]
    pub iree_compiler_lib: Option<PathBuf>,

    /// The float model's import (`tools/import_onnx.py` of the `--onnx`
    /// model): the MLIR `compile --quantize-ranges` will quantize.
    #[arg(long)]
    pub input: PathBuf,

    /// The ONNX model the import was made from: the prepared model
    /// `tools/quantize_prepare.py` writes (batch pinned, onnxruntime's
    /// `quant_pre_process` applied). Taps map to its tensors by op ordinal,
    /// checked by op type, node name and shape.
    #[arg(long)]
    pub onnx: PathBuf,

    /// A directory of `.npy` or `.npz` files, read in name order. An `.npy`
    /// holds one input of a single-input model's input shape, or a stack of
    /// them along a leading batch dimension when the model's batch is 1; an
    /// `.npz` (`numpy.savez`, not `savez_compressed`) holds one such array
    /// per model input, by name, and arrays no input names are ignored. The
    /// data types must be the inputs'.
    #[arg(long, value_name = "DIR")]
    pub calibration_inputs: PathBuf,

    /// Where to write `ranges.json` for these options.
    #[arg(long)]
    pub output: PathBuf,

    /// Calibrate for `compile --quantize-residual-skip`. The tap list, and so
    /// the file, depends on the options: use the same ones to compile.
    #[arg(long)]
    pub quantize_residual_skip: bool,

    /// Calibrate for `compile --quantize-classifier`.
    #[arg(long)]
    pub quantize_classifier: bool,

    /// Calibrate for `compile --quantize-matmul`.
    #[arg(long)]
    pub quantize_matmul: bool,

    /// Calibrate for `compile --quantize-exclude=NODE`. Repeatable.
    #[arg(long, value_name = "NODE")]
    pub quantize_exclude: Vec<String>,

    /// The `compile --place` rules the ranges are for. With `int8` rules, or
    /// float rules carving sections out of the model, only the nodes the
    /// compile will quantize get taps, and the sections are in the file's
    /// fingerprint: a compile with other rules refuses it
    /// (agent-docs/device-placement-design.md, Phase 3). Repeatable, as in
    /// `compile`.
    #[arg(long = "place", value_name = "RULE|FILE")]
    pub place: Vec<String>,

    /// The `compile` device flags `--place` resolves against (`compile
    /// --npu`); none means `--npu --cpu`. They decide which rules are legal,
    /// not the taps: an NPU and a CPU build of one section share a file.
    #[arg(long)]
    pub npu: bool,

    /// See `--npu`.
    #[arg(long)]
    pub cpu: bool,

    /// See `--npu`.
    #[arg(long)]
    pub gpu: bool,

    /// Also write the ranges for another option set from the same run:
    /// `OPTIONS=PATH`, OPTIONS being `none` or a comma list of
    /// `residual-skip`, `classifier` and `exclude:NODE`. The model runs once
    /// over the union of every set's tensors. Repeatable.
    #[arg(long, value_name = "OPTIONS=PATH")]
    pub also_output: Vec<String>,

    /// libonnxruntime.so, 1.23 or later. Falls back to $ORT_DYLIB_PATH, then
    /// to the dynamic loader's search path. The pip wheel's
    /// `onnxruntime/capi/libonnxruntime.so.<version>` works as is.
    #[arg(long, value_name = "LIB")]
    pub onnxruntime_lib: Option<PathBuf>,

    /// onnxruntime's intra-op thread count. It changes the ranges: ORT's
    /// conv kernels split the work by thread, and MobileNetV2 calibrated on
    /// 1, 2, 4 and 8 threads gives four different sets of ranges (up to 9
    /// ulp apart). So the default is 1, which gives the same file on any
    /// machine with the same ORT build and CPU features. 0 is ORT's own
    /// default, one thread per physical core, which is what
    /// `tools/quantize_onnx_int8.py` calibrates with: use it to reproduce
    /// that script's ranges on the same machine.
    #[arg(long, default_value_t = 1)]
    pub intra_op_threads: usize,

    /// Also write the augmented ONNX model (the model plus its ReduceMin and
    /// ReduceMax outputs) here, to compare with ORT's own.
    #[arg(long, value_name = "PATH")]
    pub save_augmented: Option<PathBuf>,
}

#[derive(Args)]
pub struct CompileArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// Output .vmfb path.
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Args)]
pub struct AuditArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// Optional path to also write the annotated textual IR to.
    #[arg(long)]
    pub emit_ir: Option<PathBuf>,
}
