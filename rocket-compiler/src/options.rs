//! The options of `compile`, `audit` and `calibrate`, as plain data.
//!
//! The Python front end (`rocket`, pip/src/rocket_compiler/options.py)
//! defines the command line and its help, and hands these structs over as
//! dicts keyed by field name (`rocket-compiler-py`, through this crate's
//! `python` feature). The doc comments here say what each field does to the
//! compile; the user-facing help lives with the command line. Each struct's
//! `FIELDS` lists the keys the front end passes, checked against the struct
//! at compile time.

use std::path::PathBuf;

/// `FIELDS` for `$t`: every field the front end passes, by name; the `skip`
/// ones the compiler sets itself. The destructuring below has no `..`, so a
/// field added to the struct and not listed here, or listed and not in the
/// struct, is a compile error.
macro_rules! field_names {
    ($t:ident { $($f:ident),* $(,)? } $(skip { $($s:ident),* $(,)? })?) => {
        impl $t {
            pub const FIELDS: &'static [&'static str] = &[$(stringify!($f)),*];
        }
        const _: fn($t) = |value: $t| {
            let $t { $($f: _,)* $($($s: _,)*)? } = value;
        };
    };
}

/// `name`, `NAMES` and `FromStr` (and, with the `python` feature,
/// extraction from a Python `str`) for an option whose value is one of a
/// few names.
macro_rules! named_enum {
    ($t:ident { $($v:ident => $name:literal),* $(,)? }) => {
        impl $t {
            /// Every value, as the command line spells it.
            pub const NAMES: &'static [&'static str] = &[$($name),*];

            /// The name the build record and the command line use.
            pub fn name(self) -> &'static str {
                match self {
                    $($t::$v => $name),*
                }
            }
        }

        impl std::str::FromStr for $t {
            type Err = String;

            fn from_str(value: &str) -> Result<Self, String> {
                match value {
                    $($name => Ok($t::$v),)*
                    other => Err(format!("{other:?} is not one of {}", $t::NAMES.join(", "))),
                }
            }
        }

        #[cfg(feature = "python")]
        impl<'a, 'py> pyo3::FromPyObject<'a, 'py> for $t {
            type Error = pyo3::PyErr;

            fn extract(object: pyo3::Borrowed<'a, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
                let text: String = object.extract()?;
                text.parse().map_err(pyo3::exceptions::PyValueError::new_err)
            }
        }
    };
}
pub(crate) use named_enum;

/// The board's triple; see `--llvmcpu-target-triple`.
pub const DEFAULT_TARGET_TRIPLE: &str = "aarch64-linux-gnu";

/// The `--llvmcpu-target-triple` value that leaves IREE's host default alone.
pub const HOST_TARGET_TRIPLE: &str = "host";

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject), pyo3(from_item_all))]
pub struct CommonArgs {
    /// The model's MLIR, as `rocket import` wrote it.
    pub input: PathBuf,

    /// Also write the placement audit as JSON to this path: one record per
    /// candidate with its location, kind, shape, precision, decision, reason
    /// code and message, tile summary and limit class, plus the dispatch-site
    /// and hardware-job counts and the reconciliation between them.
    pub report_json: Option<PathBuf>,

    // IREE would otherwise name the executables after the input file's stem,
    // so the same model compiled from two file names gave two different
    // `.vmfb`s. `module` is what IREE calls an unnamed module.
    /// Name of the compiled module: the `module` in `module.main_graph`,
    /// which is how a program calls the model.
    pub module_name: String,

    // The device sets are agent-docs/device-placement-design.md, contract 3.
    /// Put the NPU in the device set. The device set is exactly the
    /// `--npu`/`--cpu`/`--gpu` flags given, and a module never references a
    /// device outside it. With none of them the set is `--npu --cpu`, which
    /// is the default compile. Unplaced work the NPU does not claim goes to
    /// the CPU, which is the fallback device.
    ///
    /// The sets one module can hold: `--npu --cpu`; `--cpu` (the same as `--no-offload`);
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
    pub npu: bool,

    /// Put the CPU in the device set; see `--npu`.
    pub cpu: bool,

    /// Put the GPU (the Mali-G610, through Vulkan) in the device set; see
    /// `--npu`.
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
    /// Needs a module imported with `rocket import`, which keeps node
    /// names (and records the tensor names `between:` needs).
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
    pub place: Vec<String>,

    // The module carries `rocket.no_npu`: every matcher declines (through
    // `transform.rocket.match.admitted` or `transform.rocket.match.npu_section`,
    // which `cargo test` checks every matcher calls) and the offload-only
    // rewrites stand down. A `libIREECompiler.so` built before
    // `rocket.no_npu` existed (PR #151, 2026-11-28) is refused: its plugin
    // would offload regardless. Plain `iree-compile` skips the spec's
    // channels-last conversion and is 2.8x slower for that alone (ISSUES.md
    // M4).
    /// Build the CPU-only baseline; the same as `--cpu`. Everything runs on
    /// the CPU, through the same pipeline as an NPU build, and a module that
    /// would still reach the NPU is refused rather than written.
    ///
    /// Compare an NPU build against this, not against plain `iree-compile`:
    /// that skips this pipeline's channels-last conversion, which alone makes
    /// it several times slower.
    pub no_offload: bool,

    // The ROADMAP Phase 1 element-wise matchers, commented out in the shipped
    // spec. Off by default because ISSUES.md P8 measured that at the current
    // per-dispatch cost more offload sites make a model slower. Composes with
    // `--no-offload`: the entries are enabled first and then declined with
    // everything else, so the baseline arm runs the identical pipeline.
    /// Also offload element-wise ops (adds, multiplies, activations) on
    /// their own. Off by default because each costs more as an NPU dispatch
    /// than it saves on most models: compare against `--no-offload` to see
    /// whether it helps yours.
    pub elementwise: bool,

    // ISSUES.md C15. Multiplies dispatch count by the batch -- ViT-B/16's 24
    // sites become 288 -- against a per-dispatch cost ISSUES.md P8 measured
    // as flat. Composes with `--no-offload` the way `--elementwise` does.
    /// Split each batched matmul (an attention core's) into one matmul per
    /// batch element, so the NPU can run them. Off by default for the reason
    /// `--elementwise` is: it multiplies the dispatch count.
    pub batch_matmul: bool,

    pub quantize: QuantizeArgs,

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
    pub strict_offload: bool,

    /// Fail unless every convolution and matmul candidate the model asks to
    /// run at int8 is planned at an int8 rung. The model asks where a QDQ
    /// graph feeds the candidate a `DequantizeLinear` (a model quantized
    /// elsewhere, QOperator included), and wherever `--quantize-ranges`
    /// quantized it. Without the flag, the audit lists each such downgrade
    /// (`Precision: ...`) and the build goes on at fp16 or f32.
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
    // device-placement-design.md, "The CLI".
    /// This widens `--strict-offload` (convolution and matmul candidates
    /// only) to every node. It reads node names, so it needs a module
    /// imported with `rocket import`. A device set without the NPU
    /// (`--cpu`, `--gpu`) passes trivially.
    pub strict: bool,

    // `rocket-assign-layout` left the edge dense: the two geometries differ
    // (a pool's four-rounded surface stride, a channel count the consumer
    // pads) or the producer publishes no cube. COMPILER_ROADMAP.md 6.2.
    /// Fail the compile if the output of one NPU op has to be repacked
    /// before the next NPU op can read it, because the two disagree on the
    /// NPU's memory layout. The audit names each such edge and why.
    pub strict_layout: bool,

    // A default that followed the machine running the compiler would make
    // the same command produce different bytes on a laptop and on the board
    // (agent-docs/device-placement-design.md, "Determinism contract").
    /// LLVM target triple for the CPU half of the compile. Defaults to the
    /// board's, `aarch64-linux-gnu`, wherever the compiler runs. `host` asks
    /// for IREE's own host-triple default instead, for a module meant to run
    /// where it was built. Recorded in the module.
    pub llvmcpu_target_triple: String,

    // agent-docs/qdq-bert-profile.md, "Lever 1, measured".
    /// LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`).
    /// `generic` is the board default. `cortex-a76` changes every model's
    /// CPU code (and fp16 rounding, through `+fullfp16`) and measured
    /// between 5% faster and 5% slower across the models we tested; the one
    /// feature int8 needs comes from `--llvmcpu-target-cpu-features`.
    pub llvmcpu_target_cpu: String,

    /// LLVM features added to the CPU's own (`--iree-llvmcpu-target-cpu-features`).
    /// `auto`, the default, is `+dotprod` on an aarch64 triple and nothing on
    /// any other; an empty value adds nothing. The RK3588's A76 and A55 cores
    /// both have `+dotprod`, and it is what lets `--int8-data-tiling` pick
    /// the `sdot` tile. Recorded in the build record.
    pub llvmcpu_target_cpu_features: String,

    // Needs IREE patch 0005 in the library.
    /// Which int8 CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. `auto`,
    /// the default, is `attention` on an aarch64 triple and `off` otherwise.
    /// `attention` is the integer matmuls with a batch dimension (QDQ BERT's
    /// `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` adds the
    /// weight-bearing integer matmuls, which a `--no-offload` QDQ BERT runs
    /// 9.5x faster but ResNet50 int8's `--no-offload` arm fails to compile;
    /// `off` is IREE's default. Recorded in the build record.
    pub int8_data_tiling: crate::cpu_target::Int8DataTiling,

    // Needs IREE patches 0006 and 0007 in the library; cpu_target.rs has the measurements.
    /// Which float CPU matmuls IREE data-tiles onto its `mmt4d` ukernel.
    /// `auto`, the default, is `matmul` on an aarch64 triple and `off`
    /// otherwise. `matmul` is the float matmuls without a batch dimension:
    /// the weight-bearing projections and matvecs. An fp16 matvec runs
    /// about 10x faster (Gemma 4 E2B's decode step: 2.8 s -> 204 ms on
    /// `--no-offload`), while attention's batch matmuls keep IREE's default
    /// path. It also lifts two llvm-cpu limits that a data-tiled projection
    /// with a fused epilogue can exceed (the stack to 64 KiB, and the
    /// large-vector check). `off` is IREE's default. Recorded in the build
    /// record.
    pub float_data_tiling: crate::cpu_target::FloatDataTiling,

    /// Path to libIREECompiler.so. Falls back to $IREE_COMPILER_LIB, then to
    /// the copy installed with this executable. Only for a compiler library
    /// built separately.
    pub iree_compiler_lib: Option<PathBuf>,

    // Search order when not given: the distribution package's
    // (/usr/share/rocket-compiler), else
    // `../share/rocket/rocket_conv2d_transform_spec.mlir` beside the
    // executable (the wheel and the nightly tarball), else the one in the
    // sibling rocket-compiler-plugin checkout.
    /// The transform spec that decides what the NPU claims. Defaults to the
    /// one installed with this executable; only for an edited spec.
    pub transform_spec: Option<PathBuf>,

    // The shipped transform spec hardcodes `@rocket_device` and `@cpu_device`
    // in its `#hal.device.affinity` and `#hal.device.topology` attributes, so
    // renaming either one has to reach the spec as well;
    // `resolve_transform_spec` rewrites a copy of it (`spec::rename_device`)
    // and says how many references it moved. A spec given with
    // `--transform-spec` that names some *third* device is still rejected up
    // front, because those references live in attributes, attributes are
    // not symbol-verified, and a dangling one segfaults the compiler much
    // later instead of reporting an error.
    /// Name of the module's NPU device global. Only matters to a program that
    /// looks the device up by name.
    pub rocket_device_name: String,

    /// Name of the module's CPU (or, with `--cpu-device-backend vulkan`, GPU)
    /// device global.
    pub cpu_device_name: String,

    // `vulkan` is agent-docs/vulkan-panvk-spike.md. Anything other than
    // `local` drops the llvm-cpu flags this CLI would otherwise set, since no
    // llvm-cpu executable is produced.
    /// The IREE backend for the work the NPU does not claim. `local` (the
    /// default) is the CPU. `vulkan` puts it on the Mali GPU instead, and
    /// needs `--iree-flag=--iree-vulkan-target=valhall3` and a compiler built
    /// with IREE's `vulkan-spirv` target, which the wheel's is not; rename
    /// the device with `--cpu-device-name` too. Prefer `--gpu`.
    pub cpu_device_backend: String,

    // This exists to measure the runtime packer, which a hoisted module never
    // reaches: COMPILER_ROADMAP.md 6.3 moved constant-filter packing to
    // compile time, so the driver's packer and `weight_cache` are only on the
    // path for a filter the hoist cannot reach. A module built with this flag
    // is the pre-6.3 configuration, which `weight_cache.rs`'s 99 ms and 6.3's
    // own cold-start numbers were measured in.
    /// Leave constant weights unpacked, for the runtime to pack on first use
    /// instead of at compile time. Slower; for measuring the runtime packer,
    /// not for shipping.
    pub no_pack_weights: bool,

    /// An extra IREE compiler flag, passed through verbatim after the ones
    /// this CLI sets, so it wins where they overlap. Repeatable. For
    /// diagnostic builds the CLI has no option for, e.g. a CPU profile:
    /// `--iree-flag=--iree-llvmcpu-link-embedded=false
    /// --iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU
    /// dispatch a system shared library that `perf` can name (run it with
    /// `IREE_PRESERVE_DYLIB_TEMP_FILES=1`).
    pub iree_flags: Vec<String>,

    /// The GPU's device global when the GPU is a *section* device: in the
    /// set beside a CPU fallback (`--gpu --cpu`), so only the nodes a
    /// `--place 'gpu ...'` rule names run on it. Not a flag: `devices::resolve`
    /// sets it. `None` when the GPU is absent, or is itself the fallback
    /// (`--gpu`, `--npu --gpu`), where it is `--cpu-device-name` renamed.
    #[cfg_attr(feature = "python", pyo3(default))]
    pub gpu_section_device: Option<String>,
}

/// Static int8 quantization inside the compiler
/// (agent-docs/quantize-in-compiler-design.md). The `rocket-quantize` pass
/// runs at input conversion, on the `onnx.*` ops of a float model's import,
/// so the `--no-offload` baseline compiles the same quantized model the NPU
/// arm does.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject), pyo3(from_item_all))]
pub struct QuantizeArgs {
    // The QDQ form is the one the frozen reference,
    // `tools/quantize_onnx_int8.py --per-channel`, writes.
    /// Quantize this float model to int8 with the calibrated ranges in this
    /// `ranges.json`: uint8 asymmetric activations, int8 symmetric
    /// per-channel weights, int32 biases, Relu and Clip(0, 6) folded into the
    /// convolution in front of them. The file is tied to one import of one
    /// model and one set of these options, and the compile is refused when
    /// they do not match. `calibrate` writes it, with the same
    /// options. The file's hash is recorded in the module's build record. A
    /// shape set is quantized body by body from the one file, made for one
    /// of its shapes.
    pub quantize_ranges: Option<PathBuf>,

    /// With `--quantize-ranges`: read each residual Add's float skip operand
    /// back through its int8 quantization, so the NPU's int8 add can run it.
    /// Lossy, and a model change.
    pub quantize_residual_skip: bool,

    /// With `--quantize-ranges`: quantize the classifier tail too -- the
    /// residual Add whose ReLU only the global pool reads, the pool, the
    /// Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float bias
    /// Add. Lossy, and a model change.
    pub quantize_classifier: bool,

    // Each conv is written as the `QLinearConv` `tools/quantize_onnx_int8.py
    // --no-per-channel` writes. The ImageNet cost is in
    // agent-docs/accuracy-gate-imagenet.md.
    /// With `--quantize-ranges`: one int8 weight scale per convolution
    /// instead of one per output channel. Costs accuracy (2 to 5 points of
    /// ImageNet top-1 on the models we measured); the same ranges file serves
    /// both.
    pub quantize_per_tensor: bool,

    /// With `--quantize-ranges` or `--calibration-file`: also quantize MatMul
    /// and Gemm the way ONNX Runtime's `quantize_static` does for a
    /// transformer (QDQ, int8 activations and weights, per-channel weights,
    /// op types MatMul and Gemm): an int8 Q/DQ pair on every activation input
    /// and output, a constant weight per channel, a Gemm bias int32.
    /// Convolutions keep uint8. Changes what is calibrated, so `calibrate`
    /// takes it too.
    ///
    /// With `--data-type int8` it is on by default when the model has a MatMul
    /// or more than one Gemm (a transformer, or a CNN with MLP blocks such as
    /// ConvNeXt; not a CNN whose one Gemm is its classifier), and with
    /// `--quantize-ranges` it follows what the ranges file was calibrated
    /// for. `--no-quantize-matmul` turns it off.
    pub quantize_matmul: bool,

    /// Leave MatMul and Gemm float under `--data-type int8`, where
    /// `--quantize-matmul` would otherwise be on by default.
    pub no_quantize_matmul: bool,

    /// With `--quantize-ranges`: leave this node float. `Op:ordinal` (`Conv:0`
    /// is the first Conv in the model) or the ONNX node name a
    /// `rocket import` import keeps. Repeatable.
    pub quantize_exclude: Vec<String>,

    // agent-docs/compile-issues.md.
    /// The precision a float import runs at. `fp16` is what a float import
    /// gets without this flag: each convolution and matmul the NPU runs is
    /// demoted to fp16. `int8` quantizes the model, from ranges
    /// `--calibration-file` calibrates in this run or from `--quantize-ranges`.
    /// `--quantize-ranges` alone still implies `int8`. A model quantized
    /// before import (QDQ or QOperator) runs at int8 without this flag.
    pub data_type: Option<DataType>,

    /// With `--data-type int8`: calibrate here instead of with `rocket-compiler
    /// calibrate`. Each FILE is a `.npy` holding one input of the model's
    /// input shape or a stack of them along a leading batch dimension, an
    /// `.npz` (`numpy.savez`) holding one such array per model input by name
    /// (required for a model with several inputs, a transformer's
    /// `input_ids` and `attention_mask`), or a directory of them read in name
    /// order; files are read in the order given. `rocket prepare`
    /// writes them. onnxruntime runs the ONNX model the import was made from
    /// (which `rocket import` records in the MLIR, or `--onnx`), with the
    /// same `--quantize-*` and `--place` options as this compile, so the two
    /// cannot disagree. Loads onnxruntime; nothing else in `compile` does.
    pub calibration_file: Vec<PathBuf>,

    /// With `--calibration-file`: the ONNX model the import was made from,
    /// for an import that doesn't record one. Checked against the recorded
    /// hash when the import has one.
    pub onnx: Option<PathBuf>,

    /// With `--calibration-file`: libonnxruntime.so, 1.23 or later; see
    /// `calibrate --onnxruntime-lib`.
    pub onnxruntime_lib: Option<PathBuf>,

    /// With `--calibration-file`: onnxruntime's intra-op thread count
    /// (default 1). It changes the ranges; see `calibrate --intra-op-threads`.
    pub calibration_threads: Option<usize>,

    /// With `--calibration-file`: where to write the ranges, and where a
    /// previous run's ranges are reused from (see `--recalibrate`). `compile`
    /// defaults to the output's name with `.ranges.json` for its extension;
    /// `audit` defaults to a temporary file it removes. The module's build
    /// record holds the file's hash, as with `--quantize-ranges`, so a
    /// module built from it again with `--quantize-ranges` is identical.
    pub ranges_out: Option<PathBuf>,

    /// With `--calibration-file`: calibrate even when the ranges file is
    /// already there and matches. Without it, `compile` reuses a ranges file
    /// recording the same model import, options, ONNX model (sha256), inputs
    /// (sha256 of each, in order), onnxruntime version, machine and thread
    /// count, and says why when it recalibrates instead.
    pub recalibrate: bool,
}

/// `--data-type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Fp16,
    Int8,
}

named_enum!(DataType { Fp16 => "fp16", Int8 => "int8" });

/// `calibrate`. The only subcommand that loads onnxruntime;
/// compiling never does.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject), pyo3(from_item_all))]
pub struct CalibrateArgs {
    /// Path to libIREECompiler.so; see `compile --iree-compiler-lib`.
    pub iree_compiler_lib: Option<PathBuf>,

    /// The float model's import (`rocket import` of the `--onnx` model):
    /// the MLIR `compile --quantize-ranges` will quantize.
    pub input: PathBuf,

    /// The ONNX model the import was made from: the prepared model
    /// `rocket prepare --output` writes (batch pinned, onnxruntime's
    /// `quant_pre_process` applied). Its tensors are matched to the import's
    /// by op order, checked by op type, node name and shape.
    pub onnx: PathBuf,

    /// A directory of `.npy` or `.npz` files, read in name order. An `.npy`
    /// holds one input of a single-input model's input shape, or a stack of
    /// them along a leading batch dimension when the model's batch is 1; an
    /// `.npz` (`numpy.savez`, not `savez_compressed`) holds one such array
    /// per model input, by name, and arrays no input names are ignored. The
    /// data types must be the inputs'.
    pub calibration_inputs: PathBuf,

    /// Where to write `ranges.json` for these options.
    pub output: PathBuf,

    /// Calibrate for `compile --quantize-residual-skip`. What is calibrated,
    /// and so the file, depends on the options: use the same ones to compile.
    pub quantize_residual_skip: bool,

    /// Calibrate for `compile --quantize-classifier`.
    pub quantize_classifier: bool,

    /// Calibrate for `compile --quantize-matmul`.
    pub quantize_matmul: bool,

    /// Calibrate for `compile --quantize-exclude=NODE`. Repeatable.
    pub quantize_exclude: Vec<String>,

    // agent-docs/device-placement-design.md, Phase 3.
    /// The `compile --place` rules the ranges are for. With `int8` rules, or
    /// float rules carving sections out of the model, only the nodes the
    /// compile will quantize are calibrated, and the file records the
    /// sections: a compile with other rules refuses it. Repeatable, as in
    /// `compile`.
    pub place: Vec<String>,

    /// The `compile` device flags `--place` resolves against (`compile
    /// --npu`); none means `--npu --cpu`. They decide which rules are legal,
    /// not what is calibrated: an NPU and a CPU build of one section share a
    /// file.
    pub npu: bool,

    /// See `--npu`.
    pub cpu: bool,

    /// See `--npu`.
    pub gpu: bool,

    /// Also write the ranges for another option set from the same run:
    /// `OPTIONS=PATH`, OPTIONS being `none` or a comma list of
    /// `residual-skip`, `classifier` and `exclude:NODE`. The model runs once
    /// over the union of every set's tensors. Repeatable.
    pub also_output: Vec<String>,

    /// libonnxruntime.so, 1.23 or later. Falls back to $ORT_DYLIB_PATH, then
    /// to the dynamic loader's search path. The pip wheel's
    /// `onnxruntime/capi/libonnxruntime.so.<version>` works as is.
    pub onnxruntime_lib: Option<PathBuf>,

    /// onnxruntime's intra-op thread count. It changes the ranges: ORT's
    /// conv kernels split the work by thread, and MobileNetV2 calibrated on
    /// 1, 2, 4 and 8 threads gives four different sets of ranges (up to 9
    /// ulp apart). So the default is 1, which gives the same file on any
    /// machine with the same ORT build and CPU features. 0 is ORT's own
    /// default, one thread per physical core: faster, but the ranges then
    /// depend on the machine.
    pub intra_op_threads: usize,

    /// Also write the augmented ONNX model (the model plus its ReduceMin and
    /// ReduceMax outputs) here, to compare with ORT's own.
    pub save_augmented: Option<PathBuf>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject), pyo3(from_item_all))]
pub struct CompileArgs {
    /// Where to write the .vmfb.
    pub output: PathBuf,

    pub common: CommonArgs,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject), pyo3(from_item_all))]
pub struct AuditArgs {
    pub common: CommonArgs,

    /// Also write the compiled IR, annotated with each candidate's decision,
    /// to this path.
    pub emit_ir: Option<PathBuf>,
}

field_names!(CommonArgs {
    input, report_json, module_name, npu, cpu, gpu, place, no_offload, elementwise,
    batch_matmul, quantize, strict_offload, strict_precision, strict, strict_layout,
    llvmcpu_target_triple, llvmcpu_target_cpu, llvmcpu_target_cpu_features,
    int8_data_tiling, float_data_tiling, iree_compiler_lib, transform_spec,
    rocket_device_name, cpu_device_name, cpu_device_backend, no_pack_weights, iree_flags,
} skip { gpu_section_device });

field_names!(QuantizeArgs {
    quantize_ranges,
    quantize_residual_skip,
    quantize_classifier,
    quantize_per_tensor,
    quantize_matmul,
    no_quantize_matmul,
    quantize_exclude,
    data_type,
    calibration_file,
    onnx,
    onnxruntime_lib,
    calibration_threads,
    ranges_out,
    recalibrate,
});

field_names!(CalibrateArgs {
    iree_compiler_lib,
    input,
    onnx,
    calibration_inputs,
    output,
    quantize_residual_skip,
    quantize_classifier,
    quantize_matmul,
    quantize_exclude,
    place,
    npu,
    cpu,
    gpu,
    also_output,
    onnxruntime_lib,
    intra_op_threads,
    save_augmented,
});

field_names!(CompileArgs { output, common });

field_names!(AuditArgs { common, emit_ir });
