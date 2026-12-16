"""The compiler's options: every option of `rocket compile`, `audit` and
`calibrate` that is not about the ONNX import, and its help.

Each `Opt` names the field it sets in the options the compiler takes
(`rocket-compiler/src/options.rs`): `("common", "quantize", "data_type")` is
`CompileArgs.common.quantize.data_type`. `compile_options`,
`audit_options` and `calibrate_options` turn a parsed namespace into those
nested dicts, and the extension module checks their keys against the Rust
structs' `FIELDS` before it compiles, so a field missing on either side is
an error, not a default.

`-h` prints each option's first paragraph; `--help` adds the rest
(`more`). Validation that needs more than one option (`--quantize-matmul`
with `--no-quantize-matmul`, `--calibration-file` without `--data-type
int8`) is the compiler's, so it holds for every front end.
"""

from __future__ import annotations

import argparse
import re
import textwrap
from dataclasses import dataclass

VALUE = "value"  # one value: --output OUT
FLAG = "flag"  # no value: --npu
APPEND = "append"  # one value, repeatable: --place RULE --place RULE
MANY = "many"  # values up to the next option, repeatable: --calibration-file a.npy b.npy


@dataclass(frozen=True)
class Opt:
    flag: str
    field: tuple[str, ...]
    heading: str | None = None
    kind: str = VALUE
    type: type = str
    choices: tuple[str, ...] | None = None
    default: object = None
    metavar: str | None = None
    required: bool = False
    help: str = ""
    more: str | None = None

    @property
    def dest(self) -> str:
        return "_".join(self.field)

    def add_to(self, group, long: bool) -> None:
        text = self.help
        if long and self.more:
            text = f"{self.help}.\n\n{self.more}"
        kwargs: dict = {"dest": self.dest, "help": _escape(text)}
        if self.kind == FLAG:
            group.add_argument(self.flag, action="store_true", **kwargs)
            return
        metavar = self.metavar or self.field[-1].upper()
        kwargs.update(type=self.type, metavar=metavar)
        if self.choices:
            kwargs.update(choices=self.choices, metavar=metavar)
        if self.kind == VALUE:
            group.add_argument(self.flag, default=self.default, required=self.required, **kwargs)
        elif self.kind == APPEND:
            group.add_argument(self.flag, action="append", default=[], **kwargs)
        else:
            group.add_argument(self.flag, action="extend", nargs="+", default=[], **kwargs)

    def value(self, namespace: argparse.Namespace):
        return getattr(namespace, self.dest)


def _escape(text: str) -> str:
    return text.replace("%", "%%")


class ParagraphHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Wraps each paragraph of an option's help on its own, keeping the blank
    lines between them; argparse's default joins them into one."""

    def _split_lines(self, text: str, width: int) -> list[str]:
        lines: list[str] = []
        for i, paragraph in enumerate(re.split(r"\n\s*\n", text)):
            if i:
                lines.append("")
            wrapped = textwrap.wrap(" ".join(paragraph.split()), width, break_on_hyphens=False)
            lines += wrapped or [""]
        return lines


# -- the options, generated from the compiler's clap definitions when clap
# -- went away (2026-12-16); edit them here now.

COMMON = [
    Opt(
        "--report-json",
        ("common", "report_json"),
        help=(
            "Also write the placement audit as JSON to this path: one record per "
            "candidate with its location, kind, shape, precision, decision, "
            "reason code and message, tile summary and limit class, plus the "
            "dispatch-site and hardware-job counts and the reconciliation between "
            "them"
        ),
    ),
    Opt(
        "--module-name",
        ("common", "module_name"),
        default="module",
        help=(
            "Name of the compiled module: the `module` in `module.main_graph`, "
            "which is how a program calls the model"
        ),
    ),
    Opt(
        "--npu",
        ("common", "npu"),
        heading="Devices and placement",
        kind=FLAG,
        help=(
            "Put the NPU in the device set. The device set is exactly the "
            "`--npu`/`--cpu`/`--gpu` flags given, and a module never references a "
            "device outside it. With none of them the set is `--npu --cpu`, which "
            "is the default compile. Unplaced work the NPU does not claim goes to "
            "the CPU, which is the fallback device"
        ),
        more=(
            "The sets one module can hold: `--npu --cpu`; `--cpu` (the same as "
            "`--no-offload`); `--gpu` (everything on the Mali through Vulkan; the "
            "same as `--no-offload --cpu-device-backend=vulkan "
            "--cpu-device-name=gpu_device "
            "--iree-flag=--iree-vulkan-target=valhall3`, and it needs a compiler "
            "built with `vulkan-spirv`); and `--npu` alone, which compiles only "
            "if the NPU claims every dispatch and otherwise fails naming each "
            'ONNX node left over. That makes it the way to ask "what does not run '
            'on the NPU?". `--npu --gpu` puts what the NPU does not claim on the '
            "GPU. `--gpu --cpu` runs on the CPU except what `--place 'gpu ...'` "
            "rules put on the GPU; run it with the GPU as the lead device "
            "(`--device=vulkan://... --device=local-task`). `--npu --gpu --cpu` "
            "is the default plus GPU sections; run it with `--device=vulkan://... "
            "--device=rocket --device=local-task`."
        ),
    ),
    Opt(
        "--cpu",
        ("common", "cpu"),
        heading="Devices and placement",
        kind=FLAG,
        help="Put the CPU in the device set; see `--npu`",
    ),
    Opt(
        "--gpu",
        ("common", "gpu"),
        heading="Devices and placement",
        kind=FLAG,
        help=("Put the GPU (the Mali-G610, through Vulkan) in the device set; see `--npu`"),
    ),
    Opt(
        "--place",
        ("common", "place"),
        heading="Devices and placement",
        kind=APPEND,
        metavar="RULE|FILE",
        help=(
            "A placement rule, or a file of them (one per line, `#` comments). "
            "Repeatable; rules apply in order and the last one matching a node "
            "wins"
        ),
        more=(
            "A rule is `DEVICE [NUMERICS] SELECTOR`: DEVICE is `npu`, `cpu` or "
            "`gpu` and must be in the device set; NUMERICS is `fp16`, `int8` or "
            "`f32` (npu: fp16 or int8; cpu: f32 or int8; gpu: f32). On a QDQ "
            "model, float numerics run the section in float: the Q/DQ pairs "
            "inside it are removed and its nodes are not folded into int8. `int8` "
            "on a QDQ section keeps it int8; on a float section it quantizes the "
            "section with `--quantize-ranges`, a file `calibrate` wrote for the "
            "same rules (only the `int8` rules' nodes are quantized; without "
            "`int8` rules, float rules carve their nodes out of a whole-model "
            "`--quantize-ranges`). SELECTOR is `nodes: GLOB...` over ONNX node "
            "names (`*` crosses `/`), `op: TYPE...` over ONNX op types, or "
            "`between: START[, ...] -> END[, ...]` over ONNX tensor names: every "
            "node on a path from a start tensor to an end tensor. A rule that "
            "matches no node is an error. A value with whitespace in it is a "
            "rule; anything else is read as a file.\n\n"
            "Needs a module imported with `rocket import`, which keeps node names "
            "(and records the tensor names `between:` needs).\n\n"
            "A rule is a hard constraint. The spec's matchers decline every op "
            "whose node a rule put off the NPU, and after placement the compile "
            "fails, naming the node and the reason, if a rule did not hold: a "
            "node placed on the NPU that no Rocket matcher claimed (with the "
            "planner's reason, for a convolution or matmul), one placed on the "
            "CPU that the NPU claimed, a dispatch that fuses nodes from two "
            "devices, or an epilogue (a ReLU, a quantize) placed apart from the "
            "op it was fused into. `audit` prints the rule behind every node, "
            "where each one ran, and the tensors that cross between devices with "
            "their sizes."
        ),
    ),
    Opt(
        "--no-offload",
        ("common", "no_offload"),
        heading="Devices and placement",
        kind=FLAG,
        help=(
            "Build the CPU-only baseline; the same as `--cpu`. Everything runs on "
            "the CPU, through the same pipeline as an NPU build, and a module "
            "that would still reach the NPU is refused rather than written"
        ),
        more=(
            "Compare an NPU build against this, not against plain `iree-compile`: "
            "that skips this pipeline's channels-last conversion, which alone "
            "makes it several times slower."
        ),
    ),
    Opt(
        "--elementwise",
        ("common", "elementwise"),
        heading="Devices and placement",
        kind=FLAG,
        help=(
            "Also offload element-wise ops (adds, multiplies, activations) on "
            "their own. Off by default because each costs more as an NPU dispatch "
            "than it saves on most models: compare against `--no-offload` to see "
            "whether it helps yours"
        ),
    ),
    Opt(
        "--batch-matmul",
        ("common", "batch_matmul"),
        heading="Devices and placement",
        kind=FLAG,
        help=(
            "Split each batched matmul (an attention core's) into one matmul per "
            "batch element, so the NPU can run them. Off by default for the "
            "reason `--elementwise` is: it multiplies the dispatch count"
        ),
    ),
    Opt(
        "--quantize-ranges",
        ("common", "quantize", "quantize_ranges"),
        heading="int8 quantization",
        metavar="RANGES",
        help=(
            "Quantize this float model to int8 with the calibrated ranges in this "
            "`ranges.json`: uint8 asymmetric activations, int8 symmetric "
            "per-channel weights, int32 biases, Relu and Clip(0, 6) folded into "
            "the convolution in front of them. The file is tied to one import of "
            "one model and one set of these options, and the compile is refused "
            "when they do not match. `calibrate` writes it, with the same "
            "options. The file's hash is recorded in the module's build record. A "
            "shape set is quantized body by body from the one file, made for one "
            "of its shapes"
        ),
    ),
    Opt(
        "--quantize-residual-skip",
        ("common", "quantize", "quantize_residual_skip"),
        heading="int8 quantization",
        kind=FLAG,
        help=(
            "With `--quantize-ranges`: read each residual Add's float skip "
            "operand back through its int8 quantization, so the NPU's int8 add "
            "can run it. Lossy, and a model change"
        ),
    ),
    Opt(
        "--quantize-classifier",
        ("common", "quantize", "quantize_classifier"),
        heading="int8 quantization",
        kind=FLAG,
        help=(
            "With `--quantize-ranges`: quantize the classifier tail too -- the "
            "residual Add whose ReLU only the global pool reads, the pool, the "
            "Flatten, and the Gemm as a per-tensor QLinearMatMul plus a float "
            "bias Add. Lossy, and a model change"
        ),
    ),
    Opt(
        "--quantize-per-tensor",
        ("common", "quantize", "quantize_per_tensor"),
        heading="int8 quantization",
        kind=FLAG,
        help=(
            "With `--quantize-ranges`: one int8 weight scale per convolution "
            "instead of one per output channel. Costs accuracy (2 to 5 points of "
            "ImageNet top-1 on the models we measured); the same ranges file "
            "serves both"
        ),
    ),
    Opt(
        "--quantize-matmul",
        ("common", "quantize", "quantize_matmul"),
        heading="int8 quantization",
        kind=FLAG,
        help=(
            "With `--quantize-ranges` or `--calibration-file`: also quantize "
            "MatMul and Gemm the way ONNX Runtime's `quantize_static` does for a "
            "transformer (QDQ, int8 activations and weights, per-channel weights, "
            "op types MatMul and Gemm): an int8 Q/DQ pair on every activation "
            "input and output, a constant weight per channel, a Gemm bias int32. "
            "Convolutions keep uint8. Changes what is calibrated, so `calibrate` "
            "takes it too"
        ),
        more=(
            "With `--data-type int8` it is on by default when the model has a "
            "MatMul or more than one Gemm (a transformer, or a CNN with MLP "
            "blocks such as ConvNeXt; not a CNN whose one Gemm is its "
            "classifier), and with `--quantize-ranges` it follows what the ranges "
            "file was calibrated for. `--no-quantize-matmul` turns it off."
        ),
    ),
    Opt(
        "--no-quantize-matmul",
        ("common", "quantize", "no_quantize_matmul"),
        heading="int8 quantization",
        kind=FLAG,
        help=(
            "Leave MatMul and Gemm float under `--data-type int8`, where "
            "`--quantize-matmul` would otherwise be on by default"
        ),
    ),
    Opt(
        "--quantize-exclude",
        ("common", "quantize", "quantize_exclude"),
        heading="int8 quantization",
        kind=APPEND,
        metavar="NODE",
        help=(
            "With `--quantize-ranges`: leave this node float. `Op:ordinal` "
            "(`Conv:0` is the first Conv in the model) or the ONNX node name a "
            "`rocket import` import keeps. Repeatable"
        ),
    ),
    Opt(
        "--data-type",
        ("common", "quantize", "data_type"),
        heading="int8 quantization",
        choices=("fp16", "int8"),
        metavar="TYPE",
        help=(
            "The precision a float import runs at. `fp16` is what a float import "
            "gets without this flag: each convolution and matmul the NPU runs is "
            "demoted to fp16. `int8` quantizes the model, from ranges "
            "`--calibration-file` calibrates in this run or from "
            "`--quantize-ranges`. `--quantize-ranges` alone still implies `int8`. "
            "A model quantized before import (QDQ or QOperator) runs at int8 "
            "without this flag"
        ),
    ),
    Opt(
        "--calibration-file",
        ("common", "quantize", "calibration_file"),
        heading="int8 quantization",
        kind=MANY,
        metavar="FILE",
        help=(
            "With `--data-type int8`: calibrate here instead of with "
            "`rocket calibrate`. Each FILE is a `.npy` holding one input "
            "of the model's input shape or a stack of them along a leading batch "
            "dimension, an `.npz` (`numpy.savez`) holding one such array per "
            "model input by name (required for a model with several inputs, a "
            "transformer's `input_ids` and `attention_mask`), or a directory of "
            "them read in name order; files are read in the order given. `rocket "
            "prepare` writes them. onnxruntime runs the ONNX model the import was "
            "made from (which `rocket import` records in the MLIR, or `--onnx`), "
            "with the same `--quantize-*` and `--place` options as this compile, "
            "so the two cannot disagree. Loads onnxruntime; nothing else in "
            "`compile` does"
        ),
    ),
    Opt(
        "--onnx",
        ("common", "quantize", "onnx"),
        heading="int8 quantization",
        help=(
            "With `--calibration-file`: the ONNX model the import was made from, "
            "for an import that doesn't record one. Checked against the recorded "
            "hash when the import has one"
        ),
    ),
    Opt(
        "--onnxruntime-lib",
        ("common", "quantize", "onnxruntime_lib"),
        heading="int8 quantization",
        metavar="LIB",
        help=(
            "With `--calibration-file`: libonnxruntime.so, 1.23 or later; see "
            "`calibrate --onnxruntime-lib`"
        ),
    ),
    Opt(
        "--calibration-threads",
        ("common", "quantize", "calibration_threads"),
        heading="int8 quantization",
        type=int,
        metavar="N",
        help=(
            "With `--calibration-file`: onnxruntime's intra-op thread count "
            "(default 1). It changes the ranges; see `calibrate "
            "--intra-op-threads`"
        ),
    ),
    Opt(
        "--ranges-out",
        ("common", "quantize", "ranges_out"),
        heading="int8 quantization",
        metavar="PATH",
        help=(
            "With `--calibration-file`: where to write the ranges, and where a "
            "previous run's ranges are reused from (see `--recalibrate`). "
            "`compile` defaults to the output's name with `.ranges.json` for its "
            "extension; `audit` defaults to a temporary file it removes. The "
            "module's build record holds the file's hash, as with "
            "`--quantize-ranges`, so a module built from it again with "
            "`--quantize-ranges` is identical"
        ),
    ),
    Opt(
        "--recalibrate",
        ("common", "quantize", "recalibrate"),
        heading="int8 quantization",
        kind=FLAG,
        help=(
            "With `--calibration-file`: calibrate even when the ranges file is "
            "already there and matches. Without it, `compile` reuses a ranges "
            "file recording the same model import, options, ONNX model (sha256), "
            "inputs (sha256 of each, in order), onnxruntime version, machine and "
            "thread count, and says why when it recalibrates instead"
        ),
    ),
    Opt(
        "--strict-offload",
        ("common", "strict_offload"),
        heading="Checks",
        kind=FLAG,
        help=(
            "Fail the compile if any convolution or matmul candidate did not "
            "reach the NPU, instead of letting it fall back to the CPU"
        ),
        more=(
            'Scope, which is narrower than "everything ran on the NPU". It fails '
            "on a candidate the shared planner refused, one the admission "
            "envelope has no evidence for, one whose form the Rocket lowering "
            "cannot express, an accepted candidate with no Rocket dispatch site "
            "to account for it, and any CPU dispatch whose export name says it is "
            "running a convolution or a matmul. It cannot see an operation IREE "
            "fused into a larger element-wise dispatch, which leaves no named "
            'evidence in the module -- so a pass means "nothing observably left '
            'on the CPU", not a proof.\n\n'
            "Pointless with `--no-offload`, which exists to put everything on the "
            "CPU; the two together are rejected rather than made to contradict "
            "each other."
        ),
    ),
    Opt(
        "--strict-precision",
        ("common", "strict_precision"),
        heading="Checks",
        kind=FLAG,
        help=(
            "Fail unless every convolution and matmul candidate the model asks to "
            "run at int8 is planned at an int8 rung. The model asks where a QDQ "
            "graph feeds the candidate a `DequantizeLinear` (a model quantized "
            "elsewhere, QOperator included), and wherever `--quantize-ranges` "
            "quantized it. Without the flag, the audit lists each such downgrade "
            "(`Precision: ...`) and the build goes on at fp16 or f32"
        ),
    ),
    Opt(
        "--strict",
        ("common", "strict"),
        heading="Checks",
        kind=FLAG,
        help=(
            "Fail the compile unless every ONNX node runs on its first-choice "
            "device: the one its `--place` rule names, or, for a node no rule "
            "places, the NPU when the NPU is in the device set. The default "
            "policy falls back to the CPU quietly; with `--strict` nothing does, "
            "so a node meant for the CPU needs a rule that says so (`cpu op: "
            "Softmax`)"
        ),
        more=(
            "The failure lists every node that fell back, with the planner's "
            "reason for a convolution or matmul, and a count by op type. "
            "Shape-only ops (Reshape, Flatten, ...) run nowhere and are exempt; a "
            "node that has no dispatch of its own counts on the device it was "
            "folded into.\n\n"
            "This widens `--strict-offload` (convolution and matmul candidates "
            "only) to every node. It reads node names, so it needs a module "
            "imported with `rocket import`. A device set without the NPU "
            "(`--cpu`, `--gpu`) passes trivially."
        ),
    ),
    Opt(
        "--strict-layout",
        ("common", "strict_layout"),
        heading="Checks",
        kind=FLAG,
        help=(
            "Fail the compile if the output of one NPU op has to be repacked "
            "before the next NPU op can read it, because the two disagree on the "
            "NPU's memory layout. The audit names each such edge and why"
        ),
    ),
    Opt(
        "--llvmcpu-target-triple",
        ("common", "llvmcpu_target_triple"),
        heading="CPU code generation",
        default="aarch64-linux-gnu",
        help=(
            "LLVM target triple for the CPU half of the compile. Defaults to the "
            "board's, `aarch64-linux-gnu`, wherever the compiler runs. `host` "
            "asks for IREE's own host-triple default instead, for a module meant "
            "to run where it was built. Recorded in the module"
        ),
    ),
    Opt(
        "--llvmcpu-target-cpu",
        ("common", "llvmcpu_target_cpu"),
        heading="CPU code generation",
        default="generic",
        help=(
            "LLVM CPU name for the CPU half (`--iree-llvmcpu-target-cpu`). "
            "`generic` is the board default. `cortex-a76` changes every model's "
            "CPU code (and fp16 rounding, through `+fullfp16`) and measured "
            "between 5% faster and 5% slower across the models we tested; the one "
            "feature int8 needs comes from `--llvmcpu-target-cpu-features`"
        ),
    ),
    Opt(
        "--llvmcpu-target-cpu-features",
        ("common", "llvmcpu_target_cpu_features"),
        heading="CPU code generation",
        default="auto",
        help=(
            "LLVM features added to the CPU's own "
            "(`--iree-llvmcpu-target-cpu-features`). `auto`, the default, is "
            "`+dotprod` on an aarch64 triple and nothing on any other; an empty "
            "value adds nothing. The RK3588's A76 and A55 cores both have "
            "`+dotprod`, and it is what lets `--int8-data-tiling` pick the `sdot` "
            "tile. Recorded in the build record"
        ),
    ),
    Opt(
        "--int8-data-tiling",
        ("common", "int8_data_tiling"),
        heading="CPU code generation",
        choices=("auto", "attention", "all", "off"),
        default="auto",
        help=(
            "Which int8 CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. "
            "`auto`, the default, is `attention` on an aarch64 triple and `off` "
            "otherwise. `attention` is the integer matmuls with a batch dimension "
            "(QDQ BERT's `Q·Kᵀ` and `P·V`: 77.8 -> 64.6 ms, bit-identical); `all` "
            "adds the weight-bearing integer matmuls, which a `--no-offload` QDQ "
            "BERT runs 9.5x faster but ResNet50 int8's `--no-offload` arm fails "
            "to compile; `off` is IREE's default. Recorded in the build record"
        ),
    ),
    Opt(
        "--float-data-tiling",
        ("common", "float_data_tiling"),
        heading="CPU code generation",
        choices=("auto", "matmul", "off"),
        default="auto",
        help=(
            "Which float CPU matmuls IREE data-tiles onto its `mmt4d` ukernel. "
            "`auto`, the default, is `matmul` on an aarch64 triple and `off` "
            "otherwise. `matmul` is the float matmuls without a batch dimension: "
            "the weight-bearing projections and matvecs. An fp16 matvec runs "
            "about 10x faster (Gemma 4 E2B's decode step: 2.8 s -> 204 ms on "
            "`--no-offload`), while attention's batch matmuls keep IREE's default "
            "path. It also lifts two llvm-cpu limits that a data-tiled projection "
            "with a fused epilogue can exceed (the stack to 64 KiB, and the "
            "large-vector check). `off` is IREE's default. Recorded in the build "
            "record"
        ),
    ),
    Opt(
        "--iree-compiler-lib",
        ("common", "iree_compiler_lib"),
        heading="Advanced",
        help=(
            "Path to libIREECompiler.so. Falls back to $IREE_COMPILER_LIB, then "
            "to the copy installed with this executable. Only for a compiler "
            "library built separately"
        ),
    ),
    Opt(
        "--transform-spec",
        ("common", "transform_spec"),
        heading="Advanced",
        help=(
            "The transform spec that decides what the NPU claims. Defaults to the "
            "one installed with this executable; only for an edited spec"
        ),
    ),
    Opt(
        "--rocket-device-name",
        ("common", "rocket_device_name"),
        heading="Advanced",
        default="rocket_device",
        help=(
            "Name of the module's NPU device global. Only matters to a program "
            "that looks the device up by name"
        ),
    ),
    Opt(
        "--cpu-device-name",
        ("common", "cpu_device_name"),
        heading="Advanced",
        default="cpu_device",
        help=(
            "Name of the module's CPU (or, with `--cpu-device-backend vulkan`, GPU) device global"
        ),
    ),
    Opt(
        "--cpu-device-backend",
        ("common", "cpu_device_backend"),
        heading="Advanced",
        default="local",
        help=(
            "The IREE backend for the work the NPU does not claim. `local` (the "
            "default) is the CPU. `vulkan` puts it on the Mali GPU instead, and "
            "needs `--iree-flag=--iree-vulkan-target=valhall3` and a compiler "
            "built with IREE's `vulkan-spirv` target, which the wheel's is not; "
            "rename the device with `--cpu-device-name` too. Prefer `--gpu`"
        ),
    ),
    Opt(
        "--no-pack-weights",
        ("common", "no_pack_weights"),
        heading="Advanced",
        kind=FLAG,
        help=(
            "Leave constant weights unpacked, for the runtime to pack on first "
            "use instead of at compile time. Slower; for measuring the runtime "
            "packer, not for shipping"
        ),
    ),
    Opt(
        "--iree-flag",
        ("common", "iree_flags"),
        heading="Advanced",
        kind=APPEND,
        help=(
            "An extra IREE compiler flag, passed through verbatim after the ones "
            "this CLI sets, so it wins where they overlap. Repeatable. For "
            "diagnostic builds the CLI has no option for, e.g. a CPU profile: "
            "`--iree-flag=--iree-llvmcpu-link-embedded=false "
            "--iree-flag=--iree-llvmcpu-debug-symbols=true` makes every CPU "
            "dispatch a system shared library that `perf` can name (run it with "
            "`IREE_PRESERVE_DYLIB_TEMP_FILES=1`)"
        ),
    ),
]

OUTPUT = Opt(
    "--output",
    ("output",),
    required=True,
    help="Where to write the .vmfb",
)

EMIT_IR = Opt(
    "--emit-ir",
    ("emit_ir",),
    help=("Also write the compiled IR, annotated with each candidate's decision, to this path"),
)

CALIBRATE = [
    Opt(
        "--iree-compiler-lib",
        ("iree_compiler_lib",),
        help="Path to libIREECompiler.so; see `compile --iree-compiler-lib`",
    ),
    Opt(
        "--onnx",
        ("onnx",),
        required=True,
        help=(
            "The ONNX model the import was made from: the prepared model `rocket "
            "prepare --output` writes (batch pinned, onnxruntime's "
            "`quant_pre_process` applied). Its tensors are matched to the "
            "import's by op order, checked by op type, node name and shape"
        ),
    ),
    Opt(
        "--calibration-inputs",
        ("calibration_inputs",),
        required=True,
        metavar="DIR",
        help=(
            "A directory of `.npy` or `.npz` files, read in name order. An `.npy` "
            "holds one input of a single-input model's input shape, or a stack of "
            "them along a leading batch dimension when the model's batch is 1; an "
            "`.npz` (`numpy.savez`, not `savez_compressed`) holds one such array "
            "per model input, by name, and arrays no input names are ignored. The "
            "data types must be the inputs'"
        ),
    ),
    Opt(
        "--output",
        ("output",),
        required=True,
        help="Where to write `ranges.json` for these options",
    ),
    Opt(
        "--quantize-residual-skip",
        ("quantize_residual_skip",),
        heading="Options the compile will use",
        kind=FLAG,
        help=(
            "Calibrate for `compile --quantize-residual-skip`. What is "
            "calibrated, and so the file, depends on the options: use the same "
            "ones to compile"
        ),
    ),
    Opt(
        "--quantize-classifier",
        ("quantize_classifier",),
        heading="Options the compile will use",
        kind=FLAG,
        help="Calibrate for `compile --quantize-classifier`",
    ),
    Opt(
        "--quantize-matmul",
        ("quantize_matmul",),
        heading="Options the compile will use",
        kind=FLAG,
        help="Calibrate for `compile --quantize-matmul`",
    ),
    Opt(
        "--quantize-exclude",
        ("quantize_exclude",),
        heading="Options the compile will use",
        kind=APPEND,
        metavar="NODE",
        help="Calibrate for `compile --quantize-exclude=NODE`. Repeatable",
    ),
    Opt(
        "--place",
        ("place",),
        heading="Options the compile will use",
        kind=APPEND,
        metavar="RULE|FILE",
        help=(
            "The `compile --place` rules the ranges are for. With `int8` rules, "
            "or float rules carving sections out of the model, only the nodes the "
            "compile will quantize are calibrated, and the file records the "
            "sections: a compile with other rules refuses it. Repeatable, as in "
            "`compile`"
        ),
    ),
    Opt(
        "--npu",
        ("npu",),
        heading="Options the compile will use",
        kind=FLAG,
        help=(
            "The `compile` device flags `--place` resolves against (`compile "
            "--npu`); none means `--npu --cpu`. They decide which rules are "
            "legal, not what is calibrated: an NPU and a CPU build of one section "
            "share a file"
        ),
    ),
    Opt(
        "--cpu",
        ("cpu",),
        heading="Options the compile will use",
        kind=FLAG,
        help="See `--npu`",
    ),
    Opt(
        "--gpu",
        ("gpu",),
        heading="Options the compile will use",
        kind=FLAG,
        help="See `--npu`",
    ),
    Opt(
        "--also-output",
        ("also_output",),
        heading="Options the compile will use",
        kind=APPEND,
        metavar="OPTIONS=PATH",
        help=(
            "Also write the ranges for another option set from the same run: "
            "`OPTIONS=PATH`, OPTIONS being `none` or a comma list of "
            "`residual-skip`, `classifier` and `exclude:NODE`. The model runs "
            "once over the union of every set's tensors. Repeatable"
        ),
    ),
    Opt(
        "--onnxruntime-lib",
        ("onnxruntime_lib",),
        heading="onnxruntime",
        metavar="LIB",
        help=(
            "libonnxruntime.so, 1.23 or later. Falls back to $ORT_DYLIB_PATH, "
            "then to the dynamic loader's search path. The pip wheel's "
            "`onnxruntime/capi/libonnxruntime.so.<version>` works as is"
        ),
    ),
    Opt(
        "--intra-op-threads",
        ("intra_op_threads",),
        heading="onnxruntime",
        type=int,
        default=1,
        help=(
            "onnxruntime's intra-op thread count. It changes the ranges: ORT's "
            "conv kernels split the work by thread, and MobileNetV2 calibrated on "
            "1, 2, 4 and 8 threads gives four different sets of ranges (up to 9 "
            "ulp apart). So the default is 1, which gives the same file on any "
            "machine with the same ORT build and CPU features. 0 is ORT's own "
            "default, one thread per physical core: faster, but the ranges then "
            "depend on the machine"
        ),
    ),
    Opt(
        "--save-augmented",
        ("save_augmented",),
        heading="onnxruntime",
        metavar="PATH",
        help=(
            "Also write the augmented ONNX model (the model plus its ReduceMin "
            "and ReduceMax outputs) here, to compare with ORT's own"
        ),
    ),
]


# Options whose value may start with `-`: `--iree-flag --iree-x=1`.
HYPHEN_VALUES = ("--iree-flag",)

GROUPS = {
    None: "compiler",
    "Devices and placement": "devices and placement",
    "int8 quantization": "int8 quantization",
    "Checks": "checks that fail the compile",
    "CPU code generation": "CPU code generation",
    "Advanced": "advanced",
    "Options the compile will use": "options the compile will use",
    "onnxruntime": "onnxruntime",
}


def _add(parser: argparse.ArgumentParser, opts: list[Opt], long: bool) -> None:
    groups: dict[str | None, argparse._ArgumentGroup] = {}
    for opt in opts:
        if opt.heading not in groups:
            groups[opt.heading] = parser.add_argument_group(GROUPS[opt.heading])
        opt.add_to(groups[opt.heading], long)


def add_compile_options(parser: argparse.ArgumentParser, long: bool) -> None:
    _add(parser, [OUTPUT, *COMMON], long)


def add_audit_options(parser: argparse.ArgumentParser, long: bool) -> None:
    _add(parser, [EMIT_IR, *COMMON], long)


def add_calibrate_options(parser: argparse.ArgumentParser, long: bool) -> None:
    _add(parser, CALIBRATE, long)


def _nest(opts: list[Opt], namespace: argparse.Namespace, top: dict) -> dict:
    for opt in opts:
        node = top
        for key in opt.field[:-1]:
            node = node.setdefault(key, {})
        node[opt.field[-1]] = opt.value(namespace)
    return top


def compile_options(namespace: argparse.Namespace, model: str) -> dict:
    """`CompileArgs` as the extension module takes it, compiling `model`."""
    options = _nest([OUTPUT, *COMMON], namespace, {})
    options["common"]["input"] = model
    return options


def audit_options(namespace: argparse.Namespace, model: str) -> dict:
    """`AuditArgs`, auditing `model`."""
    options = _nest([EMIT_IR, *COMMON], namespace, {})
    options["common"]["input"] = model
    return options


def calibrate_options(namespace: argparse.Namespace, model: str) -> dict:
    """`CalibrateArgs`, calibrating the import `model`."""
    options = _nest(CALIBRATE, namespace, {})
    options["input"] = model
    return options


def quantizes(namespace: argparse.Namespace) -> bool:
    """Whether a compile quantizes a float model, which needs the model
    imported prepared for it (`rocket import --for-int8`)."""
    return namespace.common_quantize_data_type == "int8" or bool(
        namespace.common_quantize_quantize_ranges
    )
