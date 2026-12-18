"""`rocket`: an ONNX model to a `.vmfb` for the RK3588, in one command.

    rocket compile model.onnx --output model.vmfb

`compile` and `audit` take an `.onnx` model or an `.mlir` import. For an
`.onnx` they import it first (`rocket_compiler.importer.import_onnx`, the
same import `rocket import` writes), into `--work-dir` or a temporary
directory, then compile the import in this process through the `_compiler`
extension module: the rocket-compiler library, which loads the bundled
`libIREECompiler.so`.

Every option is parsed here: the import's own (`--dim`, `--sample`, ...)
and `--work-dir`, and the compiler's (`rocket_compiler.options`), which
reach the extension as a dict per options struct. The extension checks the
dict's keys against the struct's fields, so an option added on one side
only fails the first compile rather than going missing.

`--data-type int8` (or `--quantize-ranges`) on an `.onnx` model prepares it
for quantization as `rocket import --for-int8` does: batch pinned to 1 and
onnxruntime's `quant_pre_process`, which the calibration then runs.

The compiler library can be loaded once per process, so each command
compiles at most once.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import os
import shutil
import signal
import sys
import tempfile
from pathlib import Path

from . import __version__, options

PROG = "rocket"
_PACKAGE = Path(__file__).resolve().parent
_NATIVE = _PACKAGE / "_native"

COMMANDS = {
    "compile": "Compile a model (.onnx or .mlir) to a .vmfb for the board",
    "audit": "Print where each convolution and matmul runs, and why",
    "import": "Import an ONNX model to MLIR, with a reference output",
    "calibrate": "Calibrate an import for int8 as its own step",
    "prepare": "Write calibration inputs for int8 (and the prepared model)",
}

TOP_HELP = f"""\
usage: {PROG} <command> [options]

Compile ONNX models for the Rockchip RK3588 NPU. Convolutions, matmuls and
pooling go to the NPU where it can run them, everything else to the CPU, in
one IREE module.

commands:
{chr(10).join(f"  {name:<11}{text}" for name, text in COMMANDS.items())}

Run `{PROG} <command> --help` for a command's options.

examples:
  # fp16 on the NPU
  {PROG} compile model.onnx --output model.vmfb

  # where did each convolution and matmul go, and why?
  {PROG} audit model.onnx

  # int8, calibrated on .npy samples (`{PROG} prepare` writes them)
  {PROG} compile model.f32.onnx --output model.int8.vmfb \\
      --data-type int8 --calibration-file calib/

  # a model with symbolic dims, keeping the import and reference output
  {PROG} compile model.onnx --output model.vmfb --dim batch_size=1 \\
      --dim height=224 --dim width=224 --work-dir model/
"""


class UsageError(Exception):
    """A command line this module refuses before the compiler sees it."""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        return _main(argv)
    except UsageError as err:
        print(f"{PROG}: error: {err}", file=sys.stderr)
        return 2


def _main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(TOP_HELP, end="")
        return 0 if argv else 2
    if argv[0] == "--version":
        print(f"{PROG} {__version__}")
        return 0
    command, rest = argv[0], argv[1:]
    if command in ("compile", "audit"):
        return compile_or_audit(command, rest)
    if command == "calibrate":
        return calibrate(rest)
    if command == "import":
        from .importer import import_onnx

        import_onnx.main(rest)
        return 0
    if command == "prepare":
        from .importer import quantize_prepare

        quantize_prepare.main(rest)
        return 0
    raise UsageError(f"unknown command {command!r}; one of: {', '.join(COMMANDS)}")


# -- the compiler -------------------------------------------------------------


def native():
    """The `_compiler` extension, pointed at a package directory.

    In a wheel the extension sits beside this file, and `_native/` holds
    `lib/libIREECompiler.so`, `share/rocket/<spec>` and `bin/iree-lld`. A
    source checkout has neither: the extension is the newest
    `target/{release,debug}/lib_compiler.so` cargo built
    (`cargo build -p rocket-compiler-py --release`), and `$ROCKET_PACKAGE_DIR`
    may name a directory laid out like `_native/`, such as an unpacked
    nightly `iree-compile-x86_64` tarball. Without one the compiler takes
    `--iree-compiler-lib` or `$IREE_COMPILER_LIB`, and the checkout's spec.
    """
    compiler = _load_extension()
    package_dir = _NATIVE if _NATIVE.is_dir() else os.environ.get("ROCKET_PACKAGE_DIR")
    if package_dir:
        compiler.set_package_dir(str(package_dir))
    return compiler


def _load_extension():
    try:
        from . import _compiler

        return _compiler
    except ImportError as err:
        missing = err
    built = _source_build()
    if built is None:
        raise UsageError(
            f"the compiler extension is not built ({missing}). In a source checkout, "
            "build it with `cargo build -p rocket-compiler-py --release`"
        )
    name = f"{__package__}._compiler"
    loader = importlib.machinery.ExtensionFileLoader(name, str(built))
    spec = importlib.util.spec_from_file_location(name, built, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    sys.modules[name] = module
    return module


def _source_build() -> Path | None:
    """The newest extension cargo built in the checkout this package is in."""
    root = _PACKAGE.parents[2]
    if not (root / "rocket-compiler-py" / "Cargo.toml").is_file():
        return None
    target = Path(os.environ.get("CARGO_TARGET_DIR") or root / "target")
    built = [target / profile / "lib_compiler.so" for profile in ("release", "debug")]
    built = [path for path in built if path.is_file()]
    return max(built, key=lambda path: path.stat().st_mtime) if built else None


def run_native(function: str, options: dict, **hooks) -> int:
    """Runs the compiler's `function` (`compile`, `audit`, `calibrate`) on
    `options` in this process, passing it `hooks`; returns the exit code."""
    compiler = native()
    _point_at_onnxruntime()
    sys.stdout.flush()
    sys.stderr.flush()
    # The compile runs with the GIL released and does not return to Python
    # until it is done, so Python's KeyboardInterrupt would wait for it.
    # Ctrl-C ends the process instead.
    previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        getattr(compiler, function)(options, **hooks)
    except compiler.CompileError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
    return 0


def _node_table() -> dict:
    """The audit's hook for drawing its node table, or none -- the compiler
    then prints it as plain text -- where tabulate is not installed, as in a
    source checkout's bare interpreter."""
    try:
        from . import node_table
    except ImportError:
        return {}
    return {"nodes": node_table.show}


def _point_at_onnxruntime() -> None:
    """Calibration loads onnxruntime's C library. Unless `$ORT_DYLIB_PATH`
    names one, use the copy in this environment's `onnxruntime` wheel, found
    without importing it. A compile that does not calibrate never loads it."""
    if os.environ.get("ORT_DYLIB_PATH"):
        return
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return
    for location in spec.submodule_search_locations:
        found = sorted((Path(location) / "capi").glob("libonnxruntime.so*"))
        if found:
            os.environ["ORT_DYLIB_PATH"] = str(found[-1])
            return


# -- parsing --------------------------------------------------------------------


def _wants_long_help(argv: list[str]) -> bool:
    """`--help` prints every paragraph of each option's help; `-h` the first."""
    for token in argv:
        if token == "--":
            return False
        if token == "--help":
            return True
    return False


def _join_hyphen_values(argv: list[str]) -> list[str]:
    """`--iree-flag --iree-x=1` as `--iree-flag=--iree-x=1`: the value of an
    IREE flag starts with `-`, which argparse would take for an option."""
    joined: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            return joined + argv[i:]
        if token in options.HYPHEN_VALUES and i + 1 < len(argv):
            joined.append(f"{token}={argv[i + 1]}")
            i += 2
            continue
        joined.append(token)
        i += 1
    return joined


def _parser(command: str, usage: str, description: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog=f"{PROG} {command}",
        usage=usage,
        description=description,
        allow_abbrev=False,
        formatter_class=options.ParagraphHelpFormatter,
    )


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace | int:
    try:
        return parser.parse_args(_join_hyphen_values(argv))
    except SystemExit as exit:
        return int(exit.code or 0)


# -- compile and audit ------------------------------------------------------------


DESCRIPTIONS = {
    "compile": """\
Compile a model to a .vmfb for the board. Convolutions, matmuls and the work
around them go to the NPU where it can run them, and everything else to the
CPU. Float models run on the NPU at fp16 unless `--data-type int8` quantizes
them.""",
    "audit": """\
Print where each convolution and matmul runs, and why. Compiles as `rocket
compile` would, without writing a .vmfb, and prints each candidate's decision
(NPU or CPU, the reason, its tiling), how many NPU dispatches and hardware
jobs it became, and the placement of every ONNX node.""",
}

MODEL_TEXT = """

MODEL is an ONNX model, which is imported first, or an .mlir that `rocket
import` wrote. For an ONNX model, every symbolic dimension needs a --dim;
`--data-type int8` prepares the model for quantization (batch pinned to 1)
and then takes no --dim."""


def _compile_parser(command: str, long: bool) -> argparse.ArgumentParser:
    from .importer import import_onnx

    output = " --output OUTPUT" if command == "compile" else ""
    parser = _parser(
        command,
        f"{PROG} {command} MODEL{output} [options]",
        DESCRIPTIONS[command] + MODEL_TEXT,
    )
    parser.add_argument(
        "model", type=Path, metavar="MODEL", help="the .onnx model, or an .mlir import"
    )
    group = import_onnx.add_import_arguments(
        parser,
        for_int8=False,
        dim_help="settle one symbolic dimension, by its name in the model: pinned "
        "(NAME=224), a range (NAME=128:256), unbounded (NAME=?) or a shape set "
        "(NAME=224,160); `rocket import --help` says more. Repeat it for each one",
    )
    group.title = "import (an .onnx MODEL only)"
    group.add_argument(
        "--work-dir",
        type=Path,
        help="import into this directory and keep it: the .mlir, the reference input "
        "and ONNX Runtime's output on it (as `rocket import --out-dir` writes them). "
        "Default: a temporary directory, removed afterwards, with no reference output",
    )
    if command == "compile":
        options.add_compile_options(parser, long)
    else:
        options.add_audit_options(parser, long)
    return parser


def compile_or_audit(command: str, argv: list[str]) -> int:
    parser = _compile_parser(command, _wants_long_help(argv))
    args = _parse(parser, argv)
    if isinstance(args, int):
        return args

    def run(model: Path) -> int:
        if command == "compile":
            return run_native("compile", options.compile_options(args, str(model)))
        return run_native("audit", options.audit_options(args, str(model)), **_node_table())

    model: Path = args.model
    import_given = [
        name
        for name, given in (
            ("--work-dir", args.work_dir),
            ("--dim", args.dim),
            ("--sample", args.sample),
            ("--input", args.input),
            ("--opset-version", args.opset_version),
            ("--skip-oracle", args.skip_oracle),
        )
        if given
    ]
    if model.suffix == ".mlir":
        if import_given:
            raise UsageError(
                f"{', '.join(import_given)}: an import option, and {model} is already imported"
            )
        return run(model)
    if model.suffix != ".onnx":
        raise UsageError(f"{model}: MODEL must be an .onnx model or an .mlir import")
    if not model.is_file():
        raise UsageError(f"{model}: no such file")

    for_int8 = options.quantizes(args)
    if for_int8 and args.dim:
        raise UsageError(
            "--data-type int8 imports the model prepared for quantization, which pins "
            "every symbolic dimension to 1; it takes no --dim"
        )
    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix=f"rocket-{model.stem}-"))
    try:
        return run(
            import_model(args, work_dir, for_int8=for_int8, oracle=args.work_dir is not None)
        )
    finally:
        if args.work_dir is None:
            shutil.rmtree(work_dir, ignore_errors=True)


def import_model(args: argparse.Namespace, work_dir: Path, *, for_int8: bool, oracle: bool) -> Path:
    """Imports `args.model` into `work_dir`; returns the `.mlir`."""
    from .importer import import_onnx

    request = argparse.Namespace(
        model=args.model,
        out_dir=work_dir,
        dim=args.dim,
        sample=args.sample,
        input=args.input,
        opset_version=args.opset_version,
        skip_oracle=args.skip_oracle or not oracle,
        for_int8=for_int8,
        next_hint=False,
    )
    print(f"importing {args.model} into {work_dir}", flush=True)
    import_onnx.run(request)
    mlir = work_dir / f"{args.model.stem}.mlir"
    if not mlir.is_file():
        raise UsageError(f"the import wrote no {mlir}")
    print(flush=True)
    return mlir


# -- calibrate ----------------------------------------------------------------------


def calibrate(argv: list[str]) -> int:
    parser = _parser(
        "calibrate",
        f"{PROG} calibrate MODEL --onnx ONNX --calibration-inputs DIR --output RANGES [options]",
        """\
Calibrate a float import for int8 as its own step: run the ONNX model it was
imported from with onnxruntime over the calibration inputs, and write the
range of every tensor int8 quantization needs, as a ranges.json for `rocket
compile --quantize-ranges`. `rocket compile --data-type int8
--calibration-file` does the same inside the compile, which is the usual way;
`rocket prepare` writes the inputs either way.""",
    )
    parser.add_argument("model", type=Path, metavar="MODEL", help="the float model's .mlir import")
    options.add_calibrate_options(parser, _wants_long_help(argv))
    args = _parse(parser, argv)
    if isinstance(args, int):
        return args
    return run_native("calibrate", options.calibrate_options(args, str(args.model)))


if __name__ == "__main__":
    sys.exit(main())
