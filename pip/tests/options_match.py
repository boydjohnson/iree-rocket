#!/usr/bin/env python3
"""The options `rocket` builds are the ones the compiler takes.

`rocket_compiler.options` defines every compiler option in Python, and the
extension module checks each options dict's keys against the Rust structs'
fields (`FIELDS`) when it compiles. This runs that comparison with no
compiler library: it parses each command's default command line, builds the
dicts as `rocket` would, and compares their keys, level by level, with
`_compiler.fields()`.

    cargo build -p rocket-compiler-py
    python3 pip/tests/options_match.py [path/to/lib_compiler.so]

The extension defaults to the newest target/{release,debug}/lib_compiler.so,
as tools/rocket picks it. Exit status 0 means every struct matched.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip" / "src"))

from rocket_compiler import cli, options  # noqa: E402


def keys(fields: dict[str, list[str]], name: str, given: dict, problems: list[str]) -> None:
    want, have = set(fields[name]), set(given)
    if want != have:
        problems.append(
            f"{name}: rocket sends {sorted(have - want)} the compiler lacks, "
            f"and lacks {sorted(want - have)}"
        )


def main() -> int:
    if len(sys.argv) > 1:
        import importlib.machinery
        import importlib.util

        name = "rocket_compiler._compiler"
        loader = importlib.machinery.ExtensionFileLoader(name, sys.argv[1])
        spec = importlib.util.spec_from_file_location(name, sys.argv[1], loader=loader)
        compiler = importlib.util.module_from_spec(spec)
        loader.exec_module(compiler)
    else:
        compiler = cli._load_extension()
    fields = compiler.fields()
    problems: list[str] = []

    compile_args = cli._compile_parser("compile", False).parse_args(["m.mlir", "--output", "m.vmfb"])
    built = options.compile_options(compile_args, "m.mlir")
    keys(fields, "compile", built, problems)
    keys(fields, "common", built["common"], problems)
    keys(fields, "quantize", built["common"]["quantize"], problems)

    audit_args = cli._compile_parser("audit", False).parse_args(["m.mlir"])
    built = options.audit_options(audit_args, "m.mlir")
    keys(fields, "audit", built, problems)
    keys(fields, "common", built["common"], problems)

    import argparse

    parser = argparse.ArgumentParser()
    options.add_calibrate_options(parser, False)
    calibrate_args = parser.parse_args(
        ["--onnx", "m.onnx", "--calibration-inputs", "c", "--output", "r.json"]
    )
    keys(fields, "calibrate", options.calibrate_options(calibrate_args, "m.mlir"), problems)

    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print(f"ok: {', '.join(f'{k} ({len(v)})' for k, v in fields.items())}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
