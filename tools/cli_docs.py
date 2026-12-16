#!/usr/bin/env python3
"""Fill docs/cli/*.md with the command-line tools' own --help text.

Each page is hand-written prose with one generated block, between
`<!-- BEGIN GENERATED HELP -->` and `<!-- END GENERATED HELP -->`, holding the
command's `--help` output verbatim. This script rewrites only that block, so
the help on the page is exactly what the installed command prints. Run it
after changing a flag or its help:

    tools/cli_docs.py --bin-dir <venv>/bin          # rewrite the blocks
    tools/cli_docs.py --bin-dir <venv>/bin --check  # exit 1 if a block is stale

`--bin-dir` is a directory holding `rocket`, the command the
`rocket-compiler` wheel installs (a venv with the wheel in it). Without it
`rocket` is looked up on PATH. `--source` runs this checkout's instead: the
package in pip/src under this interpreter, which needs onnx and numpy (the
importer modules import them) but no compiler extension, since `rocket`
defines all of its help in Python. That is what CI checks.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "cli"
BEGIN = "<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->"
END = "<!-- END GENERATED HELP -->"

# page -> (the command, the argv lists whose --help goes on the page, in order)
PAGES = {
    "rocket": (
        "rocket",
        [["--help"], ["compile", "--help"], ["audit", "--help"], ["calibrate", "--help"]],
    ),
    "rocket-import": ("rocket", [["import", "--help"]]),
    "rocket-prepare": ("rocket", [["prepare", "--help"]]),
}

SOURCE = ROOT / "pip" / "src"


def block(name: str, command: list[str], source: bool) -> str:
    out = [BEGIN, ""]
    program, argvs = PAGES[name]
    for argv in argvs:
        # argparse wraps to $COLUMNS; pin it so the pages don't depend on
        # the terminal they were generated from.
        env = {**os.environ, "COLUMNS": "80"}
        if source:
            env.update(PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [*command, *argv], capture_output=True, text=True, env=env
        )
        if result.returncode != 0:
            raise SystemExit(
                f"error: `{program} {' '.join(argv)}` exited {result.returncode}:\n{result.stderr}"
            )
        sub = " ".join(a for a in argv if a != "--help")
        heading = f"`{program} {sub}`" if sub else f"`{program}`"
        out += [f"### {heading}", "", "```text", result.stdout.rstrip(), "```", ""]
    out.append(END)
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bin-dir", type=Path, help="directory holding `rocket`")
    parser.add_argument(
        "--source", action="store_true", help="run this checkout's package, pip/src"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare instead of writing; exit 1 if a page is stale",
    )
    args = parser.parse_args()
    stale = []
    for name in PAGES:
        check_page(name, args, stale)
    if stale:
        print(
            f"stale: {', '.join(stale)} (run tools/cli_docs.py to regenerate)",
            file=sys.stderr,
        )
        sys.exit(1)


def check_page(name: str, args: argparse.Namespace, stale: list[str]) -> None:
    program = PAGES[name][0]
    if args.source:
        command = [sys.executable, "-m", "rocket_compiler"]
    else:
        found = str(args.bin_dir / program) if args.bin_dir else shutil.which(program)
        command = [found] if found else []
        if not command or not Path(command[0]).exists():
            raise SystemExit(
                f"error: {program} not found"
                + (f" in {args.bin_dir}" if args.bin_dir else " on PATH")
            )
    page = DOCS / f"{name}.md"
    text = page.read_text()
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise SystemExit(
            f"error: {page.relative_to(ROOT)} needs exactly one BEGIN and one END marker"
        )
    head, rest = text.split(BEGIN)
    tail = rest.split(END, 1)[1]
    new = head + block(name, command, args.source) + tail
    if args.check:
        if new != text:
            stale.append(str(page.relative_to(ROOT)))
    elif new != text:
        page.write_text(new)
        print(f"updated {page.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
