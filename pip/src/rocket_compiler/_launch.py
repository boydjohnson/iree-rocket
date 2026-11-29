"""The console scripts: each replaces this process with the packaged program.

`rocket-compiler` execs the bundled binary, which finds
`../lib/libIREECompiler.so` and `../share/rocket/<spec>` beside itself
(rocket-compiler/src/main.rs, PACKAGED_LIB / PACKAGED_SPEC), the same layout
as the nightly tarball. `/proc/self/exe` is then the binary inside the
installed package, whatever directory the script itself was run from.

The import tools run as scripts, not as imported modules: `import_onnx.py`
imports its siblings by bare name and re-runs itself and
`import_onnx_named.py` by path, which only works with the script's own
directory first on `sys.path`. They run under this interpreter, the one this
package's `iree-base-compiler` is installed in, unless `$IREE_IMPORT_PYTHON`
says otherwise (`iree_import_python` in import_onnx.py).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_NATIVE = _PACKAGE / "_native"
_TOOLS = _PACKAGE / "_tools"


def _exec(program: Path, argv: list[str]) -> None:
    os.execv(program, argv + sys.argv[1:])


def rocket_compiler() -> None:
    _exec(_NATIVE / "bin" / "rocket-compiler", ["rocket-compiler"])


def _run_tool(name: str) -> None:
    _exec(Path(sys.executable), [sys.executable, str(_TOOLS / name)])


def import_onnx() -> None:
    _run_tool("import_onnx.py")


def qoperator_expand() -> None:
    _run_tool("qoperator_expand.py")
