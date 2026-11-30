"""The console scripts: each replaces this process with the packaged program.

`rocket-compiler` execs the bundled binary, which finds
`../lib/libIREECompiler.so` and `../share/rocket/<spec>` beside itself
(rocket-compiler/src/main.rs, PACKAGED_LIB / PACKAGED_SPEC), the same layout
as the nightly tarball. `/proc/self/exe` is then the binary inside the
installed package, whatever directory the script itself was run from.

The import tools run as scripts, not as imported modules: `import_onnx.py`
imports its siblings by bare name and re-runs itself and
`import_onnx_named.py` by path, which only works with the script's own
directory first on `sys.path`.

`rocket-compiler calibrate` and `compile --calibration-file` load
onnxruntime's C library. Unless `$ORT_DYLIB_PATH` already names one, the
launcher points it at the copy in this environment's `onnxruntime` wheel, so
the int8 recipe needs no `--onnxruntime-lib`. A compile without
`--calibration-file` never loads it. They run under this interpreter, the one this
package's `iree-base-compiler` is installed in, unless `$IREE_IMPORT_PYTHON`
says otherwise (`iree_import_python` in import_onnx.py).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_NATIVE = _PACKAGE / "_native"
_TOOLS = _PACKAGE / "_tools"


def _exec(program: Path, argv: list[str]) -> None:
    os.execv(program, argv + sys.argv[1:])


def _onnxruntime_library() -> Path | None:
    """This environment's onnxruntime/capi/libonnxruntime.so.<version>.

    Found without importing onnxruntime, which would load it and numpy into
    a process that is about to exec the compiler.
    """
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return None
    for location in spec.submodule_search_locations:
        found = sorted((Path(location) / "capi").glob("libonnxruntime.so*"))
        if found:
            return found[-1]
    return None


def rocket_compiler() -> None:
    if not os.environ.get("ORT_DYLIB_PATH"):
        library = _onnxruntime_library()
        if library is not None:
            os.environ["ORT_DYLIB_PATH"] = str(library)
    _exec(_NATIVE / "bin" / "rocket-compiler", ["rocket-compiler"])


def _run_tool(name: str) -> None:
    _exec(Path(sys.executable), [sys.executable, str(_TOOLS / name)])


def import_onnx() -> None:
    _run_tool("import_onnx.py")


def qoperator_expand() -> None:
    _run_tool("qoperator_expand.py")


def quantize_prepare() -> None:
    _run_tool("quantize_prepare.py")
