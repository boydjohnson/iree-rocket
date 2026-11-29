"""Tag the wheel for the platform its staged binaries were built for.

The wheel carries ELF binaries, so it is not pure Python and its tag is
`py3-none-<platform>`: any Python 3 (nothing here is an extension module),
one OS and architecture. tools/build_wheel.py works the platform out from
the staged binaries and passes it in ROCKET_WHEEL_PLATFORM.
"""

from __future__ import annotations

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

STAGED = (
    "src/rocket_compiler/_native/bin/rocket-compiler",
    "src/rocket_compiler/_native/lib/libIREECompiler.so",
    "src/rocket_compiler/_version.py",
)


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel":
            raise RuntimeError("rocket-compiler ships wheels only; build with tools/build_wheel.py")
        platform = os.environ.get("ROCKET_WHEEL_PLATFORM")
        missing = [p for p in STAGED if not Path(self.root, p).is_file()]
        if missing or not platform:
            raise RuntimeError(
                "nothing staged (missing: "
                + (", ".join(missing) or "ROCKET_WHEEL_PLATFORM")
                + "); build the wheel with tools/build_wheel.py"
            )
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{platform}"
