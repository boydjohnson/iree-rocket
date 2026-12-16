"""rocket-compiler: IREE with the Rockchip RK3588 NPU (Rocket) target.

The package installs one command, `rocket`, which takes an ONNX model to a
`.vmfb` for the board: `rocket compile model.onnx --output model.vmfb`. The
ONNX import is Python (`rocket_compiler.importer`); the compiler is the
`_compiler` extension module, which loads the bundled `libIREECompiler.so`.
"""

try:
    from ._version import __version__
except ImportError:  # a source checkout: tools/build_wheel.py writes it
    __version__ = "0+source"

__all__ = ["__version__"]
