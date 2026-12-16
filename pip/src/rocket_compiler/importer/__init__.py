"""The ONNX half of `rocket`: import an ONNX model to the MLIR the compiler
takes (`import_onnx`), and prepare a float model and its calibration inputs
for int8 (`onnx_prepare`, `quantize_prepare`).

`import_onnx_named.py` is the exception: `import_onnx` runs it as a script,
by path, under whichever Python has `iree.compiler`, so it imports nothing
from this package.
"""
