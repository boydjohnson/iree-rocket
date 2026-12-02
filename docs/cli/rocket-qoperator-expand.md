# `rocket-qoperator-expand`

Rewrites a model ONNX Runtime quantized in **QOperator** format into the
**QDQ** form the NPU's int8 path understands, and checks that ONNX Runtime
gives the same answer on both.

`quantize_static(..., quant_format=QuantFormat.QOperator)` writes some layers
as `com.microsoft` contrib ops (`QLinearAdd`, `QLinearGlobalAveragePool`,
`QGemm`) and per-channel convolutions as `QLinearConv`. The importer can't
lower the first and would import the second as a float convolution. This
command rewrites each such node as the `DequantizeLinear` -> op ->
`QuantizeLinear` it computes.

**You usually don't need to run it.** [`rocket-import-onnx`](rocket-import-onnx.md)
does the same rewrite on its own when it sees a QOperator model, so a
QOperator model imports and compiles like any other. Run this command to look
at the rewritten model, or to check ONNX Runtime's agreement on it, before
importing.

## Typical use

```sh
rocket-qoperator-expand model.qop.onnx model.qdq.onnx
```

It runs ONNX Runtime on both models and compares them unless you pass
`--no-compare`.

## Names in the help text

The help calls this command `qoperator_expand.py` (its source file) and
`rocket-import-onnx` `import_onnx.py`.

## Full help

The `--help` output of the installed command, verbatim.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-qoperator-expand`

```text
usage: qoperator_expand.py [-h] [--no-compare] input output

Rewrite a QOperator model's contrib, signed and per-channel nodes to QDQ
(import_onnx.py does this on its own), and compare ONNX Runtime on both.

positional arguments:
  input         QOperator .onnx model
  output        rewritten .onnx path

options:
  -h, --help    show this help message and exit
  --no-compare  skip the ONNX Runtime comparison
```

<!-- END GENERATED HELP -->
