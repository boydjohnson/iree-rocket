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

## Full help

The `--help` output of the installed command, verbatim.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-qoperator-expand`

```text
usage: rocket-qoperator-expand [-h] [--no-compare] input output

Rewrite a model ONNX Runtime quantized in QOperator format (QLinearConv,
QLinearAdd, QGemm, ...) as the QDQ model the NPU's int8 path reads, then
check that ONNX Runtime gives the same output on both.

rocket-import-onnx already does this rewrite on its own. Run this to look at
or check the rewritten model.

positional arguments:
  input         the QOperator .onnx model
  output        where to write the rewritten .onnx

options:
  -h, --help    show this help message and exit
  --no-compare  skip running ONNX Runtime on both models

example:
  rocket-qoperator-expand model.qop.onnx model.qdq.onnx
```

<!-- END GENERATED HELP -->
