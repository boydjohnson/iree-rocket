# `rocket import`

Imports an ONNX model into the MLIR that [`rocket compile`](rocket.md)
compiles. `rocket compile model.onnx` runs this same import itself, so you
need it on its own to compile one import several ways (fp16, int8,
`--no-offload`) without importing again, or to keep the reference output
(`rocket compile --work-dir` keeps it too). Use it instead of plain
`iree-import-onnx`. Along the way it:

- **settles every symbolic dimension**, each named by `--dim`; an
  unsettled one is an error that names it, not a guess. Each one can be:
  - **pinned** to a value: `--dim height=224`;
  - **bounded** and left symbolic: `--dim height=128:256`. The compiler
    checks the whole range against what the NPU accepts, and work that fits
    for every extent in it still goes to the NPU. The actual extent comes at
    run time, from the input's shape;
  - **unbounded**: `--dim height=?`. Anything whose NPU admission depends on
    that dimension stays on the CPU;
  - **a shape set**: `--dim height=224,160 --dim width=224,192` compiles one
    static body per shape (here 224x224 and 160x192) behind one entry point,
    which picks the body from the input's shape at run time.

  The batch is the exception: it must be 1, because the NPU path has no
  batch dimension. Run a batch of N as N calls. (Plain `iree-import-onnx`
  would import a symbolic batch without complaint, and the model would then
  offload nothing.)
- **writes a reference output** from ONNX Runtime on the same input, before
  importing, so a difference measured later can be traced;
- **keeps the ONNX node names** in the MLIR, which `rocket audit`
  prints and `--place` rules select by;
- **rewrites a few graph patterns** the importer handles badly (f16
  LayerNorm statistics, constant-index `Gather`s, ONNX Runtime contrib ops and
  QOperator nodes), writing the rewritten model beside the original;
- with `--for-int8`, **prepares the model for quantization** (batch pinned
  to 1, onnxruntime's `quant_pre_process`) and imports that. It takes no
  `--dim`, because preparation pins every symbolic dimension to 1.

Every import records in the MLIR which ONNX file it came from, so
`rocket compile --calibration-file` can find the model to calibrate.

## Typical use

```sh
# A model exported with static shapes (batch 1) needs no --dim
rocket import model.onnx --out-dir model

# Otherwise settle every symbolic dim, by the model's own dim_param names
rocket import model.onnx --out-dir vit \
    --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224

# Any height and width from 128 to 256, chosen at run time; the reference
# output is computed at the top of the range unless --sample says otherwise
rocket import model.onnx --out-dir r50 \
    --dim batch_size=1 --dim height=128:256 --dim width=128:256

# Two fixed shapes behind one entry point
rocket import model.onnx --out-dir r50 \
    --dim batch_size=1 --dim height=224,160 --dim width=224,192

# A float32 model you'll compile with --data-type int8
rocket import model.f32.onnx --out-dir model --for-int8
```

## What it writes

In `--out-dir`, named after the model's file stem:

| File | What it is |
|---|---|
| `<stem>.mlir` | The import, for `rocket compile`. |
| `<stem>.pinned.onnx` | The model with its dims pinned: what the reference ran. |
| `<stem>.input.bin`, `.input.npy` | The input the reference ran on. A model with several inputs gets one pair per input, named after it. |
| `<stem>.oracle.npy` | ONNX Runtime's output on that input. |
| `<stem>.inputs.json` | The inputs' names, shapes and types. |
| `<stem>.rewritten.onnx` | Only when a rewrite fired: the model that was imported. |
| `<stem>.prepared.onnx` | With `--for-int8`: the prepared model that was imported. |
| `<stem>.shapes/<tag>/` | For a shape set: each shape's own pinned model, inputs, reference and import. `<stem>.mlir` holds all the bodies. |

Pass the `.bin` to `iree-run-module --input=...=@file`, not the `.npy`: it
reads the file as raw bytes, so a `.npy` header would shift the tensor.

## Full help

The `--help` output of the installed command, verbatim.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket import`

```text
usage: rocket import [-h] --out-dir OUT_DIR
                     [--dim NAME=VALUE|NAME=LO:HI|NAME=?|NAME=V1,V2,...]
                     [--sample NAME=VALUE] [--input NAME=KIND]
                     [--opset-version OPSET_VERSION] [--skip-oracle]
                     [--for-int8]
                     model

Import an ONNX model to the MLIR that `rocket compile` compiles. Use
it instead of plain `iree-import-onnx`: it also settles the model's symbolic
dimensions, writes a reference output from ONNX Runtime, keeps the ONNX node
names (which `rocket audit` prints and `--place` selects by), and
rewrites a few graph patterns the importer gets wrong.

Every symbolic dimension (`dim_param`) needs a --dim, by its name in the
model; one left out is an error that names it, and so is a --dim naming a
dimension the model does not have. Each can be:
  NAME=224          pinned to one value
  NAME=128:256      bounded and left symbolic. The compiler checks the whole
                    range against what the NPU accepts, and the extent comes
                    from the input at run time
  NAME=?            symbolic with no bound: work that needs a bound stays on
                    the CPU. Needs --sample for the reference output
  NAME=224,160      a shape set: one static body per position, the lists of
                    every --dim zipped, behind one entry point that picks the
                    body from the input's shape. A name given one value
                    applies to every shape
The batch must be 1: the NPU path has no batch dimension, so a batch of N
runs as N calls.

In --out-dir, named after the model's file stem, it writes:
  <stem>.mlir              the import, for `rocket compile`
  <stem>.pinned.onnx       the model with its dims settled, which the
                           reference ran
  <stem>.<input>.bin, .npy each input the reference ran on. Give the .bin to
                           iree-run-module: it reads --input=@file as raw
                           bytes, so a .npy header would shift the tensor
  <stem>.inputs.json       the inputs' names, shapes, types and files, in order
  <stem>.oracle.npy        the reference output
  <stem>.rewritten.onnx    only when a rewrite fired: the model imported
  <stem>.prepared.onnx     with --for-int8: the model imported
  <stem>.shapes/<tag>/     for a shape set: each shape's own import

positional arguments:
  model                 the ONNX model

options:
  -h, --help            show this help message and exit
  --out-dir OUT_DIR     the directory to write the import and reference into

import:
  --dim NAME=VALUE|NAME=LO:HI|NAME=?|NAME=V1,V2,...
                        settle one symbolic dimension (see above); repeat it
                        for each one
  --opset-version OPSET_VERSION
                        upgrade the model to this ONNX opset before importing;
                        an opset-11 export with MaxPool needs 20
  --for-int8            prepare a float32 model for `rocket compile --data-
                        type int8`: pin every symbolic dimension to 1, run
                        onnxruntime's quant_pre_process, and import the
                        result. Takes no --dim

the reference output:
  --sample NAME=VALUE   the extent the reference output uses for a symbolic
                        dimension (default: a range's HI; required for NAME=?)
  --input NAME=KIND     what the reference input NAME holds: zeros, ones,
                        arange, ids or uniform (default: chosen from its type)
  --skip-oracle         don't run ONNX Runtime for a reference output; the
                        input files are still written

examples:
  # static shapes, batch 1: nothing to settle
  rocket import model.onnx --out-dir model

  # every input dim symbolic, pinned by name
  rocket import model.onnx --out-dir vit \
      --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224

  # any height and width from 128 to 256, chosen at run time
  rocket import model.onnx --out-dir r50 \
      --dim batch_size=1 --dim height=128:256 --dim width=128:256

  # two fixed shapes, 224x224 and 160x192, behind one entry point
  rocket import model.onnx --out-dir r50 \
      --dim batch_size=1 --dim height=224,160 --dim width=224,192

  # a float32 model to compile with --data-type int8
  rocket import model.f32.onnx --out-dir model --for-int8

Then: rocket compile <out-dir>/<stem>.mlir --output model.vmfb

Needs IREE's `iree-base-compiler` Python package, which the rocket-compiler
wheel installs; from a source checkout, $IREE_IMPORT_PYTHON or an
iree-import-onnx on PATH can name another Python that has it.
```

<!-- END GENERATED HELP -->
