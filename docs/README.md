# iree-rocket documentation

Documentation for using iree-rocket: compiling models for the RK3588 NPU and
running them. The rest of the repository's docs (`agent-docs/`, `ROADMAP.md`,
`ISSUES.md`, ...) are the project's working notes and measurements, and you
don't need them to use the tools.

## The workflow

On an x86_64 Linux host, with `pip install rocket-compiler`:

1. **Export** your model to ONNX, with a batch of 1.
2. **Import** it: [`rocket-import-onnx`](cli/rocket-import-onnx.md) writes
   the MLIR, a reference output and the input it was made from. Each symbolic
   dimension is pinned, bounded (`--dim height=128:256`, with the extent
   chosen at run time) or given a set of shapes.
3. **Compile** it: [`rocket-compiler compile`](cli/rocket-compiler.md) writes
   a `.vmfb` for the board. `rocket-compiler audit` shows where each
   convolution and matmul went and why.
4. **Run** it on the board through the runtime library
   ([C/C++](../rocket-runtime/README.md), [Rust](../rocket-runtime/rust/README.md)),
   which the `libiree-rocket-runtime314` package installs.

For int8, import the float32 model with `rocket-import-onnx --for-int8`, make
calibration samples with [`rocket-quantize-prepare`](cli/rocket-quantize-prepare.md),
and compile with `--data-type int8 --calibration-file`.

## Command reference

The `rocket-compiler` wheel installs four commands. Each page explains what
the command is for, then gives its full `--help`.

| Command | What it does |
|---|---|
| [`rocket-compiler`](cli/rocket-compiler.md) | Compile a model to a `.vmfb` (`compile`), explain where each op went (`audit`), calibrate for int8 (`calibrate`) |
| [`rocket-import-onnx`](cli/rocket-import-onnx.md) | Import an ONNX model to MLIR: pin its shapes, write a reference output, keep node names |
| [`rocket-quantize-prepare`](cli/rocket-quantize-prepare.md) | Write int8 calibration samples from images, text or an array |
| [`rocket-qoperator-expand`](cli/rocket-qoperator-expand.md) | Rewrite an ONNX Runtime QOperator model to QDQ; `rocket-import-onnx` already does this on its own |

The help text was written for the project's developers. It refers to the
Python commands by their source files (`tools/import_onnx.py` is
`rocket-import-onnx`, `tools/quantize_prepare.py` is
`rocket-quantize-prepare`) and to notes in `agent-docs/`. Each page lists the
names it uses.

## Elsewhere in the repository

| Topic | Where |
|---|---|
| Installing, and a first model end to end | [`README.md`](../README.md#try-it-on-a-board) |
| This release: packages, requirements, measured results | [`release-notes/v0.1.0.md`](../release-notes/v0.1.0.md) |
| The kernel patches the board needs | [`kernel-patches/7.3/`](../kernel-patches/7.3/README.md) |
| Setting up and checking the board | [`agent-docs/board-setup.md`](../agent-docs/board-setup.md) |
| A full walkthrough, from export to timing against a CPU baseline | [`agent-docs/onnx-to-numbers.md`](../agent-docs/onnx-to-numbers.md) |
| What the NPU path accepts (shapes, channels, kernels) | [`LIMITS.md`](../LIMITS.md) |
| The pip wheel | [`pip/README.md`](../pip/README.md) |

## Keeping the command pages current

The `--help` blocks are generated: `tools/cli_docs.py --bin-dir <venv>/bin`
rewrites them from the installed commands, and `--check` exits 1 if a page is
stale. Edit the prose around them by hand.
