# iree-rocket documentation

Documentation for using iree-rocket: compiling models for the RK3588 NPU and
running them. The rest of the repository's docs (`agent-docs/`, `ROADMAP.md`,
`ISSUES.md`, ...) are the project's working notes and measurements, and you
don't need them to use the tools.

## The workflow

On an x86_64 Linux host, with `pip install rocket-compiler`:

1. **Export** your model to ONNX, with a batch of 1.
2. **Compile** it: [`rocket compile model.onnx --output model.vmfb`](cli/rocket.md)
   imports the model and writes a `.vmfb` for the board. Each symbolic
   dimension is pinned, bounded (`--dim height=128:256`, with the extent
   chosen at run time) or given a set of shapes. `--work-dir DIR` keeps the
   import, a reference output and the input it was made from.
   `rocket audit` shows where each convolution and matmul went and why.
3. **Run** it on the board through the runtime library
   ([C/C++](../rocket-runtime/README.md), [Rust](../rocket-runtime/rust/README.md)),
   which the `libiree-rocket-runtime314` package installs.

For int8, make calibration samples with [`rocket prepare`](cli/rocket-prepare.md)
and compile the float32 model with `--data-type int8 --calibration-file`.

## Command reference

The `rocket-compiler` wheel installs one command, `rocket`. Each page explains
what its commands are for, then gives their full `--help`.

| Command | What it does |
|---|---|
| [`rocket compile`, `audit`, `calibrate`](cli/rocket.md) | Compile an ONNX model (or an import) to a `.vmfb`, explain where each op went, calibrate for int8 as its own step |
| [`rocket import`](cli/rocket-import.md) | Import an ONNX model to MLIR: pin its shapes, write a reference output, keep node names |
| [`rocket prepare`](cli/rocket-prepare.md) | Write int8 calibration samples from images, text or an array |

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

The `--help` blocks are generated. `tools/cli_docs.py --bin-dir <venv>/bin`
rewrites them from the installed commands, and `tools/cli_docs.py --source`
from this checkout's pip/src (under a Python with onnx and numpy; the help
needs no compiler build). `--check` exits 1
if a page is stale, and CI runs it, so a change to a command's help needs its
page regenerated in the same PR. Edit the prose around the blocks by hand.
