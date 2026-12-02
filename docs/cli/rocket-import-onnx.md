# `rocket-import-onnx`

Imports an ONNX model into the MLIR that [`rocket-compiler`](rocket-compiler.md)
compiles. Use it instead of plain `iree-import-onnx`. Along the way it:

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
- **keeps the ONNX node names** in the MLIR, which `rocket-compiler audit`
  prints and `--place` rules select by;
- **rewrites a few graph patterns** the importer handles badly (f16
  LayerNorm statistics, constant-index `Gather`s, ONNX Runtime contrib ops and
  QOperator nodes), writing the rewritten model beside the original;
- with `--for-int8`, **prepares the model for quantization** (batch pinned
  to 1, onnxruntime's `quant_pre_process`) and imports that. It takes no
  `--dim`, because preparation pins every symbolic dimension to 1.

Every import records in the MLIR which ONNX file it came from, so
`rocket-compiler compile --calibration-file` can find the model to
calibrate.

## Typical use

```sh
# A model exported with static shapes (batch 1) needs no --dim
rocket-import-onnx model.onnx --out-dir model

# Otherwise settle every symbolic dim, by the model's own dim_param names
rocket-import-onnx model.onnx --out-dir vit \
    --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224

# Any height and width from 128 to 256, chosen at run time; the reference
# output is computed at the top of the range unless --sample says otherwise
rocket-import-onnx model.onnx --out-dir r50 \
    --dim batch_size=1 --dim height=128:256 --dim width=128:256

# Two fixed shapes behind one entry point
rocket-import-onnx model.onnx --out-dir r50 \
    --dim batch_size=1 --dim height=224,160 --dim width=224,192

# A float32 model you'll compile with --data-type int8
rocket-import-onnx model.f32.onnx --out-dir model --for-int8
```

## What it writes

In `--out-dir`, named after the model's file stem:

| File | What it is |
|---|---|
| `<stem>.mlir` | The import, for `rocket-compiler`. |
| `<stem>.pinned.onnx` | The model with its dims pinned: what the reference ran. |
| `<stem>.input.bin`, `.input.npy` | The input the reference ran on. A model with several inputs gets one pair per input, named after it. |
| `<stem>.oracle.npy` | ONNX Runtime's output on that input. |
| `<stem>.inputs.json` | The inputs' names, shapes and types. |
| `<stem>.rewritten.onnx` | Only when a rewrite fired: the model that was imported. |
| `<stem>.prepared.onnx` | With `--for-int8`: the prepared model that was imported. |
| `<stem>.shapes/<tag>/` | For a shape set: each shape's own pinned model, inputs, reference and import. `<stem>.mlir` holds all the bodies. |

Pass the `.bin` to `iree-run-module --input=...=@file`, not the `.npy`: it
reads the file as raw bytes, so a `.npy` header would shift the tensor.

## Names in the help text

The help calls this command `import_onnx.py` (its source file) and
`rocket-quantize-prepare` `quantize_prepare.py`. Its references to
`agent-docs/` and `ISSUES.md` are documents in the
[repository](https://github.com/boydjohnson/iree-rocket).

## Full help

The `--help` output of the installed command, verbatim.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-import-onnx`

```text
usage: import_onnx.py [-h] --out-dir OUT_DIR
                      [--dim NAME=VALUE|NAME=LO:HI|NAME=?|NAME=V1,V2,...]
                      [--sample NAME=VALUE] [--input NAME=KIND]
                      [--opset-version OPSET_VERSION] [--skip-oracle]
                      [--for-int8]
                      model

Pin an ONNX model's symbolic dims, build an ONNX Runtime oracle, import to
MLIR. Steps that all have to happen, in this order, each of which has bitten
this repository at least once. **Pin the symbolic dims.** `iree-import-onnx`
will happily import a graph whose batch is a `dim_param`, but the Rocket ABI
fixes batch at one and every matcher in the transform spec requires it, so a
dynamic model compiles cleanly and offloads *nothing*. Some models leave more
than batch symbolic -- `vit-base-patch16-224-ONNX` leaves all four input dims
that way, so channels and the spatial extents need pinning too. `--dim
NAME=VALUE` sets each one; a `dim_param` with no value given is an error
rather than a guess. **Or give it a range.** `--dim NAME=LO:HI` keeps the dim
symbolic and bounds it: after import, the entry function opens with one
`torch.symbolic_int "NAME" {min_val = LO, max_val = HI}` per name and a
`torch.bind_symbolic_shape` per argument, which IREE's input conversion turns
into `util.assume.int` on the argument's dims (agent-docs/runtime-shapes-
design.md, Phase 1). Two inputs naming the same `dim_param` share one symbol,
so the compiler knows their extents are equal. The Rocket admission checks
read the bound: a symbolic sequence length or channel count is admitted when
its whole range is inside the envelope. Upstream keeps only the maximum (it
discards torch's `min_val`), so LO documents intent and HI decides. `--dim
NAME=?` is symbolic with no bound, and anything that needs one stays on the
CPU. Batch is still pinned: the Rocket ABI has no batch. The oracle samples a
ranged dim at HI unless `--sample NAME=VALUE` says otherwise; `NAME=?` needs
one. **Or a shape set.** `--dim height=224,160 --dim width=224,192` is one
static specialization per position. The lists are zipped, so this is 224x224
and 160x192, not four shapes, and a name given one value applies to every
shape. Each shape is this script run once (`<stem>.shapes/<tag>/` holds its
pinned ONNX, inputs, oracle and `.mlir`). The bodies are then spliced into one
`<stem>.mlir`: `@main_graph$224x224`, `@main_graph$160x192`, one shared
`dense_resource` block, and a `rocket.shape_set` attribute saying which input
dims select each body. `rocket-compiler compile` turns that into one
`main_graph` that dispatches on the input's dims and fails with
`INVALID_ARGUMENT` naming the set when nothing matches. A list element may be
a range, `--dim height=224,128:256`, which makes that specialization the
symbolic body for any extent in it (agent-docs/runtime-shapes-design.md, Phase
4). The first body that matches wins, so a shape an earlier range already
holds (`--dim height=128:256,224`) would never be called: that is refused
before any import runs. List the narrower shape first. **Build the oracle
before importing, not after.** Without a reference from the model's own
runtime, a difference measured later cannot be attributed to the NPU rather
than to the import. ISSUES.md C14 is exactly that case: a float16-converted
ViT that ONNX Runtime ran correctly and that IREE mis-imported, found only
because the f32 arm of the same model was exact against its oracle while the
fp16 arm was not -- on the host CPU, with no NPU in the picture (the cause,
and the rewrite that fixes it, are below). **Keep the ONNX node names.** Each
op in the `.mlir` carries its node's name as a location
(`loc("/features/features.0/features.0.0/Conv")`), which is what `rocket-
compiler audit` prints for each candidate and what placement rules will select
by (agent-docs/device-placement-design.md, "Import with names"). Plain `iree-
import-onnx` prints without debug info and loses them, so the import step is
`import_onnx_named.py`: the same importer API, printed with debug info. It
runs under whichever Python has `iree.compiler` -- this one,
`$IREE_IMPORT_PYTHON`, or the interpreter `iree-import-onnx` on `PATH` was
installed with. The `.mlir` is otherwise identical to what `iree-import-onnx`
writes, plus one module attribute, `rocket.onnx.node_outputs`: each node's
output tensor names, which `--place 'cpu between: A -> B'` selects by. The
compiler takes it off the module as it reads it. **Write the input as raw
`.bin` as well as `.npy`.** `iree-run-module` reads `--input=@file` as raw
bytes, so handing it a `.npy` silently shifts the tensor by the header.
Outputs *are* real npy files. **Run half-precision LayerNorm statistics in
f32, the way ONNX Runtime does.** A float16-converted graph can leave
LayerNorm decomposed in f16 (`ReduceMean`, `Sub`, `Pow(d, 2)`, `ReduceMean`,
`Add eps`, `Sqrt`, `Div`), and that is not computable in f16: `Pow` overflows
once |x - mean| passes 256 and the variance sum once it passes 65504. ONNX
Runtime still gets the right answer only because its CPU provider has no f16
kernel for those ops and runs the whole chain in f32; IREE computes the f16
graph as written and gets INF. That was ISSUES.md C14, the HuggingFace
float16-converter ViT. `widen_half_layernorm` casts the chain (and its `*
gamma + beta`) to f32 and back, and `widen_half_reduce_mean` does the same for
any other f16 `ReduceMean`, which torch-mlir sums in f16;
`tools/fixtures/c14_half_layernorm.py` reproduces both. The oracle is still
built from `<stem>.pinned.onnx`, the model as shipped; the rewrite goes to
`<stem>.rewritten.onnx`, written only when something was rewritten, and that
is what gets imported. Native `LayerNormalization` is not affected, and no
model the survey imports has either pattern, so neither rewrite changes their
`.mlir`. **Slice a constant-index `Gather`, don't gather it.** torch-mlir
lowers every `Gather` to a per-element gather loop, and IREE recomputes each
element's source offset in it -- with a run-time divide when the data has a
symbolic dim. A scalar constant index is only a window, so
`slice_constant_gathers` writes it as `Slice` + `Squeeze`, which IREE folds
into the consumer as an offset. ISSUES.md P15: BLIP's QKV head split, 36
gathers over a `[1, N, 3, 12, 64]` reshape;
`tools/fixtures/p15_constant_gather.py` reproduces it. Bit-identical (it is a
copy either way), and shape arithmetic (`Gather(Shape(x), k)`) is left alone.
It goes into `<stem>.rewritten.onnx` too. ## ONNX Runtime *optimized* exports
(com.microsoft contrib ops) `onnx-community/Qwen3-0.6B-ONNX` and models like
it are ORT-optimized exports carrying `GroupQueryAttention`,
`RotaryEmbedding`, `SimplifiedLayerNormalization` and
`SkipSimplifiedLayerNormalization`; there is often no plain-op variant
published. torch-mlir supports all four and registers them into the *default*
domain pattern set, so a node written with an empty domain still matches --
but four extra rewrites are needed, and this script applies them automatically
when it sees such a node: 1. **`value_info` is pinned, not cleared.** The
opposite of what the plain path above does, and the opposite of what agent-
docs/developer-tools.md says. ONNX has no schema for ORT's fused ops, so
`infer_shapes` cannot recompute their result types; clearing drops them, the
importer emits `!torch.none` for the result, and legalization then refuses the
op. ORT also writes *expression* dims into `value_info` (`sequence_length *
num_attention_heads`), which never appear on the graph boundary and are
therefore easy to miss -- `--dim` values are substituted into products of
known names to resolve them. 2. **Trailing empty optional node inputs are
dropped.** `OpBinder::tensorOperandsList` counts operands including the
`!torch.none` the importer materializes, and several com.microsoft patterns
dispatch on that count. ORT writes `GroupQueryAttention` with 9 inputs whose
last two are empty when `do_rotary=0`; the pattern wants 7 and silently
declines. 3. **`SkipSimplifiedLayerNormalization` is split** into `Add` +
`SimplifiedLayerNormalization`. torch-mlir's pattern declines any node with
more than two results; every one of these has four, and the residual sum is
genuinely used. Both halves are separately supported. 4. **Rank-3
`RotaryEmbedding` is routed through the rank-4 entry point.** torch-mlir's
rank-3 path reshapes where it must transpose, so every token but a handful
gets another position's rotation and the logits come out uncorrelated.
`wrap_rank3_rotary_embedding` has the formula and the evidence. ONNX Runtime
computes the wrapped graph bit-identically, which is what makes it a
workaround and not a change of model. 5. **`--large-model` is passed to the
importer**, because `onnx.checker` rejects `SimplifiedLayerNormalization` in
the default domain and that flag is what skips the checker. ## ONNX Runtime
QOperator models `quantize_static(..., quant_format=QuantFormat.QOperator)`
writes residual adds, the global average pool and the classifier as
`com.microsoft` `QLinearAdd`, `QLinearGlobalAveragePool` and `QGemm`, which
torch-mlir cannot lower, and a `per_channel=True` convolution as a
`QLinearConv` that torch-mlir imports as a float convolution. Before anything
else, `qoperator_expand.py` rewrites each of those nodes as the
DequantizeLinear -> op -> QuantizeLinear it computes, in ONNX Runtime's QDQ
shape, which is what the Rocket int8 rewrites claim. The oracle is built from
the rewritten model. ## Preparing for int8: `--for-int8` `--for-int8` first
writes `<out-dir>/<stem>.prepared.onnx`, the model with its batch pinned to 1
and onnxruntime's `quant_pre_process` run on it, and imports that.
`onnx_prepare.py` does it, the same helper `quantize_prepare.py --output`
calls, so the two write the same bytes. Calibration maps its taps to ONNX
tensors by op ordinal, so the ranges have to come from the graph that was
imported, and `quant_pre_process` changes the graph. Preparation pins every
symbolic dim on the graph boundary to 1, so `--for-int8` takes no `--dim`. It
is not the default: it changes the float graph, and fp16 modules from prepared
imports are not yet shown to be unchanged (agent-docs/compile-issues.md, issue
1). ## The source ONNX: `rocket.source_onnx` Every import stamps its module
with `rocket.source_onnx = {path = "...", sha256 = "..."}`, naming the ONNX
file the importer read -- `<stem>.pinned.onnx`, or `<stem>.rewritten.onnx`
when a rewrite above fired -- by its path relative to the `.mlir` and the
SHA-256 of its bytes (the `.onnx` file only, not an external-data file beside
it). That is the graph the module's ops came from, op for op, and it lives in
the out-dir, so the out-dir can be moved as a whole. A shape set's spliced
module names the model given on the command line instead, the graph every body
is a pinning of; each body's own import under `<stem>.shapes/<tag>/` keeps the
exact file it read. `compile` will use it to find the model to calibrate
(agent-docs/compile-issues.md, issue 2). tools/import_onnx.py model.onnx
--out-dir vit \ --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim
width=224 tools/import_onnx.py model.onnx --out-dir qwen3 \ --dim batch_size=1
--dim sequence_length=128 \ --dim past_sequence_length=0 --dim
total_sequence_length=128 \ --dim num_attention_heads=16 --dim
num_key_value_heads=8 Needs `onnx`, `onnxruntime` and `numpy` (a `uv venv` is
enough) and IREE's Python compiler package (`iree-base-compiler`), either in
this Python or behind an `iree-import-onnx` on PATH.

positional arguments:
  model

options:
  -h, --help            show this help message and exit
  --out-dir OUT_DIR
  --dim NAME=VALUE|NAME=LO:HI|NAME=?|NAME=V1,V2,...
                        value, or range, for one dim_param; repeatable, and
                        every one must be given. A comma list makes a shape
                        set: one static specialization per position, the lists
                        zipped, behind one entry point that dispatches on the
                        input dims
  --sample NAME=VALUE   the value the oracle samples a ranged dim at (default:
                        its HI)
  --input NAME=KIND     override an oracle input: zeros, ones, arange, ids or
                        uniform
  --opset-version OPSET_VERSION
                        passed to iree-import-onnx, which upgrades the graph
                        first; 20 is what an opset-11 export needs for its
                        MaxPool to legalize
  --skip-oracle
  --for-int8            prepare the model for int8 first (batch pinned to 1,
                        onnxruntime's quant_pre_process), write it to <out-
                        dir>/<stem>.prepared.onnx and import that; the same
                        bytes as quantize_prepare.py --output
```

<!-- END GENERATED HELP -->
