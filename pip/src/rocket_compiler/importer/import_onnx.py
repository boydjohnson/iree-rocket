#!/usr/bin/env python3
"""Pin an ONNX model's symbolic dims, build an ONNX Runtime oracle, import to MLIR.

Steps that all have to happen, in this order, each of which has bitten this
repository at least once.

**Pin the symbolic dims.** `iree-import-onnx` will happily import a graph whose
batch is a `dim_param`, but the Rocket ABI fixes batch at one and every matcher
in the transform spec requires it, so a dynamic model compiles cleanly and
offloads *nothing*. Some models leave more than batch symbolic --
`vit-base-patch16-224-ONNX` leaves all four input dims that way, so channels
and the spatial extents need pinning too. `--dim NAME=VALUE` sets each one; a
`dim_param` with no value given is an error rather than a guess.

**Or give it a range.** `--dim NAME=LO:HI` keeps the dim symbolic and bounds
it: after import, the entry function opens with one `torch.symbolic_int
"NAME" {min_val = LO, max_val = HI}` per name and a `torch.bind_symbolic_shape`
per argument, which IREE's input conversion turns into `util.assume.int` on the
argument's dims (agent-docs/runtime-shapes-design.md, Phase 1). Two inputs
naming the same `dim_param` share one symbol, so the compiler knows their
extents are equal. The Rocket admission checks read the bound: a symbolic
sequence length or channel count is admitted when its whole range is inside
the envelope. Upstream keeps only the maximum (it discards torch's `min_val`),
so LO documents intent and HI decides. `--dim NAME=?` is symbolic with no
bound, and anything that needs one stays on the CPU. Batch is still pinned:
the Rocket ABI has no batch. The oracle samples a ranged dim at HI unless
`--sample NAME=VALUE` says otherwise; `NAME=?` needs one.

**Or a shape set.** `--dim height=224,160 --dim width=224,192` is one static
specialization per position. The lists are zipped, so this is 224x224 and
160x192, not four shapes, and a name given one value applies to every shape.
Each shape is this script run once (`<stem>.shapes/<tag>/` holds its pinned
ONNX, inputs, oracle and `.mlir`). The bodies are then spliced into one
`<stem>.mlir`: `@main_graph$224x224`, `@main_graph$160x192`, one shared
`dense_resource` block, and a `rocket.shape_set` attribute saying which input
dims select each body. `rocket compile` turns that into one
`main_graph` that dispatches on the input's dims and fails with
`INVALID_ARGUMENT` naming the set when nothing matches. A list element may be
a range, `--dim height=224,128:256`, which makes that specialization the
symbolic body for any extent in it (agent-docs/runtime-shapes-design.md,
Phase 4). The first body that matches wins, so a shape an earlier range
already holds (`--dim height=128:256,224`) would never be called: that is
refused before any import runs. List the narrower shape first.

**Build the oracle before importing, not after.** Without a reference from the
model's own runtime, a difference measured later cannot be attributed to the
NPU rather than to the import. ISSUES.md C14 is exactly that case: a
float16-converted ViT that ONNX Runtime ran correctly and that IREE
mis-imported, found only because the f32 arm of the same model was exact
against its oracle while the fp16 arm was not -- on the host CPU, with no NPU
in the picture (the cause, and the rewrite that fixes it, are below).

**Keep the ONNX node names.** Each op in the `.mlir` carries its node's name
as a location (`loc("/features/features.0/features.0.0/Conv")`), which is what
`rocket audit` prints for each candidate and what placement rules will
select by (agent-docs/device-placement-design.md, "Import with names"). Plain
`iree-import-onnx` prints without debug info and loses them, so the import step
is `import_onnx_named.py`: the same importer API, printed with debug info. It
runs under whichever Python has `iree.compiler` -- this one, `$IREE_IMPORT_PYTHON`,
or the interpreter `iree-import-onnx` on `PATH` was installed with. The `.mlir`
is otherwise identical to what `iree-import-onnx` writes, plus one module
attribute, `rocket.onnx.node_outputs`: each node's output tensor names, which
`--place 'cpu between: A -> B'` selects by. The compiler takes it off the
module as it reads it.

**Write the input as raw `.bin` as well as `.npy`.** `iree-run-module` reads
`--input=@file` as raw bytes, so handing it a `.npy` silently shifts the tensor
by the header. Outputs *are* real npy files.

**Run half-precision LayerNorm statistics in f32, the way ONNX Runtime does.**
A float16-converted graph can leave LayerNorm decomposed in f16
(`ReduceMean`, `Sub`, `Pow(d, 2)`, `ReduceMean`, `Add eps`, `Sqrt`, `Div`), and
that is not computable in f16: `Pow` overflows once |x - mean| passes 256 and
the variance sum once it passes 65504. ONNX Runtime still gets the right
answer only because its CPU provider has no f16 kernel for those ops and runs
the whole chain in f32; IREE computes the f16 graph as written and gets INF.
That was ISSUES.md C14, the HuggingFace float16-converter ViT.
`widen_half_layernorm` casts the chain (and its `* gamma + beta`) to f32 and
back, and `widen_half_reduce_mean` does the same for any other f16
`ReduceMean`, which torch-mlir sums in f16; `tools/fixtures/c14_half_layernorm.py`
reproduces both. The oracle is still built from `<stem>.pinned.onnx`, the
model as shipped; the rewrite goes to `<stem>.rewritten.onnx`, written only when
something was rewritten, and that is what gets imported. Native
`LayerNormalization` is not affected, and no model the survey imports has
either pattern, so neither rewrite changes their `.mlir`.

**Slice a constant-index `Gather`, don't gather it.** torch-mlir lowers every
`Gather` to a per-element gather loop, and IREE recomputes each element's
source offset in it -- with a run-time divide when the data has a symbolic
dim. A scalar constant index is only a window, so `slice_constant_gathers`
writes it as `Slice` + `Squeeze`, which IREE folds into the consumer as an
offset. ISSUES.md P15: BLIP's QKV head split, 36 gathers over a
`[1, N, 3, 12, 64]` reshape; `tools/fixtures/p15_constant_gather.py`
reproduces it. Bit-identical (it is a copy either way), and shape arithmetic
(`Gather(Shape(x), k)`) is left alone. It goes into `<stem>.rewritten.onnx`
too.

**Give every intermediate a static type.** The importer types each value
from its `value_info`: an element type with no shape becomes a rank-0
tensor, no `value_info` at all becomes `!torch.none`, and torch-mlir refuses
the op that reads either. A graph typed only in part is no better: where a
static tensor meets a dynamic one torch-mlir leaves an unresolved cast. In the
onnx-community survey (survey/onnx-community-2026-12/results.md) 69 of the
103 graphs torch-mlir refused failed this way rather than on a missing
lowering; Gemma 4's shapeless `v_norm` outputs are one. `complete_shapes`
first does what was always done (a plain graph re-inferred strictly, a
contrib graph's `value_info` kept) and stops there when nothing is left
untyped, so such a graph imports exactly as before. Otherwise it drops
shapeless entries, infers with data propagation, types each shape-preserving
contrib op's result from its input, and folds shape arithmetic over pinned
extents (masks, Reshape targets) to constants, repeating until nothing new is
learned. Anything still untyped is named in a warning.
`tools/fixtures/import_shape_completion.py` is the gate.

**Upgrade a graph whose ops torch-mlir lowers only at a newer opset.** Each
torch-mlir lowering is registered at an opset, and a graph below it gets none,
so an opset-11 `Erf`, `Unsqueeze` or `Softmax` fails to legalize although the
op is unchanged (`LOWERING_SINCE` has the table; 49 survey graphs in 25 repos).
`upgrade_opset` converts such a graph to opset 17, or the newer opset its ops
need (ONNX's inference types more of a converted graph at 17 than at the bare
minimum), into `<stem>.rewritten.onnx` (the oracle stays on the graph as
shipped). It works where `--opset-version` cannot: on a model needing
`--large-model`.

## ONNX Runtime *optimized* exports (com.microsoft contrib ops)

`onnx-community/Qwen3-0.6B-ONNX` and models like it are ORT-optimized exports
carrying `GroupQueryAttention`, `RotaryEmbedding`,
`SimplifiedLayerNormalization` and `SkipSimplifiedLayerNormalization`; there is
often no plain-op variant published. torch-mlir supports all four and registers
them into the *default* domain pattern set, so a node written with an empty
domain still matches -- but four extra rewrites are needed, and this script
applies them automatically when it sees such a node:

1. **`value_info` is pinned, not cleared.** The opposite of what the plain path
   above does, and the opposite of what agent-docs/developer-tools.md says.
   ONNX has no schema for
   ORT's fused ops, so `infer_shapes` cannot recompute their result types;
   clearing drops them, the importer emits `!torch.none` for the result, and
   legalization then refuses the op. ORT also writes *expression* dims into
   `value_info` (`sequence_length * num_attention_heads`), which never appear
   on the graph boundary and are therefore easy to miss -- `--dim` values are
   substituted into products of known names to resolve them.

2. **Trailing empty optional node inputs are dropped.**
   `OpBinder::tensorOperandsList` counts operands including the `!torch.none`
   the importer materializes, and several com.microsoft patterns dispatch on
   that count. ORT writes `GroupQueryAttention` with 9 inputs whose last two
   are empty when `do_rotary=0`; the pattern wants 7 and silently declines.

3. **`SkipSimplifiedLayerNormalization` is split** into `Add` +
   `SimplifiedLayerNormalization`. torch-mlir's pattern declines any node with
   more than two results; every one of these has four, and the residual sum is
   genuinely used. Both halves are separately supported.

4. **Rank-3 `RotaryEmbedding` is routed through the rank-4 entry point.**
   torch-mlir's rank-3 path reshapes where it must transpose, so every token
   but a handful gets another position's rotation and the logits come out
   uncorrelated. `wrap_rank3_rotary_embedding` has the formula and the
   evidence. ONNX Runtime computes the wrapped graph bit-identically, which
   is what makes it a workaround and not a change of model.

5. **`--large-model` is passed to the importer**, because `onnx.checker`
   rejects `SimplifiedLayerNormalization` in the default domain and that flag
   is what skips the checker.

6. **Attention torch-mlir would refuse is written out in plain ops**, into
   `<stem>.rewritten.onnx`. torch-mlir lowers `GroupQueryAttention` only in
   its 7- and 9-input forms with no sliding window, softcap or smooth softmax,
   and `MultiHeadAttention` not at all; Gemma 3/3n/4, LFM, Qwen3.5, Olmo 3 and
   embeddinggemma write the rest. `decompose_group_query_attention` and
   `decompose_multi_head_attention` have the semantics (checked against ONNX
   Runtime by tools/fixtures/import_attention_decomposition.py). A node in the
   form torch-mlir takes, Qwen3's, is left to it.

## ONNX Runtime QOperator models

`quantize_static(..., quant_format=QuantFormat.QOperator)` writes residual
adds, the global average pool and the classifier as `com.microsoft`
`QLinearAdd`, `QLinearGlobalAveragePool` and `QGemm`, which torch-mlir cannot
lower, and a `per_channel=True` convolution as a `QLinearConv` that torch-mlir
imports as a float convolution. Before anything else, `qoperator_expand.py`
rewrites each of those nodes as the DequantizeLinear -> op -> QuantizeLinear
it computes, in ONNX Runtime's QDQ shape, which is what the Rocket int8
rewrites claim. The oracle is built from the rewritten model.

## Preparing for int8: `--for-int8`

`--for-int8` first writes `<out-dir>/<stem>.prepared.onnx`, the model with
its batch pinned to 1 and onnxruntime's `quant_pre_process` run on it, and
imports that. `onnx_prepare.py` does it, the same helper
`quantize_prepare.py --output` calls, so the two write the same bytes.
Calibration maps its taps to ONNX tensors by op ordinal, so the ranges have
to come from the graph that was imported, and `quant_pre_process` changes
the graph. Preparation pins every symbolic dim on the graph boundary to 1,
so `--for-int8` takes no `--dim`. It is not the default: it changes the
float graph, and fp16 modules from prepared imports are not yet shown to be
unchanged (agent-docs/compile-issues.md, issue 1).

## The source ONNX: `rocket.source_onnx`

Every import stamps its module with
`rocket.source_onnx = {path = "...", sha256 = "..."}`, naming the ONNX file
the importer read -- `<stem>.pinned.onnx`, or `<stem>.rewritten.onnx` when a
rewrite above fired -- by its path relative to the `.mlir` and the SHA-256 of
its bytes (the `.onnx` file only, not an external-data file beside it). That
is the graph the module's ops came from, op for op, and it lives in the
out-dir, so the out-dir can be moved as a whole. A shape set's spliced module
names the model given on the command line instead, the graph every body is
a pinning of; each body's own import under `<stem>.shapes/<tag>/` keeps the
exact file it read. `compile` will use it to find the model to calibrate
(agent-docs/compile-issues.md, issue 2).

    rocket import model.onnx --out-dir vit \\
        --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224

    rocket import model.onnx --out-dir qwen3 \\
        --dim batch_size=1 --dim sequence_length=128 \\
        --dim past_sequence_length=0 --dim total_sequence_length=128 \\
        --dim num_attention_heads=16 --dim num_key_value_heads=8

Needs `onnx`, `onnxruntime` and `numpy` (a `uv venv` is enough) and
IREE's Python compiler package (`iree-base-compiler`), either in this Python
or behind an `iree-import-onnx` on PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

# What `rocket import --help` shows. The module docstring above is the
# developer's account of why each step exists; this is the user's.
HELP_DESCRIPTION = """\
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
"""

HELP_EPILOG = """\
examples:
  # static shapes, batch 1: nothing to settle
  rocket import model.onnx --out-dir model

  # every input dim symbolic, pinned by name
  rocket import model.onnx --out-dir vit \\
      --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224

  # any height and width from 128 to 256, chosen at run time
  rocket import model.onnx --out-dir r50 \\
      --dim batch_size=1 --dim height=128:256 --dim width=128:256

  # two fixed shapes, 224x224 and 160x192, behind one entry point
  rocket import model.onnx --out-dir r50 \\
      --dim batch_size=1 --dim height=224,160 --dim width=224,192

  # a float32 model to compile with --data-type int8
  rocket import model.f32.onnx --out-dir model --for-int8

Then: rocket compile <out-dir>/<stem>.mlir --output model.vmfb

Needs IREE's `iree-base-compiler` Python package, which the rocket-compiler
wheel installs; from a source checkout, $IREE_IMPORT_PYTHON or an
iree-import-onnx on PATH can name another Python that has it.
"""

CONTRIB_OPS = frozenset(
    {
        "GroupQueryAttention",
        "RotaryEmbedding",
        "SimplifiedLayerNormalization",
        "SkipSimplifiedLayerNormalization",
        "MultiHeadAttention",
        "Attention",
    }
)


def resolve_dim(name: str, shape: dict[str, int]) -> int | None:
    """Value for one `dim_param`, resolving `a * b` products of known names.

    ORT writes expression dims into `value_info`, and they are not optional:
    an unpinned one leaves a symbolic extent inside a fused op's result type.
    """
    if name in shape:
        return shape[name]
    factors = [part.strip() for part in name.split("*")]
    if len(factors) > 1:
        values = []
        for factor in factors:
            if factor in shape:
                values.append(shape[factor])
            elif factor.isdigit():
                values.append(int(factor))
            else:
                return None
        product = 1
        for value in values:
            product *= value
        return product
    return None


def dim_param_names(value) -> set[str]:
    """Every name a `--dim` could give for one value's shape.

    A `dim_param` is usually a plain name, but ORT writes product
    expressions (`2*batch`) into a shape as well, and what a `--dim` gives
    then is a factor of one, not the expression -- `resolve_dim` multiplies
    them back out. So the factors count as names too.
    """
    names = set()
    for dim in value.type.tensor_type.shape.dim:
        if not dim.HasField("dim_param"):
            continue
        names.add(dim.dim_param)
        factors = [part.strip() for part in dim.dim_param.split("*")]
        if len(factors) > 1:
            names |= {f for f in factors if not f.isdigit()}
    return names


def symbolic_dim_names(model) -> tuple[set[str], set[str]]:
    """`(on the inputs, only inside the graph)`: the names a --dim can settle.

    The inputs' names are the ones a user pins. A contrib export also names
    dims no input carries, in its outputs and `value_info` (`unk__7`, an
    internal `num_heads`); `pin_value` settles those from the same --dim
    values, so they are names too -- just not ones to suggest.
    """
    on_inputs: set[str] = set()
    for value in model.graph.input:
        on_inputs |= dim_param_names(value)
    interior: set[str] = set()
    for value in list(model.graph.output) + list(model.graph.value_info):
        interior |= dim_param_names(value)
    return on_inputs, interior - on_inputs


def check_dim_names(model, entries: list[str]) -> None:
    """Refuse a `--dim` naming a dimension the model does not have.

    Pinning a name nothing in the graph carries used to import the model
    unchanged and say nothing, so a mistyped name -- or a `--dim` for a
    model that was exported static all along -- looked like it had worked.
    The counterpart, a symbolic dim with no `--dim`, is the `unresolved`
    check in `main`.
    """
    on_inputs, interior = symbolic_dim_names(model)
    given = [entry.partition("=")[0] for entry in entries]
    unknown = [name for name in dict.fromkeys(given) if name not in on_inputs | interior]
    if not unknown:
        return
    named = ", ".join(unknown)
    plural = "dimensions" if len(unknown) > 1 else "a dimension"
    if not on_inputs and not interior:
        raise SystemExit(
            f"error: --dim names {plural} this model does not have: {named}\n"
            "       every dimension of its inputs is already a fixed size -- this "
            "model is\n       static, so there is nothing for --dim to settle. "
            "Import it with no --dim."
        )
    lines = [
        f"error: --dim names {plural} this model does not have: {named}",
        "       its inputs leave these symbolic: "
        + (", ".join(sorted(on_inputs)) if on_inputs else "(none)"),
    ]
    if interior:
        lines.append(
            "       named inside the graph, not on an input: " + ", ".join(sorted(interior))
        )
    lines.append("       correct the name, or drop that --dim.")
    raise SystemExit("\n".join(lines))


def pin_value(
    value, shape: dict[str, int], unresolved: set[str], ranged=frozenset()
) -> None:
    for dim in value.type.tensor_type.shape.dim:
        if not dim.HasField("dim_param") or dim.dim_param in ranged:
            continue
        resolved = resolve_dim(dim.dim_param, shape)
        if resolved is None:
            unresolved.add(dim.dim_param)
            continue
        dim.Clear()
        dim.dim_value = resolved


def has_contrib_ops(model) -> bool:
    return any(
        node.domain == "com.microsoft" or node.op_type in CONTRIB_OPS
        for node in model.graph.node
    )


def drop_trailing_empty_inputs(model) -> int:
    """Removes explicitly-unset trailing optional inputs. See step 2."""
    dropped = 0
    for node in model.graph.node:
        while len(node.input) > 0 and node.input[-1] == "":
            del node.input[-1]
            dropped += 1
    return dropped


def split_skip_layernorm(model, onnx) -> int:
    """`SkipSimplifiedLayerNormalization` -> `Add` + `SimplifiedLayerNormalization`.

    ORT's node takes (input, skip, gamma) and yields (output, mean, inv_std,
    input_plus_skip). torch-mlir declines anything with more than two results,
    so the sum is computed by an explicit `Add` -- which is also the value the
    fourth result carries, so consumers of it bind to the `Add` directly.
    """
    from onnx import helper

    nodes = list(model.graph.node)
    rewritten = []
    count = 0
    for node in nodes:
        if node.op_type != "SkipSimplifiedLayerNormalization":
            rewritten.append(node)
            continue
        count += 1
        data, skip = node.input[0], node.input[1]
        gamma = node.input[2] if len(node.input) > 2 else None
        # The fourth result is the residual sum when the producer named it;
        # otherwise the Add needs a fresh name for its own result.
        summed = node.output[3] if len(node.output) > 3 and node.output[3] else (
            f"{node.name or node.output[0]}_skip_sum"
        )
        rewritten.append(
            helper.make_node("Add", [data, skip], [summed], name=f"{summed}_add")
        )
        norm_inputs = [summed] + ([gamma] if gamma else [])
        norm = helper.make_node(
            "SimplifiedLayerNormalization",
            norm_inputs,
            [node.output[0]],
            name=f"{node.output[0]}_norm",
        )
        for attribute in node.attribute:
            if attribute.name in ("epsilon", "axis"):
                norm.attribute.append(attribute)
        rewritten.append(norm)
    if count:
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    return count


def sample_for(value, shape: dict[str, int], overrides: dict[str, str], np, onnx):
    """Oracle input for one graph input.

    Heuristics, all overridable with `--input NAME=KIND`: a name mentioning
    `mask` gets ones (a zero mask can make attention's softmax degenerate),
    `position` gets an arange, another integer input gets small token ids, and
    a float input gets uniform noise -- or nothing at all when an extent is
    zero, which is what an empty KV cache looks like on a prefill.
    """
    tensor = value.type.tensor_type
    # A dim left symbolic by a `--dim NAME=LO:HI` range is sampled at the value
    # `shape` carries for it (`--sample`, else HI).
    dims = [
        shape[d.dim_param] if d.HasField("dim_param") else d.dim_value
        for d in tensor.shape.dim
    ]
    is_int = tensor.elem_type in (
        onnx.TensorProto.INT64,
        onnx.TensorProto.INT32,
    )
    # float16 is here because a natively-half export (torchvision `.half()`,
    # the recipe `tools/export_onnx.py` uses) declares half *inputs*, and
    # ONNX Runtime refuses an f32 array for one -- "Unexpected input data
    # type. Actual: (tensor(float)), expected: (tensor(float16))". Falling
    # back to f32 for an unrecognized float type is deliberate: bf16 and the
    # 8-bit float types have no numpy equivalent to sample into.
    dtype = {
        onnx.TensorProto.INT64: np.int64,
        onnx.TensorProto.INT32: np.int32,
        onnx.TensorProto.FLOAT16: np.float16,
    }.get(tensor.elem_type, np.float32)
    kind = overrides.get(value.name)
    if kind is None:
        lowered = value.name.lower()
        if 0 in dims:
            kind = "zeros"
        elif "mask" in lowered:
            kind = "ones"
        elif "position" in lowered:
            kind = "arange"
        elif is_int:
            kind = "ids"
        else:
            kind = "uniform"

    # crc32, not hash(): Python randomizes string hashing per process, so
    # hash() here would generate different inputs on every run and the
    # oracle would not be comparable with anything produced by another.
    rng = np.random.default_rng(zlib.crc32(value.name.encode()))
    if kind == "zeros":
        return np.zeros(dims, dtype=dtype)
    if kind == "ones":
        return np.ones(dims, dtype=dtype)
    if kind == "arange":
        return np.arange(int(np.prod(dims)), dtype=dtype).reshape(dims)
    if kind == "ids":
        return rng.integers(0, 1000, size=dims).astype(dtype)
    return rng.uniform(-1.0, 1.0, size=dims).astype(dtype)


def wrap_rank3_rotary_embedding(model, onnx, shapes) -> int:
    """Routes rank-3 `RotaryEmbedding` through the rank-4 entry point.

    torch-mlir's `ConvertOnnxVariantRotaryEmbeddingOp` accepts rank-3 or
    rank-4 input and **its rank-3 path is wrong**: it goes from
    `[batch, seq, heads*head_size]` to `[batch, heads, seq, head_size]` with a
    `tensor.reshape`, which reinterprets the row-major buffer instead of
    transposing the seq and head axes. The element at true (seq `s`, head `n`)
    is then visited at reinterpreted sequence index `(heads*s + n) mod seq`
    and gets that position's rotation; only pairs where
    `(heads*s + n) mod seq == s` survive, which on Qwen3-0.6B is 8 of 1024.
    The symptom is logits uncorrelated with the reference while every
    non-attention output looks fine.

    The rank-4 entry point skips that reshape and is correct, so each node is
    wrapped: `Reshape [B,S,H] -> [B,S,n,hs]`, `Transpose perm=[0,2,1,3]`,
    RotaryEmbedding, `Transpose` back, `Reshape` back. `head_size` is
    `2 * cos_cache.shape[1]`. ONNX Runtime computes the wrapped graph
    bit-identically to the unwrapped one, which is what makes this a
    workaround rather than a change of model.

    Upstream bug, worked around here, not fixed: a real fix is a transpose
    instead of the reshape in that pattern, and a rebuilt libIREECompiler.so.
    """
    from onnx import helper, numpy_helper
    import numpy as np

    # The intermediates carry the rotated tensor's element type: f16 in an
    # fp16 export, where declaring them FLOAT makes ONNX Runtime refuse the
    # graph.
    elem_types = {
        v.name: v.type.tensor_type.elem_type
        for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]
        if v.type.HasField("tensor_type") and v.type.tensor_type.elem_type
    }

    nodes = list(model.graph.node)
    rewritten = []
    count = 0
    for node in nodes:
        if node.op_type != "RotaryEmbedding":
            rewritten.append(node)
            continue
        source = shapes.get(node.input[0])
        cos = shapes.get(node.input[2]) if len(node.input) > 2 else None
        elem_type = elem_types.get(node.input[0]) or elem_types.get(node.output[0])
        if not source or len(source) != 3 or not cos or len(cos) != 2 or not elem_type:
            # Already rank 4, or a shape this cannot reason about: leave it
            # alone rather than wrap something that is not the broken form.
            rewritten.append(node)
            continue
        batch, seq, hidden = source
        head_size = 2 * cos[1]
        if head_size <= 0 or hidden % head_size:
            rewritten.append(node)
            continue
        heads = hidden // head_size
        count += 1

        tag = node.output[0]
        split_shape = f"{tag}_rope_split_shape"
        merge_shape = f"{tag}_rope_merge_shape"
        model.graph.initializer.append(
            numpy_helper.from_array(
                np.array([batch, seq, heads, head_size], dtype=np.int64), split_shape
            )
        )
        model.graph.initializer.append(
            numpy_helper.from_array(
                np.array([batch, seq, hidden], dtype=np.int64), merge_shape
            )
        )

        split, permuted, rotated, unpermuted = (
            f"{tag}_rope_split",
            f"{tag}_rope_bnsh",
            f"{tag}_rope_rotated",
            f"{tag}_rope_bsnh",
        )
        rewritten.append(
            helper.make_node("Reshape", [node.input[0], split_shape], [split])
        )
        rewritten.append(
            helper.make_node("Transpose", [split], [permuted], perm=[0, 2, 1, 3])
        )
        rank4 = helper.make_node(
            "RotaryEmbedding",
            [permuted] + list(node.input[1:]),
            [rotated],
            name=f"{tag}_rope_rank4",
        )
        rank4.attribute.extend(node.attribute)
        rank4.domain = node.domain
        rewritten.append(rank4)
        rewritten.append(
            helper.make_node("Transpose", [rotated], [unpermuted], perm=[0, 2, 1, 3])
        )
        rewritten.append(
            helper.make_node("Reshape", [unpermuted, merge_shape], [node.output[0]])
        )

        # RotaryEmbedding has no ONNX schema, so inference cannot type any of
        # these; declaring them by hand is the same requirement as step 2.
        for name, dims in (
            (split, [batch, seq, heads, head_size]),
            (permuted, [batch, heads, seq, head_size]),
            (rotated, [batch, heads, seq, head_size]),
            (unpermuted, [batch, seq, heads, head_size]),
        ):
            model.graph.value_info.append(
                helper.make_tensor_value_info(name, elem_type, dims)
            )
    if count:
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    return count


class NodeEmitter:
    """Builds the plain-op replacement of one node: fresh names under one prefix,
    small constants as initializers (one per distinct value)."""

    def __init__(self, prefix: str, np):
        from onnx import helper, numpy_helper

        self.prefix, self.np = prefix, np
        self.helper, self.numpy_helper = helper, numpy_helper
        self.nodes, self.initializers = [], []
        self.constants = {}
        self.count = 0

    def fresh(self, tag: str) -> str:
        self.count += 1
        return f"{self.prefix}/{tag}_{self.count}"

    def const(self, value, dtype) -> str:
        array = self.np.asarray(value, dtype=dtype)
        key = (array.dtype.str, array.shape, array.tobytes())
        if key not in self.constants:
            name = self.fresh("const")
            self.initializers.append(self.numpy_helper.from_array(array, name))
            self.constants[key] = name
        return self.constants[key]

    def ints(self, value) -> str:
        return self.const(value, self.np.int64)

    def op(self, op_type: str, inputs, output: str | None = None, **attrs) -> str:
        output = output or self.fresh(op_type)
        self.nodes.append(
            self.helper.make_node(op_type, list(inputs), [output], name=self.fresh(f"{op_type}_node"), **attrs)
        )
        return output

    def slice(self, x: str, start: int, end: int, axis: int) -> str:
        return self.op("Slice", [x, self.ints([start]), self.ints([end]), self.ints([axis])])

    def reshape(self, x: str, shape, output: str | None = None) -> str:
        return self.op("Reshape", [x, self.ints(list(shape))], output)


def static_dims(model) -> dict[str, list[int]]:
    """Name -> dims for every value whose shape is fully static (initializers too)."""
    dims = {}
    for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if static_shape(v):
            dims[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
    for tensor in model.graph.initializer:
        dims[tensor.name] = list(tensor.dims)
    return dims


def elem_types(model) -> dict[str, int]:
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
        if v.type.HasField("tensor_type") and v.type.tensor_type.elem_type
    }
    types.update({t.name: t.data_type for t in model.graph.initializer})
    return types


ATTENTION_FLOAT_TYPES = (1, 10)  # TensorProto.FLOAT, FLOAT16


def emit_attention(e, q, k, v, *, batch, heads, kv_heads, seq, total, head_size, v_head_size, scale, dtype,
                   softcap=0.0, bias=None, bias_dims=None, mask=None, mask_batch=1, mask_fill=None,
                   sink=None, output=None) -> str:
    """softmax(Q K^T * scale [softcapped, + bias, masked]) V, in plain ONNX ops.

    q is [B, H, S, D], k [B, Hkv, T, D] and v [B, Hkv, T, Dv]: each group of
    H / Hkv consecutive query heads shares one key/value head, so Q is viewed
    as [B, Hkv, G*S, D] (a reshape, no copy) and every MatMul is a plain
    batched one. The scores are viewed as [B, Hkv, G, S, T] for the bias, the
    mask and the softmax. `mask` is a bool [mask_batch, S, T], true where a
    key is attended; the others get `mask_fill` (the dtype's lowest finite
    value by default, which exp sends to exactly 0). `sink` is a [H] logit
    that joins each row's softmax denominator and nothing else (ONNX Runtime's
    head_sink; smooth_softmax is a sink of 0). Returns [B, S, H*Dv].
    """
    np = e.np
    groups = heads // kv_heads
    rows = e.reshape(q, [batch, kv_heads, groups * seq, head_size])
    scores = e.op("MatMul", [rows, e.op("Transpose", [k], perm=[0, 1, 3, 2])])
    scores = e.op("Mul", [scores, e.const(scale, dtype)])
    scores = e.reshape(scores, [batch, kv_heads, groups, seq, total])
    if softcap:
        cap = e.const(softcap, dtype)
        scores = e.op("Mul", [e.op("Tanh", [e.op("Div", [scores, cap])]), cap])
    if bias is not None:
        bias_batch, bias_heads = bias_dims[0], bias_dims[1]
        per_head = bias_heads == heads
        scores = e.op("Add", [scores, e.reshape(bias, [bias_batch, kv_heads if per_head else 1,
                                                       groups if per_head else 1, seq, total])])
    if mask is not None:
        fill = np.finfo(dtype).min if mask_fill is None else mask_fill
        scores = e.op("Where", [e.reshape(mask, [mask_batch, 1, 1, seq, total]), scores, e.const(fill, dtype)])
    if sink is not None:
        column = e.op("Expand", [e.reshape(sink, [1, kv_heads, groups, 1, 1]),
                                 e.ints([batch, kv_heads, groups, seq, 1])])
        probs = e.op("Softmax", [e.op("Concat", [scores, column], axis=4)], axis=-1)
        probs = e.slice(probs, 0, total, 4)
    else:
        probs = e.op("Softmax", [scores], axis=-1)
    out = e.op("MatMul", [e.reshape(probs, [batch, kv_heads, groups * seq, total]), v])
    out = e.op("Transpose", [e.reshape(out, [batch, heads, seq, v_head_size])], perm=[0, 2, 1, 3])
    return e.reshape(out, [batch, seq, heads * v_head_size], output)


def emit_rotary(e, x, cos, sin, *, batch, seq, heads, head_size, rotary_dim, interleaved) -> str:
    """ONNX Runtime's rotary embedding on x [B, S, H, D], cos/sin gathered to [B, S, R/2].

    The first R = rotary_dim channels rotate; the rest pass through. Halves
    pair channel i with i + R/2; interleaved pairs 2i with 2i + 1.
    """
    half = rotary_dim // 2
    rotated = x if rotary_dim == head_size else e.slice(x, 0, rotary_dim, 3)
    if interleaved:
        pairs = e.reshape(rotated, [batch, seq, heads, half, 2])
        x1, x2 = e.slice(pairs, 0, 1, 4), e.slice(pairs, 1, 2, 4)
        c, s = e.reshape(cos, [batch, seq, 1, half, 1]), e.reshape(sin, [batch, seq, 1, half, 1])
        axis = 4
    else:
        x1, x2 = e.slice(rotated, 0, half, 3), e.slice(rotated, half, rotary_dim, 3)
        c, s = e.reshape(cos, [batch, seq, 1, half]), e.reshape(sin, [batch, seq, 1, half])
        axis = 3
    first = e.op("Sub", [e.op("Mul", [x1, c]), e.op("Mul", [x2, s])])
    second = e.op("Add", [e.op("Mul", [x2, c]), e.op("Mul", [x1, s])])
    rotated = e.op("Concat", [first, second], axis=axis)
    if interleaved:
        rotated = e.reshape(rotated, [batch, seq, heads, rotary_dim])
    if rotary_dim == head_size:
        return rotated
    return e.op("Concat", [rotated, e.slice(x, rotary_dim, head_size, 3)], axis=3)


# The GroupQueryAttention form torch-mlir's own pattern lowers, and computes as
# ONNX Runtime does: separate Q, K and V, past and present, no window, no
# softcap, no sink. Everything else is decomposed (or, when the decomposition
# does not cover it either, left for torch-mlir to refuse with a warning).
GQA_TORCH_MLIR_ATTRS = frozenset(
    {"do_rotary", "kv_num_heads", "local_window_size", "num_heads", "rotary_interleaved", "scale",
     "smooth_softmax", "softcap", "causal"}
)


def torch_mlir_lowers_gqa(node, attrs) -> bool:
    rotary = attrs.get("do_rotary", 0)
    return (
        len(node.input) == (9 if rotary else 7)
        and all(node.input)
        and attrs.get("local_window_size", -1) == -1
        and attrs.get("softcap", 0.0) == 0.0
        and attrs.get("smooth_softmax", -1) <= 0
        and attrs.get("causal", 1) == 1
        and set(attrs) <= GQA_TORCH_MLIR_ATTRS
        and len([o for o in node.output if o]) <= 3
    )


def decompose_group_query_attention(model, onnx) -> tuple[int, list[str]]:
    """Rewrites each `GroupQueryAttention` torch-mlir would refuse as plain ONNX ops.

    torch-mlir's pattern takes only the 7- and 9-input forms with no sliding
    window, softcap or smooth softmax. In the onnx-community survey that is
    a minority: Gemma 3/3n/4, LFM, Qwen3.5, granite-speech, Voxtral, Olmo 3,
    Trinity and tiny-aya write `local_window_size` or the 11-input form with
    `position_ids` and `attention_bias` (27 graphs, the top refusal left after
    shape completion). This computes what ONNX Runtime's CPU kernel computes,
    for the non-shared KV cache (present = past + this step):

      T_b      = seqlens_k[b] + 1          tokens in the cache after this step
      past_b   = max(T_b - S, 0)           where this step's rows go (0 for a prompt)
      pos(b,s) = past_b + s                a query row's absolute position
      key j is attended by row s iff j <= pos(b,s)        (causal=1)
                                 and j > pos(b,s) - W      (local_window_size W > 0: W keys)
                 or iff j < T_b                            (causal=0)

    Rotary (do_rotary=1) rotates Q and K at `position_ids`, or pos(b,s)
    without them, from cos/sin_cache, half-split or interleaved, a leading
    2*cos_cache.shape[1] channels of each head. The present cache is the past
    padded by S rows with this step's K/V scattered in at past_b, as
    torch-mlir's own lowering does. `attention_bias` is added after scale
    and softcap, before the mask; `head_sink` or smooth_softmax adds a term
    to each row's softmax denominator. The query may be packed QKV.

    Not covered, so left in place with a reason: quantized caches,
    `sliding_window_cache`, `query_seqlens`, the q/k norm inputs, `qk_output`.
    Returns the number rewritten and the reasons for those left alone.
    """
    import numpy as np
    from onnx import TensorProto, helper

    dims, types = static_dims(model), elem_types(model)
    opset = default_opset(model)
    rewritten, refused, count = [], [], 0
    for node in model.graph.node:
        if node.op_type != "GroupQueryAttention":
            rewritten.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        attrs = {k: v.decode() if isinstance(v, bytes) else v for k, v in attrs.items()}
        if torch_mlir_lowers_gqa(node, attrs):
            rewritten.append(node)
            continue

        def given(i):
            return node.input[i] if len(node.input) > i and node.input[i] else None

        def shape(i):
            return dims.get(given(i)) if given(i) else None

        heads, kv_heads = attrs.get("num_heads", 0), attrs.get("kv_num_heads", 0)
        rotary, interleaved = attrs.get("do_rotary", 0), attrs.get("rotary_interleaved", 0)
        window, causal = attrs.get("local_window_size", -1), attrs.get("causal", 1)
        query, past_key = shape(0), shape(3)
        reason = None
        if any(given(i) for i in range(12, 17)):
            reason = "quantized cache scales, q/k norm weights or query_seqlens"
        elif attrs.get("sliding_window_cache", 0) or attrs.get("qk_output", 0) or (
                len(node.output) > 3 and node.output[3]):
            reason = "sliding_window_cache or qk_output"
        elif attrs.get("kv_cache_bit_width") or attrs.get("k_quant_type", "NONE") != "NONE" or (
                attrs.get("v_quant_type", "NONE") != "NONE"):
            reason = "a quantized KV cache"
        elif opset < 13:
            reason = f"opset {opset} (the decomposition needs 13)"
        elif types.get(node.input[0]) not in ATTENTION_FLOAT_TYPES:
            reason = "a query that is not f32 or f16"
        elif not heads or not kv_heads or heads % kv_heads:
            reason = f"num_heads {heads} / kv_num_heads {kv_heads}"
        elif not query or len(query) != 3:
            reason = "a query without a static rank-3 type"
        elif bool(given(1)) != bool(given(2)) or bool(given(3)) != bool(given(4)):
            reason = "key without value, or past_key without past_value"
        elif given(3) and (not past_key or len(past_key) != 4):
            reason = "past_key without a static rank-4 type"
        elif not given(5):
            reason = "no seqlens_k"
        if reason:
            refused.append(f"{node.name or node.output[0]}: {reason}")
            rewritten.append(node)
            continue

        batch, seq, width = query
        packed = not given(1)
        head_size = width // (heads + 2 * kv_heads) if packed else width // heads
        past = past_key[2] if given(3) else 0
        total = past + seq
        dtype = helper.tensor_dtype_to_np_dtype(types[node.input[0]])
        rotary_dim = 2 * shape(7)[1] if rotary and shape(7) and len(shape(7)) == 2 else 0
        bias_dims = shape(10)
        if packed and width != (heads + 2 * kv_heads) * head_size:
            reason = f"packed QKV width {width} for {heads}+2*{kv_heads} heads"
        elif not packed and (shape(1) != [batch, seq, kv_heads * head_size] or shape(2) is None
                             or shape(2)[:2] != [batch, seq] or shape(2)[2] % kv_heads):
            reason = f"key/value shapes {shape(1)}/{shape(2)} for query {query}"
        elif given(3) and past_key[:2] + past_key[3:] != [batch, kv_heads, head_size]:
            reason = f"past_key {past_key} for {kv_heads} heads of {head_size}"
        elif rotary and (not rotary_dim or rotary_dim > head_size or not given(8)):
            reason = f"rotary caches {shape(7)}/{shape(8)} for head size {head_size}"
        elif given(10) and (not bias_dims or len(bias_dims) != 4 or bias_dims[0] not in (1, batch)
                            or bias_dims[1] not in (1, heads) or bias_dims[2:] != [seq, total]):
            reason = f"attention_bias {bias_dims} for [{batch}, {heads}, {seq}, {total}]"
        elif given(11) and shape(11) != [heads]:
            reason = f"head_sink {shape(11)} for {heads} heads"
        elif causal not in (0, 1) or (not causal and window > 0):
            reason = f"causal={causal} with local_window_size={window}"
        if reason:
            refused.append(f"{node.name or node.output[0]}: {reason}")
            rewritten.append(node)
            continue

        e = NodeEmitter(f"{node.name or node.output[0]}/decomposed", np)
        v_head_size = head_size if packed else shape(2)[2] // kv_heads
        if packed:
            q = e.slice(node.input[0], 0, heads * head_size, 2)
            k = e.slice(node.input[0], heads * head_size, (heads + kv_heads) * head_size, 2)
            v = e.slice(node.input[0], (heads + kv_heads) * head_size, (heads + 2 * kv_heads) * head_size, 2)
        else:
            q, k, v = node.input[0], node.input[1], node.input[2]
        q = e.reshape(q, [batch, seq, heads, head_size])
        k = e.reshape(k, [batch, seq, kv_heads, head_size])
        v = e.reshape(v, [batch, seq, kv_heads, v_head_size])

        cached = e.op("Add", [e.op("Cast", [node.input[5]], to=TensorProto.INT64), e.ints(1)])  # T_b, [B]
        start = e.op("Max", [e.op("Sub", [cached, e.ints(seq)]), e.ints(0)])  # past_b, [B]
        positions = e.op("Add", [e.reshape(start, [batch, 1]), e.ints(np.arange(seq).reshape(1, seq))])  # [B, S]
        if rotary:
            at = given(9) or positions
            cos, sin = e.op("Gather", [node.input[7], at]), e.op("Gather", [node.input[8], at])
            spec = dict(batch=batch, seq=seq, head_size=head_size, rotary_dim=rotary_dim, interleaved=interleaved)
            q = emit_rotary(e, q, cos, sin, heads=heads, **spec)
            k = emit_rotary(e, k, cos, sin, heads=kv_heads, **spec)
        q = e.op("Transpose", [q], perm=[0, 2, 1, 3])

        presents = []
        for i, current, size in ((1, k, head_size), (2, v, v_head_size)):
            out = node.output[i] if len(node.output) > i and node.output[i] else None
            current = e.op("Transpose", [current], perm=[0, 2, 1, 3], output=None if past else out)
            if past:
                rows = e.op("Add", [e.reshape(start, [batch, 1, 1, 1]),
                                    e.ints(np.arange(seq).reshape(1, 1, seq, 1))])
                rows = e.op("Expand", [rows, e.ints([batch, kv_heads, seq, size])])
                padded = e.op("Pad", [node.input[2 + i], e.ints([0, 0, 0, 0, 0, 0, seq, 0])])
                current = e.op("ScatterElements", [padded, rows, current], out, axis=2)
            presents.append(current)

        keys = e.ints(np.arange(total).reshape(1, 1, total))
        if causal:
            row = e.reshape(positions, [batch, seq, 1])
            mask = e.op("LessOrEqual", [keys, row])
            if window > 0:
                mask = e.op("And", [mask, e.op("Greater", [keys, e.op("Sub", [row, e.ints(window)])])])
            mask = e.op("Expand", [mask, e.ints([batch, seq, total])])
        else:
            mask = e.op("Less", [keys, e.reshape(cached, [batch, 1, 1])])
            mask = e.op("Expand", [mask, e.ints([batch, seq, total])])

        sink = given(11)
        if sink is None and attrs.get("smooth_softmax", -1) > 0:
            sink = e.const(np.zeros(heads), dtype)
        scale = attrs.get("scale", 0.0) or 1.0 / float(np.sqrt(head_size))
        emit_attention(
            e, q, presents[0], presents[1], batch=batch, heads=heads, kv_heads=kv_heads, seq=seq, total=total,
            head_size=head_size, v_head_size=v_head_size, scale=scale, dtype=dtype,
            softcap=attrs.get("softcap", 0.0), bias=given(10), bias_dims=bias_dims, mask=mask, mask_batch=batch,
            sink=sink, output=node.output[0],
        )
        rewritten.extend(e.nodes)
        model.graph.initializer.extend(e.initializers)
        count += 1
    if count:
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    return count, refused


def decompose_multi_head_attention(model, onnx) -> tuple[int, list[str]]:
    """Rewrites each `MultiHeadAttention` as plain ONNX ops; torch-mlir has no lowering.

    The onnx-community survey found it in 23 repos (embeddinggemma, Cohere's
    transcribe encoder, ...): separate 3-D Q, K and V, usually with an
    `attention_bias`. Covered: the input-projection `bias`, a
    `key_padding_mask` of shape [B], [B, T] or [B, S, T], `attention_bias`,
    `unidirectional`, and past_key/past_value concatenated in front of this
    step's (present = past + this step). Masked scores are replaced by
    `mask_filter_value` (-10000 by default), as ONNX Runtime does. Not covered,
    so left in place with a reason: packed QKV or KV, a 4-D key (a cache passed
    in key's place), buffer sharing (`past_sequence_length`),
    `cache_indirection`, the qk output.
    """
    import numpy as np
    from onnx import TensorProto, helper

    dims, types = static_dims(model), elem_types(model)
    opset = default_opset(model)
    rewritten, refused, count = [], [], 0
    for node in model.graph.node:
        if node.op_type != "MultiHeadAttention":
            rewritten.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}

        def given(i):
            return node.input[i] if len(node.input) > i and node.input[i] else None

        def shape(i):
            return dims.get(given(i)) if given(i) else None

        heads = attrs.get("num_heads", 0)
        query, key, value = shape(0), shape(1), shape(2)
        reason = None
        if given(8) or given(9) or (len(node.output) > 3 and node.output[3]):
            reason = "past_sequence_length, cache_indirection or the qk output"
        elif opset < 13:
            reason = f"opset {opset} (the decomposition needs 13)"
        elif types.get(node.input[0]) not in ATTENTION_FLOAT_TYPES:
            reason = "a query that is not f32 or f16"
        elif not heads or not query or len(query) != 3 or query[2] % heads:
            reason = f"query {query} for {heads} heads"
        elif not key or not value or len(key) != 3 or len(value) != 3:
            reason = f"key/value {key}/{value} (packed or 4-D forms are not covered)"
        elif key[2] != query[2] or key[:2] != value[:2] or key[0] != query[0] or value[2] % heads:
            reason = f"key/value {key}/{value} for query {query}"
        elif bool(given(6)) != bool(given(7)):
            reason = "past_key without past_value"
        if reason:
            refused.append(f"{node.name or node.output[0]}: {reason}")
            rewritten.append(node)
            continue
        batch, seq, width = query
        length, v_width = key[1], value[2]
        head_size, v_head_size = width // heads, v_width // heads
        past = shape(6)[2] if given(6) and shape(6) and len(shape(6)) == 4 else 0
        total = past + length
        dtype = helper.tensor_dtype_to_np_dtype(types[node.input[0]])
        padding, bias_dims = shape(4), shape(5)
        if given(6) and (shape(6) != [batch, heads, past, head_size]
                         or shape(7) != [batch, heads, past, v_head_size]):
            reason = f"past_key/past_value {shape(6)}/{shape(7)}"
        elif given(3) and shape(3) != [2 * width + v_width]:
            reason = f"bias {shape(3)} for widths {width}+{width}+{v_width}"
        elif given(4) and padding not in ([batch], [batch, total], [batch, seq, total]):
            reason = f"key_padding_mask {padding}"
        elif given(5) and (not bias_dims or len(bias_dims) != 4 or bias_dims[0] not in (1, batch)
                           or bias_dims[1] not in (1, heads) or bias_dims[2:] != [seq, total]):
            reason = f"attention_bias {bias_dims} for [{batch}, {heads}, {seq}, {total}]"
        if reason:
            refused.append(f"{node.name or node.output[0]}: {reason}")
            rewritten.append(node)
            continue

        e = NodeEmitter(f"{node.name or node.output[0]}/decomposed", np)
        q, k, v = node.input[0], node.input[1], node.input[2]
        if given(3):
            q = e.op("Add", [q, e.slice(node.input[3], 0, width, 0)])
            k = e.op("Add", [k, e.slice(node.input[3], width, 2 * width, 0)])
            v = e.op("Add", [v, e.slice(node.input[3], 2 * width, 2 * width + v_width, 0)])
        q = e.op("Transpose", [e.reshape(q, [batch, seq, heads, head_size])], perm=[0, 2, 1, 3])
        presents = []
        for i, current, size in ((1, k, head_size), (2, v, v_head_size)):
            out = node.output[i] if len(node.output) > i and node.output[i] else None
            current = e.reshape(current, [batch, length, heads, size])
            current = e.op("Transpose", [current], perm=[0, 2, 1, 3], output=None if past else out)
            if past:
                current = e.op("Concat", [node.input[5 + i], current], out, axis=2)
            presents.append(current)

        masks = []
        if attrs.get("unidirectional", 0):
            causal = np.arange(total)[None, :] <= (past + np.arange(seq))[:, None]
            masks.append(e.const(causal.reshape(1, seq, total), np.bool_))
        if given(4):
            if padding == [batch]:
                lengths = e.reshape(e.op("Cast", [node.input[4]], to=TensorProto.INT64), [batch, 1, 1])
                masks.append(e.op("Less", [e.ints(np.arange(total).reshape(1, 1, total)), lengths]))
            else:
                flag = e.op("Cast", [node.input[4]], to=TensorProto.BOOL)
                masks.append(e.reshape(flag, [batch, 1, total]) if len(padding) == 2 else flag)
        mask, mask_batch = None, 1
        if masks:
            mask = masks[0] if len(masks) == 1 else e.op("And", masks)
            mask_batch = batch if given(4) else 1
            mask = e.op("Expand", [mask, e.ints([mask_batch, seq, total])])
        scale = attrs.get("scale", 0.0) or 1.0 / float(np.sqrt(head_size))
        emit_attention(
            e, q, presents[0], presents[1], batch=batch, heads=heads, kv_heads=heads, seq=seq, total=total,
            head_size=head_size, v_head_size=v_head_size, scale=scale, dtype=dtype, bias=given(5),
            bias_dims=bias_dims, mask=mask, mask_batch=mask_batch,
            mask_fill=attrs.get("mask_filter_value", -10000.0), output=node.output[0],
        )
        rewritten.extend(e.nodes)
        model.graph.initializer.extend(e.initializers)
        count += 1
    if count:
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    return count, refused


HALF_TYPES = (10, 16)  # TensorProto.FLOAT16, TensorProto.BFLOAT16
FLOAT = 1  # TensorProto.FLOAT


class _Widener:
    """Shared bookkeeping for the f16 -> f32 rewrites below: element types,
    and `value_info` for every new f32 edge, copied from the f16 edge it
    shadows so the contrib path (which cannot re-run inference) still types it.
    """

    def __init__(self, model):
        graph = model.graph
        self.model = model
        self.values = {
            v.name: v
            for v in [*graph.input, *graph.value_info, *graph.output]
            if v.type.HasField("tensor_type")
        }
        self.types = {name: v.type.tensor_type.elem_type for name, v in self.values.items()}
        self.constants = {}
        for initializer in graph.initializer:
            self.types[initializer.name] = initializer.data_type
            self.constants[initializer.name] = initializer
        for node in graph.node:
            if node.op_type == "Constant" and node.output:
                for attribute in node.attribute:
                    if attribute.name == "value":
                        self.types[node.output[0]] = attribute.t.data_type
                        self.constants[node.output[0]] = attribute.t

    def declare(self, name: str, wide: str) -> None:
        if name in self.values:
            info = type(self.values[name])()
            info.CopyFrom(self.values[name])
            info.name = wide
            info.type.tensor_type.elem_type = FLOAT
            self.model.graph.value_info.append(info)

    def is_scalar(self, name: str, value: float) -> bool:
        from onnx import numpy_helper

        tensor = self.constants.get(name)
        if tensor is None:
            return False
        array = numpy_helper.to_array(tensor)
        return array.size == 1 and float(array.reshape(-1)[0]) == value


def widen_half_layernorm(model) -> int:
    """Runs a decomposed f16/bf16 LayerNorm's statistics in f32, as ONNX Runtime does.

    ISSUES.md C14. The HuggingFace float16 converter leaves LayerNorm
    decomposed, all in f16:

        m = ReduceMean(x); d = x - m; v = ReduceMean(Pow(d, 2))
        n = d / Sqrt(v + eps)        # then n * gamma + beta

    That graph is **not computable in f16**. `Pow(d, 2)` overflows once
    |x - mean| passes 256, and the variance sum overflows once a row's sum of
    squares passes 65504. On `vit-base-patch16-224-ONNX`'s `model_fp16.onnx`
    both happen from layer 5 on: the residual stream reaches 304 at layer 4's
    output and 1500 by layer 8, and the variance is INF on 5 of 197 tokens at
    layer 5, 13 at layer 6, and all 197 at layer 11. `d / INF` is 0, the outlier
    tokens normalize to the bias, and the logits come out wrong (max|diff| 6.0
    against the f32 oracle, top-1 600 instead of 767). ONNX Runtime gets it
    right only by accident of coverage: its CPU provider has no f16 kernel for
    `Pow`, `Sqrt` or `ReduceMean`, so `InsertCastTransformer` wraps them in
    `Cast` and its duplicate-cast removal leaves the whole chain, input `Cast`
    through the final `Add`, in f32. IREE computes the f16 graph as written,
    and the f16 answer is INF.

    This does what ONNX Runtime does: `Cast` `x` to f32, compute `m` through
    `n` in f32 -- and the `* gamma + beta` after it, when there is one --
    then `Cast` the last result back. Op for op that is ORT's own f32 region.
    The chain's f16 constants get f32 initializer copies. Any intermediate
    something else reads is cast back under its own name. On the ViT: 25
    LayerNorms, and IREE's fp16 logits go from max|diff| 6.02 to 0.0098
    against the f32 oracle (ORT's own fp16 run is 0.034 from it), top-5
    identical.

    The result is for the importer, not for ORT: ORT's LayerNormFusion fuses
    the widened chain, absorbs its input `Cast`, and then refuses the graph
    for mixing f16 and f32. `main` builds the oracle from the unwidened
    `<stem>.pinned.onnx` and imports `<stem>.rewritten.onnx`. A chain that does not match exactly is
    left alone (and its `ReduceMean`s still go through `widen_half_reduce_mean`).

    Needs element types, so call it after shape inference (or with
    `value_info` pinned). Returns the number of LayerNorms rewritten.
    """
    from onnx import helper, numpy_helper

    w = _Widener(model)
    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output}
    readers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)
    graph_outputs = {o.name for o in graph.output}

    def made_by(name: str, op: str):
        node = producer.get(name)
        if node is not None and node.op_type == op and node.domain in ("", "ai.onnx"):
            return node
        return None

    def only_reader(name: str, op: str):
        nodes = readers.get(name, [])
        if len(nodes) == 1 and nodes[0].op_type == op and name not in graph_outputs:
            return nodes[0]
        return None

    chains = []
    claimed: set[int] = set()
    for variance in graph.node:
        if variance.op_type != "ReduceMean" or variance.domain not in ("", "ai.onnx"):
            continue
        power = made_by(variance.input[0], "Pow")
        if power is None or not w.is_scalar(power.input[1], 2.0):
            continue
        centred = made_by(power.input[0], "Sub")
        if centred is None:
            continue
        mean = made_by(centred.input[1], "ReduceMean")
        x = centred.input[0]
        if mean is None or mean.input[0] != x or w.types.get(x) not in HALF_TYPES:
            continue
        if list(mean.attribute) != list(variance.attribute) or mean.input[1:] != variance.input[1:]:
            continue  # the two reductions must be over the same axes
        plus_eps = only_reader(variance.output[0], "Add")
        if plus_eps is None:
            continue
        eps = [n for n in plus_eps.input if n != variance.output[0]]
        if len(eps) != 1 or eps[0] not in w.constants:
            continue
        root = only_reader(plus_eps.output[0], "Sqrt")
        if root is None:
            continue
        divide = only_reader(root.output[0], "Div")
        if divide is None or list(divide.input) != [centred.output[0], root.output[0]]:
            continue
        chain = [mean, centred, power, variance, plus_eps, root, divide]
        # The affine tail, when there is one: ONNX Runtime runs it in f32 too.
        # Left f16 it costs a few ulps (the reproducer's LayerNorm: 0.0039
        # against ORT, 0.00049 with it widened).
        scale = only_reader(divide.output[0], "Mul")
        if scale is not None and any(n in w.constants for n in scale.input if n != divide.output[0]):
            chain.append(scale)
            shift = only_reader(scale.output[0], "Add")
            if shift is not None and any(n in w.constants for n in shift.input if n != scale.output[0]):
                chain.append(shift)
        if any(id(n) in claimed for n in chain):
            continue
        claimed.update(id(n) for n in chain)
        chains.append((x, w.types[x], chain))

    if not chains:
        return 0

    replace: dict[int, list] = {}
    # f32 copies of the chain's f16 constants (exponent, epsilon, gamma, beta).
    wide_constants: dict[str, str] = {}
    for x, half, chain in chains:
        # Named after the chain, in case one tensor feeds two LayerNorms.
        wide = {x: f"{chain[0].output[0]}_x_f32"}
        w.declare(x, wide[x])
        members = {id(n) for n in chain}
        for index, node in enumerate(chain):
            block = []
            if index == 0:
                block.append(helper.make_node("Cast", [x], [wide[x]], to=FLOAT))
            clone = type(node)()
            clone.CopyFrom(node)
            for slot, name in enumerate(node.input):
                if name in wide:
                    clone.input[slot] = wide[name]
                elif name in w.constants and w.types.get(name) in HALF_TYPES:
                    if name not in wide_constants:
                        wide_constants[name] = f"{name}_f32"
                        array = numpy_helper.to_array(w.constants[name]).astype("float32")
                        graph.initializer.append(numpy_helper.from_array(array, wide_constants[name]))
                    clone.input[slot] = wide_constants[name]
            out = node.output[0]
            wide[out] = f"{out}_f32"
            clone.output[0] = wide[out]
            w.declare(out, wide[out])
            block.append(clone)
            outside = [r for r in readers.get(out, []) if id(r) not in members]
            if node is chain[-1] or outside or out in graph_outputs:
                block.append(helper.make_node("Cast", [wide[out]], [out], to=half))
            replace[id(node)] = block

    rewritten = []
    for node in graph.node:
        rewritten.extend(replace.get(id(node), [node]))
    del graph.node[:]
    graph.node.extend(rewritten)
    return len(chains)


def widen_half_reduce_mean(model) -> int:
    """Runs each remaining f16/bf16 `ReduceMean` in f32: `Cast` up, reduce, `Cast` back.

    torch-mlir lowers `onnx.ReduceMean` to `aten.mean.dim`, and
    `DecomposeAtenMeanDimOp` turns that into `aten.sum.dim_IntList` in the
    *result* dtype followed by a divide, so an f16 mean accumulates its sum in
    f16 and overflows to INF once the sum passes 65504 -- even though the mean
    itself is small (PyTorch eager accumulates a half sum in f32). The mean of
    768 values of 100.0 comes back INF; `tools/fixtures/c14_half_layernorm.py`
    is the reproducer. ONNX Runtime has no f16 `ReduceMean` on its CPU provider
    and computes it in f32, which is what this matches (the reproducer has ORT
    bit-identical on the rewritten graph, though the oracle is built from the
    unwidened one regardless).

    Run after `widen_half_layernorm`, whose reductions are already f32. Upstream
    torch-mlir behaviour, worked around here: a real fix accumulates half sums
    in f32 and needs a rebuilt libIREECompiler.so.

    Needs the input's element type, so call it after shape inference (or with
    `value_info` pinned). Returns the number of nodes rewritten.
    """
    from onnx import helper

    w = _Widener(model)
    rewritten = []
    count = 0
    for node in model.graph.node:
        half = w.types.get(node.input[0]) if node.input else None
        if node.op_type != "ReduceMean" or node.domain not in ("", "ai.onnx") or half not in HALF_TYPES:
            rewritten.append(node)
            continue
        count += 1
        source, result = node.input[0], node.output[0]
        wide_in, wide_out = f"{result}_f32_in", f"{result}_f32"
        rewritten.append(helper.make_node("Cast", [source], [wide_in], to=FLOAT))
        wide = type(node)()
        wide.CopyFrom(node)
        wide.input[0] = wide_in
        wide.output[0] = wide_out
        rewritten.append(wide)
        rewritten.append(helper.make_node("Cast", [wide_out], [result], to=half))
        w.declare(source, wide_in)
        w.declare(result, wide_out)
    if count:
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    return count


def widen_half_precision(model) -> tuple[int, int]:
    """Both rewrites, in the order they must run: (LayerNorms, ReduceMeans)."""
    return widen_half_layernorm(model), widen_half_reduce_mean(model)


# Element types a shape computation carries: `Gather(Shape(x), k)` and its
# kin are scalar extracts that torch-mlir folds into `aten.size.int`, not
# data movement, and stay as they are.
INDEX_TYPES = (6, 7)  # TensorProto.INT32, TensorProto.INT64


def slice_constant_gathers(model) -> int:
    """Rewrites `Gather(data, k)` with a constant scalar `k` as `Squeeze(Slice(data, k, k+1))`.

    ISSUES.md P15. torch-mlir lowers every `onnx.Gather` to a gather: a
    `linalg.generic` over the result that recomputes each element's source
    offset with `tensor.extract`. IREE names the dispatch
    `elementwise_broadcast_*` and, when a dim of `data` is not a constant,
    delinearizes the offset with a run-time divide per element. BLIP's
    vision attention splits Q, K and V out of a `[1, N, 3, 12, 64]` reshape
    with three such gathers per layer, and at a symbolic image size N is a
    run-time value: 46.8 ms of those dispatches at 384, against 12.5 ms with
    N the constant 577 (where the divides are multiplies). A constant index
    is only a window, though, and `Slice` + `Squeeze` say so:
    `tensor.extract_slice` + `tensor.collapse_shape`, which IREE folds into
    the consumer as an offset -- the same dispatch becomes the transpose
    after it, with no index arithmetic at all, static or symbolic.
    `tools/fixtures/p15_constant_gather.py` reproduces both forms.

    The copy is exact either way, so the result is bit-identical. Only a
    gather whose index is a scalar initializer or `Constant`, on the default
    domain, whose `data` has a known rank and a non-index element type: a
    1-element index *tensor* keeps its axis and is left alone, and so is
    shape arithmetic (`INDEX_TYPES`). A negative index is taken from the end,
    as Gather does. The `Squeeze` keeps the gather's name and output, so
    `rocket.onnx.node_outputs` and any `--place` rule naming the tensor still
    find it; the `Slice` is `<name>/slice`.

    Needs element types and ranks, so call it after shape inference (or with
    `value_info` pinned); it declares `value_info` for each new edge so the
    contrib path, which does not re-infer, still types it. Returns the number
    of gathers rewritten.
    """
    from onnx import helper, numpy_helper

    graph = model.graph
    w = _Widener(model)
    opset = next(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0
    )
    taken = {i.name for i in graph.initializer} | {o for n in graph.node for o in n.output}

    def fresh(name: str) -> str:
        base, n = name, 1
        while name in taken:
            name, n = f"{base}_{n}", n + 1
        taken.add(name)
        return name

    def int64s(name: str, values: list[int]) -> str:
        name = fresh(name)
        graph.initializer.append(helper.make_tensor(name, 7, [len(values)], values))
        return name

    rewritten = []
    count = 0
    indices = set()
    for index, node in enumerate(graph.node):
        info = w.values.get(node.input[0]) if node.input else None
        constant = w.constants.get(node.input[1]) if len(node.input) > 1 else None
        if (
            node.op_type != "Gather"
            or node.domain not in ("", "ai.onnx")
            or constant is None
            or len(constant.dims) != 0
            or constant.data_type not in INDEX_TYPES
            or info is None
            or not info.type.tensor_type.HasField("shape")
            or w.types.get(node.input[0]) in INDEX_TYPES
        ):
            rewritten.append(node)
            continue
        dims = info.type.tensor_type.shape.dim
        rank = len(dims)
        axis = next((a.i for a in node.attribute if a.name == "axis"), 0)
        axis = axis + rank if axis < 0 else axis
        if not 0 <= axis < rank:
            rewritten.append(node)
            continue
        k = int(numpy_helper.to_array(constant).reshape(-1)[0])
        # Gather takes k < 0 from the end; so does Slice, but its end bound
        # k + 1 is 0 at k = -1, which Slice would also count from the end.
        end = k + 1 if k != -1 else 2**63 - 1
        count += 1
        indices.add(node.input[1])
        name = node.name or f"Gather_{index}"
        window = fresh(f"{node.output[0]}/slice")
        axes = int64s(f"{name}/axes", [axis])
        rewritten.append(
            helper.make_node(
                "Slice",
                [node.input[0], int64s(f"{name}/starts", [k]), int64s(f"{name}/ends", [end]), axes],
                [window],
                name=f"{name}/slice",
            )
        )
        if opset >= 13:
            squeeze = helper.make_node("Squeeze", [window, axes], [node.output[0]], name=name)
        else:
            squeeze = helper.make_node("Squeeze", [window], [node.output[0]], name=name, axes=[axis])
        rewritten.append(squeeze)
        shaped = type(info)()
        shaped.CopyFrom(info)
        shaped.name = window
        shaped.type.tensor_type.shape.dim[axis].Clear()
        shaped.type.tensor_type.shape.dim[axis].dim_value = 1
        graph.value_info.append(shaped)
    if count:
        del graph.node[:]
        graph.node.extend(rewritten)
        # The index initializers nothing reads any more (a `Constant` node is
        # left for the importer's dead-code elimination).
        read = {i for n in graph.node for i in n.input} | {o.name for o in graph.output}
        unread = [i for i in graph.initializer if i.name in indices and i.name not in read]
        for initializer in unread:
            graph.initializer.remove(initializer)
    return count


# Protobuf refuses to serialize a message of 2 GiB or more, and ONNX's shape
# inference and version converter both serialize the model they are given.
PROTOBUF_LIMIT = (1 << 31) - (64 << 20)
# Initializers above this many serialized bytes are weights: the skeleton keeps
# their name, type and dims and leaves their bytes behind. Everything shape
# arithmetic reads (Reshape targets, Gather indices, Slice bounds) is far smaller.
SKELETON_PAYLOAD = 1 << 20


def skeleton(model, onnx) -> tuple[object, set[str]]:
    """A copy of `model` small enough to serialize: large initializers lose their bytes.

    Copying the whole model and clearing fields does not work for a large one:
    protobuf's arena keeps a cleared field's bytes until the message is freed,
    so a 9 GB model would cost 18 GB or more. This builds the copy field by
    field instead, so only the graph's structure and small constants are copied.
    Returns the copy and the names of the initializers it holds without data.
    """
    def copy_fields(src, dst, skip):
        for field, value in src.ListFields():
            if field.name == skip:
                continue
            # Repeated fields are containers (upb's descriptors have no `label`).
            if hasattr(value, "extend"):
                getattr(dst, field.name).extend(value)
            elif field.message_type:
                getattr(dst, field.name).CopyFrom(value)
            else:
                setattr(dst, field.name, value)

    skel = onnx.ModelProto()
    copy_fields(model, skel, "graph")
    graph, out = model.graph, skel.graph
    copy_fields(graph, out, "initializer")
    hollow = set()
    for tensor in graph.initializer:
        if serialized_size(tensor) <= SKELETON_PAYLOAD or not tensor.name:
            out.initializer.add().CopyFrom(tensor)
            continue
        light = out.initializer.add()
        light.name = tensor.name
        light.data_type = tensor.data_type
        light.dims.extend(tensor.dims)
        hollow.add(tensor.name)
    return skel, hollow


def serialized_size(message) -> int:
    """`ByteSize()`, except that past 2 GiB upb raises instead of answering."""
    from google.protobuf.message import EncodeError

    try:
        return message.ByteSize()
    except EncodeError:
        return 1 << 31


def fits_in_protobuf(model) -> bool:
    return serialized_size(model) < PROTOBUF_LIMIT


def check_model(model, onnx) -> None:
    """`onnx.checker.check_model`, on the skeleton when the model is past protobuf's limit.

    The checker serializes what it is given, so a model of 2 GiB or more fails
    with `EncodeError: Failed to serialize proto` (21 graphs of the 2026-12
    onnx-community survey, EXAONE-3.5-2.4B to PaliGemma2-3B). The skeleton's
    weights have no bytes, which the checker refuses ("one and only one value
    field"), so they become graph inputs of the same type and shape: the
    structure checked is the model's, only the weights' bytes go unread. So
    do tensors stored externally, which `onnx.save(save_as_external_data=True)`
    leaves the in-memory model holding.
    """
    stored = onnx.TensorProto.EXTERNAL
    if fits_in_protobuf(model) and all(t.data_location != stored for t in model.graph.initializer):
        onnx.checker.check_model(model)
        return
    skel, hollow = skeleton(model, onnx)
    graph = skel.graph
    # A tensor already saved to a side file is a weight like a hollow one:
    # the in-memory checker cannot read its bytes either.
    weight = lambda t: t.name in hollow or t.data_location == stored  # noqa: E731
    kept = [t for t in graph.initializer if not weight(t)]
    weights = [t for t in graph.initializer if weight(t)]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    declared = {value.name for value in graph.input}
    graph.input.extend(
        onnx.helper.make_tensor_value_info(t.name, t.data_type, list(t.dims))
        for t in weights
        if t.name not in declared
    )
    onnx.checker.check_model(skel)


def static_shape(value) -> bool:
    tensor = value.type.tensor_type
    return tensor.HasField("shape") and all(d.HasField("dim_value") for d in tensor.shape.dim)


# Contrib ops whose first result has its first input's shape and type. ONNX has
# no schema for them, so its inference cannot type their results, and an
# exporter that left one out (or wrote it with no shape) leaves the importer
# guessing: no `value_info` becomes `!torch.none`, a shapeless one rank 0.
SHAPE_PRESERVING_CONTRIB = frozenset(
    {
        "SimplifiedLayerNormalization",
        "SkipSimplifiedLayerNormalization",
        "SkipLayerNormalization",
        "RotaryEmbedding",
        "FastGelu",
        "QuickGelu",
        "Gelu",
        "BiasGelu",
    }
)


def infer(model, onnx, *, strict: bool, data_prop: bool):
    """ONNX shape inference, on the skeleton when the model is past protobuf's limit.

    Returns the model to continue with: a new one when it was small enough to
    infer whole (subgraph `value_info` included), else `model` with its
    top-level `value_info` replaced by the skeleton's.
    """
    from onnx import shape_inference

    if fits_in_protobuf(model):
        return shape_inference.infer_shapes(model, strict_mode=strict, data_prop=data_prop)
    skel, _ = skeleton(model, onnx)
    inferred = shape_inference.infer_shapes(skel, strict_mode=strict, data_prop=data_prop)
    del model.graph.value_info[:]
    model.graph.value_info.extend(inferred.graph.value_info)
    return model


def fill_contrib_types(model, onnx) -> int:
    """Types each shape-preserving contrib op's result from its input."""
    from onnx import helper

    types = {}
    for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if static_shape(v):
            types[v.name] = v.type.tensor_type
    for tensor in model.graph.initializer:
        types.setdefault(tensor.name, helper.make_tensor_type_proto(tensor.data_type, list(tensor.dims)).tensor_type)
    added = 0
    for node in model.graph.node:
        if node.op_type not in SHAPE_PRESERVING_CONTRIB or not node.input or not node.output:
            continue
        source, result = node.input[0], node.output[0]
        if source in types and result not in types:
            tensor = types[source]
            model.graph.value_info.append(
                helper.make_tensor_value_info(result, tensor.elem_type, [d.dim_value for d in tensor.shape.dim])
            )
            types[result] = tensor
            added += 1
    return added


# Shape arithmetic is folded only into tensors this small (elements): masks
# and Reshape targets, never anything weight-sized.
FOLD_ELEMENTS = 1 << 16
# Ops never folded: random, or carrying subgraphs.
FOLD_NEVER = frozenset(
    {"RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike", "Multinomial", "Bernoulli",
     "If", "Loop", "Scan", "SequenceMap"}
)
# Ops whose float result numpy computes bit-identically to any backend: they
# move, select or fill values and do no arithmetic. A float result of any
# other op stays a node, so folding never changes the model's numbers.
FOLD_EXACT_FLOAT = frozenset(
    {"ConstantOfShape", "Expand", "Where", "Cast", "Reshape", "Unsqueeze", "Squeeze", "Concat", "Slice",
     "Gather", "Transpose", "Identity", "Tile", "Flatten"}
)


def fold_shape_arithmetic(model, onnx) -> int:
    """Replaces shape arithmetic over static extents with the constants it computes.

    Exporters build masks and Reshape targets out of `Shape(x)`: Hugging Face's
    causal mask is a Range of a length read back through Shape, reshaped to
    [n, 1] and compared with itself. With every extent pinned all of it is
    constant, but ONNX's inference sizes a Range only from literal bounds, so
    the mask stays unsized; torch-mlir then meets a statically typed tensor
    downstream of a dynamic one and leaves an unresolved cast between them
    (CLIP's and Whisper's text towers in the onnx-community survey). Every
    default-domain node whose inputs are all known is evaluated with ONNX's
    reference evaluator, where known means a small initializer, a folded
    result, or `Shape`/`Size` of a statically typed value. Its results become
    initializers when integer or boolean, or a float from an op that only
    moves values (FOLD_EXACT_FLOAT), and FOLD_ELEMENTS or fewer. Returns the
    number of nodes folded.
    """
    import numpy as np
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    graph = model.graph
    shapes = {}
    for v in list(graph.input) + list(graph.output) + list(graph.value_info):
        if static_shape(v):
            shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
    known = {}
    for tensor in graph.initializer:
        n = 1
        for d in tensor.dims:
            n *= d
        if n <= FOLD_ELEMENTS and tensor.data_location != tensor.EXTERNAL and (
            tensor.HasField("raw_data") or n == 0 or len(tensor.int64_data) or len(tensor.int32_data)
            or len(tensor.float_data) or len(tensor.double_data)
        ):
            known[tensor.name] = numpy_helper.to_array(tensor)
    opsets = list(model.opset_import)
    folded, kept, new_initializers = 0, [], []
    for node in graph.node:
        value = None
        if node.domain in ("", "ai.onnx") and node.op_type not in FOLD_NEVER and all(
            i == "" or i in known for i in node.input
        ) or (node.op_type in ("Shape", "Size") and node.input and node.input[0] in shapes):
            try:
                if node.op_type in ("Shape", "Size") and node.input[0] in shapes:
                    dims = shapes[node.input[0]]
                    if node.op_type == "Size":
                        value = [np.array(int(np.prod(dims)), dtype=np.int64)]
                    else:
                        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                        value = [np.array(dims[attrs.get("start", 0): attrs.get("end", len(dims))], dtype=np.int64)]
                else:
                    feeds = {i: known[i] for i in node.input if i}
                    single = helper.make_model(
                        helper.make_graph(
                            [node], "fold",
                            [helper.make_tensor_value_info(i, helper.np_dtype_to_tensor_dtype(known[i].dtype),
                                                           list(known[i].shape)) for i in feeds],
                            [helper.make_tensor_value_info(o, 0, None) for o in node.output if o],
                        ),
                        opset_imports=opsets,
                        ir_version=model.ir_version,
                    )
                    value = ReferenceEvaluator(single).run(None, feeds)
            except Exception:  # noqa: BLE001 -- anything the evaluator cannot do stays a node
                value = None
        if value is not None:
            arrays = [np.asarray(v) for v in value]
            exact = all(a.dtype.kind in "iub" or (a.dtype.kind == "f" and node.op_type in FOLD_EXACT_FLOAT)
                        for a in arrays)
            if exact and all(a.size <= FOLD_ELEMENTS for a in arrays):
                for name, array in zip([o for o in node.output if o], arrays):
                    known[name] = array
                    new_initializers.append(numpy_helper.from_array(array, name))
                folded += 1
                continue
        kept.append(node)
    if folded:
        read = {i for n in kept for i in n.input} | {o.name for o in graph.output}
        for n in kept:
            for attr in n.attribute:
                for g in ([attr.g] if attr.type == attr.GRAPH else []) + list(attr.graphs):
                    read |= {i for sub in g.node for i in sub.input}
        del graph.node[:]
        graph.node.extend(kept)
        produced = {t.name for t in graph.initializer}
        graph.initializer.extend(t for t in new_initializers if t.name in read and t.name not in produced)
        folded_names = {t.name for t in new_initializers}
        live = [v for v in graph.value_info if v.name not in folded_names]
        del graph.value_info[:]
        graph.value_info.extend(live)
    return folded


def complete_shapes(model, onnx, *, strict: bool, symbolic: bool = False):
    """Gives every intermediate a static type before the importer sees the graph.

    The importer types a value from its `value_info`: one with an element type
    and no shape becomes a rank-0 tensor, and a value with none at all becomes
    `!torch.none`. Either way torch-mlir then refuses the op that reads it.
    Gemma 4's `v_norm` outputs are the first case (the exporter wrote them with
    no shape); a Reshape or Expand whose target is computed by `Shape -> Gather
    -> Concat` is the second. In the onnx-community survey
    (survey/onnx-community-2026-12/results.md) 69 of 103 graphs torch-mlir
    refused failed this way, not on a missing lowering. A graph typed only in
    part is not better: torch-mlir leaves an unresolved cast where a static
    tensor meets a dynamic one.

    So, in order, stopping as soon as every intermediate has a static type:
    the previous treatment (a plain graph re-inferred strictly, a contrib
    graph's `value_info` kept, shapeless entries dropped as an exporter's guess);
    ONNX's inference with data propagation plus each shape-preserving contrib
    op's result typed from its input; then shape arithmetic folded to
    constants (`fold_shape_arithmetic`) and inference again, until nothing new
    is learned. A graph the first step already types is returned exactly as
    before this existed, and an inference error in a later step keeps the
    last good model. A model past protobuf's limit is inferred on its
    skeleton. Returns the model and the number of intermediates that gained a
    static type.
    """

    def shaped_names(m) -> set[str]:
        return {v.name for v in list(m.graph.value_info) + list(m.graph.output) if static_shape(v)}

    keep = [v for v in model.graph.value_info if v.type.tensor_type.HasField("shape")]
    dropped = len(model.graph.value_info) - len(keep)
    if dropped:
        del model.graph.value_info[:]
        model.graph.value_info.extend(keep)
    def blocking(m) -> list[str]:
        return blocking_untyped(m, contrib=not strict, symbolic=symbolic)

    if strict:
        try:
            model = infer(model, onnx, strict=True, data_prop=False)
        except Exception as error:  # noqa: BLE001 -- onnx raises InferenceError and friends
            # Strict inference finds a contradiction ONNX Runtime would only
            # meet at run time: often a pin the model was not built for (a
            # TopK k computed from a 640x640 grid, given 224x224). Say so and
            # carry on without strictness rather than refuse the import.
            first = str(error).strip().splitlines()
            print(f"    warning: strict shape inference failed ({(first[1] if len(first) > 1 else first[0])[:160]}); "
                  "continuing without it -- check the pinned dims")
            model = infer(model, onnx, strict=False, data_prop=False)
    before = shaped_names(model)
    if not blocking(model) and not dropped:
        return model, 0
    for _ in range(8):
        progress = False
        try:
            model = infer(model, onnx, strict=strict, data_prop=True)
        except Exception:  # noqa: BLE001 -- data propagation trips ONNX bugs; keep what we have
            try:
                model = infer(model, onnx, strict=False, data_prop=True)
            except Exception:  # noqa: BLE001
                pass
        progress |= fill_contrib_types(model, onnx) > 0
        if not blocking(model):
            break
        if not symbolic:
            progress |= fold_shape_arithmetic(model, onnx) > 0
        if not progress:
            break
    return model, len(shaped_names(model) - before)


def loosen_interior_dims(model, names: set[str]) -> int:
    """Hands the dims named `names` in a contrib graph's outputs and value_info to inference.

    ORT's exports write dim names into `value_info` that no graph input
    carries: `unk__N` from its own symbolic inference (Kokoro has hundreds), an
    internal `num_heads` (embeddinggemma), `total_token_count` (Qwen3.5). No
    --dim can be given for them, and pinning refused the whole import: 43
    graphs in 24 repos of the onnx-community survey. Their extents follow from
    the inputs, so a `value_info` entry naming one is dropped, as an
    exporter's guess, and a graph output's dim is cleared; `complete_shapes`
    then derives both (shape-preserving contrib ops from their input, the
    rest by ONNX's inference), and any it cannot is named in the final
    warning. Returns the number of values loosened.
    """
    def named(value) -> bool:
        return any(d.HasField("dim_param") and d.dim_param in names for d in value.type.tensor_type.shape.dim)

    if not names:
        return 0
    keep = [v for v in model.graph.value_info if not named(v)]
    loosened = len(model.graph.value_info) - len(keep)
    if loosened:
        del model.graph.value_info[:]
        model.graph.value_info.extend(keep)
    for value in model.graph.output:
        if named(value):
            loosened += 1
            for dim in value.type.tensor_type.shape.dim:
                if dim.HasField("dim_param") and dim.dim_param in names:
                    dim.Clear()
    return loosened


def untyped_intermediates(model, symbolic: bool) -> list[str]:
    """Node results the importer would have to guess a type for.

    In a static import a value is typed when every dim is a value. A symbolic
    import (`--dim NAME=LO:HI`) keeps named dims on purpose, and ONNX Runtime's
    inference names the ones it derives, so there any dim counts, value or
    name; only a value with no `value_info` or no shape is untyped.
    """
    typed = set()
    for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        tensor = v.type.tensor_type
        if tensor.HasField("shape") and all(
            d.HasField("dim_value") or (symbolic and d.HasField("dim_param")) for d in tensor.shape.dim
        ):
            typed.add(v.name)
    typed |= {t.name for t in model.graph.initializer}
    return [o for n in model.graph.node for o in n.output if o and o not in typed]


def blocking_untyped(model, *, contrib: bool, symbolic: bool) -> list[str]:
    """The untyped intermediates the importer cannot type for itself.

    In a plain graph that is all of them: `value_info` is cleared and
    re-inferred here, so whatever inference left open stays open. A contrib
    graph keeps its `value_info`, and a value with none is typed by the
    importer's own ONNX inference, unless a contrib op produced it: ONNX has
    no schema to infer that one from. (Qwen3's export leaves its logits
    MatMul untyped and imports fine; the importer types it.)
    """
    untyped = untyped_intermediates(model, symbolic)
    if not contrib:
        return untyped
    producers = {o: n for n in model.graph.node for o in n.output}
    # A graph output's type is the function's result type, so it counts too:
    # loosen_interior_dims can leave one with a dim to derive.
    outputs = {v.name for v in model.graph.output}
    return [
        name for name in untyped
        if name in outputs
        or producers[name].domain == "com.microsoft"
        or producers[name].op_type in CONTRIB_OPS | SHAPE_PRESERVING_CONTRIB
    ]


# The opset each torch-mlir ONNX lowering is registered at, for every lowering
# registered above opset 1: IREE v3.14.0's torch-mlir (68244564),
# lib/Conversion/TorchOnnxToTorch/DefaultDomain*.cpp, `onOp(NAME, SINCE, ...)`.
# A lowering applies only to a graph whose opset is at least SINCE, so an
# opset-11 graph's Erf has none, although Erf has not changed since opset 13
# and was there long before. Regenerate this table after an IREE bump.
LOWERING_SINCE = {
    "GlobalLpPool": 2, "Reshape": 5,
    **dict.fromkeys(("Elu", "Exp", "HardSigmoid", "InstanceNormalization", "Selu", "Tile"), 6),
    **dict.fromkeys(("Acos", "Add", "Asin", "Atan", "Cos", "Div", "Greater", "Mul", "Multinomial", "Sin", "Tan"), 7),
    **dict.fromkeys(("Acosh", "Asinh", "Atanh", "Compress", "Cosh", "EyeLike", "IsNaN", "MaxUnpool", "Scatter",
                     "Shape", "Shrink", "Sign", "Sinh", "TfIdfVectorizer", "Upsample"), 9),
    **dict.fromkeys(("ConvInteger", "IsInf", "MatMulInteger", "NonMaxSuppression", "ReverseSequence",
                     "ThresholdedRelu"), 10),
    **dict.fromkeys(("BitShift", "Concat", "ConvTranspose", "CumSum", "DynamicQuantizeLinear", "Flatten", "Range",
                     "Resize", "Round", "Scan", "ScatterND", "SequenceAt", "SequenceConstruct", "SequenceEmpty",
                     "SequenceErase", "SequenceInsert", "SequenceLength", "SplitToSequence", "TopK", "Unique"), 11),
    **dict.fromkeys(("Celu", "Dropout", "Einsum", "MaxPool", "SoftmaxCrossEntropyLoss"), 12),
    **dict.fromkeys(("Ceil", "Erf", "Floor", "GatherElements", "GatherND", "Less", "Loop",
                     "MeanVarianceNormalization", "Mod", "NegativeLogLikelihoodLoss", "NonZero", "ReduceMax",
                     "ReduceMin", "ReduceProd", "Slice", "Softmax", "Unsqueeze"), 13),
    **dict.fromkeys(("HardSwish", "Trilu"), 14),
    **dict.fromkeys(("BatchNormalization", "Bernoulli", "CastLike", "Optional", "OptionalGetElement",
                     "OptionalHasElement"), 15),
    **dict.fromkeys(("GreaterOrEqual", "RoiAlign"), 16),
    **dict.fromkeys(("BlackmanWindow", "GridSample", "HammingWindow", "HannWindow", "LayerNormalization",
                     "MelWeightMatrix", "STFT", "SequenceMap"), 17),
    **dict.fromkeys(("BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor", "CenterCropPad", "Col2Im",
                     "GroupNormalization", "LpPool", "Mish"), 18),
    "DeformConv": 19, "DFT": 20, "Gelu": 20, "Softsign": 22,
}


UPGRADE_TARGET = 17


def default_opset(model) -> int:
    return next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0)


def opset_gated_ops(model) -> dict[str, int]:
    """Default-domain ops in `model` (subgraphs included) whose lowering needs a newer opset."""
    opset = default_opset(model)
    gated = {}

    def walk(graph):
        for node in graph.node:
            if node.domain in ("", "ai.onnx"):
                since = LOWERING_SINCE.get(node.op_type, 0)
                if since > opset:
                    gated[node.op_type] = since
            for attr in node.attribute:
                if attr.type == attr.GRAPH:
                    walk(attr.g)
                for g in attr.graphs:
                    walk(g)

    walk(model.graph)
    return gated


def upgrade_opset(model, onnx):
    """Converts `model` to an opset every one of its ops has a lowering at (17 at least).

    The onnx-community survey found 49 graphs in 25 repos (DETR, OWL-ViT,
    MaskFormer, ConvNeXt, Marian, older optimum exports at opsets 11 and 12)
    holding such an op, and 41 of torch-mlir's refusals were exactly that.
    `iree-import-onnx --opset-version` cannot do this for a model needing
    `--large-model`, and the converter's own 2 GiB limit applies, so the
    conversion runs here, on the skeleton when the model is large, with the
    weights copied back by name. Returns the model to continue with (the
    converted one, or `model` itself) and `(old, new, gated ops)`, or None when
    nothing was converted; a graph the converter cannot convert is left as it
    was, with a warning, since its other ops may still lower.
    """
    from onnx import version_converter

    gated = opset_gated_ops(model)
    if not gated:
        return model, None
    old, needed = default_opset(model), max(gated.values())

    def convert(target):
        if fits_in_protobuf(model):
            return version_converter.convert_version(model, target)
        skel, hollow = skeleton(model, onnx)
        converted = version_converter.convert_version(skel, target)
        weights = {t.name: t for t in model.graph.initializer if t.name in hollow}
        for tensor in converted.graph.initializer:
            if tensor.name in weights:
                tensor.CopyFrom(weights[tensor.name])
        return converted

    # Opset 17 at least, not just the opset the gated ops need: ONNX's own
    # inference types more of the converted graph there. DETR's decoder at 13
    # keeps 37 values unsized after inference (Softmax written out longhand,
    # Squeeze with input axes); at 17 none. The minimal opset is the fallback.
    targets = sorted({max(needed, UPGRADE_TARGET), needed}, reverse=True)
    errors = []
    for target in targets:
        try:
            return convert(target), (old, target, gated)
        except Exception as error:  # noqa: BLE001 -- the converter raises bare RuntimeErrors
            first = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
            errors.append(f"{target}: {first}")
    print(f"    warning: opset {old} -> {needed} failed ({'; '.join(errors)}); importing as is")
    return model, None


def infer_symbolic_shapes(model):
    """Re-types `model`'s intermediates with ONNX Runtime's symbolic shape inference.

    ONNX's own inference gives up on a dim computed at run time: a Reshape
    whose target is `Concat(Shape(x)[0], Shape(x)[1], 12, 64)` comes out
    `[unk, unk, unk, unk]`, the batch and head dims included. torch-mlir then
    lowers a matmul over such operands into invalid IR -- an `expand_shape`
    from `?x16x?` to `1x12x16x?` (BLIP's text cross-attention, whose keys are
    the image tokens). ONNX Runtime's inference carries the arithmetic as an
    expression, `floor(height/16)*floor(width/16) + 1`, and keeps every dim it
    can prove static. Only for a symbolic import: with every dim pinned,
    `complete_shapes` types what ONNX's inference alone leaves open
    (agent-docs/runtime-shapes-design.md).
    """
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True, guess_output_rank=False)
    if inferred is None:
        raise SystemExit("error: ONNX Runtime's symbolic shape inference failed on this model")
    print("    symbolic extents: intermediates re-typed by ONNX Runtime's symbolic shape inference")
    return inferred


def iree_import_python() -> str:
    """The Python interpreter that can import `iree.compiler`.

    In order: `$IREE_IMPORT_PYTHON`; this interpreter, if it has the package;
    the interpreter on the shebang line of `iree-import-onnx` on PATH (a pipx
    install, the usual case, keeps it in a venv of its own).
    """
    explicit = os.environ.get("IREE_IMPORT_PYTHON")
    if explicit:
        return explicit
    try:
        if importlib.util.find_spec("iree.compiler") is not None:
            return sys.executable
    except ModuleNotFoundError:
        pass
    tool = shutil.which("iree-import-onnx")
    if tool:
        with open(tool, "rb") as f:
            first = f.readline().decode("utf-8", "replace").strip()
        if first.startswith("#!"):
            interpreter = first[2:].split()
            # `#!/usr/bin/env python3` names the interpreter second.
            if interpreter and Path(interpreter[0]).name == "env" and len(interpreter) > 1:
                found = shutil.which(interpreter[1])
                if found:
                    return found
            elif interpreter:
                return interpreter[0]
    raise SystemExit(
        "error: no Python with iree.compiler: install iree-base-compiler here, "
        "put iree-import-onnx on PATH, or set IREE_IMPORT_PYTHON"
    )


def split_top_level(text: str, sep: str = ",") -> list[str]:
    """Splits on `sep` outside any (), [], <> or {}."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([<{":
            depth += 1
        elif ch in ")]>}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def bind_symbolic_dims(
    text: str, inputs, ranges: dict[str, tuple[int, int | None]]
) -> tuple[str, int]:
    """Opens the entry function with `torch.symbolic_int` + `bind_symbolic_shape`.

    `inputs` are the graph inputs in argument order (initializers excluded),
    `ranges` the `--dim NAME=LO:HI` names. Each argument with a ranged dim is
    bound with an affine map over the symbols, e.g. `(1, 3, s0, s1)`. The
    importer's argument types are checked against the ONNX dims first: a `?`
    where ONNX says a number, or the reverse, means the two disagree on which
    dim is which, and binding the wrong one would hand the compiler a false
    bound.
    """
    match = re.search(
        r"func\.func @[\w$.-]+\((.*?)\) -> .*?attributes \{[^\n]*torch\.onnx_meta[^\n]*\{\n",
        text,
    )
    if not match:
        raise SystemExit("error: no torch.onnx_meta entry function to bind dims on")
    args = split_top_level(match.group(1))
    if len(args) != len(inputs):
        raise SystemExit(
            f"error: the entry function has {len(args)} argument(s) but the graph "
            f"has {len(inputs)} non-initializer input(s)"
        )
    names = sorted(
        {d.dim_param for v in inputs for d in v.type.tensor_type.shape.dim
         if d.HasField("dim_param") and d.dim_param in ranges}
    )
    if not names:
        return text, 0
    MAX_DIM = (1 << 53) - 1
    symbol = {name: f"%rocket_dim_{i}" for i, name in enumerate(names)}
    # IREE's BindSymbolicShapes keeps a symbol's maximum but replaces its
    # minimum with 1 (torch's minimums encode 0/1-specialization quirks). It
    # does evaluate the bounds of each dim *expression* from the symbols'
    # [1, max], though, so a minimum that matters -- a pool window's
    # `umin = 2`, which a [128, 512] input satisfies only through its LO -- is
    # carried by writing the dim as `s + (LO - 1)` over a symbol ranging
    # [1, HI - LO + 1]. The cost: such a symbol backs no dim, so two inputs
    # sharing the name are no longer tied to one SSA extent. LO = 1 keeps the
    # plain form, and with it the equality.
    offset = {name: (ranges[name][0] - 1 if ranges[name][1] is not None else 0) for name in names}
    lines = []
    for name in names:
        lo, hi = ranges[name]
        if offset[name]:
            lines.append(
                f"    // {name} in [{lo}, {hi}], written as {symbol[name]} + {offset[name]} so "
                "IREE keeps the minimum"
            )
            lines.append(
                f'    {symbol[name]} = torch.symbolic_int "{name}" '
                f"{{min_val = 1, max_val = {hi - offset[name]}}} : !torch.int"
            )
        else:
            lines.append(
                f'    {symbol[name]} = torch.symbolic_int "{name}" '
                f"{{min_val = {lo}, max_val = {hi if hi is not None else MAX_DIM}}} : !torch.int"
            )
    bound = 0
    for arg, value in zip(args, inputs):
        ssa, _, mlir_type = arg.partition(":")
        # A named import gives each argument its input's name as a trailing
        # `loc(...)`; it is not part of the type.
        mlir_type = re.sub(r"\s+loc\(.*\)$", "", mlir_type.strip())
        dims_text = re.match(r"!torch\.vtensor<\[([^\]]*)\]", mlir_type)
        onnx_dims = value.type.tensor_type.shape.dim
        if not dims_text:
            continue
        mlir_dims = [d.strip() for d in dims_text.group(1).split(",") if d.strip()]
        if len(mlir_dims) != len(onnx_dims):
            raise SystemExit(f"error: {value.name}: rank {len(mlir_dims)} in MLIR, {len(onnx_dims)} in ONNX")
        used, exprs = [], []
        for mlir_dim, onnx_dim in zip(mlir_dims, onnx_dims):
            symbolic = onnx_dim.HasField("dim_param") and onnx_dim.dim_param in ranges
            if symbolic != (mlir_dim == "?"):
                raise SystemExit(
                    f"error: {value.name}: MLIR dim {mlir_dim!r} against ONNX "
                    f"{onnx_dim.dim_param or onnx_dim.dim_value!r}; the importer and the "
                    "graph disagree on which dim is symbolic"
                )
            if symbolic:
                if onnx_dim.dim_param not in used:
                    used.append(onnx_dim.dim_param)
                expr = f"s{used.index(onnx_dim.dim_param)}"
                if offset[onnx_dim.dim_param]:
                    expr += f" + {offset[onnx_dim.dim_param]}"
                exprs.append(expr)
            else:
                exprs.append(mlir_dim)
        if not used:
            continue
        syms = ", ".join(f"s{i}" for i in range(len(used)))
        lines.append(
            f"    torch.bind_symbolic_shape {ssa.strip()}, "
            f"[{', '.join(symbol[n] for n in used)}], "
            f"affine_map<()[{syms}] -> ({', '.join(exprs)})> : {mlir_type}"
        )
        bound += 1
    return text[: match.end()] + "\n".join(lines) + "\n" + text[match.end():], bound


SHAPE_SET_ATTR = "rocket.shape_set"
SOURCE_ONNX_ATTR = "rocket.source_onnx"


def add_module_attr(module: str, attr: str) -> str:
    """The top-level `module` line with `attr` added to its attribute dict."""
    if module.startswith("module attributes {"):
        return module.replace("module attributes {", f"module attributes {{{attr}, ", 1)
    if module.rstrip() == "module {":
        return f"module attributes {{{attr}}} {{"
    raise SystemExit(f"error: unexpected module header: {module[:80]!r}")


def drop_module_attr(module: str, name: str) -> str:
    """The `module` line without the `name = {...}` entry `add_module_attr` put there.

    Only for a dict value with no dict nested in it, which is what
    `source_onnx_attr` writes.
    """
    entry = re.escape(name) + r' = \{(?:"(?:[^"\\]|\\.)*"|[^"}])*\}'
    module = re.sub(r"module attributes \{" + entry + r"\} \{", "module {", module, count=1)
    module = re.sub(entry + ", ", "", module, count=1)
    return re.sub(", " + entry, "", module, count=1)


def mlir_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_onnx_attr(onnx_path: Path, mlir: Path) -> str:
    rel = Path(os.path.relpath(Path(onnx_path).resolve(), Path(mlir).resolve().parent)).as_posix()
    return (
        f"{SOURCE_ONNX_ATTR} = {{path = {mlir_string(rel)}, "
        f"sha256 = {mlir_string(file_sha256(onnx_path))}}}"
    )


def stamp_source_onnx(mlir: Path, onnx_path: Path) -> str:
    """Adds `rocket.source_onnx` naming `onnx_path` to `mlir`'s module, in place.

    Rewrites the one `module` line and streams the rest, since a `.mlir` with
    its weights inline runs to hundreds of megabytes. Returns the attribute.
    """
    attr = source_onnx_attr(onnx_path, mlir)
    stamped = mlir.with_name(mlir.name + ".stamping")
    done = False
    with open(mlir, encoding="utf-8") as src, open(stamped, "w", encoding="utf-8") as dst:
        for line in src:
            if not done and line.startswith("module"):
                line = add_module_attr(drop_module_attr(line.rstrip("\n"), SOURCE_ONNX_ATTR), attr) + "\n"
                done = True
            dst.write(line)
    if not done:
        stamped.unlink()
        raise SystemExit(f"error: {mlir}: no top-level module to stamp")
    os.replace(stamped, mlir)
    return attr


def parse_dim_value(entry: str, value: str):
    """One `--dim` value: an int, `(lo, hi)` for `LO:HI`, or `(1, None)` for `?`."""
    if value == "?":
        return (1, None)
    if ":" in value:
        lo, _, hi = value.partition(":")
        if not (lo.isdigit() and hi.isdigit()) or not 1 <= int(lo) <= int(hi):
            raise SystemExit(f"error: --dim wants NAME=LO:HI with 1 <= LO <= HI, got {entry!r}")
        return (int(lo), int(hi))
    if value.lstrip("-").isdigit():
        return int(value)
    raise SystemExit(f"error: --dim wants NAME=VALUE, NAME=LO:HI or NAME=?, got {entry!r}")


def dim_text(value) -> str:
    if isinstance(value, int):
        return str(value)
    lo, hi = value
    return "?" if hi is None else f"{lo}:{hi}"


def tag_text(value) -> str:
    """A shape's piece of the specialization's symbol: `224`, `128_256`, `any`."""
    if isinstance(value, int):
        return str(value)
    lo, hi = value
    return "any" if hi is None else f"{lo}_{hi}"


def shape_set_plan(dims: list[str]):
    """`--dim NAME=V1,V2,...` -> one `--dim` list per specialization, or None.

    Set-valued names are zipped position by position, so `--dim height=224,160
    --dim width=224,192` is two shapes, 224x224 and 160x192, not their four
    combinations. Each set-valued name lists the same number of values, and a
    name given one value applies to every shape. A value can be `LO:HI` or `?`
    like any `--dim`: that specialization is then the symbolic body for that
    name, and the dispatcher sends it any extent in the range.
    """
    parsed = []
    for entry in dims:
        name, _, value = entry.partition("=")
        values = [parse_dim_value(entry, v) for v in value.split(",")]
        parsed.append((name, values))
    lengths = {len(values) for _, values in parsed if len(values) > 1}
    if not lengths:
        return None
    if len(lengths) > 1:
        raise SystemExit(
            "error: set-valued --dim lists differ in length "
            f"({', '.join(f'{n}={len(v)}' for n, v in parsed if len(v) > 1)}); they are zipped "
            "position by position, one specialization per position"
        )
    count = lengths.pop()
    varying = [name for name, values in parsed if len(values) > 1]
    shapes = []
    for i in range(count):
        values = {name: (vs[i] if len(vs) > 1 else vs[0]) for name, vs in parsed}
        tag = "x".join(tag_text(values[name]) for name in varying)
        shapes.append(
            {
                "tag": tag,
                "values": values,
                "dims": [f"{name}={dim_text(values[name])}" for name, _ in parsed],
            }
        )
    tags = [s["tag"] for s in shapes]
    if len(set(tags)) != len(tags):
        raise SystemExit(f"error: the shape set names one shape twice: {', '.join(tags)}")
    # The dispatcher takes the first body that matches, so a shape whose every
    # extent an earlier shape's range already holds is never called. That is
    # `rocket-compiler`'s check too (shapeset.rs, `covers`), but here it
    # fails before a single import runs rather than after all of them.
    for j, later in enumerate(shapes):
        for earlier in shapes[:j]:
            if all(value_within(later["values"][n], earlier["values"][n]) for n in varying):
                described = lambda shape: " ".join(f"{n}={dim_text(shape['values'][n])}" for n in varying)
                raise SystemExit(
                    f"error: the shape set's {later['tag']} ({described(later)}) can never be "
                    f"called: {earlier['tag']} ({described(earlier)}) comes first and takes "
                    "every shape it would; list the narrower shape first"
                )
    return varying, shapes


def value_within(inner, outer) -> bool:
    """Whether every extent `inner` admits, `outer` admits too."""

    def bounds(value):
        if isinstance(value, int):
            return value, value
        lo, hi = value
        return lo, float("inf") if hi is None else hi

    (ilo, ihi), (olo, ohi) = bounds(inner), bounds(outer)
    return olo <= ilo and ihi <= ohi


def module_parts(text: str, path) -> dict:
    """Splits one importer module into the pieces a splice moves separately."""
    lines = text.rstrip("\n").split("\n")
    try:
        i_mod = next(i for i, l in enumerate(lines) if l.startswith("module"))
        i_end = next(i for i, l in enumerate(lines) if l.startswith("}"))
    except StopIteration:
        raise SystemExit(f"error: {path}: not one top-level module")
    i_res = next((i for i, l in enumerate(lines) if l.startswith("{-#")), len(lines))
    body = lines[i_mod + 1 : i_end]
    funcs = [i for i, l in enumerate(body) if l.startswith("  func.func ")]
    if len(funcs) != 1:
        raise SystemExit(f"error: {path}: {len(funcs)} top-level functions, expected the one entry")
    match = re.match(r"  func\.func @([\w$.]+)\(", body[funcs[0]])
    if not match:
        raise SystemExit(f"error: {path}: cannot read the entry function's name")
    return {
        "pre": lines[:i_mod],
        "module": lines[i_mod],
        "body": body,
        "end": lines[i_end],
        "post": lines[i_end + 1 : i_res],
        "resources": "\n".join(lines[i_res:]),
        "entry": match.group(1),
        "func_line": funcs[0],
    }


def rename_aliases(lines: list[str], prefix: str) -> list[str]:
    """Gives every top-level `#alias` defined in `lines` a per-module prefix."""
    defined = set()
    for line in lines:
        m = re.match(r"#([\w$.]+) = ", line)
        if m:
            defined.add(m.group(1))
    if not defined:
        return lines
    pattern = re.compile(r"#([\w$.]+)(?![\w$.])")
    swap = lambda m: f"#{prefix}{m.group(1)}" if m.group(1) in defined else m.group(0)
    return [pattern.sub(swap, line) for line in lines]


def splice_shape_set(parts: list[dict], tags: list[str], bodies_attr: str) -> str:
    """One module from N single-shape imports of the same model.

    Each entry function becomes `@<entry>$<tag>`, public, so IREE's input
    conversion gives each its own ABI stubs; rocket-compiler replaces those
    with one dispatching `@<entry>` after the `abi` phase. The weights are one
    `dense_resource` block, which both bodies name -- and which has to be
    byte-identical across the imports, since the pins only change extents.
    """
    first = parts[0]
    for tag, p in zip(tags, parts):
        if p["resources"] != first["resources"]:
            raise SystemExit(
                f"error: the {tag} import's dense_resource block differs from the {tags[0]} "
                "one; a shape set needs the same weights in every specialization"
            )
        if p["module"] != first["module"] or p["entry"] != first["entry"]:
            raise SystemExit(f"error: the {tag} import's module header differs from the {tags[0]} one")
    entry = first["entry"]
    pre, body, post = [], [], []
    end = None
    for k, (tag, p) in enumerate(zip(tags, parts)):
        renamed = rename_aliases(p["pre"] + p["body"] + [p["end"]] + p["post"], f"s{k}_")
        n_pre, n_body = len(p["pre"]), len(p["body"])
        func = renamed[n_pre : n_pre + n_body]
        line = func[p["func_line"]]
        func[p["func_line"]] = line.replace(f"func.func @{entry}(", f"func.func @{entry}${tag}(", 1)
        pre += renamed[:n_pre]
        body += func
        if end is None:
            end = renamed[n_pre + n_body]
        post += [l for l in renamed[n_pre + n_body + 1 :] if l.strip()]
    attr = f"{SHAPE_SET_ATTR} = {{entry = \"{entry}\", bodies = {bodies_attr}}}"
    module = add_module_attr(first["module"], attr)
    return "\n".join(pre + [module] + body + [end] + post + [first["resources"]]) + "\n"


def import_shape_set(args, varying, shapes) -> None:
    """`--dim NAME=V1,V2,...`: one import per shape, spliced into one module.

    Each shape is this script run on its own (`<stem>.shapes/<tag>/`: pinned
    ONNX, inputs, oracle, `.mlir`), so a specialization is exactly the
    single-shape import. The spliced `<stem>.mlir` holds every body and a
    `rocket.shape_set` attribute saying which input dims select each one;
    `rocket compile` builds the dispatching entry point from it
    (agent-docs/runtime-shapes-design.md, Phase 4).
    """
    import onnx

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.model.stem
    samples = {}
    for entry in args.sample:
        name, _, _ = entry.partition("=")
        if all(isinstance(s["values"].get(name, 0), int) for s in shapes):
            raise SystemExit(f"error: --sample {entry!r}: {name} is not a range in any shape of the set")
        samples[name] = entry
    print(f"shape set: {len(shapes)} specialization(s) over {', '.join(varying)}")
    parts, manifest = [], []
    for shape in shapes:
        sub = args.out_dir / f"{stem}.shapes" / shape["tag"]
        command = [sys.executable, "-m", __spec__.name, str(args.model), "--out-dir", str(sub)]
        for d in shape["dims"]:
            command += ["--dim", d]
        for name, entry in samples.items():
            if not isinstance(shape["values"].get(name), int):
                command += ["--sample", entry]
        for entry in args.input:
            command += ["--input", entry]
        if args.opset_version:
            command += ["--opset-version", str(args.opset_version)]
        if args.skip_oracle:
            command.append("--skip-oracle")
        print(f"\n== {shape['tag']}: {' '.join(shape['dims'])}", flush=True)
        subprocess.run(command, check=True, env=package_env())
        mlir = sub / f"{stem}.mlir"
        part = module_parts(mlir.read_text(), mlir)
        # Each body names the pinned file it read, which differs per shape;
        # the spliced module gets one attribute of its own below.
        part["module"] = drop_module_attr(part["module"], SOURCE_ONNX_ATTR)
        parts.append(part)
        manifest.append({"tag": shape["tag"], "dims": shape["dims"], "dir": str(sub.relative_to(args.out_dir))})

    # Which input dims each varying name sits on, from the graph's own inputs.
    model = onnx.load(str(args.model), load_external_data=False)
    initializers = {i.name for i in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in initializers]
    where = []
    for a, value in enumerate(inputs):
        for d, dim in enumerate(value.type.tensor_type.shape.dim):
            if dim.HasField("dim_param") and dim.dim_param in varying:
                where.append((dim.dim_param, a, d))
    missing = set(varying) - {name for name, _, _ in where}
    if missing:
        raise SystemExit(f"error: no graph input has dim_param {', '.join(sorted(missing))}")

    entry = parts[0]["entry"]
    bodies = []
    for shape, m in zip(shapes, manifest):
        matches = []
        for name, a, d in where:
            value = shape["values"][name]
            lo, hi = (value, value) if isinstance(value, int) else (value[0], value[1] if value[1] is not None else -1)
            matches.append(f"[{a}, {d}, {lo}, {hi}]")
        described = " ".join(f"{name}={dim_text(shape['values'][name])}" for name in varying)
        m["function"] = f"{entry}${shape['tag']}"
        bodies.append(
            f"{{function = \"{entry}${shape['tag']}\", shape = \"{described}\", "
            f"match = [{', '.join(matches)}]}}"
        )
    mlir = args.out_dir / f"{stem}.mlir"
    mlir.write_text(splice_shape_set(parts, [s["tag"] for s in shapes], f"[{', '.join(bodies)}]"))
    stamp_source_onnx(mlir, args.model)
    (args.out_dir / f"{stem}.shapes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nspliced {len(shapes)} specialization(s) -> {mlir} ({mlir.stat().st_size / 1e6:.0f} MB)")
    for m in manifest:
        print(f"    @{m['function']}: inputs and oracle in {m['dir']}/")
    if getattr(args, "next_hint", True):
        print(f"\nnext: rocket compile {mlir} --output {stem}.vmfb")


def build_parser(prog: str = "rocket import") -> argparse.ArgumentParser:
    """`rocket import`'s arguments. `rocket compile` and `rocket audit` reuse
    them through `add_import_arguments` for an `.onnx` model."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=HELP_DESCRIPTION,
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("model", type=Path, help="the ONNX model")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="the directory to write the import and reference into"
    )
    add_import_arguments(parser)
    return parser


def add_import_arguments(
    parser: argparse.ArgumentParser, *, for_int8: bool = True, dim_help: str | None = None
) -> argparse._ArgumentGroup:
    """The options that say how to import an ONNX model: every one but the
    model and `--out-dir`, in two groups on `parser`; returns the first, the
    import's own. `for_int8=False` leaves `--for-int8` out, for a command
    that decides it from its own options."""
    importing = parser.add_argument_group("import")
    reference = parser.add_argument_group("the reference output")
    importing.add_argument(
        "--dim",
        action="append",
        default=[],
        metavar="NAME=VALUE|NAME=LO:HI|NAME=?|NAME=V1,V2,...",
        help=dim_help or "settle one symbolic dimension (see above); repeat it for each one",
    )
    reference.add_argument(
        "--sample",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="the extent the reference output uses for a symbolic dimension (default: "
        "a range's HI; required for NAME=?)",
    )
    reference.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=KIND",
        help="what the reference input NAME holds: zeros, ones, arange, ids or uniform "
        "(default: chosen from its type)",
    )
    importing.add_argument(
        "--opset-version",
        type=int,
        help="upgrade the model to this ONNX opset before importing; an opset-11 export "
        "with MaxPool needs 20",
    )
    reference.add_argument(
        "--skip-oracle",
        action="store_true",
        help="don't run ONNX Runtime for a reference output; the input files are still written",
    )
    if not for_int8:
        return importing
    importing.add_argument(
        "--for-int8",
        action="store_true",
        help="prepare a float32 model for `rocket compile --data-type int8`: pin "
        "every symbolic dimension to 1, run onnxruntime's quant_pre_process, and import "
        "the result. Takes no --dim",
    )
    return importing


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


def package_env() -> dict[str, str]:
    """This process's environment, with the directory holding the
    `rocket_compiler` package first on PYTHONPATH: a source checkout's
    `pip/src` is on no path a child interpreter would search."""
    root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    return env


def run(args: argparse.Namespace) -> None:
    """Imports `args.model` into `args.out_dir`, as `rocket import` does.
    Errors raise SystemExit with the message."""

    if args.for_int8 and args.dim:
        raise SystemExit(
            "error: --for-int8 pins every symbolic dim on the graph boundary to 1 "
            "(onnxruntime's quantization tools want a static batch); it takes no --dim"
        )

    if args.dim:
        # Before anything else, and before the shape set fans out into one
        # sub-import per shape: a name the model does not carry settles
        # nothing, and used to pass without a word.
        import onnx

        check_dim_names(onnx.load(str(args.model), load_external_data=False), args.dim)

    plan = shape_set_plan(args.dim)
    if plan is not None:
        import_shape_set(args, *plan)
        return

    import numpy as np
    import onnx

    from .qoperator_expand import drop_unused_microsoft_opset, expand_qoperator_ops

    shape = {}
    ranges: dict[str, tuple[int, int | None]] = {}
    for entry in args.dim:
        name, _, value = entry.partition("=")
        if value == "?":
            ranges[name] = (1, None)
        elif ":" in value:
            lo, _, hi = value.partition(":")
            if not (lo.isdigit() and hi.isdigit()) or not 1 <= int(lo) <= int(hi):
                raise SystemExit(f"error: --dim wants NAME=LO:HI with 1 <= LO <= HI, got {entry!r}")
            ranges[name] = (int(lo), int(hi))
        elif value.lstrip("-").isdigit():
            shape[name] = int(value)
        else:
            raise SystemExit(f"error: --dim wants NAME=VALUE, NAME=LO:HI or NAME=?, got {entry!r}")
    samples_at = dict(shape)
    for name, (lo, hi) in ranges.items():
        samples_at[name] = hi
    for entry in args.sample:
        name, _, value = entry.partition("=")
        if name not in ranges or not value.isdigit():
            raise SystemExit(f"error: --sample wants NAME=VALUE for a ranged --dim, got {entry!r}")
        lo, hi = ranges[name]
        if not (lo <= int(value) and (hi is None or int(value) <= hi)):
            raise SystemExit(f"error: --sample {entry!r} is outside its range")
        samples_at[name] = int(value)
    for name, (_, hi) in ranges.items():
        if hi is None and name not in dict(e.split("=", 1) for e in args.sample):
            raise SystemExit(f"error: --dim {name}=? needs --sample {name}=VALUE for the oracle")
    overrides = dict(entry.split("=", 1) for entry in args.input)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.model.stem

    source = args.model
    if args.for_int8:
        from .onnx_prepare import prepare

        source = args.out_dir / f"{stem}.prepared.onnx"
        if source.resolve() == args.model.resolve():
            raise SystemExit(f"error: --for-int8 would overwrite its input {args.model}")
        print(f"[0/3] preparing for int8 (batch pinned to 1, quant_pre_process) -> {source}")
        prepare(args.model, source)

    print(f"[1/3] pinning {source}")
    model = onnx.load(str(source))
    expanded = expand_qoperator_ops(model)
    if expanded:
        drop_unused_microsoft_opset(model)
        print(
            "    QOperator nodes rewritten to QDQ: "
            + ", ".join(f"{count} {kind}" for kind, count in expanded.items())
        )
    contrib = has_contrib_ops(model)
    print(f"    com.microsoft contrib ops: {'yes' if contrib else 'no'}")

    unresolved: set[str] = set()
    if not has_contrib_ops(model):
        # An output's extents follow from the inputs', and an exporter names
        # its symbolic ones itself (`LayerNormalizationlast_hidden_state_dim_1`
        # for what is really `sequence_length`). Clear any name the user did
        # not give and let shape inference, which runs below, derive it.
        known = set(shape) | set(ranges)
        for value in model.graph.output:
            for dim in value.type.tensor_type.shape.dim:
                if dim.HasField("dim_param") and resolve_dim(dim.dim_param, shape) is None and dim.dim_param not in known:
                    dim.Clear()
    # A contrib graph's outputs and value_info may name dims no input has
    # (`unk__N`, an internal `num_heads`): nothing a --dim can give. Those are
    # collected apart and handed to inference below rather than refused.
    interior: set[str] = set()
    for value in model.graph.input:
        pin_value(value, shape, unresolved, frozenset(ranges))
    for value in model.graph.output:
        pin_value(value, shape, interior if contrib else unresolved, frozenset(ranges))

    if contrib and ranges:
        raise SystemExit(
            "error: --dim NAME=LO:HI is not supported with com.microsoft contrib ops: "
            "their value_info has to be pinned (step 1 below), and a range cannot be"
        )
    if contrib:
        # Pin, do not clear: infer_shapes cannot recompute a fused op's result
        # type, and a dropped one becomes !torch.none at the importer.
        for value in model.graph.value_info:
            pin_value(value, shape, interior)
        loosened = loosen_interior_dims(model, interior)
        if loosened:
            listed = ", ".join(sorted(interior)[:4]) + (", ..." if len(interior) > 4 else "")
            print(
                f"    {len(interior)} dim name(s) no input carries ({listed}): {loosened} "
                "value(s) left to shape inference"
            )
        dropped = drop_trailing_empty_inputs(model)
        split = split_skip_layernorm(model, onnx)
        if loosened:
            # complete_shapes counts only contrib-produced values as blocking;
            # a loosened output a plain op produces needs inference too.
            model = infer(model, onnx, strict=False, data_prop=False)
        model, completed = complete_shapes(model, onnx, strict=False)
        shapes = {}
        for value in (
            list(model.graph.input)
            + list(model.graph.output)
            + list(model.graph.value_info)
        ):
            if static_shape(value):
                shapes[value.name] = [d.dim_value for d in value.type.tensor_type.shape.dim]
        for initializer in model.graph.initializer:
            shapes[initializer.name] = list(initializer.dims)
        wrapped = wrap_rank3_rotary_embedding(model, onnx, shapes)
        print(f"    dropped {dropped} empty optional input(s)")
        print(f"    split {split} SkipSimplifiedLayerNormalization node(s)")
        print(f"    wrapped {wrapped} rank-3 RotaryEmbedding node(s)")
        if completed:
            print(f"    typed {completed} intermediate(s) the export left without a static shape")
    else:
        del model.graph.value_info[:]
        model, _ = complete_shapes(model, onnx, strict=True, symbolic=bool(ranges))
        if ranges:
            model = infer_symbolic_shapes(model)
        check_model(model, onnx)

    if unresolved:
        raise SystemExit(
            "error: unpinned dim_param(s): "
            + ", ".join(sorted(unresolved))
            + "\n       pass each as --dim NAME=VALUE. A product of pinned "
            "names resolves on its own; anything else does not, and guessing "
            "one is worse than stopping."
        )

    pinned = args.out_dir / f"{stem}.pinned.onnx"
    # A contrib graph's weights go to a side file (the importer reads them
    # from there), and so must any model past protobuf's 2 GiB limit. Measured
    # once, here: saving with external data also empties the in-memory
    # tensors, so the model looks small from then on.
    external = contrib or not fits_in_protobuf(model)
    onnx.save(
        model,
        str(pinned),
        save_as_external_data=external,
        all_tensors_to_one_file=True,
        location=f"{stem}.pinned.onnx_data" if external else None,
    )

    # The opset upgrade goes into the rewritten file like the rewrites below,
    # so the oracle stays on the graph as shipped. It runs first because
    # slice_constant_gathers writes the opset-13 forms of Slice and Squeeze.
    model, upgraded = upgrade_opset(model, onnx)
    if upgraded:
        old, new, gated = upgraded
        listed = ", ".join(f"{op} ({since})" for op, since in sorted(gated.items(), key=lambda kv: (kv[1], kv[0])))
        print(f"    opset {old} -> {new}: torch-mlir lowers these only from the opset given: {listed}")
    # After the pinned model is saved, because the oracle is built from that
    # one: it should be ONNX Runtime on the model as shipped, not on this
    # rewrite of it (and ORT cannot load the rewrite anyway -- its
    # LayerNormFusion fuses the widened chain and mistypes the input Cast).
    widened = widen_half_precision(model)
    if any(widened):
        print(
            f"    widened {widened[0]} decomposed f16 LayerNorm(s) and {widened[1]} other "
            "f16 ReduceMean(s) to f32 (ISSUES.md C14)"
        )
    sliced = slice_constant_gathers(model)
    if sliced:
        print(f"    {sliced} constant-index Gather(s) rewritten as Slice + Squeeze (ISSUES.md P15)")
    # After the pinned model is saved, like the rest: the oracle runs ONNX
    # Runtime's own kernels, which is what the decomposition is checked against.
    gqa, gqa_left = decompose_group_query_attention(model, onnx)
    mha, mha_left = decompose_multi_head_attention(model, onnx)
    decomposed = gqa + mha
    if decomposed:
        print(
            f"    decomposed {gqa} GroupQueryAttention and {mha} MultiHeadAttention node(s) "
            "torch-mlir would refuse into plain ops"
        )
    for reason in (gqa_left + mha_left)[:5]:
        print(f"    warning: attention left as is, torch-mlir will refuse it: {reason}")
    if len(gqa_left + mha_left) > 5:
        print(f"    warning: ... and {len(gqa_left + mha_left) - 5} more")
    imported = pinned
    if upgraded or any(widened) or sliced or decomposed:
        if not contrib:
            # Re-derive the new edges rather than trust the copied value_info,
            # except after an opset upgrade alone: the converter writes some ops
            # out longhand under their old result names (opset-12 Softmax becomes
            # Flatten -> Softmax -> Reshape(Shape(x))), and that Reshape's rank
            # is lost to inference while the old type still holds. Dropping it
            # unsized the rest of DETR's decoder. Widening does retype edges.
            if not upgraded or any(widened):
                del model.graph.value_info[:]
            model, _ = complete_shapes(model, onnx, strict=True, symbolic=bool(ranges))
            if ranges:
                model = infer_symbolic_shapes(model)
            check_model(model, onnx)
        elif upgraded or decomposed:
            # The converter rewrites nodes (an Unsqueeze's axes become an
            # input) and their results need types like every other; so do
            # the decomposition's, which no contrib op produced, so
            # complete_shapes alone would not count them as blocking.
            if decomposed:
                model = infer(model, onnx, strict=False, data_prop=False)
            model, _ = complete_shapes(model, onnx, strict=False)
        imported = args.out_dir / f"{stem}.rewritten.onnx"
        onnx.save(
            model,
            str(imported),
            save_as_external_data=external,
            all_tensors_to_one_file=True,
            location=f"{stem}.rewritten.onnx_data" if external else None,
        )

    untyped = blocking_untyped(model, contrib=contrib, symbolic=bool(ranges))
    if untyped:
        shown = ", ".join(untyped[:5]) + (", ..." if len(untyped) > 5 else "")
        print(
            f"    warning: {len(untyped)} intermediate(s) still have no static type ({shown}); "
            "the importer will type them rank 0 or !torch.none and torch-mlir will likely "
            "refuse the op that reads them"
        )

    samples = {
        value.name: sample_for(value, samples_at, overrides, np, onnx)
        for value in model.graph.input
    }
    manifest = []
    for name, sample in samples.items():
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        np.save(args.out_dir / f"{stem}.{safe}.npy", sample)
        # Raw bytes, because that is what --input=@file reads.
        sample.tofile(args.out_dir / f"{stem}.{safe}.bin")
        manifest.append(
            {
                "name": name,
                "file": f"{stem}.{safe}.bin",
                "dtype": str(sample.dtype),
                "shape": list(sample.shape),
            }
        )
    # The manifest exists because argument *order* is not recoverable from the
    # files afterwards: `iree-run-module` takes its inputs positionally, the
    # names are mangled to be filesystem-safe, and a multi-input model whose
    # arguments get swapped runs and produces plausible garbage. It is written
    # here, where `model.graph.input` still says the order, rather than
    # re-derived later from a several-hundred-megabyte ONNX file.
    (args.out_dir / f"{stem}.inputs.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"    {len(samples)} input(s) written")

    if args.skip_oracle:
        print("[2/3] oracle skipped")
    else:
        print("[2/3] ONNX Runtime oracle")
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(pinned), providers=["CPUExecutionProvider"]
        )
        wanted = {i.name for i in session.get_inputs()}
        outputs = session.run(
            None, {k: v for k, v in samples.items() if k in wanted}
        )
        primary = np.asarray(outputs[0], dtype=np.float32)
        np.save(args.out_dir / f"{stem}.oracle.npy", primary)
        flat = primary.reshape(-1)
        print(
            f"    {primary.shape} argmax={int(flat.argmax())} "
            f"min={flat.min():.4f} max={flat.max():.4f}"
        )

    mlir = args.out_dir / f"{stem}.mlir"
    print(f"[3/3] import (ONNX node names kept) -> {mlir}")
    command = [
        iree_import_python(),
        str(Path(__file__).resolve().with_name("import_onnx_named.py")),
        str(imported),
        "-o",
        str(mlir),
    ]
    if args.opset_version:
        command += ["--opset-version", str(args.opset_version)]
    if external:
        # onnx.checker rejects SimplifiedLayerNormalization in the default
        # domain, and both it and shape inference serialize the whole model,
        # which fails past 2 GiB; --large-model is what skips them.
        command.append("--large-model")
    subprocess.run(command, check=True)
    if ranges:
        initializers = {i.name for i in model.graph.initializer}
        inputs = [v for v in model.graph.input if v.name not in initializers]
        text, bound = bind_symbolic_dims(mlir.read_text(), inputs, ranges)
        mlir.write_text(text)
        print(
            f"    bound {', '.join(f'{n}={lo}:{hi if hi else chr(63)}' for n, (lo, hi) in sorted(ranges.items()))} "
            f"on {bound} argument(s)"
        )
    print(f"    {stamp_source_onnx(mlir, imported)}")
    print(f"    {mlir.stat().st_size / 1e6:.0f} MB")
    if getattr(args, "next_hint", True):
        print(
            f"\nnext: rocket audit {mlir}\n"
            f"      and compare any run against {stem}.oracle.npy, not against zero."
        )


if __name__ == "__main__":
    sys.exit(main())
