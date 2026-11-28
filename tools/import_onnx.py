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

**Build the oracle before importing, not after.** Without a reference from the
model's own runtime, a difference measured later cannot be attributed to the
NPU rather than to the import. ISSUES.md C14 is exactly that case: a
float16-converted ViT that ONNX Runtime runs correctly and that IREE
mis-imports, found only because the f32 arm of the same model was exact
against its oracle while the fp16 arm was not -- on the host CPU, with no NPU
in the picture.

**Keep the ONNX node names.** Each op in the `.mlir` carries its node's name
as a location (`loc("/features/features.0/features.0.0/Conv")`), which is what
`rocket-compiler audit` prints for each candidate and what placement rules will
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

## ONNX Runtime QOperator models

`quantize_static(..., quant_format=QuantFormat.QOperator)` writes residual
adds, the global average pool and the classifier as `com.microsoft`
`QLinearAdd`, `QLinearGlobalAveragePool` and `QGemm`, which torch-mlir cannot
lower, and a `per_channel=True` convolution as a `QLinearConv` that torch-mlir
imports as a float convolution. Before anything else, `qoperator_expand.py`
rewrites each of those nodes as the DequantizeLinear -> op -> QuantizeLinear
it computes, in ONNX Runtime's QDQ shape, which is what the Rocket int8
rewrites claim. The oracle is built from the rewritten model.

    tools/import_onnx.py model.onnx --out-dir vit \\
        --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224

    tools/import_onnx.py model.onnx --out-dir qwen3 \\
        --dim batch_size=1 --dim sequence_length=128 \\
        --dim past_sequence_length=0 --dim total_sequence_length=128 \\
        --dim num_attention_heads=16 --dim num_key_value_heads=8

Needs `onnx`, `onnxruntime` and `numpy` (a `uv venv` is enough) and
IREE's Python compiler package (`iree-base-compiler`), either in this Python
or behind an `iree-import-onnx` on PATH.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--dim",
        action="append",
        default=[],
        metavar="NAME=VALUE|NAME=LO:HI|NAME=?",
        help="value, or range, for one dim_param; repeatable, and every one must be given",
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="the value the oracle samples a ranged dim at (default: its HI)",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=KIND",
        help="override an oracle input: zeros, ones, arange, ids or uniform",
    )
    parser.add_argument(
        "--opset-version",
        type=int,
        help="passed to iree-import-onnx, which upgrades the graph first; 20 is "
        "what an opset-11 export needs for its MaxPool to legalize",
    )
    parser.add_argument("--skip-oracle", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import onnx
    from onnx import shape_inference

    from qoperator_expand import drop_unused_microsoft_opset, expand_qoperator_ops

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

    print(f"[1/3] pinning {args.model}")
    model = onnx.load(str(args.model))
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
    for value in list(model.graph.input) + list(model.graph.output):
        pin_value(value, shape, unresolved, frozenset(ranges))

    if contrib and ranges:
        raise SystemExit(
            "error: --dim NAME=LO:HI is not supported with com.microsoft contrib ops: "
            "their value_info has to be pinned (step 1 below), and a range cannot be"
        )
    if contrib:
        # Pin, do not clear: infer_shapes cannot recompute a fused op's result
        # type, and a dropped one becomes !torch.none at the importer.
        for value in model.graph.value_info:
            pin_value(value, shape, unresolved)
        dropped = drop_trailing_empty_inputs(model)
        split = split_skip_layernorm(model, onnx)
        shapes = {}
        for value in (
            list(model.graph.input)
            + list(model.graph.output)
            + list(model.graph.value_info)
        ):
            dims = value.type.tensor_type.shape.dim
            if all(not d.HasField("dim_param") for d in dims):
                shapes[value.name] = [d.dim_value for d in dims]
        for initializer in model.graph.initializer:
            shapes[initializer.name] = list(initializer.dims)
        wrapped = wrap_rank3_rotary_embedding(model, onnx, shapes)
        print(f"    dropped {dropped} empty optional input(s)")
        print(f"    split {split} SkipSimplifiedLayerNormalization node(s)")
        print(f"    wrapped {wrapped} rank-3 RotaryEmbedding node(s)")
    else:
        del model.graph.value_info[:]
        model = shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model)

    if unresolved:
        raise SystemExit(
            "error: unpinned dim_param(s): "
            + ", ".join(sorted(unresolved))
            + "\n       pass each as --dim NAME=VALUE. A product of pinned "
            "names resolves on its own; anything else does not, and guessing "
            "one is worse than stopping."
        )

    pinned = args.out_dir / f"{stem}.pinned.onnx"
    onnx.save(
        model,
        str(pinned),
        save_as_external_data=contrib,
        all_tensors_to_one_file=True,
        location=f"{stem}.pinned.onnx_data" if contrib else None,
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
        str(pinned),
        "-o",
        str(mlir),
    ]
    if args.opset_version:
        command += ["--opset-version", str(args.opset_version)]
    if contrib:
        # onnx.checker rejects SimplifiedLayerNormalization in the default
        # domain; --large-model is what skips it.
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
    print(f"    {mlir.stat().st_size / 1e6:.0f} MB")
    print(
        f"\nnext: rocket-compiler audit --input {mlir}\n"
        f"      and compare any run against {stem}.oracle.npy, not against zero."
    )


if __name__ == "__main__":
    sys.exit(main())
