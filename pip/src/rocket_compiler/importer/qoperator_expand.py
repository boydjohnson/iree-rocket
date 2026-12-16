"""Rewrite ONNX Runtime QOperator nodes that torch-mlir cannot import faithfully.

ONNX Runtime's QOperator quantizer (`quantize_static(...,
quant_format=QuantFormat.QOperator)`) writes three of ResNet50's and
MobileNetV2's ops as `com.microsoft` contrib ops that torch-mlir has no
lowering for:

- `QLinearAdd` (the residual adds),
- `QLinearGlobalAveragePool` (the pool in front of the classifier),
- `QGemm` (the classifier).

Two standard ops come out in a form the Rocket rewrites do not take either:

- A `QLinearConv` with a per-channel weight scale (`per_channel=True`).
  torch-mlir imports it as a float convolution over dequantized operands:
  the result is right and nothing of it is int8.
- A `QLinearConv` with `int8` activations (ORT's default `QInt8`). torch-mlir
  imports it as an integer convolution, but
  `rocket-fuse-int8-requant-epilogue`, the QOperator path, knows only the
  `uint8` epilogue. Each conv then takes the int8 accumulator path, with
  its requantization on the CPU.

A `MaxPool` on quantized codes (QOperator's passthrough form) becomes
`DequantizeLinear -> MaxPool -> QuantizeLinear` with the producer's scale
and zero point on both sides, which is exact (max commutes with a monotone
dequantization). That is the form `rocket-fuse-int8-max-pool` claims.

Each such node becomes the `DequantizeLinear -> float op -> QuantizeLinear`
it computes, with the node's own scales and zero points, in the same shape
ONNX Runtime's QDQ quantizer writes:

- weights and an int32 bias as constant `DequantizeLinear`s, `axis=0` when
  per-channel;
- the bias scale `x_scale * w_scale` as a new float32 initializer, and an
  int32 zero zero point, as QDQ has them.

That QDQ form is what the Rocket int8 rewrites claim:

- `rocket-fuse-qdq-conv` (convolutions, including per-channel, and the
  `Gemm` as a 1x1 conv);
- `rocket-fuse-int8-residual-add`;
- `rocket-fuse-int8-global-avg-pool`.

ONNX Runtime runs the rewritten graph the same as the original: each contrib
kernel is specified as exactly this dequantize / compute / requantize. The
expansion is not bit-exact against ORT's fused kernels (they round once, in
fixed point, where the expansion rounds a float result), so the oracle should
come from the rewritten model, which is the one the compiler sees.

A per-tensor `QLinearConv` with `uint8` activations, which is what
`tools/quantize_onnx_int8.py` writes, is left alone: it already takes the
QOperator requant path.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _attributes(node: onnx.NodeProto) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


ALL_OPS = frozenset({"QLinearAdd", "QLinearGlobalAveragePool", "QGemm", "QLinearConv", "MaxPool"})


class _Expander:
    def __init__(self, model: onnx.ModelProto, ops: frozenset[str] = ALL_OPS):
        self.model = model
        self.ops = ops
        self.initializers = {i.name: i for i in model.graph.initializer}
        self.added: list[onnx.TensorProto] = []
        self.nodes: list[onnx.NodeProto] = []
        self.names: set[str] = {i.name for i in model.graph.initializer}
        # Quantized tensor -> (scale, zero point), for ops that pass codes
        # through without naming them.
        self.codes: dict[str, tuple[str, str]] = {}
        for node in model.graph.node:
            self.names.update(node.output)

    def array(self, name: str) -> np.ndarray | None:
        initializer = self.initializers.get(name)
        return None if initializer is None else numpy_helper.to_array(initializer)

    def fresh(self, base: str) -> str:
        name, k = base, 0
        while name in self.names:
            k += 1
            name = f"{base}_{k}"
        self.names.add(name)
        return name

    def constant(self, base: str, value: np.ndarray) -> str:
        name = self.fresh(base)
        self.added.append(numpy_helper.from_array(value, name))
        return name

    def dequantize(self, value: str, scale: str, zero_point: str | None, base: str, axis: int | None = None) -> str:
        out = self.fresh(f"{value}_dequantized")
        inputs = [value, scale] + ([zero_point] if zero_point else [])
        # Numbered by position, as quantize_onnx_int8.py has always named them.
        name = self.fresh(f"{base}_{len(self.nodes)}_DequantizeLinear")
        node = helper.make_node("DequantizeLinear", inputs, [out], name=name)
        if axis is not None:
            node.attribute.append(helper.make_attribute("axis", axis))
        self.nodes.append(node)
        return out

    def quantize(self, value: str, scale: str, zero_point: str, output: str, base: str) -> None:
        self.nodes.append(
            helper.make_node(
                "QuantizeLinear", [value, scale, zero_point], [output], name=self.fresh(f"{base}_QuantizeLinear")
            )
        )

    def bias(self, bias: str, x_scale: str, w_scale: str, base: str) -> str | None:
        """`DequantizeLinear(bias, x_scale * w_scale, 0)`, the QDQ bias."""
        xs, ws, b = self.array(x_scale), self.array(w_scale), self.array(bias)
        if xs is None or ws is None or b is None or b.dtype != np.int32 or xs.size != 1:
            return None
        scale = (np.float32(xs.reshape(())) * ws.astype(np.float32)).astype(np.float32)
        scale_name = self.constant(f"{bias}_scale", scale)
        zero_name = self.constant(f"{bias}_zero_point", np.zeros(scale.shape, np.int32))
        return self.dequantize(bias, scale_name, zero_name, base, axis=0 if scale.ndim else None)

    # -- per op -------------------------------------------------------------

    def qlinear_add(self, node: onnx.NodeProto) -> bool:
        a, a_s, a_z, b, b_s, b_z, y_s, y_z = node.input
        base = node.name or node.output[0]
        total = self.fresh(f"{node.output[0]}_float")
        self.nodes.append(
            helper.make_node(
                "Add",
                [self.dequantize(a, a_s, a_z, base), self.dequantize(b, b_s, b_z, base)],
                [total],
                name=self.fresh(f"{base}_float"),
            )
        )
        self.quantize(total, y_s, y_z, node.output[0], base)
        return True

    def qlinear_global_average_pool(self, node: onnx.NodeProto) -> bool:
        if _attributes(node).get("channels_last", 0) != 0:
            return False
        x, x_s, x_z, y_s, y_z = node.input
        base = node.name or node.output[0]
        pooled = self.fresh(f"{node.output[0]}_float")
        self.nodes.append(
            helper.make_node(
                "GlobalAveragePool", [self.dequantize(x, x_s, x_z, base)], [pooled], name=self.fresh(f"{base}_float")
            )
        )
        self.quantize(pooled, y_s, y_z, node.output[0], base)
        return True

    def qgemm(self, node: onnx.NodeProto) -> bool:
        attrs = _attributes(node)
        if attrs.get("alpha", 1.0) != 1.0 or attrs.get("transA", 0) != 0:
            return False
        inputs = list(node.input) + [""] * (9 - len(node.input))
        a, a_s, a_z, b, b_s, b_z, c, y_s, y_z = inputs
        trans_b = attrs.get("transB", 0)
        w_scale = self.array(b_s)
        if w_scale is None:
            return False
        base = node.name or node.output[0]
        gemm_inputs = [
            self.dequantize(a, a_s, a_z, base),
            # A per-channel scale runs along N: B's dim 0 when transposed.
            self.dequantize(b, b_s, b_z, base, axis=(0 if trans_b else 1) if w_scale.size > 1 else None),
        ]
        if c:
            dequantized = self.bias(c, a_s, b_s, base)
            if dequantized is None:
                return False
            gemm_inputs.append(dequantized)
        result = node.output[0] if not y_s else self.fresh(f"{node.output[0]}_float")
        self.nodes.append(
            helper.make_node("Gemm", gemm_inputs, [result], name=self.fresh(f"{base}_float"), transB=trans_b)
        )
        if y_s:
            self.quantize(result, y_s, y_z, node.output[0], base)
        return True

    def qlinear_conv(self, node: onnx.NodeProto) -> bool:
        x, x_s, x_z, w, w_s, w_z, y_s, y_z, *rest = node.input
        w_scale, x_zero_point = self.array(w_s), self.array(x_z)
        if w_scale is None:
            return False
        per_channel = w_scale.size > 1
        signed = x_zero_point is not None and x_zero_point.dtype == np.int8
        if not (per_channel or signed):
            return False
        base = node.name or node.output[0]
        conv_inputs = [self.dequantize(x, x_s, x_z, base), self.dequantize(w, w_s, w_z, base, axis=0)]
        if rest and rest[0]:
            dequantized = self.bias(rest[0], x_s, w_s, base)
            if dequantized is None:
                return False
            conv_inputs.append(dequantized)
        result = self.fresh(f"{node.output[0]}_float")
        conv = helper.make_node("Conv", conv_inputs, [result], name=self.fresh(f"{base}_float"))
        conv.attribute.extend(node.attribute)
        self.nodes.append(conv)
        self.quantize(result, y_s, y_z, node.output[0], base)
        return True

    def max_pool_on_codes(self, node: onnx.NodeProto) -> bool:
        if len(node.output) != 1 or node.input[0] not in self.codes:
            return False
        scale, zero_point = self.codes[node.input[0]]
        scale_value = self.array(scale)
        if scale_value is None or scale_value.size != 1:
            return False
        base = node.name or node.output[0]
        pooled = self.fresh(f"{node.output[0]}_float")
        pool = helper.make_node(
            "MaxPool",
            [self.dequantize(node.input[0], scale, zero_point, base)],
            [pooled],
            name=self.fresh(f"{base}_float"),
        )
        pool.attribute.extend(node.attribute)
        self.nodes.append(pool)
        self.quantize(pooled, scale, zero_point, node.output[0], base)
        return True

    # Where each op that writes codes names their scale and zero point.
    _OUTPUT_PARAMS = {
        "QuantizeLinear": (1, 2),
        "QLinearConv": (6, 7),
        "QLinearMatMul": (6, 7),
        "QLinearAdd": (6, 7),
        "QLinearGlobalAveragePool": (3, 4),
        "QGemm": (7, 8),
    }

    def note_codes(self, node: onnx.NodeProto) -> None:
        params = self._OUTPUT_PARAMS.get(node.op_type)
        if params is not None:
            scale, zero = params
            if len(node.input) > zero and node.input[scale] and node.input[zero]:
                self.codes[node.output[0]] = (node.input[scale], node.input[zero])
        elif node.op_type in ("MaxPool", "Flatten", "Reshape") and node.input[0] in self.codes:
            self.codes[node.output[0]] = self.codes[node.input[0]]

    def run(self) -> dict[str, int]:
        handlers = {
            ("com.microsoft", "QLinearAdd"): self.qlinear_add,
            ("com.microsoft", "QLinearGlobalAveragePool"): self.qlinear_global_average_pool,
            ("com.microsoft", "QGemm"): self.qgemm,
            ("", "QLinearConv"): self.qlinear_conv,
            ("ai.onnx", "QLinearConv"): self.qlinear_conv,
            ("", "MaxPool"): self.max_pool_on_codes,
            ("ai.onnx", "MaxPool"): self.max_pool_on_codes,
        }
        counts: dict[str, int] = {}
        for node in self.model.graph.node:
            handler = handlers.get((node.domain, node.op_type)) if node.op_type in self.ops else None
            mark = len(self.nodes)
            self.note_codes(node)
            if handler is not None and handler(node):
                key = {"MaxPool": "MaxPool on codes"}.get(node.op_type, node.op_type)
                counts[key] = counts.get(key, 0) + 1
            else:
                del self.nodes[mark:]
                self.nodes.append(node)
        if counts:
            del self.model.graph.node[:]
            self.model.graph.node.extend(self.nodes)
            self.model.graph.initializer.extend(self.added)
            # A rewritten node's float intermediates have no value_info; the
            # old quantized ones keep theirs and stay right.
        return counts


def expand_qoperator_ops(model: onnx.ModelProto, ops: frozenset[str] = ALL_OPS) -> dict[str, int]:
    """Rewrites the nodes described in the module docstring, in place.

    `ops` limits the rewrite to those op types (names from `ALL_OPS`).

    Returns how many nodes of each kind were rewritten; empty when the model
    has none, in which case it is untouched. A node outside what is handled
    (a `QGemm` with `alpha != 1`, a `QLinearGlobalAveragePool` with
    `channels_last=1`, a bias whose scale is not an initializer) is left as
    it was.
    """
    return _Expander(model, ops).run()


def has_microsoft_opset_users(model: onnx.ModelProto) -> bool:
    return any(node.domain == "com.microsoft" for node in model.graph.node)


def drop_unused_microsoft_opset(model: onnx.ModelProto) -> None:
    """Removes the `com.microsoft` opset import once no node uses it."""
    if has_microsoft_opset_users(model):
        return
    kept = [o for o in model.opset_import if o.domain != "com.microsoft"]
    del model.opset_import[:]
    model.opset_import.extend(kept)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m rocket_compiler.importer.qoperator_expand",
        description=(
            "Rewrite a model ONNX Runtime quantized in QOperator format (QLinearConv,\n"
            "QLinearAdd, QGemm, ...) as the QDQ model the NPU's int8 path reads, then\n"
            "check that ONNX Runtime gives the same output on both.\n"
            "\n"
            "rocket import already does this rewrite on its own. Run this to look at\n"
            "or check the rewritten model."
        ),
        epilog="example:\n  python -m rocket_compiler.importer.qoperator_expand model.qop.onnx model.qdq.onnx",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="the QOperator .onnx model")
    parser.add_argument("output", help="where to write the rewritten .onnx")
    parser.add_argument(
        "--no-compare", action="store_true", help="skip running ONNX Runtime on both models"
    )
    args = parser.parse_args()

    model = onnx.load(args.input)
    counts = expand_qoperator_ops(model)
    drop_unused_microsoft_opset(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print("rewritten: " + (", ".join(f"{n} {kind}" for kind, n in counts.items()) or "nothing"))
    if args.no_compare:
        return

    import onnxruntime as ort

    def run(path: str, feeds: dict | None = None):
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        if feeds is None:
            rng = np.random.default_rng(0)
            feeds = {}
            for i in session.get_inputs():
                if i.type != "tensor(float)" or not all(isinstance(d, int) for d in i.shape):
                    raise SystemExit(f"error: input {i.name} is {i.type} {i.shape}; pass --no-compare")
                feeds[i.name] = rng.normal(0.45, 0.225, i.shape).astype(np.float32)
        return feeds, session.run(None, feeds)

    feeds, before = run(args.input)
    _, after = run(args.output, feeds)
    for k, (a, b) in enumerate(zip(before, after)):
        a, b = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
        top = min(5, a.size)
        same = len(set(np.argsort(-a)[:top]) & set(np.argsort(-b)[:top]))
        print(
            f"output {k}: max|d| {float(np.abs(a - b).max()):.4f}, argmax {int(a.argmax())} -> {int(b.argmax())}, "
            f"top-{top} overlap {same}/{top}"
        )


if __name__ == "__main__":
    main()
