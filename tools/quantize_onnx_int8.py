#!/usr/bin/env python3
"""Statically quantize an fp32 ONNX model into the int8 form Rocket can offload.

FROZEN REFERENCE (2026-11-29). To quantize a model, use the compiler:
`tools/quantize_prepare.py`, then `rocket-compiler calibrate` and
`rocket-compiler compile --quantize-ranges` (agent-docs/onnx-to-numbers.md,
"int8"). This script stays, unchanged, as the reference the compiler's
quantizer is gated against: the ImageNet accuracy table's `ours_*` models
(agent-docs/accuracy-gate-imagenet.md) and the bit-exact Phase 0 and Phase 1
gates (agent-docs/quantize-in-compiler-design.md) are its output. Do not add
features or change its numbers; a change here moves the reference. Its
calibration runs at onnxruntime's default thread count, one per physical
core, so its ranges belong to the machine that ran it; `rocket-compiler
calibrate --intra-op-threads 0` reproduces them on that machine.

Run with a Python that has onnxruntime, e.g.

    ~/.local/share/pipx/venvs/optimum-onnx/bin/python tools/quantize_onnx_int8.py ...

Why static rather than ORT's `quantize_dynamic`: dynamic quantization emits
DynamicQuantizeLinear, which recomputes each activation's scale at runtime by
scanning the whole tensor in f32. On MobileNetV2 that is ~19M f32 elements of
reduction traffic per inference -- far more work than the convolutions it is
trying to speed up. Static quantization bakes the scales in from a calibration
pass, so all of that disappears.

Three choices here are not stylistic; the Rocket path breaks without them, and
`verify_quantized_model` below re-checks each one on the result rather than
trusting the flags:

  * QuantFormat.QOperator, so convolutions become `QLinearConv`. That is the
    op torch-mlir lowers to `linalg.conv_2d_nchw_fchw_q`, which the Rocket
    transform spec then dequantizes and claims.

  * No per-channel QLinearConv in the output. Weights are quantized per
    channel by default, which accuracy wants (see `--per-channel`), but
    torch-mlir's QLinearConv pattern *silently* falls back to dequantizing
    both operands and running a full f32 convolution when the weight scales
    are per-channel -- no error, just a much slower model than the one you
    started with. So each per-channel QLinearConv is respelled as
    DQ -> Conv -> Q, the QDQ form Rocket's `rocket-fuse-qdq-conv` takes to
    int8 with per-channel scales. `--no-per-channel` leaves per-tensor
    QLinearConvs, the form this tool wrote before 2026-11-28.

  * A symmetric (zero-point 0) weight quantization, which QuantType.QInt8
    gives by default. Rocket's `int8_accumulator` precision refuses a non-zero
    weight zero point, because only the zero-zero-point hardware bypass is
    validated. Activation zero points are free to be non-zero: the compiler
    folds those into a CPU-side correction.

One choice is about speed rather than correctness: Relu and Clip are
quantized alongside Conv (`--quantize-op-types Conv Relu Clip`, the
default). For either, ORT's QOperator quantizer does not emit a quantized op
-- it *removes* the activation and gives the convolution in front of it the
activation's output scale and zero point. The uint8 saturation then does
the clamping: zero point 0 is the ReLU, and for ReLU6 (`Clip(0, 6)`) the top
of the calibrated range, at most 6, is the upper clamp. Left in float,
every Conv -> Relu -> Conv edge became QLinearConv -> Dequantize -> Relu ->
Quantize -> QLinearConv: a CPU requantization pass between every pair of
offloaded convolutions (33 of them on ResNet50) and no NPU->NPU edge
anywhere. Folding Relu took ResNet50 from 64.8 to 57.6 ms. Folding Clip
took MobileNetV2 from 30.0 to 21.0 ms, against 44 ms for its own
`--no-offload` build (agent-docs/quantization-byo-measured.md). It also
changes the model's numbers (one rounding instead of two), so outputs are
not comparable with a model quantized without it. A Relu whose input is not
quantized -- after a residual Add, which stays float -- is left as it is.
So is one that ORT's fold would delete without clamping (see
`unfoldable_activations`).

The batch dimension is pinned to 1 first. Every matcher in the Rocket
transform spec requires batch 1, so a symbolic-batch model compiles perfectly
cleanly and offloads nothing at all.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qoperator_expand import expand_qoperator_ops  # noqa: E402

try:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process
except ImportError as err:  # pragma: no cover - environment guard
    raise SystemExit(
        "onnxruntime is required. Try "
        "~/.local/share/pipx/venvs/optimum-onnx/bin/python"
    ) from err


def pin_batch(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace every symbolic dim on the graph boundary with 1 and re-infer."""

    def pin(values) -> None:
        for value in values:
            for dim in value.type.tensor_type.shape.dim:
                if dim.HasField("dim_param"):
                    dim.ClearField("dim_param")
                    dim.dim_value = 1

    pin(model.graph.input)
    pin(model.graph.output)
    # Stale value_info carries the old symbolic dims through inference and
    # produces a model that disagrees with its own inputs.
    del model.graph.value_info[:]
    return shape_inference.infer_shapes(model)


class ArrayCalibrationReader(CalibrationDataReader):
    """Feeds a fixed stack of already-preprocessed NCHW batches to the calibrator."""

    def __init__(self, input_name: str, batches: np.ndarray) -> None:
        self.input_name = input_name
        self.batches = batches
        self.index = 0

    def get_next(self):
        if self.index >= len(self.batches):
            return None
        batch = self.batches[self.index : self.index + 1]
        self.index += 1
        return {self.input_name: batch}

    def rewind(self) -> None:
        self.index = 0


def load_images(
    directory: Path,
    count: int,
    mean: float,
    std: float,
    torchvision_weights: str | None = None,
) -> np.ndarray:
    from PIL import Image

    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in suffixes)
    if not paths:
        raise SystemExit(f"no images found under {directory}")
    paths = paths[:count]
    print(f"calibrating on {len(paths)} image(s) from {directory}")

    if torchvision_weights:
        from imagenet_preprocess import describe, preprocess, torchvision_transform

        transform = torchvision_transform(torchvision_weights)
        print(f"preprocessing as {torchvision_weights}: {describe(transform)}")
        return np.stack([preprocess(Image.open(p), transform) for p in paths])

    batches = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        # Resize-shortest-side-to-256 then center crop 224, the standard
        # ImageNet eval transform this model was trained against.
        width, height = image.size
        scale = 256 / min(width, height)
        image = image.resize(
            (round(width * scale), round(height * scale)), Image.BILINEAR
        )
        width, height = image.size
        left, top = (width - 224) // 2, (height - 224) // 2
        image = image.crop((left, top, left + 224, top + 224))
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - mean) / std
        batches.append(array.transpose(2, 0, 1))
    return np.stack(batches).astype(np.float32)


def synthetic_batches(count: int, mean: float, std: float) -> np.ndarray:
    """Random calibration input.

    This produces a *functional* model with *bad* accuracy: calibration is
    what picks each activation's range, and noise has neither the dynamic
    range nor the per-channel structure of real images. Use it to bring up
    and benchmark the compile/offload path, never to judge accuracy.
    """
    rng = np.random.default_rng(20260830)
    # Uniform over the pixel range, then the model's own normalization, so
    # the ranges are at least the right order of magnitude.
    pixels = rng.uniform(0.0, 1.0, size=(count, 224, 224, 3)).astype(np.float32)
    normalized = (pixels - mean) / std
    return normalized.transpose(0, 3, 1, 2).copy()


def asymmetric_pad_convs(path: Path) -> list[str]:
    """Conv nodes whose ONNX `pads` are asymmetric.

    torch-mlir's QLinearConv lowering *segfaults* on these. Its padding helper
    picks a pad value with `isa<IntegerType>` / `isa<FloatType>` on the input
    dtype, and a quantized dtype is neither, so the value stays null and the
    aten.pad it builds gets a null operand. Nothing warns; iree-compile dumps
    core. (The ConvInteger path avoids this because
    RocketExpandOnnxConvIntegerPass does its own padding.)

    Leaving these few nodes in float is a real fix rather than a dodge: the
    Rocket transform spec demotes leftover f32 convolutions to f16 and offloads
    them through the fp16 path, so they still run on the NPU.
    """
    model = onnx.load(path)
    names = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        for attr in node.attribute:
            if attr.name == "pads":
                pads = list(attr.ints)
                half = len(pads) // 2
                if pads[:half] != pads[half:]:
                    names.append(node.name)
    return names


def unfoldable_activations(path: Path) -> list[tuple[str, str]]:
    """Conv-fed Relu/Clip nodes that ORT's QOperator fold would silently drop.

    ORT implements the fold in two places that do not check each other.
    `QLinearActivation` deletes *every* Relu/Clip whose input is a quantized
    tensor and aliases its output to that input. Only `adjust_tensor_ranges`
    makes the clamp real, by giving the convolution the activation's
    calibrated output range so the uint8 saturation does the clamping. And it
    does that only when the convolution's output has exactly one consumer.
    Even then, a range always includes 0, so a Clip whose bounds exclude 0
    (`min > 0` or `max < 0`) loses that bound. In both cases the activation is
    gone from the model and nothing warns.

    MobileNetV2's ReLU6 is `Clip(0, 6)` on a single-consumer convolution
    output, so every one of them folds. Returns `(name, reason)` for each node
    that must stay in float instead.
    """
    model = onnx.load(path)
    initializers = {init.name: init for init in model.graph.initializer}
    producers = {out: node for node in model.graph.node for out in node.output}
    consumers: dict[str, int] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers[name] = consumers.get(name, 0) + 1

    def bound(node: onnx.NodeProto, slot: int, attr: str) -> float | None:
        """A Clip bound as a float, +-inf when absent, None when not constant."""
        if any(a.name == attr for a in node.attribute):  # opset < 11
            return next(a.f for a in node.attribute if a.name == attr)
        if len(node.input) <= slot or not node.input[slot]:
            return -np.inf if attr == "min" else np.inf
        init = initializers.get(node.input[slot])
        return None if init is None else float(numpy_helper.to_array(init))

    unfoldable = []
    for node in model.graph.node:
        if node.op_type not in ("Relu", "Clip"):
            continue
        producer = producers.get(node.input[0])
        if producer is None or producer.op_type != "Conv":
            continue  # input stays float, so ORT keeps the node as it is
        if consumers.get(node.input[0], 0) != 1:
            unfoldable.append((node.name, "its input has other consumers"))
        elif node.op_type == "Clip":
            low, high = bound(node, 1, "min"), bound(node, 2, "max")
            if low is None or high is None:
                unfoldable.append((node.name, "non-constant bounds"))
            elif low > 0 or high < 0:
                unfoldable.append((node.name, f"bounds [{low}, {high}] exclude 0"))
    return unfoldable


def share_maxpool_quantization(path: Path) -> int:
    """Give each MaxPool's output its input's quantization.

    QOperator format leaves MaxPool in float: `DequantizeLinear(x) ->
    MaxPool -> QuantizeLinear` with an output scale calibrated on its own.
    Max commutes with a monotone dequantization, so with equal parameters
    the pair is exactly a max pool on the int8 codes -- no rounding at all --
    and that is what lets the NPU run it at int8. With different parameters
    it is a max pool followed by a requantization, which only adds rounding:
    every value a max pool outputs is already on its input's grid. ONNX
    Runtime's QDQ quantizer shares the parameters the same way.

    Rewrites the output scale and zero-point initializers in place, so every
    consumer (the QuantizeLinear and the convolutions that read its scale)
    stays consistent. Returns the number of MaxPools changed.
    """
    model = onnx.load(path)
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    initializers = {init.name: init for init in graph.initializer}
    changed = 0
    for node in graph.node:
        if node.op_type != "MaxPool":
            continue
        dequant = producers.get(node.input[0])
        if dequant is None or dequant.op_type != "DequantizeLinear":
            continue
        quants = [n for n in graph.node if n.op_type == "QuantizeLinear" and n.input[0] == node.output[0]]
        if len(quants) != 1:
            continue
        quant = quants[0]
        if len(dequant.input) < 3 or len(quant.input) < 3:
            continue
        pairs = [(dequant.input[1], quant.input[1]), (dequant.input[2], quant.input[2])]
        if not all(src in initializers and dst in initializers for src, dst in pairs):
            continue
        for src, dst in pairs:
            initializers[dst].CopyFrom(
                numpy_helper.from_array(numpy_helper.to_array(initializers[src]), dst)
            )
        changed += 1
    onnx.save(model, path)
    return changed


def quantize_residual_skips(path: Path) -> int:
    """Make every residual Add read its float operand back through int8.

    After QOperator quantization a residual block's tail is
    `Add(DequantizeLinear(conv_out), skip)` with `skip` a *float* tensor --
    the previous block's ReLU output, kept in float because Add is not a
    quantized op here. That skip is also quantized (a QuantizeLinear feeds
    the next convolutions from it), so this points the Add at
    `DequantizeLinear(that QuantizeLinear)` instead: both operands int8, the
    form a fully quantized ResNet deploys, and one the NPU's int8 EW add can
    run. It is lossy -- the skip loses everything below its 8-bit
    quantization step -- and it is a model change, so compare the result
    with its own `--no-offload` build, not with the model without it.
    Returns the number of Add operands rewritten.
    """
    model = onnx.load(path)
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    quantizers: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            quantizers.setdefault(node.input[0], node)

    new_nodes: list[onnx.NodeProto] = []
    rewritten = 0
    dequantized: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "Add":
            for slot, name in enumerate(node.input):
                producer = producers.get(name)
                if producer is not None and producer.op_type == "DequantizeLinear":
                    continue
                quantizer = quantizers.get(name)
                if quantizer is None:
                    continue
                if name not in dequantized:
                    out = f"{name}_requantized_skip"
                    new_nodes.append(
                        onnx.helper.make_node(
                            "DequantizeLinear",
                            [quantizer.output[0], quantizer.input[1], quantizer.input[2]],
                            [out],
                            name=f"{name}_skip_DequantizeLinear",
                        )
                    )
                    dequantized[name] = out
                node.input[slot] = dequantized[name]
                rewritten += 1
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return rewritten


def split_gemms_for_quantization(path: Path) -> list[str]:
    """Rewrite each classifier `Gemm` as `MatMul` + `Add`, in place.

    QOperator format quantizes a `Gemm` as com.microsoft `QGemm`, which
    torch-mlir cannot lower, but a `MatMul` as the standard `QLinearMatMul`,
    which it lowers to `linalg.quantized_matmul` -- and Rocket runs that as
    the int8 1x1 convolution `fc.rs` lowers an FC to. So the Gemm is split
    first: `MatMul(x, transpose(B))` with the weight transposed once at
    quantization time, then the bias `Add`, which stays float after the
    `QLinearMatMul`'s DequantizeLinear.

    Only the plain classifier form is split: `alpha = beta = 1`, no `transA`,
    a constant 2-D `B` and a constant 1-D `C` (or none). Returns the names of
    the new MatMul nodes, so the caller quantizes those and no other MatMul.
    It must run after `quant_pre_process`, whose optimizer fuses a MatMul and
    an Add straight back into a Gemm.
    """
    model = onnx.load(path)
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    matmuls: list[str] = []
    new_nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        if node.op_type != "Gemm" or node.domain not in ("", "ai.onnx"):
            new_nodes.append(node)
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        weight = initializers.get(node.input[1])
        bias = initializers.get(node.input[2]) if len(node.input) > 2 and node.input[2] else None
        plain = (
            attrs.get("alpha", 1.0) == 1.0
            and attrs.get("beta", 1.0) == 1.0
            and attrs.get("transA", 0) == 0
            and weight is not None
            and len(weight.dims) == 2
            and (bias is None or len(bias.dims) == 1)
            and (len(node.input) < 3 or not node.input[2] or bias is not None)
        )
        if not plain:
            new_nodes.append(node)
            continue
        w = numpy_helper.to_array(weight)
        if attrs.get("transB", 0):
            w = w.T
        name = node.name or node.output[0]
        weight_name = f"{node.input[1]}_matmul"
        graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w), weight_name))
        product = node.output[0] if bias is None else f"{node.output[0]}_matmul"
        new_nodes.append(
            onnx.helper.make_node(
                "MatMul", [node.input[0], weight_name], [product], name=f"{name}_MatMul"
            )
        )
        if bias is not None:
            new_nodes.append(
                onnx.helper.make_node(
                    "Add", [product, node.input[2]], [node.output[0]], name=f"{name}_bias_Add"
                )
            )
        matmuls.append(f"{name}_MatMul")
    del graph.node[:]
    graph.node.extend(new_nodes)
    # The original weights are now unused; drop them rather than ship both.
    used = {name for node in graph.node for name in node.input}
    kept = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return matmuls


def classifier_pool_adds(path: Path) -> list[str]:
    """The residual Adds whose (ReLU'd) output only a GlobalAveragePool reads.

    ResNet's last block ends `Relu(Add(conv, skip)) -> GlobalAveragePool`, and
    QOperator quantizes a pool only when its input is already quantized, so
    with that Add left float the whole classifier tail stays float. Each Add
    returned here is quantized too. Only a single-consumer Add -> Relu edge
    qualifies: that is when ORT's `adjust_tensor_ranges` gives the Add the
    Relu's range, so the uint8 saturation does the ReLU that
    `QLinearActivation` then deletes (see `unfoldable_activations`).
    """
    model = onnx.load(path)
    producers = {out: node for node in model.graph.node for out in node.output}
    consumers: dict[str, int] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers[name] = consumers.get(name, 0) + 1
    adds = []
    for node in model.graph.node:
        if node.op_type != "GlobalAveragePool":
            continue
        relu = producers.get(node.input[0])
        if relu is None or relu.op_type != "Relu" or consumers.get(relu.output[0], 0) != 1:
            continue
        add = producers.get(relu.input[0])
        if add is not None and add.op_type == "Add" and consumers.get(add.output[0], 0) == 1:
            adds.append(add.name)
    return adds


def expand_contrib_qlinear_ops(path: Path) -> int:
    """Spell com.microsoft QLinearAdd / QLinearGlobalAveragePool in standard ops.

    QOperator writes a quantized Add or GlobalAveragePool as those two
    contrib ops, which torch-mlir cannot lower. `qoperator_expand.py`
    rewrites each as the DequantizeLinear -> float op -> QuantizeLinear it
    computes, with the same scales and zero points: the form Rocket's int8
    residual-add and integer global-pool rewrites claim. `import_onnx.py`
    applies the same rewrite to any QOperator model; doing it here as well
    keeps this tool's output importable by plain `iree-import-onnx`.
    Returns the number of nodes expanded.
    """
    model = onnx.load(path)
    # Only the two contrib ops: the QLinearConvs stay for the passes and the
    # verify step that read them, and `respell_per_channel_convs` runs last.
    counts = expand_qoperator_ops(model, ops=frozenset({"QLinearAdd", "QLinearGlobalAveragePool"}))
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return sum(counts.values())


def respell_per_channel_convs(path: Path) -> int:
    """Spell each per-channel QLinearConv as DQ(x), DQ(w), DQ(b) -> Conv -> Q.

    torch-mlir lowers a QLinearConv with per-channel weight scales by
    dequantizing it to an f32 convolution, which Rocket then runs at fp16:
    the int8 path is lost without an error. The QDQ form computes the same
    thing -- onnxruntime gives bit-identical outputs for the two -- and is
    the one `rocket-fuse-qdq-conv` takes to the requantized int8 path, per-
    channel scales included (the BS plane's shift lanes). The bias keeps
    QLinearConv's meaning: int32 in units of x_scale * w_scale[c].

    Runs last, after every pass that looks for QLinearConv by name. Returns
    the number of convolutions respelled; per-tensor ones are left alone.
    """
    model = onnx.load(path)
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}

    def const(name: str) -> np.ndarray:
        return numpy_helper.to_array(initializers[name])

    new_nodes: list[onnx.NodeProto] = []
    respelled = 0
    for node in graph.node:
        if node.op_type != "QLinearConv" or const(node.input[4]).size == 1:
            new_nodes.append(node)
            continue
        x, xs, xz, w, ws, wz, ys, yz = node.input[:8]
        bias = node.input[8] if len(node.input) > 8 and node.input[8] else None
        base = node.name or node.output[0]
        conv_inputs = [f"{base}_x_dequantized", f"{base}_w_dequantized"]
        new_nodes.append(
            onnx.helper.make_node("DequantizeLinear", [x, xs, xz], [conv_inputs[0]], name=f"{base}_DequantizeLinear_x")
        )
        new_nodes.append(
            onnx.helper.make_node(
                "DequantizeLinear", [w, ws, wz], [conv_inputs[1]], name=f"{base}_DequantizeLinear_w", axis=0
            )
        )
        if bias:
            scale = (const(xs).astype(np.float32) * const(ws).astype(np.float32)).astype(np.float32)
            graph.initializer.append(numpy_helper.from_array(scale, f"{base}_bias_scale"))
            graph.initializer.append(
                numpy_helper.from_array(np.zeros(scale.shape, np.int32), f"{base}_bias_zero_point")
            )
            conv_inputs.append(f"{base}_bias_dequantized")
            new_nodes.append(
                onnx.helper.make_node(
                    "DequantizeLinear",
                    [bias, f"{base}_bias_scale", f"{base}_bias_zero_point"],
                    [conv_inputs[2]],
                    name=f"{base}_DequantizeLinear_bias",
                    axis=0,
                )
            )
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        new_nodes.append(
            onnx.helper.make_node("Conv", conv_inputs, [f"{base}_float"], name=f"{base}_float", **attrs)
        )
        new_nodes.append(
            onnx.helper.make_node(
                "QuantizeLinear", [f"{base}_float", ys, yz], [node.output[0]], name=f"{base}_QuantizeLinear"
            )
        )
        respelled += 1
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return respelled


def per_tensor_qlinear_matmuls(path: Path, float_model: Path) -> int:
    """Re-quantize each per-channel QLinearMatMul's weight with one scale.

    Rocket's int8 matmul (a QLinearMatMul as a 1x1 requantized convolution)
    takes scalar weight scales and zero points, and a QDQ MatMul is not
    claimed at all, so a per-channel classifier would fall back to fp16. Its
    weight is re-quantized from the float original exactly as per-tensor
    quantization would (ORT's own `quantize_data`, symmetric int8); the
    activation scales are untouched. The classifier's per-tensor weights cost
    nothing measurable on ImageNet (`ours_cls` vs `ours`, tools/accuracy_gate).
    Returns the number of matmuls changed.
    """
    from onnxruntime.quantization.quant_utils import quantize_data

    model = onnx.load(path)
    originals = {init.name: init for init in onnx.load(float_model).graph.initializer}
    initializers = {init.name: init for init in model.graph.initializer}
    changed = 0
    for node in model.graph.node:
        if node.op_type != "QLinearMatMul":
            continue
        b, bs, bz = node.input[3:6]
        if numpy_helper.to_array(initializers[bs]).size == 1:
            continue
        source = b.removesuffix("_quantized")
        if source == b or source not in originals:
            raise SystemExit(f"{node.name}: cannot find the float weight behind {b}")
        weight = numpy_helper.to_array(originals[source])
        zero_point, scale, quantized = quantize_data(
            weight.flatten(), onnx.TensorProto.INT8, True
        )
        for name, value in (
            (b, np.asarray(quantized, np.int8).reshape(weight.shape)),
            (bs, np.asarray(scale, np.float32).reshape(())),
            (bz, np.asarray(zero_point, np.int8).reshape(())),
        ):
            initializers[name].CopyFrom(numpy_helper.from_array(value, name))
        changed += 1
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return changed


def verify_quantized_model(path: Path, per_channel: bool = False) -> int:
    """Re-check on the output the three properties the Rocket path depends on.

    Returns the number of offloadable QLinearConv nodes. Raises if any node
    would take a path that silently defeats the point of quantizing. With
    |per_channel|, a per-channel weight scale is what was asked for and is
    accepted; the weight zero points must still be zero.
    """
    model = onnx.load(path)
    initializers = {init.name: init for init in model.graph.initializer}

    def const(name: str):
        init = initializers.get(name)
        return None if init is None else numpy_helper.to_array(init)

    qlinear = [n for n in model.graph.node if n.op_type == "QLinearConv"]
    leftover = [n for n in model.graph.node if n.op_type == "Conv"]
    problems: list[str] = []

    # QOperator format spells anything but Conv/MatMul in Microsoft's own
    # domain (QLinearAdd, QLinearGlobalAveragePool, QGemm, ...). torch-mlir
    # has no lowering for those, so they do not merely stay on the CPU -- they
    # fail input conversion and the whole compile dies.
    microsoft = sorted({n.op_type for n in model.graph.node if n.domain == "com.microsoft"})
    if microsoft:
        problems.append(
            "com.microsoft ops present: "
            + ", ".join(microsoft)
            + ". torch-mlir cannot lower these; restrict --quantize-op-types."
        )

    for node in qlinear:
        # QLinearConv inputs: x, x_scale, x_zp, w, w_scale, w_zp, y_scale, y_zp
        weight_scale = const(node.input[4])
        weight_zp = const(node.input[5])
        if weight_scale is not None and weight_scale.size > 1 and not per_channel:
            problems.append(
                f"{node.name}: per-channel weight scale ({weight_scale.size} values). "
                "torch-mlir dequantizes this to a full f32 convolution."
            )
        if weight_zp is not None and np.any(weight_zp != 0):
            problems.append(
                f"{node.name}: non-zero weight zero point. Rocket's "
                "int8_accumulator precision rejects this."
            )

    print(f"  QLinearConv nodes (offloadable): {len(qlinear)}")
    matmuls = sum(1 for n in model.graph.node if n.op_type == "QLinearMatMul")
    if matmuls:
        print(f"  QLinearMatMul nodes (offloadable as 1x1 convolutions): {matmuls}")
    print(f"  Conv nodes left in float (fp16 path): {len(leftover)}")
    if problems:
        print("\nverification failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        raise SystemExit("quantized model would not offload as intended")
    scales = "per-channel" if per_channel else "per-tensor"
    print(f"  weight scales {scales}, weight zero points zero: OK")
    return len(qlinear)


def tap_tensor_name(graph: onnx.GraphProto, tap: dict) -> str:
    """The ONNX tensor a `rocket-quantize-taps` tap names.

    Taps are keyed by program order (agent-docs/quantize-in-compiler-design.md,
    "One tap list"): the importer emits nodes in graph order, so the k-th
    `onnx.<Op>` in the MLIR is the k-th `<Op>` node here. `slot` is
    `input<i>`, `result0`, or, for a classifier `Gemm`, `product`: the
    `MatMul` result in front of the bias `Add` that
    `split_gemms_for_quantization` writes, which exists in no unsplit graph and
    is named here exactly as that function names it.
    """
    nodes = [n for n in graph.node if n.op_type == tap["op"]]
    if tap["ordinal"] >= len(nodes):
        raise SystemExit(
            f"tap {tap['index']}: {tap['op']} #{tap['ordinal']} does not exist; the "
            f"prepared ONNX has {len(nodes)} {tap['op']} node(s). Was the MLIR imported "
            "from this prepared model?"
        )
    node = nodes[tap["ordinal"]]
    if tap.get("name") and node.name and tap["name"] != node.name:
        raise SystemExit(
            f"tap {tap['index']}: {tap['op']} #{tap['ordinal']} is {node.name!r} here but "
            f"{tap['name']!r} in the MLIR"
        )
    slot = tap["slot"]
    if slot == "result0":
        return node.output[0]
    if slot == "product":
        has_bias = len(node.input) > 2 and bool(node.input[2])
        return f"{node.output[0]}_matmul" if has_bias else node.output[0]
    if slot.startswith("input"):
        return node.input[int(slot[len("input"):])]
    raise SystemExit(f"tap {tap['index']}: unknown slot {slot!r}")


def tensor_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    shapes = {}
    for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
        dims = value.type.tensor_type.shape.dim
        shapes[value.name] = [d.dim_value if d.HasField("dim_value") else -1 for d in dims]
    return shapes


def write_ranges(taps_path: Path, prepared: Path, tensors_data_path: Path, out: Path, inputs: int) -> None:
    """Write `ranges.json` for `rocket-compiler --quantize-ranges` (Phase 0).

    Reads the tap list `rocket-quantize-taps` wrote for the import of
    |prepared|, maps each tap to its ONNX tensor by ordinal, checks the
    tensor's shape against the MLIR type the tap recorded, and writes ORT's
    own calibrated min and max for it, straight out of the `TensorsData` this
    run calibrated (`calibration_cache_path`). Any tap that cannot be mapped,
    whose shape disagrees, or that ORT did not calibrate is an error, never a
    skipped tap.
    """
    import json

    import onnxruntime
    from onnxruntime.quantization.calibrate import load_tensors_data

    taps = json.loads(taps_path.read_text())
    model = onnx.load(prepared)
    shapes = tensor_shapes(model)
    data = load_tensors_data(tensors_data_path)
    entries = []
    for tap in taps["taps"]:
        tensor = tap_tensor_name(model.graph, tap)
        if tap["slot"] == "product":
            gemm = [n for n in model.graph.node if n.op_type == "Gemm"][tap["ordinal"]]
            expected = shapes.get(gemm.output[0])
        else:
            expected = shapes.get(tensor)
        if expected is not None and expected != tap["shape"]:
            raise SystemExit(
                f"tap {tap['index']} ({tap['op']} #{tap['ordinal']} {tap['slot']}): ONNX tensor "
                f"{tensor!r} has shape {expected}, the MLIR operand {tap['shape']}"
            )
        if tensor not in data.data:
            raise SystemExit(
                f"tap {tap['index']} ({tap['op']} #{tap['ordinal']} {tap['slot']}): onnxruntime "
                f"did not calibrate {tensor!r}"
            )
        low, high = data[tensor].range_value
        entries.append(
            {
                "index": tap["index"],
                "tensor": tensor,
                # float(np.float32) is that float32 exactly, and Python prints
                # the shortest decimal that round-trips it.
                "min": float(np.asarray(low, np.float32).reshape(())),
                "max": float(np.asarray(high, np.float32).reshape(())),
            }
        )
    out.write_text(
        json.dumps(
            {
                "version": 1,
                "fingerprint": taps["fingerprint"],
                "options": taps["options"],
                "source": f"onnxruntime {onnxruntime.__version__} MinMax TensorsData "
                "(tools/quantize_onnx_int8.py)",
                "inputs": inputs,
                "taps": entries,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {len(entries)} tap range(s) to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Frozen reference: quantize with tools/quantize_prepare.py, "
        "`rocket-compiler calibrate` and `compile --quantize-ranges` instead.",
    )
    parser.add_argument("--input", type=Path, required=True, help="fp32 .onnx model")
    parser.add_argument("--output", type=Path, required=True, help="quantized .onnx path")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--calibration-dir", type=Path, help="directory of calibration images"
    )
    source.add_argument(
        "--calibration-npy",
        type=Path,
        help="pre-preprocessed float32 array, shape [N, 3, 224, 224]",
    )
    source.add_argument(
        "--synthetic-calibration",
        type=int,
        metavar="N",
        help="calibrate on N random inputs. Functional but inaccurate -- for "
        "bringing up the offload path, not for judging accuracy.",
    )

    parser.add_argument("--calibration-count", type=int, default=64)
    # google/mobilenet_v2_1.0_224 preprocessing: pixels scaled to [-1, 1].
    # Wrong values here do not break the model, they just calibrate it
    # against ranges it will never see.
    parser.add_argument("--mean", type=float, default=0.5)
    parser.add_argument("--std", type=float, default=0.5)
    parser.add_argument(
        "--torchvision-weights",
        metavar="ENUM.MEMBER",
        help="preprocess --calibration-dir images with this torchvision "
        "weights' own eval transform (e.g. ResNet50_Weights.DEFAULT: resize "
        "232, crop 224, per-channel ImageNet mean/std) instead of --mean/--std "
        "and a 256 resize. Use it for any model export_onnx.py exported.",
    )
    parser.add_argument(
        "--exclude-node",
        action="append",
        default=[],
        metavar="NAME",
        help="leave this node in float; it takes the Rocket fp16 path instead. "
        "Repeatable.",
    )
    parser.add_argument(
        "--quantize-op-types",
        nargs="+",
        default=["Conv", "Relu", "Clip"],
        metavar="OP",
        help="ONNX op types to quantize (default: Conv Relu Clip). Relu and "
        "Clip (ReLU6) are not quantized ops here: ORT folds each one into the "
        "convolution in front of it, "
        "which is what lets consecutive offloaded convolutions chain on the "
        "NPU (see the module docstring). Widening further is usually wrong: "
        "QOperator format spells quantized Add/Gemm/pooling as com.microsoft "
        "ops that torch-mlir cannot lower at all (for a classifier Gemm, use "
        "--quantize-classifier instead). Everything left in float is demoted to f16 "
        "and can still take the Rocket fp16 path.",
    )
    parser.add_argument(
        "--quantize-residual-skip",
        action="store_true",
        help="read every residual Add's float skip back through its own int8 "
        "quantization, so both Add operands are int8 and the NPU can run the "
        "add. Lossy and a model change; off by default.",
    )
    parser.add_argument(
        "--quantize-classifier",
        action="store_true",
        help="quantize the classifier tail too: each Gemm as a QLinearMatMul "
        "plus a float bias Add (QOperator's own QGemm is com.microsoft and "
        "cannot be imported), the GlobalAveragePool and Flatten in front of "
        "it, and a residual Add whose ReLU only that pool reads. Rocket then "
        "runs the FC as an int8 1x1 convolution and the pool as an integer "
        "sum instead of fp16. Lossy -- the FC product is rounded to 8 bits "
        "before the bias, the pool input and output are rounded -- and a "
        "model change; off by default.",
    )
    parser.add_argument(
        "--per-channel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="quantize each convolution's weights with one scale per output "
        "channel (the default) rather than one per tensor "
        "(--no-per-channel); weight zero points stay zero either way. On "
        "ImageNet, per-tensor costs 5.2 points of top-1 on MobileNetV2 (its "
        "depthwise weight ranges vary widely per channel) and 2.0 on ResNet50; "
        "per-channel costs 0.1-0.6, at the same NPU latency "
        "(agent-docs/accuracy-gate-imagenet.md). The convs are written as "
        "DQ -> Conv -> Q, which Rocket runs on its requantized int8 path with "
        "the scales in the BS plane's per-channel lanes. A "
        "--quantize-classifier QLinearMatMul keeps a per-tensor weight, since "
        "Rocket's int8 matmul takes scalar scales.",
    )
    parser.add_argument(
        "--quantize-asymmetric-pads",
        action="store_true",
        help="quantize convolutions with asymmetric padding too. They are "
        "excluded by default because torch-mlir's QLinearConv lowering "
        "segfaults on them; pass this only once that is fixed.",
    )
    parser.add_argument(
        "--keep-prepared",
        type=Path,
        metavar="PATH",
        help="also save the model as quant_pre_process left it (batch pinned, before "
        "any rewrite of this tool's) to PATH: the model `rocket-compiler "
        "--quantize-ranges` quantizes (agent-docs/quantize-in-compiler-design.md)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="stop after --keep-prepared; calibrate and quantize nothing",
    )
    parser.add_argument(
        "--calibration-cache",
        type=Path,
        metavar="PATH",
        help="onnxruntime's calibration_cache_path: the raw MinMax TensorsData as JSON. "
        "Reused, not recomputed, when the file exists.",
    )
    parser.add_argument(
        "--quantize-taps",
        type=Path,
        metavar="TAPS",
        help="the tap list `rocket-quantize-taps` wrote for the import of the "
        "--keep-prepared model, with the same --quantize-* options; with "
        "--ranges-output, this run's calibrated ranges are written per tap",
    )
    parser.add_argument(
        "--ranges-output",
        type=Path,
        metavar="RANGES",
        help="write ranges.json for `rocket-compiler --quantize-ranges` (needs --quantize-taps)",
    )
    args = parser.parse_args()
    if bool(args.quantize_taps) != bool(args.ranges_output):
        parser.error("--quantize-taps and --ranges-output go together")
    if args.ranges_output and not args.keep_prepared:
        # The taps index the model as quant_pre_process left it, and the
        # --quantize-classifier split rewrites the working copy in place.
        parser.error("--ranges-output needs --keep-prepared: the taps index that model")
    if args.prepare_only and not args.keep_prepared:
        parser.error("--prepare-only needs --keep-prepared")

    print(
        "quantize_onnx_int8.py is the frozen reference; to quantize a model, use "
        "tools/quantize_prepare.py + `rocket-compiler calibrate` + "
        "`compile --quantize-ranges` (agent-docs/onnx-to-numbers.md)",
        file=sys.stderr,
    )
    work = args.output.parent / f".{args.output.stem}.pinned.onnx"
    prepared = args.output.parent / f".{args.output.stem}.prepared.onnx"

    print(f"pinning batch to 1 in {args.input}")
    model = pin_batch(onnx.load(args.input))
    onnx.save(model, work)

    input_name = model.graph.input[0].name
    print(f"input tensor: {input_name}")

    # ORT strongly recommends this before static quantization: it runs symbolic
    # shape inference and folds constants, without which the calibrator sees
    # far fewer quantizable tensors.
    print("running quant_pre_process")
    quant_pre_process(str(work), str(prepared), skip_symbolic_shape=False)
    if args.keep_prepared:
        import shutil

        shutil.copyfile(prepared, args.keep_prepared)
        print(f"kept the prepared model as {args.keep_prepared}")
    if args.prepare_only:
        for scratch in (work, prepared):
            scratch.unlink(missing_ok=True)
        return

    if args.calibration_dir:
        batches = load_images(
            args.calibration_dir,
            args.calibration_count,
            args.mean,
            args.std,
            args.torchvision_weights,
        )
    elif args.calibration_npy:
        batches = np.load(args.calibration_npy).astype(np.float32)
        print(f"calibrating on {len(batches)} batch(es) from {args.calibration_npy}")
    else:
        batches = synthetic_batches(args.synthetic_calibration, args.mean, args.std)
        print(
            f"WARNING: calibrating on {len(batches)} RANDOM inputs. The model will "
            "run, but its accuracy is meaningless. Use --calibration-dir with real "
            "images before trusting any output.",
            file=sys.stderr,
        )

    excluded = list(args.exclude_node)
    if not args.quantize_asymmetric_pads:
        asymmetric = asymmetric_pad_convs(prepared)
        if asymmetric:
            print(
                f"leaving {len(asymmetric)} asymmetrically-padded conv(s) in float "
                "(torch-mlir's QLinearConv lowering crashes on them); they will "
                "take the Rocket fp16 path:"
            )
            for name in asymmetric:
                print(f"    {name}")
            excluded.extend(asymmetric)

    if {"Relu", "Clip"} & set(args.quantize_op_types):
        unfoldable = unfoldable_activations(prepared)
        if unfoldable:
            print(
                f"leaving {len(unfoldable)} activation(s) in float (ORT would "
                "delete them without applying the clamp):"
            )
            for name, reason in unfoldable:
                print(f"    {name}: {reason}")
            excluded.extend(name for name, _ in unfoldable)

    op_types = list(args.quantize_op_types)
    if args.quantize_classifier:
        split = split_gemms_for_quantization(prepared)
        print(f"split {len(split)} Gemm(s) into MatMul + Add for QLinearMatMul")
        pool_adds = classifier_pool_adds(prepared)
        print(f"quantizing {len(pool_adds)} residual Add(s) feeding a global pool")
        # Only the nodes asked for: a model's own MatMuls, and every other Add
        # (the residual adds, and the bias Adds the split just wrote), keep
        # whatever the other flags give them.
        for op_type, wanted in (("MatMul", set(split)), ("Add", set(pool_adds))):
            if op_type in op_types:
                continue
            op_types.append(op_type)
            excluded.extend(
                node.name
                for node in onnx.load(prepared).graph.node
                if node.op_type == op_type and node.name not in wanted
            )
        for op_type in ("GlobalAveragePool", "Flatten"):
            if op_type not in op_types:
                op_types.append(op_type)

    cache = args.calibration_cache
    if args.ranges_output and cache is None:
        cache = args.output.parent / f".{args.output.stem}.tensors_data.json"
        cache.unlink(missing_ok=True)

    print(f"quantizing -> {args.output}")
    quantize_static(
        str(prepared),
        str(args.output),
        ArrayCalibrationReader(input_name, batches),
        quant_format=QuantFormat.QOperator,
        per_channel=args.per_channel,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=op_types,
        nodes_to_exclude=excluded,
        calibration_cache_path=str(cache) if cache else None,
    )
    if args.ranges_output:
        write_ranges(args.quantize_taps, args.keep_prepared, cache, args.ranges_output, len(batches))

    if args.quantize_classifier:
        expanded = expand_contrib_qlinear_ops(args.output)
        print(f"expanded {expanded} com.microsoft QLinear op(s) into DQ -> op -> Q")

    shared = share_maxpool_quantization(args.output)
    if shared:
        print(f"gave {shared} MaxPool output(s) their input's quantization")

    if args.quantize_residual_skip:
        count = quantize_residual_skips(args.output)
        print(f"read {count} residual skip operand(s) back through int8")

    if args.per_channel:
        count = per_tensor_qlinear_matmuls(args.output, prepared)
        if count:
            print(f"re-quantized {count} QLinearMatMul weight(s) per-tensor")

    print("verifying:")
    verify_quantized_model(args.output, per_channel=args.per_channel)

    if args.per_channel:
        count = respell_per_channel_convs(args.output)
        print(f"respelled {count} per-channel QLinearConv(s) as DQ -> Conv -> Q")

    for scratch in (work, prepared):
        scratch.unlink(missing_ok=True)
    print(f"\nwrote {args.output}")
    print("next: iree-import-onnx, then rocket-compiler audit")


if __name__ == "__main__":
    main()
