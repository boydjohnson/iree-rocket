# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The prepared model for int8: batch pinned to 1, then `quant_pre_process`.

One helper for the two tools that write it, so they write the same bytes:
`quantize_prepare.py --output` and `import_onnx.py --for-int8`
(agent-docs/compile-issues.md, issue 1). Calibration maps its taps to ONNX
tensors by op ordinal, so the model that is calibrated has to be this exact
graph, not a re-preparation of it.

Needs onnx and onnxruntime.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import onnx
from onnx import shape_inference


def pin_batch(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace every symbolic dim on the graph boundary with 1 and re-infer.

    The same function as `quantize_onnx_int8.pin_batch`, kept separate so
    the frozen reference script stays self-contained.
    """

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


def prepare(source: Path, out: Path) -> onnx.ModelProto:
    """Writes the prepared model to `out`; returns the batch-pinned model.

    The returned model is the input to `quant_pre_process`, not its output:
    its graph inputs are what the calibration samples have to match.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    model = pin_batch(onnx.load(source))
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        pinned = Path(scratch) / f"{out.stem}.pinned.onnx"
        onnx.save(model, pinned)
        # ORT recommends this before static quantization: without its shape
        # inference and constant folding the calibrator sees far fewer
        # tensors, and the taps would index a different graph.
        quant_pre_process(str(pinned), str(out), skip_symbolic_shape=False)
    return model
