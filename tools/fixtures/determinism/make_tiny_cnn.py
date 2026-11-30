#!/usr/bin/env python3
"""Writes `tiny_cnn.onnx`, the determinism gate's model, and imports it.

A small classifier with every kind of executable a real compile builds: an
fp16-demoted 3x3 conv and a 1x1 conv the NPU claims (Rocket executables, and
the transform spec's own dispatches), and a pool, a Gemm and a Softmax left
on the CPU (an llvm-cpu ELF with DWARF). Weights are a fixed function of their
index, so regenerating gives the same bytes.

    python tools/fixtures/determinism/make_tiny_cnn.py
        # -> tools/fixtures/determinism/tiny_cnn.mlir (node names kept)
    python tools/fixtures/determinism/make_tiny_cnn.py --int8
        # -> tools/fixtures/determinism/int8/tiny_cnn.mlir and
        #    tiny_cnn.pinned.onnx: the same model imported with
        #    `tools/import_onnx.py --for-int8`, for the one-command int8 gate
        #    (tools/check_int8_one_command.sh). The module's
        #    `rocket.source_onnx` names the pinned file by a relative path and
        #    its sha256, so the two are committed together.

Needs `onnx` and `numpy`, plus what `tools/import_onnx_named.py` needs;
`--int8` also needs onnxruntime (for `quant_pre_process`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent
sys.path.insert(0, str(TOOLS))
from import_onnx import iree_import_python  # noqa: E402


def weights(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
    count = int(np.prod(shape))
    values = ((np.arange(count) * 37 % 101) - 50).astype(np.float32) / 500.0
    return numpy_helper.from_array(values.reshape(shape), name)


def main() -> int:
    nodes = [
        helper.make_node("Conv", ["input", "stem.w", "stem.b"], ["stem"], name="/stem/Conv",
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["stem"], ["stem_relu"], name="/stem/Relu"),
        helper.make_node("Conv", ["stem_relu", "proj.w", "proj.b"], ["proj"], name="/proj/Conv",
                         kernel_shape=[1, 1]),
        helper.make_node("Relu", ["proj"], ["proj_relu"], name="/proj/Relu"),
        helper.make_node("GlobalAveragePool", ["proj_relu"], ["pool"], name="/pool/GlobalAveragePool"),
        helper.make_node("Flatten", ["pool"], ["flat"], name="/head/Flatten", axis=1),
        helper.make_node("Gemm", ["flat", "head.w", "head.b"], ["logits"], name="/head/Gemm", transB=1),
        helper.make_node("Softmax", ["logits"], ["probs"], name="/head/Softmax", axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_cnn",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 16, 32, 32])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 10])],
        initializer=[
            weights("stem.w", (32, 16, 3, 3)),
            weights("stem.b", (32,)),
            weights("proj.w", (64, 32, 1, 1)),
            weights("proj.b", (64,)),
            weights("head.w", (10, 64)),
            weights("head.b", (10,)),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                              producer_name="make_tiny_cnn")
    model.ir_version = 8
    onnx.checker.check_model(model)
    if "--int8" in sys.argv[1:]:
        return write_int8(model)
    onnx_path = HERE / "tiny_cnn.onnx"
    onnx.save(model, str(onnx_path))
    mlir_path = HERE / "tiny_cnn.mlir"
    subprocess.run(
        [iree_import_python(), str(TOOLS / "import_onnx_named.py"), str(onnx_path), "-o", str(mlir_path)],
        check=True,
    )
    onnx_path.unlink()
    print(f"wrote {mlir_path} ({mlir_path.stat().st_size} bytes)")
    return 0


def write_int8(model: onnx.ModelProto) -> int:
    out = HERE / "int8"
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "tiny_cnn.onnx"
        onnx.save(model, str(onnx_path))
        work = Path(tmp) / "import"
        subprocess.run(
            [sys.executable, str(TOOLS / "import_onnx.py"), str(onnx_path), "--out-dir", str(work),
             "--for-int8", "--skip-oracle"],
            check=True,
        )
        # Only the import and the file its `rocket.source_onnx` names.
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        for name in ("tiny_cnn.mlir", "tiny_cnn.pinned.onnx"):
            shutil.copy(work / name, out / name)
    for name in ("tiny_cnn.mlir", "tiny_cnn.pinned.onnx"):
        print(f"wrote {out / name} ({(out / name).stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
