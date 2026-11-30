#!/usr/bin/env python3
"""ISSUES.md P15 reproducer: a constant-index `Gather` costs a divide per element.

torch-mlir lowers `onnx.Gather` to a gather loop, and IREE recomputes each
element's source offset in it. When `data` has a run-time dim that is an
integer divide per element; BLIP's vision attention pays it on three gathers
per layer at a symbolic image size. `slice_constant_gathers` in
tools/import_onnx.py writes a scalar constant index as `Slice` + `Squeeze`
instead. This builds small graphs with the patterns it must rewrite and the
ones it must leave alone, all compiled for the host CPU (no NPU, no board):

  qkv_split   BLIP's head split: `[1, N, 2304]` reshaped to
              `[1, N, 3, 12, 64]`, `Gather(axis=2)` at 0, 1 and -1, each
              transposed to `[1, 12, N, 64]`. N is symbolic, run at 577
              (BLIP 384) and 197 (224).
  cls_token   ViT's `x[:, 0]`: `Gather(axis=-2)` of `[1, N, 768]`, static N.
  declined    must not change: `Gather(Shape(x), 1)` (shape arithmetic), a
              1-element index *tensor* (keeps the axis), a run-time index,
              and a gather over an initializer.

Each case checks, against ONNX Runtime on the unmodified graph:

  - the number of gathers rewritten (and that `declined` rewrites none);
  - ONNX Runtime on the rewritten graph is bit-identical;
  - IREE on the raw and on the rewritten import are bit-identical to ORT
    (both are copies, so exact equality, not a tolerance);
  - the dispatches: the raw import's are `elementwise_broadcast_*` gathers
    with `arith` divides/remainders at a symbolic N, the rewritten import's
    have none. Printed for every case; the gate is qkv_split's.

Exit status 0 when every check passes. Needs onnx, onnxruntime, numpy, an
`iree-import-onnx` on PATH (or $IREE_IMPORT_ONNX), and a host `iree-compile`
and `iree-run-module` (defaults: iree-build/build/tools here or in the main
checkout, then PATH).

    tools/fixtures/p15_constant_gather.py --work-dir /tmp/p15
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "fixtures"))

from c14_half_layernorm import tool  # noqa: E402
from import_onnx import slice_constant_gathers  # noqa: E402

DIVIDES = re.compile(r"arith\.(divsi|divui|remsi|remui|floordivsi|ceildivsi|ceildivui)\b")


def finish(onnx, helper, nodes, inputs, outputs, initializers, name):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    # ir_version 8 / opset 17: what iree-import-onnx's checker accepts.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    return model


def qkv_split_model(onnx, np):
    from onnx import TensorProto as T, helper

    nodes = [helper.make_node("Reshape", ["x", "shape"], ["qkv"])]
    outputs = []
    for k, index in enumerate((0, 1, -1)):
        nodes.append(helper.make_node("Gather", ["qkv", f"k{k}"], [f"h{k}"], axis=2, name=f"Gather_{k}"))
        nodes.append(helper.make_node("Transpose", [f"h{k}"], [f"y{k}"], perm=[0, 2, 1, 3]))
        outputs.append(helper.make_tensor_value_info(f"y{k}", T.FLOAT16, [1, 12, "N", 64]))
    initializers = [helper.make_tensor("shape", T.INT64, [5], [1, -1, 3, 12, 64])]
    initializers += [helper.make_tensor(f"k{k}", T.INT64, [], [i]) for k, i in enumerate((0, 1, -1))]
    inputs = [helper.make_tensor_value_info("x", T.FLOAT16, [1, "N", 2304])]
    return finish(onnx, helper, nodes, inputs, outputs, initializers, "p15_qkv_split")


def cls_token_model(onnx, np):
    from onnx import TensorProto as T, helper

    nodes = [
        helper.make_node("Constant", [], ["zero"], value=helper.make_tensor("v", T.INT64, [], [0])),
        helper.make_node("Gather", ["x", "zero"], ["y0"], axis=-2, name="cls"),
    ]
    inputs = [helper.make_tensor_value_info("x", T.FLOAT16, [1, 197, 768])]
    outputs = [helper.make_tensor_value_info("y0", T.FLOAT16, [1, 768])]
    return finish(onnx, helper, nodes, inputs, outputs, [], "p15_cls_token")


def declined_model(onnx, np):
    from onnx import TensorProto as T, helper, numpy_helper

    table = numpy_helper.from_array(np.arange(8 * 16, dtype=np.float16).reshape(8, 16), "table")
    nodes = [
        # Shape arithmetic: Gather(Shape(x), 1) is the extent of dim 1.
        helper.make_node("Shape", ["x"], ["x_shape"]),
        helper.make_node("Gather", ["x_shape", "one"], ["n"], axis=0),
        helper.make_node("Cast", ["n"], ["n_half"], to=T.FLOAT16),
        # A 1-element index tensor keeps the axis: [1, 1, 16].
        helper.make_node("Gather", ["x", "one_vec"], ["kept"], axis=1),
        helper.make_node("Mul", ["kept", "n_half"], ["y0"]),
        # A run-time index, and a gather over an initializer (an embedding).
        helper.make_node("Gather", ["x", "ids"], ["y1"], axis=1),
        helper.make_node("Gather", ["table", "two"], ["y2"], axis=0),
    ]
    initializers = [
        table,
        helper.make_tensor("one", T.INT64, [], [1]),
        helper.make_tensor("two", T.INT64, [], [2]),
        helper.make_tensor("one_vec", T.INT64, [1], [1]),
    ]
    inputs = [
        helper.make_tensor_value_info("x", T.FLOAT16, [1, 8, 16]),
        helper.make_tensor_value_info("ids", T.INT64, [2]),
    ]
    outputs = [
        helper.make_tensor_value_info("y0", T.FLOAT16, [1, 1, 16]),
        helper.make_tensor_value_info("y1", T.FLOAT16, [1, 2, 16]),
        helper.make_tensor_value_info("y2", T.FLOAT16, [16]),
    ]
    return finish(onnx, helper, nodes, inputs, outputs, initializers, "p15_declined")


def run_iree(model_path: Path, feeds: dict, work: Path, args, np, tag: str):
    """Imports and compiles once per graph (cached by path), runs once per tag."""
    stem = model_path.stem
    mlir, vmfb, sources = (work / f"{stem}{ext}" for ext in (".mlir", ".vmfb", ".sources.mlir"))
    if not vmfb.exists():
        subprocess.run([args.iree_import_onnx, str(model_path), "-o", str(mlir)], check=True)
        common = [
            args.iree_compile,
            str(mlir),
            "--iree-hal-target-device=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
            "--iree-llvmcpu-target-cpu=host",
        ]
        subprocess.run([*common, "-o", str(vmfb)], check=True)
        subprocess.run([*common, "--compile-to=executable-sources", "-o", str(sources)], check=True)
    command = [args.iree_run_module, f"--module={vmfb}", "--device=local-task"]
    for name, value in feeds.items():
        path = work / f"{name}.{tag}.bin"
        # Raw bytes: --input=@x.npy would read the npy header as data.
        value.tofile(path)
        dtype = {np.dtype(np.float16): "f16", np.dtype(np.int64): "i64"}[value.dtype]
        command.append(f"--input={'x'.join(map(str, value.shape))}x{dtype}=@{path}")
    outs = [work / f"{stem}.{tag}.out{i}.npy" for i in range(args.outputs)]
    command += [f"--output=@{o}" for o in outs]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    text = sources.read_text()
    exports = re.findall(r"hal\.executable\.export public @(\S+)", text)
    return [np.load(o) for o in outs], exports, len(DIVIDES.findall(text))


def run_case(name, build, feeds_at, expect, args, np, onnx, ort) -> bool:
    work = args.work_dir / name
    work.mkdir(parents=True, exist_ok=True)
    raw = build(onnx, np)
    sliced = build(onnx, np)
    count = slice_constant_gathers(sliced)
    sliced = onnx.shape_inference.infer_shapes(sliced, strict_mode=True)
    onnx.checker.check_model(sliced)
    paths = {"raw": work / "raw.onnx", "rewritten": work / "rewritten.onnx"}
    onnx.save(raw, str(paths["raw"]))
    onnx.save(sliced, str(paths["rewritten"]))
    args.outputs = len(raw.graph.output)

    ok = count == expect
    print(f"== {name}: {count} gather(s) rewritten (expected {expect}) {'ok' if ok else 'FAIL'}")
    for tag, feeds in feeds_at.items():
        def ort_run(path):
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            return session.run(None, feeds)

        oracle = ort_run(paths["raw"])
        same_ort = all(np.array_equal(a, b) for a, b in zip(oracle, ort_run(paths["rewritten"])))
        line = [f"   {tag}: ORT rewritten {'bit-identical' if same_ort else 'DIFFERS'}"]
        ok &= same_ort
        for arm, path in paths.items():
            got, exports, divides = run_iree(path, feeds, work, args, np, tag)
            exact = all(np.array_equal(a, b.reshape(a.shape)) for a, b in zip(oracle, got))
            ok &= exact
            gathers = sum("elementwise_broadcast" in e for e in exports)
            line.append(
                f"IREE {arm} {'exact' if exact else 'DIFFERS'} "
                f"({len(exports)} dispatches, {gathers} gather, {divides} divides)"
            )
            if name == "qkv_split":
                # The gate: the gather form divides, the slice form does not.
                ok &= (divides > 0) if arm == "raw" else (divides == 0 and gathers == 0)
        print("; ".join(line))
    print(f"   {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--iree-compile")
    parser.add_argument("--iree-run-module")
    parser.add_argument("--iree-import-onnx", default=os.environ.get("IREE_IMPORT_ONNX"))
    args = parser.parse_args()
    args.iree_compile = tool("iree-compile", args.iree_compile)
    args.iree_run_module = tool("iree-run-module", args.iree_run_module)
    args.iree_import_onnx = args.iree_import_onnx or shutil.which("iree-import-onnx")
    if not args.iree_import_onnx:
        raise SystemExit("error: no iree-import-onnx; pass --iree-import-onnx")

    import numpy as np
    import onnx
    import onnxruntime as ort

    rng = np.random.default_rng(20261129)

    def half(*shape):
        # Arbitrary bit patterns would include NaNs, which array_equal refuses.
        return rng.normal(0.0, 4.0, shape).astype(np.float16)

    results = [
        run_case(
            "qkv_split",
            qkv_split_model,
            {"n577": {"x": half(1, 577, 2304)}, "n197": {"x": half(1, 197, 2304)}},
            3,
            args, np, onnx, ort,
        ),
        run_case("cls_token", cls_token_model, {"n197": {"x": half(1, 197, 768)}}, 1, args, np, onnx, ort),
        run_case(
            "declined",
            declined_model,
            {"x": {"x": half(1, 8, 16), "ids": np.array([5, 2], dtype=np.int64)}},
            0,
            args, np, onnx, ort,
        ),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
