#!/usr/bin/env python3
"""ISSUES.md C14 reproducer: half-precision LayerNorm statistics overflow in IREE.

Two one-row-per-case graphs, both compiled for the host CPU (no NPU, no board):

  reduce_mean  one f16 `ReduceMean` over 768 values. torch-mlir sums it in
               f16, so 768 values of 100.0 (mean 100, sum 76800) come back
               INF where ONNX Runtime gives 100.
  layernorm    the decomposed f16 LayerNorm the HuggingFace float16 converter
               writes (`ReduceMean`, `Sub`, `Pow 2`, `ReduceMean`, `Add eps`,
               `Sqrt`, `Div`, `Mul gamma`, `Add beta`). A row with an outlier
               at |x - mean| > 256 makes `Pow` overflow f16, the variance is
               INF, and the row normalizes to `beta`. ONNX Runtime has no f16
               kernel for these ops and computes the chain in f32, which is
               the only reason it gets the right answer.

Each case runs two arms against ONNX Runtime on the unmodified graph:

  raw       as exported. Expected to show the overflow. If it stops doing so,
            something upstream changed; re-check C14 before retiring anything.
  widened   through `widen_half_precision` in tools/import_onnx.py. Must
            match ONNX Runtime on the raw graph to an f16 ulp. (ONNX Runtime
            itself cannot load the widened LayerNorm: its LayerNormFusion
            mistypes the input `Cast`. That is why tools/import_onnx.py builds
            its oracle from the unwidened graph; this prints what ORT does.)

Exit status 0 when every widened arm matches (whatever the raw arms do; it
prints which). Needs onnx, onnxruntime, numpy, an `iree-import-onnx` on PATH
(or $IREE_IMPORT_ONNX), and a host `iree-compile` and `iree-run-module`
(defaults: iree-build/build/tools here or in the main checkout, then PATH).

    tools/fixtures/c14_half_layernorm.py --work-dir /tmp/c14
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

from import_onnx import widen_half_precision  # noqa: E402

ROWS, WIDTH = 4, 768


def tool(name: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    roots = [REPO]
    # A git worktree has no build of its own; the main checkout does.
    common = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
    )
    if common.returncode == 0:
        roots.append(Path(common.stdout.strip()).parent)
    for root in roots:
        built = root / "iree-build" / "build" / "tools" / name
        if built.exists():
            return str(built)
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"error: no {name}; pass --{name}")
    return found


def finish(onnx, helper, nodes, out_width, initializers, name):
    from onnx import TensorProto as T

    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", T.FLOAT16, [1, ROWS, WIDTH])],
        [helper.make_tensor_value_info("y", T.FLOAT16, [1, ROWS, out_width])],
        initializers,
    )
    # ir_version 8 / opset 17: what iree-import-onnx's checker accepts.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    return model


def reduce_mean_model(onnx, np):
    from onnx import helper

    nodes = [helper.make_node("ReduceMean", ["x"], ["y"], axes=[-1], keepdims=1)]
    return finish(onnx, helper, nodes, 1, [], "c14_reduce_mean")


def layernorm_model(onnx, np):
    from onnx import helper, numpy_helper

    rng = np.random.default_rng(7)
    half = np.float16
    initializers = [
        numpy_helper.from_array(np.array(2.0, half), "two"),
        numpy_helper.from_array(np.array(1e-5, half), "eps"),
        numpy_helper.from_array(rng.uniform(0.5, 1.5, WIDTH).astype(half), "gamma"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, WIDTH).astype(half), "beta"),
    ]
    # Written the way the converter writes it, node for node.
    nodes = [
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1]),
        helper.make_node("Sub", ["x", "mean"], ["d"]),
        helper.make_node("Pow", ["d", "two"], ["d2"]),
        helper.make_node("ReduceMean", ["d2"], ["var"], axes=[-1]),
        helper.make_node("Add", ["var", "eps"], ["var_eps"]),
        helper.make_node("Sqrt", ["var_eps"], ["std"]),
        helper.make_node("Div", ["d", "std"], ["n"]),
        helper.make_node("Mul", ["n", "gamma"], ["scaled"]),
        helper.make_node("Add", ["scaled", "beta"], ["y"]),
    ]
    return finish(onnx, helper, nodes, WIDTH, initializers, "c14_layernorm")


def reduce_mean_input(np):
    rng = np.random.default_rng(20261129)
    rows = [
        np.full(WIDTH, 100.0),  # sum 76800 > 65504: INF if accumulated in f16
        np.full(WIDTH, 1.0),  # exact either way
        rng.uniform(0.0, 2.0, WIDTH),  # f16 accumulation rounding only
        rng.normal(0.0, 1.0, WIDTH),
    ]
    return np.stack(rows).astype(np.float16).reshape(1, ROWS, WIDTH)


def layernorm_input(np):
    rng = np.random.default_rng(20261130)
    outlier = rng.normal(0.0, 1.0, WIDTH)
    outlier[[3, 400]] = [300.0, -500.0]  # what ViT's residual stream does from layer 5 on
    rows = [
        outlier,  # Pow(d, 2) > 65504: INF variance in f16
        rng.normal(0.0, 1.0, WIDTH),  # ordinary
        rng.normal(0.0, 12.0, WIDTH),  # sum of squares ~110000 > 65504, each square < 65504
        rng.normal(5.0, 0.5, WIDTH),
    ]
    return np.stack(rows).astype(np.float16).reshape(1, ROWS, WIDTH)


def run_iree(model_path: Path, x_bin: Path, work: Path, args, np):
    stem = model_path.stem
    mlir, vmfb, out = work / f"{stem}.mlir", work / f"{stem}.vmfb", work / f"{stem}.out.npy"
    subprocess.run([args.iree_import_onnx, str(model_path), "-o", str(mlir)], check=True)
    subprocess.run(
        [
            args.iree_compile,
            str(mlir),
            "--iree-hal-target-device=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
            "--iree-llvmcpu-target-cpu=host",
            "-o",
            str(vmfb),
        ],
        check=True,
    )
    subprocess.run(
        [
            args.iree_run_module,
            f"--module={vmfb}",
            "--device=local-task",
            # Raw bytes: --input=@x.npy would read the npy header as data.
            f"--input=1x{ROWS}x{WIDTH}xf16=@{x_bin}",
            f"--output=@{out}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return np.load(out).astype(np.float32).reshape(ROWS, -1)


def run_case(name, build, make_input, args, np, onnx, ort) -> bool:
    work = args.work_dir / name
    work.mkdir(parents=True, exist_ok=True)
    x = make_input(np)
    x_bin = work / "x.bin"
    x.tofile(x_bin)

    raw = build(onnx, np)
    widened = build(onnx, np)
    counts = widen_half_precision(widened)
    if not any(counts):
        raise SystemExit(f"error: {name}: widen_half_precision rewrote nothing")
    onnx.checker.check_model(widened)
    paths = {"raw": work / "raw.onnx", "widened": work / "widened.onnx"}
    onnx.save(raw, str(paths["raw"]))
    onnx.save(widened, str(paths["widened"]))

    def ort_run(path):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session.run(None, {"x": x})[0].astype(np.float32).reshape(ROWS, -1)

    oracle = ort_run(paths["raw"])
    try:
        on_widened = "bit-identical" if np.array_equal(oracle, ort_run(paths["widened"])) else "differs"
    except Exception as error:  # onnxruntime raises its own Fail type
        on_widened = f"refused ({str(error).splitlines()[0][:90]}...)"
    got = {arm: run_iree(path, x_bin, work, args, np) for arm, path in paths.items()}

    print(f"== {name}: widened {counts[0]} LayerNorm(s), {counts[1]} ReduceMean(s); "
          f"ORT on the widened graph: {on_widened}")
    for arm, values in got.items():
        per_row = np.nan_to_num(np.abs(values - oracle), nan=np.inf).max(axis=1)
        print(f"   IREE {arm:8s} max|diff| vs ORT per row: " + "  ".join(f"{d:.3g}" for d in per_row))
    raw_bad = not np.allclose(got["raw"], oracle, rtol=2.0**-8, atol=2.0**-8)
    print(f"   raw: {'overflow reproduced' if raw_bad else 'matches ORT -- upstream changed; re-check C14'}")

    # f32 throughout then one rounding to f16 is what ORT computes; allow one
    # f16 ulp for a different summation order.
    ok = bool(np.isfinite(got["widened"]).all()) and np.allclose(
        got["widened"], oracle, rtol=2.0**-10, atol=2.0**-14
    )
    print(f"   widened: {'PASS' if ok else 'FAIL'} max|diff| {np.abs(got['widened'] - oracle).max():.3g}")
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

    results = [
        run_case("reduce_mean", reduce_mean_model, reduce_mean_input, args, np, onnx, ort),
        run_case("layernorm", layernorm_model, layernorm_input, args, np, onnx, ort),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
