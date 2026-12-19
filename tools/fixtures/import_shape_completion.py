#!/usr/bin/env python3
"""Gate for import_onnx.py's shape completion and opset upgrade (onnx-community survey).

The survey (survey/onnx-community-2026-12/results.md) found two causes behind
most of the graphs torch-mlir refused, neither a missing lowering:

  - an intermediate with no static type: the importer types a shapeless
    `value_info` as rank 0 and a missing one as `!torch.none`, and the op
    reading it then fails to legalize (69 of 103 refusals; Gemma 4's
    `v_norm` is one);
  - an op whose torch-mlir lowering is registered at a newer opset than the
    graph's (41 refusals): an opset-11 Erf has no lowering at all.

`complete_shapes` and `upgrade_opset` in tools/import_onnx.py address them.
This builds one small graph per cause, all run on the host CPU:

  opset11      Unsqueeze (axes attribute), Erf and Softmax at opset 11.
  computed     Hugging Face's causal mask as Whisper's decoder exports it: a
               Range of a length read back through Shape, reshaped to [n, 1].
               Typed [?, 1] without data propagation, which torch-mlir turns
               into an unresolved cast (Whisper, manga-ocr, DialoGPT, CLIP
               text towers in the survey). Gated on the mask's type and on
               nothing left untyped: ONNX sizes a Range only from literal
               bounds, so the whole mask is folded to one [4, 4] constant
               (`fold_shape_arithmetic`).
  contrib      a `SimplifiedLayerNormalization` (ORT's contrib op, default
               domain) whose result `value_info` has no shape, the way
               Gemma 4's export writes it, feeding a MatMul.
  interior     the same graph with dims no input carries, as ORT's exports
               name them: `unk__7` in the norm's `value_info`, `unk__3` on
               the output. No --dim can give those, and the import used to
               refuse them as unpinned (43 survey graphs: Kokoro, Qwen3.5,
               embeddinggemma, ERNIE, Voxtral...). Gated on both coming out
               typed [1, 4, ...] (`loosen_interior_dims`).

Each case checks:

  - the raw import (`iree-import-onnx`, no import_onnx.py) does NOT lower
    (`iree-compile --compile-to=input`), so the case tests the fix;
  - the import_onnx.py import does, and compiled for the host it matches ONNX
    Runtime on the original graph (rtol 1e-5);
  - for opset11, that the rewritten graph is at opset 17 (the upgrade target; it needs 13).

It also checks the large-model path (the skeleton that leaves weights
behind): with PROTOBUF_LIMIT forced to 0, `complete_shapes` gives the same
types and `upgrade_opset` the same graph and weights as the direct path,
and `check_model` passes the model and still refuses a broken one.

Exit status 0 when every check passes. Run it with the Python that has
`iree.compiler`, onnx and onnxruntime (the rocket-compiler wheel's venv);
iree-compile and iree-run-module default to iree-build/build/tools here or in
the main checkout, then PATH.

    tools/fixtures/import_shape_completion.py --work-dir /tmp/shapes
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "fixtures"))

import import_onnx  # noqa: E402
from c14_half_layernorm import tool  # noqa: E402


def opset11_model(onnx, np):
    from onnx import TensorProto as T, helper

    nodes = [
        helper.make_node("Unsqueeze", ["x"], ["u"], axes=[1]),
        helper.make_node("Erf", ["u"], ["e"]),
        helper.make_node("Softmax", ["e"], ["y"], axis=-1),
    ]
    graph = helper.make_graph(
        nodes, "opset11",
        [helper.make_tensor_value_info("x", T.FLOAT, [1, 4, 16])],
        [helper.make_tensor_value_info("y", T.FLOAT, [1, 1, 4, 16])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)


def computed_model(onnx, np):
    from onnx import TensorProto as T, helper, numpy_helper

    def const(name, value):
        return numpy_helper.from_array(np.array(value, dtype=np.int64), name)

    nodes = [
        # Hugging Face's causal mask, as Whisper's decoder exports it: the
        # length is read back through Shape(ConstantOfShape([n, n])), and a
        # Range of it is reshaped to [n, 1]. Without data propagation the
        # Reshape is typed [?, 1], and torch-mlir leaves an unresolved
        # tensor<4x1> -> tensor<?x1> cast behind.
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Gather", ["s", "one"], ["n"], axis=0),
        helper.make_node("Unsqueeze", ["n", "axis0"], ["n1"]),
        helper.make_node("Concat", ["n1", "n1"], ["nn"], axis=0),
        helper.make_node("ConstantOfShape", ["nn"], ["square"]),
        helper.make_node("Shape", ["square"], ["s2"]),
        helper.make_node("Slice", ["s2", "minus1", "big", "axis0"], ["last"]),
        helper.make_node("Squeeze", ["last", "axis0"], ["len"]),
        helper.make_node("Range", ["zero", "len", "step"], ["r"]),
        helper.make_node("Add", ["r", "step"], ["r1"]),
        helper.make_node("Concat", ["last", "onev"], ["col"], axis=0),
        helper.make_node("Reshape", ["r1", "col"], ["rc"]),
        helper.make_node("Less", ["r", "rc"], ["mask"]),
        helper.make_node("Cast", ["mask"], ["m"], to=T.FLOAT),
        helper.make_node("MatMul", ["m", "x"], ["y"]),
    ]
    inits = [const("one", 1), const("axis0", [0]), const("minus1", [-1]), const("big", [1 << 62]),
             const("zero", 0), const("step", 1), const("onev", [1])]
    graph = helper.make_graph(
        nodes, "computed",
        [helper.make_tensor_value_info("x", T.FLOAT, [1, 4, 16])],
        [helper.make_tensor_value_info("y", T.FLOAT, [1, 4, 16])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def contrib_model(onnx, np, batch="batch"):
    from onnx import TensorProto as T, helper, numpy_helper

    rng = np.random.default_rng(1)
    scale = numpy_helper.from_array(rng.uniform(0.5, 1.5, 16).astype(np.float32), "scale")
    w = numpy_helper.from_array(rng.normal(0, 0.25, (16, 8)).astype(np.float32), "w")
    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["n"], axis=-1, epsilon=1e-6, stash_type=1),
        helper.make_node("MatMul", ["n", "w"], ["y"]),
    ]
    shapeless = onnx.ValueInfoProto()
    shapeless.name = "n"
    shapeless.type.tensor_type.elem_type = T.FLOAT  # element type, no shape: Gemma 4's v_norm
    graph = helper.make_graph(
        nodes, "contrib",
        [helper.make_tensor_value_info("x", T.FLOAT, [batch, 4, 16])],
        [helper.make_tensor_value_info("y", T.FLOAT, [batch, 4, 8])],
        [scale, w],
        value_info=[shapeless],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)], ir_version=8
    )


def interior_model(onnx, np):
    """contrib_model with ORT's interior dim names: `unk__7` in value_info, `unk__3` on the output."""
    from onnx import TensorProto as T, helper

    model = contrib_model(onnx, np)
    del model.graph.value_info[:]
    model.graph.value_info.append(helper.make_tensor_value_info("n", T.FLOAT, ["batch", "unk__7", 16]))
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("y", T.FLOAT, ["batch", "unk__3", 8]))
    return model


def lowers(mlir: Path, args) -> tuple[bool, str]:
    p = subprocess.run([args.iree_compile, str(mlir), "--compile-to=input", "-o", "/dev/null"],
                       capture_output=True, text=True)
    first = next((line for line in p.stderr.splitlines() if "error" in line), "")
    op = re.search(r'name = "(onnx\.[A-Za-z]+)"', first)
    types = re.search(r"\} : (\(.*?\)) ->", first)
    return p.returncode == 0, f"{op.group(1)} {types.group(1) if types else ''}" if op else first[:160]


def run_iree(mlir: Path, x, work: Path, args, np):
    vmfb = mlir.with_suffix(".vmfb")
    subprocess.run([args.iree_compile, str(mlir), "--iree-hal-target-device=local",
                    "--iree-hal-local-target-device-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=host",
                    "-o", str(vmfb)], check=True)
    inp, out = work / "x.bin", work / "y.npy"
    x.tofile(inp)
    subprocess.run([args.iree_run_module, f"--module={vmfb}", "--device=local-task",
                    f"--input={'x'.join(map(str, x.shape))}xf32=@{inp}", f"--output=@{out}"],
                   check=True, stdout=subprocess.DEVNULL)
    return np.load(out)


def run_case(name, build, dims, args, np, onnx, ort, typed=None) -> bool:
    work = args.work_dir / name
    work.mkdir(parents=True, exist_ok=True)
    model = build(onnx, np)
    src = work / f"{name}.onnx"
    onnx.save(model, str(src))
    x = np.random.default_rng(7).normal(0, 2, (1, 4, 16)).astype(np.float32)
    oracle = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]

    # The raw arm is import_onnx.py's previous treatment: a plain graph's
    # value_info cleared and re-inferred strictly without data propagation, a
    # contrib graph's kept as exported; the batch pinned like the fixed arm.
    before = build(onnx, np)
    for value in list(before.graph.input) + list(before.graph.output):
        for d in value.type.tensor_type.shape.dim:
            if d.HasField("dim_param"):
                d.Clear()
                d.dim_value = 1
    if not import_onnx.has_contrib_ops(before):
        del before.graph.value_info[:]
        before = onnx.shape_inference.infer_shapes(before, strict_mode=True)
    old = work / f"{name}.before.onnx"
    onnx.save(before, str(old))
    raw = work / "raw.mlir"
    subprocess.run([import_onnx.iree_import_python(), str(REPO / "tools" / "import_onnx_named.py"), str(old),
                    "-o", str(raw), "--large-model"], check=True, capture_output=True)
    raw_ok, raw_err = lowers(raw, args)

    out = work / "import"
    command = [sys.executable, str(REPO / "tools" / "import_onnx.py"), str(src), "--out-dir", str(out), "--skip-oracle"]
    for d in dims:
        command += ["--dim", d]
    p = subprocess.run(command, capture_output=True, text=True)
    log = p.stdout + p.stderr
    (work / "import.log").write_text(log)
    ok = p.returncode == 0
    fixed_ok, fixed_err = lowers(out / f"{name}.mlir", args) if ok else (False, log.strip().splitlines()[-1])
    close = False
    if fixed_ok:
        got = run_iree(out / f"{name}.mlir", x, work, args, np).reshape(oracle.shape)
        close = bool(np.allclose(got, oracle, rtol=1e-5, atol=1e-6))
    # A case with `typed` gates on the types themselves: its previous import
    # may well lower (the survey's failures need more of their graph), but the
    # names in `typed` must come out with exactly these static shapes.
    if typed is None:
        ok = ok and not raw_ok and fixed_ok and close
        print(f"== {name}: previous import {'lowers (case tests nothing!)' if raw_ok else 'refused: ' + raw_err}")
    else:
        pinned = onnx.load(str(out / f"{name}.pinned.onnx"))
        shapes = {v.name: [d.dim_value if d.HasField("dim_value") else "?" for d in v.type.tensor_type.shape.dim]
                  for v in pinned.graph.value_info}
        # A value folded to a constant is typed by its initializer.
        shapes.update({t.name: list(t.dims) for t in pinned.graph.initializer})
        shapes.update({v.name: [d.dim_value if d.HasField("dim_value") else "?" for d in v.type.tensor_type.shape.dim]
                       for v in pinned.graph.output})
        untyped = import_onnx.untyped_intermediates(pinned, symbolic=False)
        before_shapes = {v.name: [d.dim_value if d.HasField("dim_value") else "?" for d in v.type.tensor_type.shape.dim]
                         for v in before.graph.value_info}
        got_types = {k: shapes.get(k) for k in typed}
        ok = ok and fixed_ok and close and got_types == typed and not untyped
        print(f"== {name}: previous typing {({k: before_shapes.get(k) for k in typed})}, now {got_types} "
              f"(expected {typed}); untyped now: {untyped or 'none'}")
    print(f"   import_onnx.py: {'lowers' if fixed_ok else 'REFUSED ' + fixed_err}; "
          f"vs ONNX Runtime {'match' if close else 'DIFFERS' if fixed_ok else 'n/a'}")
    if name == "opset11":
        rewritten = onnx.load(str(out / f"{name}.rewritten.onnx"))
        at = import_onnx.default_opset(rewritten)
        ok &= at == 17
        print(f"   rewritten graph at opset {at} (expected 17)")
    print(f"   {'PASS' if ok else 'FAIL'}")
    return ok


def skeleton_case(np, onnx) -> bool:
    """The >2 GiB path, forced on small models: same answers as the direct path."""
    from onnx import helper, numpy_helper

    old_limit, old_payload = import_onnx.PROTOBUF_LIMIT, import_onnx.SKELETON_PAYLOAD
    ok = True
    try:
        # contrib: complete_shapes, direct vs skeleton.
        direct, n_direct = import_onnx.complete_shapes(contrib_model(onnx, np, 1), onnx, strict=False)
        import_onnx.PROTOBUF_LIMIT, import_onnx.SKELETON_PAYLOAD = 0, 0
        skel, n_skel = import_onnx.complete_shapes(contrib_model(onnx, np, 1), onnx, strict=False)
        types = lambda m: sorted((v.name, str(v.type)) for v in m.graph.value_info)  # noqa: E731
        same_types = types(direct) == types(skel) and n_direct == n_skel == 1
        # opset11 plus a weight: upgrade_opset, direct vs skeleton.
        def weighted():
            m = opset11_model(onnx, np)
            w = numpy_helper.from_array(np.arange(64, dtype=np.float32).reshape(1, 4, 16), "w")
            m.graph.initializer.append(w)
            m.graph.node.insert(0, helper.make_node("Add", ["x", "w"], ["xw"]))
            m.graph.node[1].input[0] = "xw"
            return m
        import_onnx.PROTOBUF_LIMIT, import_onnx.SKELETON_PAYLOAD = old_limit, old_payload
        up_direct, _ = import_onnx.upgrade_opset(weighted(), onnx)
        import_onnx.PROTOBUF_LIMIT, import_onnx.SKELETON_PAYLOAD = 0, 0
        up_skel, _ = import_onnx.upgrade_opset(weighted(), onnx)
        same_graph = up_direct.SerializeToString() == up_skel.SerializeToString()
        # check_model: the skeleton (weights as graph inputs) passes a sound
        # model and still refuses a broken one (a node reading a missing value).
        import_onnx.check_model(weighted(), onnx)
        broken = weighted()
        broken.graph.node[0].input[1] = "missing"
        try:
            import_onnx.check_model(broken, onnx)
            checked = False
        except onnx.checker.ValidationError:
            checked = True
        # After onnx.save(save_as_external_data=True) the in-memory model
        # names a side file instead of holding the bytes; the checker,
        # handed it directly, refuses. check_model treats those as weights.
        import tempfile
        import_onnx.PROTOBUF_LIMIT, import_onnx.SKELETON_PAYLOAD = old_limit, old_payload
        saved = weighted()
        with tempfile.TemporaryDirectory() as tmp:
            onnx.save(saved, f"{tmp}/m.onnx", save_as_external_data=True,
                      all_tensors_to_one_file=True, location="m.onnx_data", size_threshold=0)
        try:
            import_onnx.check_model(saved, onnx)
            external_ok = True
        except onnx.checker.ValidationError as error:
            print(f"   check_model on a saved-external model: {error}")
            external_ok = False
        checked = checked and external_ok
        ok = same_types and same_graph and checked
        print(f"== skeleton path: complete_shapes {'same' if same_types else 'DIFFERS'} "
              f"({n_skel} typed); upgrade_opset {'same bytes' if same_graph else 'DIFFERS'}; "
              f"check_model {'refuses a broken graph' if checked else 'MISSED a broken graph'}")
    finally:
        import_onnx.PROTOBUF_LIMIT, import_onnx.SKELETON_PAYLOAD = old_limit, old_payload
    print(f"   {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--iree-compile")
    parser.add_argument("--iree-run-module")
    args = parser.parse_args()
    args.iree_compile = tool("iree-compile", args.iree_compile)
    args.iree_run_module = tool("iree-run-module", args.iree_run_module)

    import numpy as np
    import onnx
    import onnxruntime as ort

    results = [
        run_case("opset11", opset11_model, [], args, np, onnx, ort),
        run_case("computed", computed_model, [], args, np, onnx, ort, typed={"m": [4, 4]}),
        run_case("contrib", contrib_model, ["batch=1"], args, np, onnx, ort),
        run_case("interior", interior_model, ["batch=1"], args, np, onnx, ort, typed={"n": [1, 4, 16], "y": [1, 4, 8]}),
        skeleton_case(np, onnx),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
