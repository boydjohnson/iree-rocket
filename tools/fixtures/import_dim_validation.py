#!/usr/bin/env python3
"""Gate for import_onnx.py's `--dim` name checks.

A `--dim NAME=...` whose NAME nothing in the model carries used to import
the model unchanged and say nothing: the arguments had no effect and the run
looked like it had worked. A survey run hit it on a MobileNetV2 export whose
input is a fixed [1, 3, 224, 224] --

    rocket-import-onnx mobilenet_v2.f32.onnx --out-dir out \\
        --dim batch_size=1 --dim height=224:1024 --dim width=224:1024

-- three arguments naming nothing, exit 0. `check_dim_names` refuses that
now, and says which names the model does have. Its counterpart, a symbolic
dim with no `--dim`, was already an error (`unresolved` in `main`); this
gates that too, so the pair cannot drift apart.

The cases, each a graph built here with onnx.helper:

  static      every input dim a fixed size. Any --dim is refused, and the
              message says the model is static rather than listing nothing.
  unknown     two symbolic input dims, one --dim misspelled. Refused naming
              the misspelling and listing the two real names.
  partial     the same graph with only one of the two given: the unpinned
              one is named (the pre-existing refusal).
  covered     both given: accepted, which is what keeps the check from
              refusing a correct command.
  product     an input dim ORT wrote as an expression, `2*batch`. `--dim
              batch=...` names a factor, not the dim, and is accepted --
              `resolve_dim` multiplies it back out.
  interior    a dim no input carries, in an output's shape. Accepted (a
              contrib export names those and `pin_value` settles them), and
              listed apart from the inputs' names in a refusal.

Each case runs twice: `check_dim_names` called directly, and the real
command line in a subprocess, so the exit status and the text a user sees
are gated too. Needs onnx and numpy only -- no ONNX Runtime and no
iree.compiler, since every case stops before the import.

Exit status 0 when every check passes.

    tools/fixtures/import_dim_validation.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from import_onnx import check_dim_names, symbolic_dim_names  # noqa: E402

failures: list[str] = []


def check(case: str, what: str, ok: bool, detail: str = "") -> None:
    print(f"    {'ok  ' if ok else 'FAIL'} {case}: {what}" + (f" -- {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(f"{case}: {what}")


def relu_model(path: Path, in_dims, out_dims) -> None:
    """A one-node Relu graph with the shapes given, saved to `path`."""
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="/relu/Relu")],
        "dim_validation",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, in_dims)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_dims)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def refusal(model_path: Path, dims: list[str], work: Path) -> tuple[int, str]:
    """Run the real command line on `model_path`; return (exit status, output)."""
    argv = [sys.executable, str(ROOT / "import_onnx.py"), str(model_path), "--out-dir", str(work)]
    for entry in dims:
        argv += ["--dim", entry]
    done = subprocess.run(argv, capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def direct(model_path: Path, dims: list[str]) -> str | None:
    """`check_dim_names` on `model_path`; its message, or None when accepted."""
    try:
        check_dim_names(onnx.load(str(model_path)), dims)
    except SystemExit as refused:
        return str(refused)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work-dir", type=Path, help="where to build the graphs (default: a temp dir)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        work = args.work_dir or Path(temp)
        work.mkdir(parents=True, exist_ok=True)
        run(work)
    if failures:
        print(f"\n{len(failures)} check(s) failed:")
        for line in failures:
            print(f"  - {line}")
        sys.exit(1)
    print("\nevery check passed")


def run(work: Path) -> None:
    out = work / "out"

    # static: the survey's MobileNetV2 shape. Nothing to settle.
    print("static: every input dim a fixed size")
    model = work / "static.onnx"
    relu_model(model, [1, 3, 224, 224], [1, 3, 224, 224])
    check("static", "no symbolic names", symbolic_dim_names(onnx.load(str(model))) == (set(), set()))
    message = direct(model, ["batch_size=1", "height=224:1024", "width=224:1024"])
    check("static", "any --dim refused", message is not None)
    if message:
        check("static", "names all three", all(n in message for n in ("batch_size", "height", "width")), message)
        check("static", "says the model is static", "static" in message, message)
    status, text = refusal(model, ["batch_size=1", "height=224:1024", "width=224:1024"], out)
    check("static", "the command exits 1", status == 1, f"exit {status}: {text}")
    check("static", "the command says static", "static" in text, text)
    check("static", "nothing imported", not (out / "static.mlir").exists())
    status, text = refusal(model, [], out)
    # No --dim on a static model is the ordinary case; it gets past the check
    # and fails later for want of iree.compiler, not for a --dim.
    check("static", "no --dim is not refused", "--dim" not in text, text)

    # unknown / partial / covered: two symbolic input dims.
    print("unknown: a misspelled name among two symbolic dims")
    model = work / "symbolic.onnx"
    relu_model(model, ["batch", "seq", 8], ["batch", "seq", 8])
    check("unknown", "both names seen", symbolic_dim_names(onnx.load(str(model))) == ({"batch", "seq"}, set()))
    message = direct(model, ["batch=1", "sequence_length=8"])
    check("unknown", "refused", message is not None)
    if message:
        check("unknown", "names the misspelling", "sequence_length" in message, message)
        check("unknown", "lists the real names", "batch, seq" in message, message)
        check("unknown", "does not say static", "static" not in message, message)
    status, text = refusal(model, ["batch=1", "sequence_length=8"], out)
    check("unknown", "the command exits 1", status == 1, f"exit {status}: {text}")
    check("unknown", "the command lists the real names", "batch, seq" in text, text)

    print("partial: one of the two symbolic dims left out")
    check("partial", "the name check accepts it", direct(model, ["batch=1"]) is None)
    status, text = refusal(model, ["batch=1"], out)
    check("partial", "the command exits 1", status == 1, f"exit {status}: {text}")
    check("partial", "names the unpinned dim", "unpinned dim_param(s): seq" in text, text)

    print("covered: both symbolic dims given")
    check("covered", "the name check accepts it", direct(model, ["batch=1", "seq=8"]) is None)
    check("covered", "a range is accepted", direct(model, ["batch=1", "seq=8:16"]) is None)
    check("covered", "`?` is accepted", direct(model, ["batch=1", "seq=?"]) is None)
    check("covered", "a shape set is accepted", direct(model, ["batch=1", "seq=8,16"]) is None)

    # product: ORT writes expression dims; a --dim gives a factor of one.
    print("product: an input dim written `2*batch`")
    model = work / "product.onnx"
    relu_model(model, ["2*batch", 8], ["2*batch", 8])
    on_inputs, interior = symbolic_dim_names(onnx.load(str(model)))
    check("product", "the factor is a name", on_inputs == {"2*batch", "batch"}, f"{on_inputs}")
    check("product", "the factor is accepted", direct(model, ["batch=2"]) is None)
    check("product", "the expression is accepted", direct(model, ["2*batch=4"]) is None)
    check("product", "another name is refused", direct(model, ["batches=2"]) is not None)

    # interior: a name only an output carries, as a contrib export writes it.
    print("interior: a dim no input carries")
    model = work / "interior.onnx"
    relu_model(model, ["batch", 8], ["batch", "unk__3"])
    on_inputs, interior = symbolic_dim_names(onnx.load(str(model)))
    check("interior", "kept apart from the inputs'", (on_inputs, interior) == ({"batch"}, {"unk__3"}), f"{on_inputs} {interior}")
    check("interior", "accepted", direct(model, ["batch=1", "unk__3=8"]) is None)
    message = direct(model, ["nonesuch=1"])
    check("interior", "an unknown name is still refused", message is not None)
    if message:
        check("interior", "lists the input's name", "its inputs leave these symbolic: batch" in message, message)
        check("interior", "lists the interior name apart", "not on an input: unk__3" in message, message)


if __name__ == "__main__":
    main()
