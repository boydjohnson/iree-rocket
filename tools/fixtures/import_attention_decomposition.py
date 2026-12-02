#!/usr/bin/env python3
"""Gate for import_onnx.py's attention decomposition (GroupQueryAttention, MultiHeadAttention).

torch-mlir lowers `GroupQueryAttention` only in its 7- and 9-input forms with
no sliding window, softcap or smooth softmax, and has no `MultiHeadAttention`
lowering at all. After shape completion that was the top refusal left in the
onnx-community survey (survey/onnx-community-2026-12/results.md): Gemma 3,
3n and 4, LFM, Qwen3.5, Olmo 3, Trinity, tiny-aya, Voxtral, granite-speech,
embeddinggemma. `decompose_group_query_attention` and
`decompose_multi_head_attention` in tools/import_onnx.py rewrite those nodes
as plain ONNX ops.

Each case is one node with every operand a graph input, built in the form a
survey graph writes it, run on the host CPU:

  gqa_bias_window     11 inputs, rotary + attention_bias, local_window_size,
                      4 query heads on 2 KV heads, 6 cached + 4 new tokens
                      (Gemma 3, LFM, Qwen3.5, granite-speech).
  gqa_position_bias   11 inputs, no rotary, position_ids + attention_bias,
                      a window, a prompt with no past (Gemma 3n, Gemma 4).
  gqa_interleaved     9 inputs, interleaved rotary on a leading 16 of 32
                      channels, a window of 2, one decode step (tiny-aya).
  gqa_packed          packed QKV, softcap and smooth_softmax.
  gqa_sink_noncausal  head_sink, causal=0.
  gqa_ragged_batch    two sequences, 5 and 3 tokens cached in a buffer of 5,
                      one decode step with a window: this step's K/V land at
                      row 5 and row 3, not after the buffer, and each row's
                      rotary position and window follow its own length.
  gqa_fp16            gqa_bias_window in f16.
  gqa_torch_mlir      the 7-input form torch-mlir's own pattern lowers: left
                      alone, and still matching (Qwen3 imports this way).
  mha_bias            MultiHeadAttention, 3-D Q/K/V with a cross length, an
                      attention_bias and a [B, L] key_padding_mask
                      (embeddinggemma, Cohere transcribe).
  mha_causal_past     MultiHeadAttention with the projection bias,
                      unidirectional, and a past.

Each checks:

  - with the decomposition turned off, the import does NOT lower
    (`iree-compile --compile-to=input`), so the case tests it (the
    torch-mlir control instead checks it is left alone);
  - with it on, the import lowers, and compiled for the host every output
    matches ONNX Runtime on the original node (f32 rtol 1e-4 atol 1e-5,
    f16 atol 2e-2). Present rows past a sequence's own length are
    unspecified and not compared.

Exit status 0 when every check passes. Run it with the Python that has
`iree.compiler`, onnx and onnxruntime (the rocket-compiler wheel's venv).

    tools/fixtures/import_attention_decomposition.py --work-dir /tmp/attention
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

from c14_half_layernorm import tool  # noqa: E402

IREE_TYPES = {"float32": "f32", "float16": "f16", "int32": "i32", "int64": "i64"}


def rotary_caches(np, max_seq, half, dtype):
    freq = 1.0 / (10000 ** (np.arange(half) / half))
    angles = np.arange(max_seq)[:, None] * freq[None, :]
    return np.cos(angles).astype(dtype), np.sin(angles).astype(dtype)


def gqa_case(np, *, batch=1, seq=4, past=6, heads=4, kv_heads=2, head_size=16, dtype="float32", rotary=False,
             rotary_dim=None, interleaved=0, window=-1, bias=False, position_ids=False, packed=False, softcap=0.0,
             smooth=0, sink=False, causal=None, seqlens=None):
    """(inputs as (name, array) in node order with "" for unset, attrs, outputs, valid rows per batch)."""
    rng = np.random.default_rng(3)
    dt = np.dtype(dtype)
    total = past + seq
    lengths = seqlens or [total] * batch

    def normal(*shape, s=1.0):
        return rng.normal(0, s, shape).astype(dt)

    width = (heads + 2 * kv_heads) * head_size if packed else heads * head_size
    inputs = [("query", normal(batch, seq, width))]
    inputs += [("", None), ("", None)] if packed else [
        ("key", normal(batch, seq, kv_heads * head_size)), ("value", normal(batch, seq, kv_heads * head_size))]
    inputs += [("past_key", normal(batch, kv_heads, past, head_size)),
               ("past_value", normal(batch, kv_heads, past, head_size))] if past else [("", None), ("", None)]
    inputs += [("seqlens_k", np.array([n - 1 for n in lengths], np.int32)),
               ("total_sequence_length", np.array(max(lengths), np.int32))]
    if rotary:
        cos, sin = rotary_caches(np, 32, (rotary_dim or head_size) // 2, dt)
        inputs += [("cos_cache", cos), ("sin_cache", sin)]
    else:
        inputs += [("", None), ("", None)]
    inputs.append(("position_ids", np.tile(np.arange(past, total, dtype=np.int64), (batch, 1)))
                  if position_ids else ("", None))
    inputs.append(("attention_bias", normal(1, heads, seq, total, s=0.5)) if bias else ("", None))
    inputs.append(("head_sink", normal(heads)) if sink else ("", None))
    while inputs and not inputs[-1][0]:
        inputs.pop()
    attrs = dict(num_heads=heads, kv_num_heads=kv_heads, do_rotary=int(rotary), rotary_interleaved=interleaved,
                 local_window_size=window, softcap=softcap, scale=0.0)
    if smooth:
        attrs["smooth_softmax"] = smooth
    if causal is not None:
        attrs["causal"] = causal
    outputs = [("output", dt, [batch, seq, heads * head_size]),
               ("present_key", dt, [batch, kv_heads, total, head_size]),
               ("present_value", dt, [batch, kv_heads, total, head_size])]
    return "GroupQueryAttention", inputs, attrs, outputs, lengths


def mha_case(np, *, batch=1, seq=4, length=6, past=0, heads=2, head_size=8, proj_bias=False, bias=False,
             padding=False, unidirectional=0):
    rng = np.random.default_rng(5)
    width = heads * head_size
    total = past + length

    def normal(*shape, s=1.0):
        return rng.normal(0, s, shape).astype(np.float32)

    inputs = [("query", normal(batch, seq, width)), ("key", normal(batch, length, width)),
              ("value", normal(batch, length, width)),
              ("bias", normal(3 * width, s=0.2)) if proj_bias else ("", None)]
    if padding:
        mask = np.ones((batch, total), np.int32)
        mask[:, -2:] = 0
        inputs.append(("key_padding_mask", mask))
    else:
        inputs.append(("", None))
    inputs.append(("attention_bias", normal(1, heads, seq, total, s=0.5)) if bias else ("", None))
    if past:
        inputs += [("past_key", normal(batch, heads, past, head_size)),
                   ("past_value", normal(batch, heads, past, head_size))]
    while inputs and not inputs[-1][0]:
        inputs.pop()
    attrs = dict(num_heads=heads, unidirectional=unidirectional)
    outputs = [("output", np.dtype(np.float32), [batch, seq, width])]
    if past:
        outputs += [("present_key", np.dtype(np.float32), [batch, heads, total, head_size]),
                    ("present_value", np.dtype(np.float32), [batch, heads, total, head_size])]
    return "MultiHeadAttention", inputs, attrs, outputs, [total] * batch


def build_model(onnx, np, op_type, inputs, attrs, outputs):
    from onnx import helper

    graph_inputs = [helper.make_tensor_value_info(n, helper.np_dtype_to_tensor_dtype(a.dtype), list(a.shape))
                    for n, a in inputs if n]
    node = helper.make_node(op_type, [n for n, _ in inputs], [n for n, _, _ in outputs], domain="com.microsoft",
                            name=op_type, **attrs)
    graph = helper.make_graph(
        [node], op_type, graph_inputs,
        [helper.make_tensor_value_info(n, helper.np_dtype_to_tensor_dtype(dt), shape) for n, dt, shape in outputs],
    )
    return helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17),
                                                                   helper.make_opsetid("com.microsoft", 1)])


def lowers(mlir: Path, args) -> tuple[bool, str]:
    p = subprocess.run([args.iree_compile, str(mlir), "--compile-to=input", "-o", "/dev/null"],
                       capture_output=True, text=True)
    first = next((line for line in p.stderr.splitlines() if "error" in line), "")
    op = re.search(r'name = "(onnx\.[A-Za-z]+)"', first)
    return p.returncode == 0, op.group(1) if op else first[:160]


def run_iree(mlir: Path, inputs, outputs, work: Path, args, np):
    vmfb = mlir.with_suffix(".vmfb")
    subprocess.run([args.iree_compile, str(mlir), "--iree-hal-target-device=local",
                    "--iree-hal-local-target-device-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=host",
                    "-o", str(vmfb)], check=True)
    command = [args.iree_run_module, f"--module={vmfb}", "--device=local-task"]
    for name, array in inputs:
        if not name:
            continue
        kind = IREE_TYPES[str(array.dtype)]
        if array.ndim == 0:
            command.append(f"--input={kind}={array.item()}")
            continue
        path = work / f"in.{name}.bin"
        array.tofile(path)
        command.append(f"--input={'x'.join(map(str, array.shape))}x{kind}=@{path}")
    paths = [work / f"out.{name}.npy" for name, _, _ in outputs]
    command += [f"--output=@{p}" for p in paths]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return [np.load(p) for p in paths]


# Runs import_onnx.main() with the decomposition replaced by a no-op: the arm
# that shows torch-mlir refusing the node as it comes.
NO_DECOMPOSITION = """
import sys
sys.path.insert(0, {tools!r})
import import_onnx
import_onnx.decompose_group_query_attention = lambda model, onnx: (0, [])
import_onnx.decompose_multi_head_attention = lambda model, onnx: (0, [])
sys.argv = {argv!r}
import_onnx.main()
"""


def run_case(name, case, args, np, onnx, ort, *, expect_decomposed=True) -> bool:
    op_type, inputs, attrs, outputs, lengths = case
    work = args.work_dir / name
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"{name}.onnx"
    onnx.save(build_model(onnx, np, op_type, inputs, attrs, outputs), str(src))
    feeds = {n: a for n, a in inputs if n}
    oracle = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, feeds)

    def imported(tag, argv_prefix):
        out = work / tag
        argv = ["import_onnx.py", str(src), "--out-dir", str(out), "--skip-oracle"]
        p = subprocess.run(argv_prefix + argv[1:], capture_output=True, text=True)
        (work / f"{tag}.log").write_text(p.stdout + p.stderr)
        return out / f"{name}.mlir", p

    raw_mlir, raw = imported("off", [sys.executable, "-c", NO_DECOMPOSITION.format(
        tools=str(REPO / "tools"),
        argv=["import_onnx.py", str(src), "--out-dir", str(work / "off"), "--skip-oracle"])])
    raw_ok, raw_err = lowers(raw_mlir, args) if raw.returncode == 0 else (False, "import failed")

    mlir, p = imported("on", [sys.executable, str(REPO / "tools" / "import_onnx.py")])
    log = p.stdout + p.stderr
    said = re.search(r"decomposed (\d+) GroupQueryAttention and (\d+) MultiHeadAttention", log)
    count = sum(map(int, said.groups())) if said else 0
    ok = p.returncode == 0 and count == (1 if expect_decomposed else 0)
    fixed_ok, fixed_err = lowers(mlir, args) if p.returncode == 0 else (False, log.strip().splitlines()[-1])
    worst, close = [], fixed_ok
    if fixed_ok:
        got = run_iree(mlir, inputs, outputs, work, args, np)
        half = outputs[0][1] == np.float16
        for (out_name, _, _), want, have in zip(outputs, oracle, got):
            want, have = want.astype(np.float32), have.astype(np.float32).reshape(want.shape)
            if out_name.startswith("present"):
                # Rows at or past a sequence's own length are unspecified.
                want = np.concatenate([want[b:b + 1, :, :lengths[b]] for b in range(len(lengths))], axis=2)
                have = np.concatenate([have[b:b + 1, :, :lengths[b]] for b in range(len(lengths))], axis=2)
            err = float(np.abs(want - have).max())
            worst.append(f"{out_name} {err:.1e}")
            close &= bool(np.allclose(have, want, rtol=1e-2 if half else 1e-4, atol=2e-2 if half else 1e-5))
    if expect_decomposed:
        ok = ok and not raw_ok and fixed_ok and close
        print(f"== {name}: without the decomposition {'lowers (case tests nothing!)' if raw_ok else 'refused: ' + raw_err}")
    else:
        ok = ok and raw_ok and fixed_ok and close
        print(f"== {name}: left for torch-mlir ({'lowers' if raw_ok else 'REFUSED ' + raw_err})")
    print(f"   import_onnx.py: {count} decomposed, {'lowers' if fixed_ok else 'REFUSED ' + fixed_err}; "
          f"vs ONNX Runtime {'match' if close else 'DIFFERS'} (max |err| {', '.join(worst) or 'n/a'})")
    print(f"   {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--iree-compile")
    parser.add_argument("--iree-run-module")
    parser.add_argument("--only", help="comma-separated case names")
    args = parser.parse_args()
    args.iree_compile = tool("iree-compile", args.iree_compile)
    args.iree_run_module = tool("iree-run-module", args.iree_run_module)

    import numpy as np
    import onnx
    import onnxruntime as ort

    cases = {
        "gqa_bias_window": (gqa_case(np, rotary=True, bias=True, window=3), True),
        "gqa_position_bias": (gqa_case(np, seq=6, past=0, bias=True, position_ids=True, window=3), True),
        "gqa_interleaved": (gqa_case(np, seq=1, past=3, head_size=32, rotary=True, rotary_dim=16, interleaved=1, window=2), True),
        "gqa_packed": (gqa_case(np, past=2, packed=True, softcap=2.0, smooth=1), True),
        "gqa_sink_noncausal": (gqa_case(np, past=2, sink=True, causal=0), True),
        "gqa_ragged_batch": (gqa_case(np, batch=2, seq=1, past=5, rotary=True, window=3, seqlens=[6, 4]), True),
        "gqa_fp16": (gqa_case(np, rotary=True, bias=True, window=3, dtype="float16"), True),
        "gqa_torch_mlir": (gqa_case(np), False),
        "mha_bias": (mha_case(np, bias=True, padding=True), True),
        "mha_causal_past": (mha_case(np, seq=3, length=3, past=4, proj_bias=True, unidirectional=1), True),
    }
    wanted = set(args.only.split(",")) if args.only else set(cases)
    results = [run_case(name, case, args, np, onnx, ort, expect_decomposed=dec)
               for name, (case, dec) in cases.items() if name in wanted]
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
