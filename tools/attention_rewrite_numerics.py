"""Numerics of candidate attention rewrites on BLIP's real vision activations.

Captures Q, K^T (QK^T MatMul inputs) and V (the next MatMul's second input) for
every self/cross-attention site, then compares, per site, against an f64
reference O = softmax(scale * Q K^T) V:

  current  : what the module computes today: S f16 (NPU/CPU f16 out), softmax in
             f32, P rounded to f16, P V accumulated in f32, O rounded to f16.
  denom    : the ones-column rewrite: exact row max on S, P~ = exp(S - m) rounded
             to f16 (unnormalized, <= 1), [O~ | l] = P~ [V | 1] accumulated in f32,
             both rounded to f16, O = O~ / l.
  q15      : denom, but P~ quantized to a fixed-point 2^-15 grid (what a Q15
             DPU LUT exp would produce even with the exact max).
  q15_lin  : q15 plus a 32-entry linear-interpolated table over [-16, 0];
             far coarser than the real 513-entry DPU LUT, so a sensitivity
             check only, not a model of the hardware
             (a LUT's interpolation error on top of the output grid).

Reported: max |O - ref| / sd(ref) per site, and the max relative row error.

usage: python -I tools/attention_rewrite_numerics.py <blip.f32.onnx> <pixel_values.npy> <input_ids.npy> <out.json>
"""

import json
import sys

import numpy as np
import onnx
import onnxruntime as ort

model_path, pix_path, ids_path, out_path = sys.argv[1:5]
model = onnx.load(model_path)
g = model.graph
producer = {o: n for n in g.node for o in n.output}
consumers = {}
for n in g.node:
    for i in n.input:
        consumers.setdefault(i, []).append(n)


def downstream_matmul(start, limit=12):
    """First MatMul reached from `start` through single-consumer elementwise ops."""
    frontier = [start]
    for _ in range(limit):
        nxt = []
        for name in frontier:
            for c in consumers.get(name, []):
                if c.op_type == "MatMul" and c.input[0] == name:
                    return c
                if c.op_type in ("Mul", "Div", "Sub", "Exp", "Cast", "Softmax", "Add", "Where"):
                    nxt.extend(c.output)
        frontier = nxt
    return None


sites = []
for n in g.node:
    if n.op_type != "MatMul":
        continue
    a, b = (producer.get(x) for x in n.input)
    if a is None or b is None or a.op_type != "Transpose" or b.op_type != "Transpose":
        continue
    av = downstream_matmul(n.output[0])
    if av is None:
        continue
    sites.append({"q": n.input[0], "kt": n.input[1], "v": av.input[1], "o": av.output[0]})

existing = {o.name for o in g.output}
for s in sites:
    for name in (s["q"], s["kt"], s["v"], s["o"]):
        if name not in existing:
            g.output.append(onnx.helper.make_empty_tensor_value_info(name))
            existing.add(name)
opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
pix = np.load(pix_path).astype(np.float32)
ids = np.load(ids_path).astype(np.int64)
feeds = {i.name: (pix if len(i.shape) == 4 else ids) for i in sess.get_inputs()}
names = [o.name for o in sess.get_outputs()]
vals = dict(zip(names, sess.run(names, feeds)))

f16 = lambda x: x.astype(np.float16).astype(np.float64)
f32 = lambda x: x.astype(np.float32).astype(np.float64)
grid = np.linspace(-16.0, 0.0, 33)
table = np.round(np.exp(grid) * 32768) / 32768


def lut_exp(x):
    y = np.interp(np.clip(x, -16.0, 0.0), grid, table)
    return np.where(x < -16.0, 0.0, y)


out = []
for idx, s in enumerate(sites):
    q = vals[s["q"]][0].astype(np.float64)
    k = np.swapaxes(vals[s["kt"]][0].astype(np.float64), 1, 2)
    v = vals[s["v"]][0].astype(np.float64)
    o_ort = vals[s["o"]][0].astype(np.float64)
    scale = 1.0 / np.sqrt(q.shape[-1])
    S_ref = scale * np.einsum("hmd,hnd->hmn", q, k)
    P_ref = np.exp(S_ref - S_ref.max(axis=2, keepdims=True))
    P_ref /= P_ref.sum(axis=2, keepdims=True)
    ref = np.einsum("hmn,hnd->hmd", P_ref, v)
    sd = ref.std()
    if np.abs(ref - o_ort).max() > 1e-3 * max(sd, 1e-6) + 1e-4:
        # a masked site (BLIP's causal text self-attention): the unmasked
        # reference does not describe it, so say so instead of scoring it
        print(f"{idx:2d} {list(S_ref.shape)} skipped: masked attention, reference mismatch", flush=True)
        continue

    qh, kh, vh = f16(q * scale), f16(k), f16(v)       # scale folded into Q (exact: 1/8)
    S = f16(np.einsum("hmd,hnd->hmn", qh, kh))          # f32 accumulate, f16 out
    m = S.max(axis=2, keepdims=True)

    P = f32(np.exp(S - m))
    P = f16(P / P.sum(axis=2, keepdims=True))
    current = f16(np.einsum("hmn,hnd->hmd", P, vh))

    def denom(Pt):
        num = f16(np.einsum("hmn,hnd->hmd", Pt, vh))
        l = f16(Pt.sum(axis=2, keepdims=True))
        return f16(num / l)

    res = {"site": idx, "shape": list(S.shape), "sd_ref": float(sd)}
    for name, o in (("current", current),
                    ("denom", denom(f16(np.exp(S - m)))),
                    ("q15", denom(np.round(np.exp(S - m) * 32768) / 32768)),
                    ("q15_lin", denom(lut_exp(S - m)))):
        err = np.abs(o - ref)
        row = err.max(axis=2) / (np.abs(ref).max(axis=2) + 1e-6)
        res[name] = {"max_err_over_sd": float(err.max() / sd), "mean_err_over_sd": float(err.mean() / sd),
                     "max_row_rel": float(row.max())}
    out.append(res)
    print(f"{idx:2d} {str(res['shape']):16s} " + "  ".join(
        f"{n}: max {res[n]['max_err_over_sd']:.2e} mean {res[n]['mean_err_over_sd']:.1e}"
        for n in ("current", "denom", "q15", "q15_lin")), flush=True)

json.dump(out, open(out_path, "w"), indent=1)
