"""Capture BLIP's attention Q and K^T from the f32 ONNX export and measure how
tight cheap upper bounds on each softmax row's max are.

For every QK^T MatMul (both inputs produced by Transpose), expose its inputs and
the scale Mul's constant, run ONNX Runtime once on the survey's sample, and per
(layer, head, query row) compare the true row max of s = scale * q.k against:

  cs   : scale * |q_i| * max_j |k_j|                 (Cauchy-Schwarz)
  ball : scale * (q_i.c + |q_i| * r), c = mean key, r = max_j |k_j - c|

The gap g = bound - true_max is what a max-free NPU softmax pays: with
p~ = exp(s - bound), the row's largest entry is exp(-g), so the LUT's fixed
absolute precision costs a factor exp(g) in relative precision and the row
underflows entirely once g is large.

usage: python -I tools/attention_rowmax_bounds.py <blip.f32.onnx> <pixel_values.npy> <input_ids.npy> <out.json>
"""

import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

model_path, pix_path, ids_path, out_path = sys.argv[1:5]

model = onnx.load(model_path)
g = model.graph
producer = {o: n for n in g.node for o in n.output}
consumers = {}
for n in g.node:
    for i in n.input:
        consumers.setdefault(i, []).append(n)
inits = {t.name: t for t in g.initializer}


def const_value(name):
    if name in inits:
        return numpy_helper.to_array(inits[name])
    p = producer.get(name)
    if p is not None and p.op_type == "Constant":
        for a in p.attribute:
            if a.name == "value":
                return numpy_helper.to_array(a.t)
    return None


sites = []
for n in g.node:
    if n.op_type != "MatMul":
        continue
    a, b = (producer.get(x) for x in n.input)
    if not (a is not None and b is not None and a.op_type == "Transpose" and b.op_type == "Transpose"):
        continue
    scale = None
    for c in consumers.get(n.output[0], []):
        if c.op_type in ("Mul", "Div"):
            for x in c.input:
                v = const_value(x)
                if v is not None and v.size == 1:
                    scale = float(v.reshape(())) if c.op_type == "Mul" else 1.0 / float(v.reshape(()))
    sites.append({"node": n.name, "q": n.input[0], "kt": n.input[1], "scale": scale})

existing = {o.name for o in g.output}
for s in sites:
    for name in (s["q"], s["kt"]):
        if name not in existing:
            g.output.append(onnx.helper.make_empty_tensor_value_info(name))
            existing.add(name)

opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
feeds = {}
pix = np.load(pix_path).astype(np.float32)
ids = np.load(ids_path).astype(np.int64)
for i in sess.get_inputs():
    feeds[i.name] = pix if len(i.shape) == 4 else ids
names = [o.name for o in sess.get_outputs()]
vals = dict(zip(names, sess.run(names, feeds)))

report = []
for idx, s in enumerate(sites):
    q = vals[s["q"]][0].astype(np.float64)   # [H, M, d]
    kt = vals[s["kt"]][0].astype(np.float64)  # [H, d, N]
    k = np.swapaxes(kt, 1, 2)                 # [H, N, d]
    sc = s["scale"] if s["scale"] is not None else 1.0 / np.sqrt(q.shape[-1])
    S = sc * np.einsum("hmd,hnd->hmn", q, k)
    true_max = S.max(axis=2)                                   # [H, M]
    qn = np.linalg.norm(q, axis=2)                             # [H, M]
    kn = np.linalg.norm(k, axis=2)                             # [H, N]
    cs = sc * qn * kn.max(axis=1, keepdims=True)
    c = k.mean(axis=1, keepdims=True)                          # [H, 1, d]
    r = np.linalg.norm(k - c, axis=2).max(axis=1, keepdims=True)  # [H, 1]
    ball = sc * (np.einsum("hmd,hd->hm", q, c[:, 0]) + qn * r)
    P = np.exp(S - true_max[..., None])
    rowsum = P.sum(axis=2)
    # mass a fixed-point exp with absolute step 2^-15 would drop entirely (entries below half a step)
    def stats(bound):
        gap = bound - true_max
        return {
            "gap_p50": float(np.percentile(gap, 50)),
            "gap_p99": float(np.percentile(gap, 99)),
            "gap_max": float(gap.max()),
            "min_gap": float(gap.min()),  # must be >= 0 for a valid bound
        }
    report.append({
        "site": idx,
        "node": s["node"],
        "shape": [int(x) for x in S.shape],
        "scale": sc,
        "score_max": float(S.max()),
        "score_min": float(S.min()),
        "rowmax_p50": float(np.percentile(true_max, 50)),
        "rowmax_min": float(true_max.min()),
        "rowmax_max": float(true_max.max()),
        "rowmax_spread_per_head": float((true_max.max(axis=1) - true_max.min(axis=1)).max()),
        "rowsum_min": float(rowsum.min()),
        "rowsum_max": float(rowsum.max()),
        "cs": stats(cs),
        "ball": stats(ball),
        # fraction of probability mass in entries more than 10.4 nats (2^-15) below the row max
        "mass_below_q15": float((P * (P < 2.0 ** -15)).sum(axis=2).max() / 1.0),
    })

json.dump(report, open(out_path, "w"), indent=1)
for r in report:
    print(f"{r['site']:2d} {str(r['shape']):16s} s[{r['score_min']:7.2f},{r['score_max']:6.2f}] "
          f"rowmax[{r['rowmax_min']:6.2f},{r['rowmax_max']:6.2f}] spread/head {r['rowmax_spread_per_head']:5.2f} "
          f"cs gap p50/p99/max {r['cs']['gap_p50']:6.2f}/{r['cs']['gap_p99']:6.2f}/{r['cs']['gap_max']:6.2f} "
          f"ball {r['ball']['gap_p50']:6.2f}/{r['ball']['gap_p99']:6.2f}/{r['ball']['gap_max']:6.2f} "
          f"minGap {min(r['cs']['min_gap'], r['ball']['min_gap']):.3f} massQ15 {r['mass_below_q15']:.1e}")
