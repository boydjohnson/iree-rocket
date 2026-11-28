#!/usr/bin/env python3
"""Standalone kernels for the D1 A/B in agent-docs/blip-attention-cpu-ops.md §5.

One BLIP vision attention core, [1,12,577,64] fp16, written the way the fp16
export writes it (f16 matmuls, the softmax in f32 between Casts, the 1/8
scale as a Mul after the widen), in three forms:

  attn_cur.onnx  : P = softmax(S) -> f16 -> P V              (today)
  attn_def.onnx  : E = exp(S - m), l = rowsum(E); O = (f16(E) V) / l
  attn_def2.onnx : def, with the row max taken on the f16 scores (exact) and
                   l summed over the f16 E the AV matmul reads

plus attn_ext.mlir, the same core as one `iree_linalg_ext.attention`.
Writes q.bin / kt.bin / v.bin (raw, for --input=...=@file) and an f64
reference ref.npy into the output directory.

Then, per form: `iree-import-onnx attn_X.onnx -o attn_X.mlir`,
`rocket-compiler compile --input attn_X.mlir --output attn_X.vmfb
--llvmcpu-target-triple aarch64-linux-gnu`, and on the board
`iree-benchmark-module --module=attn_X.vmfb --function=X --device=local-task
--task_topology_cpu_ids=4,5,6,7 --input=1x12x577x64xf16=@q.bin
--input=1x12x64x577xf16=@kt.bin --input=1x12x577x64xf16=@v.bin`
(the ext module's function is `main_graph`).

usage: python -I tools/attention_deferred_kernels.py <out_dir>
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

os.makedirs(sys.argv[1], exist_ok=True)
os.chdir(sys.argv[1])
H, N, D = 12, 577, 64
def vi(name, dt, shape): return h.make_tensor_value_info(name, dt, shape)
ins = [vi("q", T.FLOAT16, [1, H, N, D]), vi("kt", T.FLOAT16, [1, H, D, N]), vi("v", T.FLOAT16, [1, H, N, D])]
inits = [nh.from_array(np.array(0.125, np.float32), "scale"), nh.from_array(np.array([-1], np.int64), "axes")]
common = [
    h.make_node("MatMul", ["q", "kt"], ["s16"]),
    h.make_node("Cast", ["s16"], ["s"], to=T.FLOAT),
    h.make_node("Mul", ["s", "scale"], ["ss"]),
    h.make_node("ReduceMax", ["ss", "axes"], ["m"], keepdims=1),
    h.make_node("Sub", ["ss", "m"], ["x"]),
    h.make_node("Exp", ["x"], ["e"]),
    h.make_node("ReduceSum", ["e", "axes"], ["l"], keepdims=1),
]
cur = common + [
    h.make_node("Div", ["e", "l"], ["p"]),
    h.make_node("Cast", ["p"], ["p16"], to=T.FLOAT16),
    h.make_node("MatMul", ["p16", "v"], ["o"]),
]
dfr = common + [
    h.make_node("Cast", ["e"], ["e16"], to=T.FLOAT16),
    h.make_node("MatMul", ["e16", "v"], ["n16"]),
    h.make_node("Cast", ["n16"], ["n"], to=T.FLOAT),
    h.make_node("Div", ["n", "l"], ["o32"]),
    h.make_node("Cast", ["o32"], ["o"], to=T.FLOAT16),
]
nodes = [
    h.make_node("MatMul", ["q", "kt"], ["s16"]),
    h.make_node("ReduceMax", ["s16", "axes"], ["m16"], keepdims=1),
    h.make_node("Cast", ["m16"], ["m32"], to=T.FLOAT),
    h.make_node("Mul", ["m32", "scale"], ["m"]),
    h.make_node("Cast", ["s16"], ["s"], to=T.FLOAT),
    h.make_node("Mul", ["s", "scale"], ["ss"]),
    h.make_node("Sub", ["ss", "m"], ["x"]),
    h.make_node("Exp", ["x"], ["e"]),
    h.make_node("Cast", ["e"], ["e16"], to=T.FLOAT16),
    h.make_node("Cast", ["e16"], ["e32"], to=T.FLOAT),
    h.make_node("ReduceSum", ["e32", "axes"], ["l"], keepdims=1),
    h.make_node("MatMul", ["e16", "v"], ["n16"]),
    h.make_node("Cast", ["n16"], ["n"], to=T.FLOAT),
    h.make_node("Div", ["n", "l"], ["o32"]),
    h.make_node("Cast", ["o32"], ["o"], to=T.FLOAT16),
]
def2 = nodes
for name, nodes in (("cur", cur), ("def", dfr), ("def2", def2)):
    g = h.make_graph(nodes, name, ins, [vi("o", T.FLOAT16, [1, H, N, D])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 21)])
    m.ir_version = 10
    onnx.checker.check_model(m)
    onnx.save(m, f"attn_{name}.onnx")

EXT = """func.func @main_graph(%q: tensor<1x12x577x64xf16>, %kt: tensor<1x12x64x577xf16>, %v: tensor<1x12x577x64xf16>) -> tensor<1x12x577x64xf16> {
  %e = tensor.empty() : tensor<1x12x577x64xf16>
  %scale = arith.constant 0.125 : f16
  %o = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(b, h, m, k1, k2, n) -> (b, h, m, k1)>,
      affine_map<(b, h, m, k1, k2, n) -> (b, h, k1, k2)>,
      affine_map<(b, h, m, k1, k2, n) -> (b, h, k2, n)>,
      affine_map<(b, h, m, k1, k2, n) -> ()>,
      affine_map<(b, h, m, k1, k2, n) -> (b, h, m, n)>]>
      ins(%q, %kt, %v, %scale : tensor<1x12x577x64xf16>, tensor<1x12x64x577xf16>, tensor<1x12x577x64xf16>, f16)
      outs(%e : tensor<1x12x577x64xf16>) {
    ^bb0(%s: f32):
      iree_linalg_ext.yield %s : f32
  } -> tensor<1x12x577x64xf16>
  return %o : tensor<1x12x577x64xf16>
}
"""

rng = np.random.default_rng(0)
# per-head score scales spread like BLIP's (row maxes up to ~30): |q||k|/8
q = (rng.standard_normal((1, H, N, D)) * np.linspace(0.6, 2.2, H)[None, :, None, None]).astype(np.float16)
k = (rng.standard_normal((1, H, N, D)) * 1.4).astype(np.float16)
v = rng.standard_normal((1, H, N, D)).astype(np.float16)
kt = np.ascontiguousarray(np.swapaxes(k, 2, 3))
for n, a in (("q", q), ("kt", kt), ("v", v)): a.tofile(f"{n}.bin")
S = 0.125 * np.einsum("bhmd,bhdn->bhmn", q.astype(np.float64), kt.astype(np.float64))
print("row max range", S.max(-1).min(), S.max(-1).max())
P = np.exp(S - S.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
np.save("ref.npy", np.einsum("bhmn,bhnd->bhmd", P, v.astype(np.float64)))

open("attn_ext.mlir", "w").write(EXT)
