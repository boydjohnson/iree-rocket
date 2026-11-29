// RUN: iree-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(util.func(rocket-defer-softmax-normalization))' \
// RUN:   | FileCheck %s

// agent-docs/blip-attention-cpu-ops.md D1. The attention softmax's per-row
// divide moves past the AV batch_matmul onto its [B, M, D] result. The IR is
// what the ONNX importer gives BLIP's vision attention at preprocessing time,
// shrunk to 2 heads, 40 keys and head dim 8: the row max carries ONNX
// ReduceMax's argmax result, the divisor keeps a unit last dimension, and a
// collapse folds the unit batch into the heads before the matmul.

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>

// CHECK-LABEL: util.func public @blip_vision_form
//  CHECK-SAME:   %[[X:[a-z0-9]+]]: tensor<1x2x40x40xf32>, %[[V:[a-z0-9]+]]: tensor<2x40x8xf16>
//       CHECK:   tensor.expand_shape
//       CHECK:     arith.subf
//       CHECK:   %[[EXP:[0-9]+]] = linalg.generic
//  CHECK-NEXT:   ^bb0
//  CHECK-NEXT:     math.exp
//       CHECK:   %[[SUM:[0-9]+]] = linalg.generic {{.*}} ins(%[[EXP]] : tensor<1x2x40x40xf32>)
//  CHECK-NEXT:   ^bb0
//  CHECK-NEXT:     arith.addf
//   The probabilities' divide is gone; f16(E) feeds the matmul instead.
//   CHECK-NOT:   arith.divf
//       CHECK:   %[[E16:[0-9]+]] = linalg.generic {{.*}} ins(%[[EXP]] : tensor<1x2x40x40xf32>) outs(%{{.+}} : tensor<1x2x40x40xf16>)
//       CHECK:     arith.truncf
//       CHECK:   %[[E16C:[a-z0-9_]+]] = tensor.collapse_shape %[[E16]] {{\[}}[0, 1], [2], [3]] : tensor<1x2x40x40xf16> into tensor<2x40x40xf16>
//       CHECK:   %[[ROWS:[a-z0-9_]+]] = tensor.collapse_shape %[[SUM]] {{\[}}[0, 1], [2, 3]] : tensor<1x2x40x1xf32> into tensor<2x40xf32>
//       CHECK:   %[[N:[0-9]+]] = linalg.batch_matmul ins(%[[E16C]], %[[V]] : tensor<2x40x40xf16>, tensor<2x40x8xf16>)
//       CHECK:   %[[O:[0-9]+]] = linalg.generic {{.*}} ins(%[[N]], %[[ROWS]] : tensor<2x40x8xf32>, tensor<2x40xf32>)
//       CHECK:     arith.divf
//       CHECK:   util.return %[[O]]
util.func public @blip_vision_form(%x: tensor<1x2x40x40xf32>, %v: tensor<2x40x8xf16>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i64 = arith.constant 0 : i64
  %ninf = arith.constant 0xFF800000 : f32
  %e4 = tensor.empty() : tensor<1x2x40x40xf32>
  %i0 = tensor.empty() : tensor<1x2x40xi64>
  %i1 = linalg.fill ins(%c0_i64 : i64) outs(%i0 : tensor<1x2x40xi64>) -> tensor<1x2x40xi64>
  %m0 = tensor.empty() : tensor<1x2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%m0 : tensor<1x2x40xf32>) -> tensor<1x2x40xf32>
  %max:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%x : tensor<1x2x40x40xf32>) outs(%m1, %i1 : tensor<1x2x40xf32>, tensor<1x2x40xi64>) {
  ^bb0(%in: f32, %out: f32, %out_7: i64):
    %31 = linalg.index 3 : index
    %32 = arith.index_cast %31 : index to i64
    %33 = arith.maximumf %in, %out : f32
    %34 = arith.cmpf ogt, %in, %out : f32
    %35 = arith.select %34, %32, %out_7 : i64
    linalg.yield %33, %35 : f32, i64
  } -> (tensor<1x2x40xf32>, tensor<1x2x40xi64>)
  %mx = tensor.expand_shape %max#0 [[0], [1], [2, 3]] output_shape [1, 2, 40, 1] : tensor<1x2x40xf32> into tensor<1x2x40x1xf32>
  %sub = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x, %mx : tensor<1x2x40x40xf32>, tensor<1x2x40x1xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.subf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%sub : tensor<1x2x40x40xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = math.exp %in : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %s0 = tensor.empty() : tensor<1x2x40x1xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%s0 : tensor<1x2x40x1xf32>) -> tensor<1x2x40x1xf32>
  %sum = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%exp : tensor<1x2x40x40xf32>) outs(%s1 : tensor<1x2x40x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = arith.addf %in, %out : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x1xf32>
  %div = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<1x2x40x40xf32>, tensor<1x2x40x1xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.divf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %h0 = tensor.empty() : tensor<1x2x40x40xf16>
  %p16 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%div : tensor<1x2x40x40xf32>) outs(%h0 : tensor<1x2x40x40xf16>) {
  ^bb0(%in: f32, %out: f16):
    %31 = arith.truncf %in : f32 to f16
    linalg.yield %31 : f16
  } -> tensor<1x2x40x40xf16>
  %pc = tensor.collapse_shape %p16 [[0, 1], [2], [3]] : tensor<1x2x40x40xf16> into tensor<2x40x40xf16>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%pc, %v : tensor<2x40x40xf16>, tensor<2x40x8xf16>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// -----

// Rank 3, no collapse, the max and the divisor without a unit dimension:
// the divisor is already [batch, row] and is read as it is.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: util.func public @rank3_no_collapse
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   %[[N:[0-9]+]] = linalg.batch_matmul ins(%{{.+}}, %{{.+}} : tensor<2x40x40xf16>, tensor<2x40x8xf16>)
//       CHECK:   linalg.generic {{.*}} ins(%[[N]], %{{.+}} : tensor<2x40x8xf32>, tensor<2x40xf32>)
//       CHECK:     arith.divf
util.func public @rank3_no_collapse(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf16>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x40x40xf32>) outs(%m1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %out, %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x40x40xf32>) outs(%s1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %h0 = tensor.empty() : tensor<2x40x40xf16>
  %p16 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%div : tensor<2x40x40xf32>) outs(%h0 : tensor<2x40x40xf16>) {
  ^bb0(%in: f32, %out: f16):
    %0 = arith.truncf %in : f32 to f16
    linalg.yield %0 : f16
  } -> tensor<2x40x40xf16>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%p16, %v : tensor<2x40x40xf16>, tensor<2x40x8xf16>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// -----

// Declined cases, each one change away from @rank3_no_collapse.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Fewer keys than head channels (BLIP's 16-token text self-attention has 16
// keys and 64 channels): the divide would grow, so the matmul is left alone.
// CHECK-LABEL: util.func public @short_row_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
//       CHECK:   util.return
util.func public @short_row_declined(%x: tensor<2x16x16xf32>, %v: tensor<2x16x64xf16>) -> tensor<2x16x64xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<2x16x16xf32>
  %r0 = tensor.empty() : tensor<2x16xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x16xf32>) -> tensor<2x16xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x16x16xf32>) outs(%m1 : tensor<2x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x16xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x16x16xf32>, tensor<2x16xf32>) outs(%e : tensor<2x16x16xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x16x16xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x16x16xf32>) outs(%e : tensor<2x16x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x16x16xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x16xf32>) -> tensor<2x16xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x16x16xf32>) outs(%s1 : tensor<2x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x16xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x16x16xf32>, tensor<2x16xf32>) outs(%e : tensor<2x16x16xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x16x16xf32>
  %h0 = tensor.empty() : tensor<2x16x16xf16>
  %p16 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%div : tensor<2x16x16xf32>) outs(%h0 : tensor<2x16x16xf16>) {
  ^bb0(%in: f32, %out: f16):
    %0 = arith.truncf %in : f32 to f16
    linalg.yield %0 : f16
  } -> tensor<2x16x16xf16>
  %o0 = tensor.empty() : tensor<2x16x64xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x16x64xf32>) -> tensor<2x16x64xf32>
  %o = linalg.batch_matmul ins(%p16, %v : tensor<2x16x16xf16>, tensor<2x16x64xf16>) outs(%o1 : tensor<2x16x64xf32>) -> tensor<2x16x64xf32>
  util.return %o : tensor<2x16x64xf32>
}

// An exp with nothing subtracted is unbounded: f16(E) could overflow where
// f16(E / l) did not, so the rewrite is declined.
// CHECK-LABEL: util.func public @unshifted_exp_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
//       CHECK:   util.return
util.func public @unshifted_exp_declined(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf16>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x40x40xf32>) outs(%s1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %h0 = tensor.empty() : tensor<2x40x40xf16>
  %p16 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%div : tensor<2x40x40xf32>) outs(%h0 : tensor<2x40x40xf16>) {
  ^bb0(%in: f32, %out: f16):
    %0 = arith.truncf %in : f32 to f16
    linalg.yield %0 : f16
  } -> tensor<2x40x40xf16>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%p16, %v : tensor<2x40x40xf16>, tensor<2x40x8xf16>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// The probabilities are also returned (a model exposing attention weights):
// they have to be materialised anyway, so nothing is gained and the pass
// leaves the chain as it is.
// CHECK-LABEL: util.func public @probabilities_escape_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
//       CHECK:   util.return
util.func public @probabilities_escape_declined(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf16>) -> (tensor<2x40x8xf32>, tensor<2x40x40xf16>) {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x40x40xf32>) outs(%m1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x40x40xf32>) outs(%s1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %h0 = tensor.empty() : tensor<2x40x40xf16>
  %p16 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%div : tensor<2x40x40xf32>) outs(%h0 : tensor<2x40x40xf16>) {
  ^bb0(%in: f32, %out: f16):
    %0 = arith.truncf %in : f32 to f16
    linalg.yield %0 : f16
  } -> tensor<2x40x40xf16>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%p16, %v : tensor<2x40x40xf16>, tensor<2x40x8xf16>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o, %p16 : tensor<2x40x8xf32>, tensor<2x40x40xf16>
}

// -----

// BERT's form (f32 import): no truncf, and between the divide and the matmul
// the ONNX exporter's NaN guard, select(p != p, 0, p), as a compare generic
// and a select generic reading a splat zero. The divide and the guard both
// move onto the [B, M, D] output, as `l > 0 ? acc / l : 0`, and E feeds the
// matmul unnarrowed.

#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>
#map5 = affine_map<(d0, d1, d2, d3) -> (0)>

// CHECK-LABEL: util.func public @bert_guarded_f32
//  CHECK-SAME:   %[[X:[a-z0-9]+]]: tensor<1x2x40x40xf32>, %[[V:[a-z0-9]+]]: tensor<2x40x8xf32>
//       CHECK:   %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
//       CHECK:     arith.subf
//       CHECK:   %[[EXP:[0-9]+]] = linalg.generic
//  CHECK-NEXT:   ^bb0
//  CHECK-NEXT:     math.exp
//       CHECK:   %[[SUM:[0-9]+]] = linalg.generic {{.*}} ins(%[[EXP]] : tensor<1x2x40x40xf32>)
//  CHECK-NEXT:   ^bb0
//  CHECK-NEXT:     arith.addf
//   CHECK-NOT:   arith.divf
//   CHECK-NOT:   arith.cmpf une
//   CHECK-NOT:   arith.truncf
//       CHECK:   %[[EC:[a-z0-9_]+]] = tensor.collapse_shape %[[EXP]] {{\[}}[0, 1], [2], [3]] : tensor<1x2x40x40xf32> into tensor<2x40x40xf32>
//       CHECK:   %[[ROWS:[a-z0-9_]+]] = tensor.collapse_shape %[[SUM]] {{\[}}[0, 1], [2, 3]] : tensor<1x2x40x1xf32> into tensor<2x40xf32>
//       CHECK:   %[[N:[0-9]+]] = linalg.batch_matmul ins(%[[EC]], %[[V]] : tensor<2x40x40xf32>, tensor<2x40x8xf32>)
//       CHECK:   %[[O:[0-9]+]] = linalg.generic {{.*}} ins(%[[N]], %[[ROWS]] : tensor<2x40x8xf32>, tensor<2x40xf32>)
//  CHECK-NEXT:   ^bb0(%[[ACC:.+]]: f32, %[[L:.+]]: f32, %{{.+}}: f32):
//  CHECK-NEXT:     %[[Q:.+]] = arith.divf %[[ACC]], %[[L]] : f32
//  CHECK-NEXT:     %[[LIVE:.+]] = arith.cmpf ogt, %[[L]], %[[ZERO]] : f32
//  CHECK-NEXT:     %[[R:.+]] = arith.select %[[LIVE]], %[[Q]], %[[ZERO]] : f32
//  CHECK-NEXT:     linalg.yield %[[R]] : f32
//       CHECK:   util.return %[[O]]
util.func public @bert_guarded_f32(%x: tensor<1x2x40x40xf32>, %v: tensor<2x40x8xf32>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %zero1 = arith.constant dense<0.000000e+00> : tensor<1xf32>
  %c0_i64 = arith.constant 0 : i64
  %ninf = arith.constant 0xFF800000 : f32
  %e4 = tensor.empty() : tensor<1x2x40x40xf32>
  %i0 = tensor.empty() : tensor<1x2x40xi64>
  %i1 = linalg.fill ins(%c0_i64 : i64) outs(%i0 : tensor<1x2x40xi64>) -> tensor<1x2x40xi64>
  %m0 = tensor.empty() : tensor<1x2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%m0 : tensor<1x2x40xf32>) -> tensor<1x2x40xf32>
  %max:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%x : tensor<1x2x40x40xf32>) outs(%m1, %i1 : tensor<1x2x40xf32>, tensor<1x2x40xi64>) {
  ^bb0(%in: f32, %out: f32, %out_7: i64):
    %31 = linalg.index 3 : index
    %32 = arith.index_cast %31 : index to i64
    %33 = arith.maximumf %in, %out : f32
    %34 = arith.cmpf ogt, %in, %out : f32
    %35 = arith.select %34, %32, %out_7 : i64
    linalg.yield %33, %35 : f32, i64
  } -> (tensor<1x2x40xf32>, tensor<1x2x40xi64>)
  %mx = tensor.expand_shape %max#0 [[0], [1], [2, 3]] output_shape [1, 2, 40, 1] : tensor<1x2x40xf32> into tensor<1x2x40x1xf32>
  %sub = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x, %mx : tensor<1x2x40x40xf32>, tensor<1x2x40x1xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.subf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%sub : tensor<1x2x40x40xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = math.exp %in : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %s0 = tensor.empty() : tensor<1x2x40x1xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%s0 : tensor<1x2x40x1xf32>) -> tensor<1x2x40x1xf32>
  %sum = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%exp : tensor<1x2x40x40xf32>) outs(%s1 : tensor<1x2x40x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = arith.addf %in, %out : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x1xf32>
  %div = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<1x2x40x40xf32>, tensor<1x2x40x1xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.divf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %b0 = tensor.empty() : tensor<1x2x40x40xi1>
  %isnan = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%div, %div : tensor<1x2x40x40xf32>, tensor<1x2x40x40xf32>) outs(%b0 : tensor<1x2x40x40xi1>) {
  ^bb0(%in: f32, %in_7: f32, %out: i1):
    %31 = arith.cmpf une, %in, %in_7 : f32
    linalg.yield %31 : i1
  } -> tensor<1x2x40x40xi1>
  %guard = linalg.generic {indexing_maps = [#map1, #map5, #map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%isnan, %zero1, %div : tensor<1x2x40x40xi1>, tensor<1xf32>, tensor<1x2x40x40xf32>) outs(%e4 : tensor<1x2x40x40xf32>) {
  ^bb0(%in: i1, %in_7: f32, %in_8: f32, %out: f32):
    %31 = arith.select %in, %in_7, %in_8 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x40x40xf32>
  %pc = tensor.collapse_shape %guard [[0, 1], [2], [3]] : tensor<1x2x40x40xf32> into tensor<2x40x40xf32>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%pc, %v : tensor<2x40x40xf32>, tensor<2x40x8xf32>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// -----

// f32 without a NaN guard: E feeds the matmul as it is and only the divide
// moves.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: util.func public @f32_unguarded
//   CHECK-NOT:   arith.truncf
//       CHECK:   %[[N:[0-9]+]] = linalg.batch_matmul ins(%{{.+}}, %{{.+}} : tensor<2x40x40xf32>, tensor<2x40x8xf32>)
//       CHECK:   linalg.generic {{.*}} ins(%[[N]], %{{.+}} : tensor<2x40x8xf32>, tensor<2x40xf32>)
//  CHECK-NEXT:   ^bb0
//  CHECK-NEXT:     arith.divf
//  CHECK-NEXT:     linalg.yield
util.func public @f32_unguarded(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf32>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x40x40xf32>) outs(%m1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x40x40xf32>) outs(%s1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%div, %v : tensor<2x40x40xf32>, tensor<2x40x8xf32>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// -----

// Declined guarded and accumulating cases, each one change away from
// @bert_guarded_f32 (rank 3 here).

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#zero3 = affine_map<(d0, d1, d2) -> (0)>

// A guard filling 1 instead of 0: a fully masked row would then sum V,
// which the rewrite cannot reproduce from the output row.
// CHECK-LABEL: util.func public @guard_nonzero_fill_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
//       CHECK:   util.return
util.func public @guard_nonzero_fill_declined(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf32>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %fill = arith.constant dense<1.000000e+00> : tensor<1xf32>
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x40x40xf32>) outs(%m1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x40x40xf32>) outs(%s1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %b0 = tensor.empty() : tensor<2x40x40xi1>
  %isnan = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%div, %div : tensor<2x40x40xf32>, tensor<2x40x40xf32>) outs(%b0 : tensor<2x40x40xi1>) {
  ^bb0(%in: f32, %in_1: f32, %out: i1):
    %0 = arith.cmpf une, %in, %in_1 : f32
    linalg.yield %0 : i1
  } -> tensor<2x40x40xi1>
  %guard = linalg.generic {indexing_maps = [#id3, #zero3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%isnan, %fill, %div : tensor<2x40x40xi1>, tensor<1xf32>, tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: i1, %in_1: f32, %in_2: f32, %out: f32):
    %0 = arith.select %in, %in_1, %in_2 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%guard, %v : tensor<2x40x40xf32>, tensor<2x40x8xf32>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// A guarded divide by something other than the row's own sum: a NaN
// probability is then no longer a whole-row property, so the guard cannot
// move onto the output row.
// CHECK-LABEL: util.func public @guard_divisor_not_row_sum_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
//       CHECK:   util.return
util.func public @guard_divisor_not_row_sum_declined(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf32>, %l: tensor<2x40xf32>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %fill = arith.constant dense<0.000000e+00> : tensor<1xf32>
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x40x40xf32>) outs(%m1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %l : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %b0 = tensor.empty() : tensor<2x40x40xi1>
  %isnan = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%div, %div : tensor<2x40x40xf32>, tensor<2x40x40xf32>) outs(%b0 : tensor<2x40x40xi1>) {
  ^bb0(%in: f32, %in_1: f32, %out: i1):
    %0 = arith.cmpf une, %in, %in_1 : f32
    linalg.yield %0 : i1
  } -> tensor<2x40x40xi1>
  %guard = linalg.generic {indexing_maps = [#id3, #zero3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%isnan, %fill, %div : tensor<2x40x40xi1>, tensor<1xf32>, tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: i1, %in_1: f32, %in_2: f32, %out: f32):
    %0 = arith.select %in, %in_1, %in_2 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %o0 = tensor.empty() : tensor<2x40x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  %o = linalg.batch_matmul ins(%guard, %v : tensor<2x40x40xf32>, tensor<2x40x8xf32>) outs(%o1 : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// An accumulating matmul: (init + E . V) / l would divide the init too.
// CHECK-LABEL: util.func public @nonzero_init_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
//       CHECK:   util.return
util.func public @nonzero_init_declined(%x: tensor<2x40x40xf32>, %v: tensor<2x40x8xf32>, %acc: tensor<2x40x8xf32>) -> tensor<2x40x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<2x40x40xf32>
  %r0 = tensor.empty() : tensor<2x40xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %max = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<2x40x40xf32>) outs(%m1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.maximumf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %sub = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %max : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.subf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %exp = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%sub : tensor<2x40x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%r0 : tensor<2x40xf32>) -> tensor<2x40xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%exp : tensor<2x40x40xf32>) outs(%s1 : tensor<2x40xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<2x40xf32>
  %div = linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<2x40x40xf32>, tensor<2x40xf32>) outs(%e : tensor<2x40x40xf32>) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %0 = arith.divf %in, %in_1 : f32
    linalg.yield %0 : f32
  } -> tensor<2x40x40xf32>
  %o = linalg.batch_matmul ins(%div, %v : tensor<2x40x40xf32>, tensor<2x40x8xf32>) outs(%acc : tensor<2x40x8xf32>) -> tensor<2x40x8xf32>
  util.return %o : tensor<2x40x8xf32>
}

// -----

// The same form at a symbolic key count (BLIP imported with a ranged
// resolution: N = h/16 * w/16 + 1). N is bounded at 40..60, so it is longer
// than the head dim 8 at its shortest and the divide moves, with every new
// tensor sized from the values it replaces.
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>

// CHECK-LABEL: util.func public @symbolic_keys
//       CHECK:     math.exp
//       CHECK:     arith.addf
//   CHECK-NOT:   arith.divf
//       CHECK:   %[[E16:[0-9]+]] = linalg.generic {{.*}} outs(%{{.+}} : tensor<1x2x?x?xf16>)
//       CHECK:     arith.truncf
//       CHECK:   %[[N:[0-9]+]] = linalg.batch_matmul
//       CHECK:   %[[O:[0-9]+]] = linalg.generic {{.*}} ins(%[[N]], %{{.+}} : tensor<2x?x8xf32>, tensor<2x?xf32>)
//       CHECK:     arith.divf
//       CHECK:   util.return %[[O]]
util.func public @symbolic_keys(%x0: tensor<1x2x?x?xf32>, %v0: tensor<2x?x8xf16>, %n: index) -> tensor<2x?x8xf32> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i64 = arith.constant 0 : i64
  %ninf = arith.constant 0xFF800000 : f32
  %nb = util.assume.int %n<umin = 40, umax = 60> : index
  %x = flow.tensor.tie_shape %x0 : tensor<1x2x?x?xf32>{%nb, %nb}
  %v = flow.tensor.tie_shape %v0 : tensor<2x?x8xf16>{%nb}
  %e4 = tensor.empty(%nb, %nb) : tensor<1x2x?x?xf32>
  %i0 = tensor.empty(%nb) : tensor<1x2x?xi64>
  %i1 = linalg.fill ins(%c0_i64 : i64) outs(%i0 : tensor<1x2x?xi64>) -> tensor<1x2x?xi64>
  %m0 = tensor.empty(%nb) : tensor<1x2x?xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%m0 : tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  %max:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%x : tensor<1x2x?x?xf32>) outs(%m1, %i1 : tensor<1x2x?xf32>, tensor<1x2x?xi64>) {
  ^bb0(%in: f32, %out: f32, %out_7: i64):
    %31 = linalg.index 3 : index
    %32 = arith.index_cast %31 : index to i64
    %33 = arith.maximumf %in, %out : f32
    %34 = arith.cmpf ogt, %in, %out : f32
    %35 = arith.select %34, %32, %out_7 : i64
    linalg.yield %33, %35 : f32, i64
  } -> (tensor<1x2x?xf32>, tensor<1x2x?xi64>)
  %mx = tensor.expand_shape %max#0 [[0], [1], [2, 3]] output_shape [1, 2, %nb, 1] : tensor<1x2x?xf32> into tensor<1x2x?x1xf32>
  %sub = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x, %mx : tensor<1x2x?x?xf32>, tensor<1x2x?x1xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.subf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %exp = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%sub : tensor<1x2x?x?xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = math.exp %in : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %s0 = tensor.empty(%nb) : tensor<1x2x?x1xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%s0 : tensor<1x2x?x1xf32>) -> tensor<1x2x?x1xf32>
  %sum = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%exp : tensor<1x2x?x?xf32>) outs(%s1 : tensor<1x2x?x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = arith.addf %in, %out : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x1xf32>
  %div = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<1x2x?x?xf32>, tensor<1x2x?x1xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.divf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %h0 = tensor.empty(%nb, %nb) : tensor<1x2x?x?xf16>
  %p16 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%div : tensor<1x2x?x?xf32>) outs(%h0 : tensor<1x2x?x?xf16>) {
  ^bb0(%in: f32, %out: f16):
    %31 = arith.truncf %in : f32 to f16
    linalg.yield %31 : f16
  } -> tensor<1x2x?x?xf16>
  %pc = tensor.collapse_shape %p16 [[0, 1], [2], [3]] : tensor<1x2x?x?xf16> into tensor<2x?x?xf16>
  %o0 = tensor.empty(%nb) : tensor<2x?x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  %o = linalg.batch_matmul ins(%pc, %v : tensor<2x?x?xf16>, tensor<2x?x8xf16>) outs(%o1 : tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  util.return %o : tensor<2x?x8xf32>
}

// -----

// A key count that can be as short as the head dim: not provably longer, so
// declined (the divide stays before the matmul).
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>

// CHECK-LABEL: util.func public @symbolic_short_keys_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
util.func public @symbolic_short_keys_declined(%x0: tensor<1x2x?x?xf32>, %v0: tensor<2x?x8xf16>, %n: index) -> tensor<2x?x8xf32> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i64 = arith.constant 0 : i64
  %ninf = arith.constant 0xFF800000 : f32
  %nb = util.assume.int %n<umin = 4, umax = 60> : index
  %x = flow.tensor.tie_shape %x0 : tensor<1x2x?x?xf32>{%nb, %nb}
  %v = flow.tensor.tie_shape %v0 : tensor<2x?x8xf16>{%nb}
  %e4 = tensor.empty(%nb, %nb) : tensor<1x2x?x?xf32>
  %i0 = tensor.empty(%nb) : tensor<1x2x?xi64>
  %i1 = linalg.fill ins(%c0_i64 : i64) outs(%i0 : tensor<1x2x?xi64>) -> tensor<1x2x?xi64>
  %m0 = tensor.empty(%nb) : tensor<1x2x?xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%m0 : tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  %max:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%x : tensor<1x2x?x?xf32>) outs(%m1, %i1 : tensor<1x2x?xf32>, tensor<1x2x?xi64>) {
  ^bb0(%in: f32, %out: f32, %out_7: i64):
    %31 = linalg.index 3 : index
    %32 = arith.index_cast %31 : index to i64
    %33 = arith.maximumf %in, %out : f32
    %34 = arith.cmpf ogt, %in, %out : f32
    %35 = arith.select %34, %32, %out_7 : i64
    linalg.yield %33, %35 : f32, i64
  } -> (tensor<1x2x?xf32>, tensor<1x2x?xi64>)
  %mx = tensor.expand_shape %max#0 [[0], [1], [2, 3]] output_shape [1, 2, %nb, 1] : tensor<1x2x?xf32> into tensor<1x2x?x1xf32>
  %sub = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x, %mx : tensor<1x2x?x?xf32>, tensor<1x2x?x1xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.subf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %exp = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%sub : tensor<1x2x?x?xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = math.exp %in : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %s0 = tensor.empty(%nb) : tensor<1x2x?x1xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%s0 : tensor<1x2x?x1xf32>) -> tensor<1x2x?x1xf32>
  %sum = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%exp : tensor<1x2x?x?xf32>) outs(%s1 : tensor<1x2x?x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = arith.addf %in, %out : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x1xf32>
  %div = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<1x2x?x?xf32>, tensor<1x2x?x1xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.divf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %h0 = tensor.empty(%nb, %nb) : tensor<1x2x?x?xf16>
  %p16 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%div : tensor<1x2x?x?xf32>) outs(%h0 : tensor<1x2x?x?xf16>) {
  ^bb0(%in: f32, %out: f16):
    %31 = arith.truncf %in : f32 to f16
    linalg.yield %31 : f16
  } -> tensor<1x2x?x?xf16>
  %pc = tensor.collapse_shape %p16 [[0, 1], [2], [3]] : tensor<1x2x?x?xf16> into tensor<2x?x?xf16>
  %o0 = tensor.empty(%nb) : tensor<2x?x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  %o = linalg.batch_matmul ins(%pc, %v : tensor<2x?x?xf16>, tensor<2x?x8xf16>) outs(%o1 : tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  util.return %o : tensor<2x?x8xf32>
}

// -----

// An unbounded key count: no lower bound to compare, declined.
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>

// CHECK-LABEL: util.func public @unbounded_keys_declined
//       CHECK:   arith.divf
//       CHECK:   linalg.batch_matmul
//   CHECK-NOT:   arith.divf
util.func public @unbounded_keys_declined(%x0: tensor<1x2x?x?xf32>, %v0: tensor<2x?x8xf16>, %n: index) -> tensor<2x?x8xf32> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i64 = arith.constant 0 : i64
  %ninf = arith.constant 0xFF800000 : f32
  %nb = arith.addi %n, %c0 : index
  %x = flow.tensor.tie_shape %x0 : tensor<1x2x?x?xf32>{%nb, %nb}
  %v = flow.tensor.tie_shape %v0 : tensor<2x?x8xf16>{%nb}
  %e4 = tensor.empty(%nb, %nb) : tensor<1x2x?x?xf32>
  %i0 = tensor.empty(%nb) : tensor<1x2x?xi64>
  %i1 = linalg.fill ins(%c0_i64 : i64) outs(%i0 : tensor<1x2x?xi64>) -> tensor<1x2x?xi64>
  %m0 = tensor.empty(%nb) : tensor<1x2x?xf32>
  %m1 = linalg.fill ins(%ninf : f32) outs(%m0 : tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  %max:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%x : tensor<1x2x?x?xf32>) outs(%m1, %i1 : tensor<1x2x?xf32>, tensor<1x2x?xi64>) {
  ^bb0(%in: f32, %out: f32, %out_7: i64):
    %31 = linalg.index 3 : index
    %32 = arith.index_cast %31 : index to i64
    %33 = arith.maximumf %in, %out : f32
    %34 = arith.cmpf ogt, %in, %out : f32
    %35 = arith.select %34, %32, %out_7 : i64
    linalg.yield %33, %35 : f32, i64
  } -> (tensor<1x2x?xf32>, tensor<1x2x?xi64>)
  %mx = tensor.expand_shape %max#0 [[0], [1], [2, 3]] output_shape [1, 2, %nb, 1] : tensor<1x2x?xf32> into tensor<1x2x?x1xf32>
  %sub = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x, %mx : tensor<1x2x?x?xf32>, tensor<1x2x?x1xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.subf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %exp = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%sub : tensor<1x2x?x?xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = math.exp %in : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %s0 = tensor.empty(%nb) : tensor<1x2x?x1xf32>
  %s1 = linalg.fill ins(%cst : f32) outs(%s0 : tensor<1x2x?x1xf32>) -> tensor<1x2x?x1xf32>
  %sum = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%exp : tensor<1x2x?x?xf32>) outs(%s1 : tensor<1x2x?x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %31 = arith.addf %in, %out : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x1xf32>
  %div = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%exp, %sum : tensor<1x2x?x?xf32>, tensor<1x2x?x1xf32>) outs(%e4 : tensor<1x2x?x?xf32>) {
  ^bb0(%in: f32, %in_7: f32, %out: f32):
    %31 = arith.divf %in, %in_7 : f32
    linalg.yield %31 : f32
  } -> tensor<1x2x?x?xf32>
  %h0 = tensor.empty(%nb, %nb) : tensor<1x2x?x?xf16>
  %p16 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%div : tensor<1x2x?x?xf32>) outs(%h0 : tensor<1x2x?x?xf16>) {
  ^bb0(%in: f32, %out: f16):
    %31 = arith.truncf %in : f32 to f16
    linalg.yield %31 : f16
  } -> tensor<1x2x?x?xf16>
  %pc = tensor.collapse_shape %p16 [[0, 1], [2], [3]] : tensor<1x2x?x?xf16> into tensor<2x?x?xf16>
  %o0 = tensor.empty(%nb) : tensor<2x?x8xf32>
  %o1 = linalg.fill ins(%cst : f32) outs(%o0 : tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  %o = linalg.batch_matmul ins(%pc, %v : tensor<2x?x?xf16>, tensor<2x?x8xf16>) outs(%o1 : tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  util.return %o : tensor<2x?x8xf32>
}
