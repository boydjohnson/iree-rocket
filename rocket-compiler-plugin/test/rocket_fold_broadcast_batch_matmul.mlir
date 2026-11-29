// RUN: iree-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(util.func(rocket-fold-broadcast-batch-matmul))' \
// RUN:   | FileCheck %s

// ConvNeXt-Tiny's first MLP matmul from a dynamic-H/W export, pinned to
// 224x224 and lowered by torch-mlir exactly as it arrives: the `[96,384]`
// weight broadcast to `[1,56,96,384]` by a copy generic, both operands'
// leading pair collapsed, and a batch matmul over H = 56. It becomes one
// `3136x96 x 96x384` matmul against the original weight, with the
// zero-filled accumulator rebuilt at the flat shape.
// CHECK-LABEL: util.func public @convnext_mlp
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<1x56x56x96xf16>, %[[W:[a-z0-9]+]]: tensor<96x384xf16>
// CHECK-NOT: linalg.batch_matmul
// CHECK: %[[XC:.+]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1], [2], [3]]
// CHECK: %[[FLAT:.+]] = tensor.collapse_shape %[[XC]] {{\[}}[0, 1], [2]] : tensor<56x56x96xf16> into tensor<3136x96xf16>
// CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<3136x384xf32>
// CHECK: %[[FILL:.+]] = linalg.fill ins(%{{.+}} : f32) outs(%[[EMPTY]] : tensor<3136x384xf32>)
// CHECK: %[[MM:.+]] = linalg.matmul ins(%[[FLAT]], %[[W]] : tensor<3136x96xf16>, tensor<96x384xf16>) outs(%[[FILL]] : tensor<3136x384xf32>)
// CHECK: tensor.expand_shape %[[MM]] {{\[}}[0, 1], [2]] output_shape [56, 56, 384] : tensor<3136x384xf32> into tensor<56x56x384xf32>
// CHECK-NOT: linalg.batch_matmul
util.func public @convnext_mlp(%x: tensor<1x56x56x96xf16>, %w: tensor<96x384xf16>) -> tensor<56x56x384xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<1x56x96x384xf16>
  %b = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%w : tensor<96x384xf16>) outs(%e : tensor<1x56x96x384xf16>) {
  ^bb0(%in: f16, %out: f16):
    linalg.yield %in : f16
  } -> tensor<1x56x96x384xf16>
  %xc = tensor.collapse_shape %x [[0, 1], [2], [3]] : tensor<1x56x56x96xf16> into tensor<56x56x96xf16>
  %bc = tensor.collapse_shape %b [[0, 1], [2], [3]] : tensor<1x56x96x384xf16> into tensor<56x96x384xf16>
  %ie = tensor.empty() : tensor<56x56x384xf32>
  %init = linalg.fill ins(%cst : f32) outs(%ie : tensor<56x56x384xf32>) -> tensor<56x56x384xf32>
  %r = linalg.batch_matmul ins(%xc, %bc : tensor<56x56x96xf16>, tensor<56x96x384xf16>) outs(%init : tensor<56x56x384xf32>) -> tensor<56x56x384xf32>
  util.return %r : tensor<56x56x384xf32>
}

// -----

// The same broadcast after `linalg-specialize-generic-ops` has named it.
// CHECK-LABEL: util.func public @named_broadcast
// CHECK: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<64x8xf32>, tensor<8x16xf32>) outs(%{{.+}} : tensor<64x16xf32>)
// CHECK-NOT: linalg.batch_matmul
util.func public @named_broadcast(%x: tensor<4x16x8xf32>, %w: tensor<8x16xf32>) -> tensor<4x16x16xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<4x8x16xf32>
  %b = linalg.broadcast ins(%w : tensor<8x16xf32>) outs(%e : tensor<4x8x16xf32>) dimensions = [0]
  %ie = tensor.empty() : tensor<4x16x16xf32>
  %init = linalg.fill ins(%cst : f32) outs(%ie : tensor<4x16x16xf32>) -> tensor<4x16x16xf32>
  %r = linalg.batch_matmul ins(%x, %b : tensor<4x16x8xf32>, tensor<4x8x16xf32>) outs(%init : tensor<4x16x16xf32>) -> tensor<4x16x16xf32>
  util.return %r : tensor<4x16x16xf32>
}

// -----

// A symbolic H and W, as a runtime-shaped export lowers it: the batch and
// the row count are both dynamic, so the flat row count is their product
// and the result is expanded back from the accumulator's own extents.
// CHECK-LABEL: util.func public @symbolic_extent
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<?x?x96xf16>
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK: %[[FLAT:.+]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1], [2]] : tensor<?x?x96xf16> into tensor<?x96xf16>
// CHECK: %[[ROWS:.+]] = arith.muli
// CHECK: %[[EMPTY:.+]] = tensor.empty(%[[ROWS]]) : tensor<?x384xf32>
// CHECK: %[[MM:.+]] = linalg.matmul ins(%[[FLAT]], %{{.+}} : tensor<?x96xf16>, tensor<96x384xf16>)
// CHECK: tensor.expand_shape %[[MM]] {{\[}}[0, 1], [2]] output_shape [%{{.+}}, %{{.+}}, 384] : tensor<?x384xf32> into tensor<?x?x384xf32>
util.func public @symbolic_extent(%x: tensor<?x?x96xf16>, %w: tensor<96x384xf16>) -> tensor<?x?x384xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %h = tensor.dim %x, %c0 : tensor<?x?x96xf16>
  %wd = tensor.dim %x, %c1 : tensor<?x?x96xf16>
  %e = tensor.empty(%h) : tensor<?x96x384xf16>
  %b = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%w : tensor<96x384xf16>) outs(%e : tensor<?x96x384xf16>) {
  ^bb0(%in: f16, %out: f16):
    linalg.yield %in : f16
  } -> tensor<?x96x384xf16>
  %ie = tensor.empty(%h, %wd) : tensor<?x?x384xf32>
  %init = linalg.fill ins(%cst : f32) outs(%ie : tensor<?x?x384xf32>) -> tensor<?x?x384xf32>
  %r = linalg.batch_matmul ins(%x, %b : tensor<?x?x96xf16>, tensor<?x96x384xf16>) outs(%init : tensor<?x?x384xf32>) -> tensor<?x?x384xf32>
  util.return %r : tensor<?x?x384xf32>
}

// -----

// A transformer projection, `[1,T,C] x [C,C]`, has the same broadcast with a
// unit batch. The spec's unit-batch fold has always owned that, so it is left
// for the fold.
// CHECK-LABEL: util.func public @unit_batch_is_left_to_the_spec
// CHECK: linalg.batch_matmul
// CHECK-NOT: linalg.matmul
util.func public @unit_batch_is_left_to_the_spec(%x: tensor<1x197x64xf32>, %w: tensor<64x64xf32>, %init: tensor<1x197x64xf32>) -> tensor<1x197x64xf32> {
  %e = tensor.empty() : tensor<1x64x64xf32>
  %b = linalg.broadcast ins(%w : tensor<64x64xf32>) outs(%e : tensor<1x64x64xf32>) dimensions = [0]
  %r = linalg.batch_matmul ins(%x, %b : tensor<1x197x64xf32>, tensor<1x64x64xf32>) outs(%init : tensor<1x197x64xf32>) -> tensor<1x197x64xf32>
  util.return %r : tensor<1x197x64xf32>
}

// -----

// Attention's `Q K^T`: each batch element has its own right operand, so
// there is no single matrix to multiply by and nothing is folded.
// CHECK-LABEL: util.func public @per_batch_operand_is_left_alone
// CHECK: linalg.batch_matmul
// CHECK-NOT: linalg.matmul
util.func public @per_batch_operand_is_left_alone(%q: tensor<12x197x64xf32>, %k: tensor<12x64x197xf32>, %init: tensor<12x197x197xf32>) -> tensor<12x197x197xf32> {
  %r = linalg.batch_matmul ins(%q, %k : tensor<12x197x64xf32>, tensor<12x64x197xf32>) outs(%init : tensor<12x197x197xf32>) -> tensor<12x197x197xf32>
  util.return %r : tensor<12x197x197xf32>
}

// -----

// A broadcast of the *transposed* weight is a different matrix: the copy
// generic's input map must read the last two loop dims in order.
// CHECK-LABEL: util.func public @transposing_broadcast_is_left_alone
// CHECK: linalg.batch_matmul
// CHECK-NOT: linalg.matmul
util.func public @transposing_broadcast_is_left_alone(%x: tensor<4x16x8xf32>, %w: tensor<16x8xf32>, %init: tensor<4x16x16xf32>) -> tensor<4x16x16xf32> {
  %e = tensor.empty() : tensor<4x8x16xf32>
  %b = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%w : tensor<16x8xf32>) outs(%e : tensor<4x8x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x8x16xf32>
  %r = linalg.batch_matmul ins(%x, %b : tensor<4x16x8xf32>, tensor<4x8x16xf32>) outs(%init : tensor<4x16x16xf32>) -> tensor<4x16x16xf32>
  util.return %r : tensor<4x16x16xf32>
}

// -----

// A broadcast whose body converts is a cast, not a copy, and the matmul
// would see a different element type than the weight holds.
// CHECK-LABEL: util.func public @converting_broadcast_is_left_alone
// CHECK: linalg.batch_matmul
// CHECK-NOT: linalg.matmul
util.func public @converting_broadcast_is_left_alone(%x: tensor<4x16x8xf32>, %w: tensor<8x16xf16>, %init: tensor<4x16x16xf32>) -> tensor<4x16x16xf32> {
  %e = tensor.empty() : tensor<4x8x16xf32>
  %b = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%w : tensor<8x16xf16>) outs(%e : tensor<4x8x16xf32>) {
  ^bb0(%in: f16, %out: f32):
    %c = arith.extf %in : f16 to f32
    linalg.yield %c : f32
  } -> tensor<4x8x16xf32>
  %r = linalg.batch_matmul ins(%x, %b : tensor<4x16x8xf32>, tensor<4x8x16xf32>) outs(%init : tensor<4x16x16xf32>) -> tensor<4x16x16xf32>
  util.return %r : tensor<4x16x16xf32>
}
