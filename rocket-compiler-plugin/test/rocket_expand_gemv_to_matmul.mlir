// RUN: iree-opt %s --pass-pipeline='builtin.module(rocket-expand-gemv-to-matmul)' \
// RUN:   | FileCheck %s

// The pass in isolation. A GEMV is a matmul with one extent pinned to 1, and
// everything downstream of this point already handles a matmul with a unit
// extent, so raising is cheaper than teaching the demotion, the matcher, the
// shim and the executable about two more ops.
//
// Both reshapes are pure metadata on a contiguous tensor, so this costs
// nothing at runtime.

// matvec pins N: the vector is the rhs and becomes [k, 1], and the
// accumulator becomes [m, 1] -- the real extent on dim 0 in both, which is
// the part that is easy to get backwards.
// CHECK-LABEL: util.func public @matvec
// CHECK-NOT: linalg.matvec
// CHECK: %[[RHS:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [768, 1]
// CHECK-SAME: tensor<768xf32> into tensor<768x1xf32>
// CHECK: %[[INIT:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [197, 1]
// CHECK-SAME: tensor<197xf32> into tensor<197x1xf32>
// CHECK: %[[MM:.+]] = linalg.matmul ins(%{{.+}}, %[[RHS]] : tensor<197x768xf32>, tensor<768x1xf32>)
// CHECK-SAME: outs(%[[INIT]] : tensor<197x1xf32>)
// CHECK: tensor.collapse_shape %[[MM]] {{\[}}[0, 1]] : tensor<197x1xf32> into tensor<197xf32>
util.func public @matvec(
    %a: tensor<197x768xf32>,
    %y: tensor<768xf32>,
    %init: tensor<197xf32>) -> tensor<197xf32> {
  %result = linalg.matvec
      ins(%a, %y : tensor<197x768xf32>, tensor<768xf32>)
      outs(%init : tensor<197xf32>) -> tensor<197xf32>
  util.return %result : tensor<197xf32>
}

// vecmat pins M instead: the vector is the lhs and becomes [1, k], the
// accumulator [1, n] -- the real extent on dim 1 in both.
// CHECK-LABEL: util.func public @vecmat
// CHECK-NOT: linalg.vecmat
// CHECK: %[[LHS:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [1, 768]
// CHECK-SAME: tensor<768xf32> into tensor<1x768xf32>
// CHECK: %[[INIT:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [1, 1000]
// CHECK-SAME: tensor<1000xf32> into tensor<1x1000xf32>
// CHECK: %[[MM:.+]] = linalg.matmul ins(%[[LHS]], %{{.+}} : tensor<1x768xf32>, tensor<768x1000xf32>)
// CHECK-SAME: outs(%[[INIT]] : tensor<1x1000xf32>)
// CHECK: tensor.collapse_shape %[[MM]] {{\[}}[0, 1]] : tensor<1x1000xf32> into tensor<1000xf32>
util.func public @vecmat(
    %y: tensor<768xf32>,
    %a: tensor<768x1000xf32>,
    %init: tensor<1000xf32>) -> tensor<1000xf32> {
  %result = linalg.vecmat
      ins(%y, %a : tensor<768xf32>, tensor<768x1000xf32>)
      outs(%init : tensor<1000xf32>) -> tensor<1000xf32>
  util.return %result : tensor<1000xf32>
}

// linalg.dot is left alone deliberately: it reduces two vectors to a scalar,
// so offloading it would spend a dispatch, a weight pack and an output
// compaction to produce one number. Same reasoning as the 1x1 pool identity.
// CHECK-LABEL: util.func public @dot_is_left_alone
// CHECK: linalg.dot
// CHECK-NOT: linalg.matmul
util.func public @dot_is_left_alone(
    %x: tensor<768xf32>,
    %y: tensor<768xf32>,
    %init: tensor<f32>) -> tensor<f32> {
  %result = linalg.dot
      ins(%x, %y : tensor<768xf32>, tensor<768xf32>)
      outs(%init : tensor<f32>) -> tensor<f32>
  util.return %result : tensor<f32>
}

// A one-token decode step's projection as it reaches this pass on IREE 3.14:
// the spec folds the unit batch and the unit M of `1x1xK x 1xKxN`, and
// `linalg-specialize-generic-ops` re-specializes the f16 x f16 -> f32 result
// as a `linalg.contract` with vecmat maps, not a `linalg.vecmat`. Raised the
// same way, mixed precision kept: the matmul matcher wants f16 x f16 -> f32.
// CHECK-LABEL: util.func public @contract_vecmat_f16
// CHECK-NOT: linalg.contract
// CHECK: %[[LHS:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [1, 1024]
// CHECK-SAME: tensor<1024xf16> into tensor<1x1024xf16>
// CHECK: %[[INIT:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [1, 3072]
// CHECK-SAME: tensor<3072xf32> into tensor<1x3072xf32>
// CHECK: %[[MM:.+]] = linalg.matmul ins(%[[LHS]], %{{.+}} : tensor<1x1024xf16>, tensor<1024x3072xf16>)
// CHECK-SAME: outs(%[[INIT]] : tensor<1x3072xf32>)
// CHECK: tensor.collapse_shape %[[MM]] {{\[}}[0, 1]] : tensor<1x3072xf32> into tensor<3072xf32>
util.func public @contract_vecmat_f16(
    %y: tensor<1024xf16>,
    %a: tensor<1024x3072xf16>,
    %init: tensor<3072xf32>) -> tensor<3072xf32> {
  %result = linalg.contract
      indexing_maps = [affine_map<(d0, d1) -> (d1)>,
                       affine_map<(d0, d1) -> (d1, d0)>,
                       affine_map<(d0, d1) -> (d0)>]
      ins(%y, %a : tensor<1024xf16>, tensor<1024x3072xf16>)
      outs(%init : tensor<3072xf32>) -> tensor<3072xf32>
  util.return %result : tensor<3072xf32>
}

// The matvec spelling of the same thing.
// CHECK-LABEL: util.func public @contract_matvec
// CHECK-NOT: linalg.contract
// CHECK: %[[RHS:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1]] output_shape [768, 1]
// CHECK: %[[MM:.+]] = linalg.matmul ins(%{{.+}}, %[[RHS]] : tensor<197x768xf16>, tensor<768x1xf16>)
// CHECK: tensor.collapse_shape %[[MM]] {{\[}}[0, 1]] : tensor<197x1xf32> into tensor<197xf32>
util.func public @contract_matvec(
    %a: tensor<197x768xf16>,
    %y: tensor<768xf16>,
    %init: tensor<197xf32>) -> tensor<197xf32> {
  %result = linalg.contract
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d1)>,
                       affine_map<(d0, d1) -> (d0)>]
      ins(%a, %y : tensor<197x768xf16>, tensor<768xf16>)
      outs(%init : tensor<197xf32>) -> tensor<197xf32>
  util.return %result : tensor<197xf32>
}

// A transposed matrix operand is not the canonical vecmat, and `linalg.matmul`
// with default maps would read it the wrong way round: left alone.
// CHECK-LABEL: util.func public @contract_transposed_is_left_alone
// CHECK: linalg.contract
// CHECK-NOT: linalg.matmul
util.func public @contract_transposed_is_left_alone(
    %y: tensor<1024xf16>,
    %a: tensor<3072x1024xf16>,
    %init: tensor<3072xf32>) -> tensor<3072xf32> {
  %result = linalg.contract
      indexing_maps = [affine_map<(d0, d1) -> (d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0)>]
      ins(%y, %a : tensor<1024xf16>, tensor<3072x1024xf16>)
      outs(%init : tensor<3072xf32>) -> tensor<3072xf32>
  util.return %result : tensor<3072xf32>
}

// A rank-2 contraction is a real matmul already, not this pass's business.
// CHECK-LABEL: util.func public @contract_matmul_is_left_alone
// CHECK: linalg.contract
// CHECK-NOT: linalg.matmul
util.func public @contract_matmul_is_left_alone(
    %a: tensor<4x1024xf16>,
    %b: tensor<1024x3072xf16>,
    %init: tensor<4x3072xf32>) -> tensor<4x3072xf32> {
  %result = linalg.contract
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d2, d1)>,
                       affine_map<(d0, d1, d2) -> (d0, d1)>]
      ins(%a, %b : tensor<4x1024xf16>, tensor<1024x3072xf16>)
      outs(%init : tensor<4x3072xf32>) -> tensor<4x3072xf32>
  util.return %result : tensor<4x3072xf32>
}
