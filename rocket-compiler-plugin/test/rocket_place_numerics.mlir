// RUN: iree-opt --pass-pipeline="builtin.module(func.func(rocket-fuse-qdq-conv))" %s | FileCheck %s

// `rocket-compiler --place 'npu fp16 ...'` on a QDQ model writes
// `rocket.numerics` (ONNX node -> fp16/f32) on the module for the nodes a
// rule runs in float (device-placement-design.md, Phase 3). The QDQ
// rewrites leave such a node in float between its DQ and its Q; every other
// node is folded into int8 as before. Here: rocket_fuse_qdq_conv.mlir's
// per-tensor FC twice, once named by the attribute.
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>
module attributes {rocket.numerics = {"/head/Gemm" = "fp16"}} {

// CHECK-LABEL: func.func @fc_in_a_float_section
// CHECK:       iree_linalg_ext.dequantize_affine
// CHECK:       linalg.matmul
// CHECK-NOT:   linalg.conv_2d_nhwc_hwcf
// CHECK:       iree_linalg_ext.quantize_affine
func.func @fc_in_a_float_section(%x: tensor<1x16xi8>) -> tensor<1x8xi8> {
  %wq = arith.constant dense<3> : tensor<8x16xi8>
  %sw = arith.constant 4.000000e-03 : f32
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -70 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x16xi8>, f32, i64) outs(%e0 : tensor<1x16xf32>) -> tensor<1x16xf32>
  %e1 = tensor.empty() : tensor<8x16xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<8x16xi8>, f32) outs(%e1 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e2 = tensor.empty() : tensor<16x8xf32>
  %wt = linalg.transpose ins(%wf : tensor<8x16xf32>) outs(%e2 : tensor<16x8xf32>) permutation = [1, 0]
  %e3 = tensor.empty() : tensor<1x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x8xf32>) -> tensor<1x8xf32>
  %y = linalg.matmul ins(%xf, %wt : tensor<1x16xf32>, tensor<16x8xf32>) outs(%init : tensor<1x8xf32>) -> tensor<1x8xf32> loc("/head/Gemm")
  %e5 = tensor.empty() : tensor<1x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%y, %sy, %zy : tensor<1x8xf32>, f32, i64) outs(%e5 : tensor<1x8xi8>) -> tensor<1x8xi8>
  return %q : tensor<1x8xi8>
}

// CHECK-LABEL: func.func @fc_elsewhere
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x1x1x8xi32>
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @fc_elsewhere(%x: tensor<1x16xi8>) -> tensor<1x8xi8> {
  %wq = arith.constant dense<3> : tensor<8x16xi8>
  %sw = arith.constant 4.000000e-03 : f32
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -70 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x16xi8>, f32, i64) outs(%e0 : tensor<1x16xf32>) -> tensor<1x16xf32>
  %e1 = tensor.empty() : tensor<8x16xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<8x16xi8>, f32) outs(%e1 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e2 = tensor.empty() : tensor<16x8xf32>
  %wt = linalg.transpose ins(%wf : tensor<8x16xf32>) outs(%e2 : tensor<16x8xf32>) permutation = [1, 0]
  %e3 = tensor.empty() : tensor<1x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x8xf32>) -> tensor<1x8xf32>
  %y = linalg.matmul ins(%xf, %wt : tensor<1x16xf32>, tensor<16x8xf32>) outs(%init : tensor<1x8xf32>) -> tensor<1x8xf32> loc("/backbone/Gemm")
  %e5 = tensor.empty() : tensor<1x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%y, %sy, %zy : tensor<1x8xf32>, f32, i64) outs(%e5 : tensor<1x8xi8>) -> tensor<1x8xi8>
  return %q : tensor<1x8xi8>
}

}
