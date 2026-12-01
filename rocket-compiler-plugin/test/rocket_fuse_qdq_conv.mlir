// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(rocket-fuse-qdq-conv))" %s | FileCheck %s

// An ONNX QDQ convolution as IREE 3.14 has it after the channels-last
// conversion, copied in shape from stock `quantize_static` ResNet50: the
// activation and the constant weights come through
// `iree_linalg_ext.dequantize_affine`, the bias is a dequantized i32
// broadcast into the f32 accumulator's init, and the result goes back to
// NCHW and through `quantize_affine`. Signed activations (S8S8, ORT's
// default), input zero point -128.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>

// CHECK-LABEL: func.func @qdq_conv_s8s8
//   The requantization's scalars: scale = 0.02 * 0.004 / 0.05 = 0.0016,
//   output zero point -128 as it is (signed), the int8 clamp bounds.
// CHECK-DAG:   %[[HI:.+]] = arith.constant 1.270000e+02 : f32
// CHECK-DAG:   %[[LO:.+]] = arith.constant -1.280000e+02 : f32
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 1.600000e-03 : f32
// CHECK-DAG:   %[[ZP:.+]] = arith.constant -128 : i32
//   Per-tensor weights: a per-channel factor of exactly 1 everywhere.
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<1.000000e+00> : tensor<32xf32>
//   The convolution reads the activation's codes, transposed on i8, and the
//   weight codes, over a zero init.
// CHECK:       %[[XT:.+]] = linalg.transpose ins(%[[X:.+]] : tensor<1x64x8x8xi8>)
// CHECK:       %[[WT:.+]] = linalg.transpose ins(%{{.+}} : tensor<32x64x1x1xi8>)
// CHECK:       %[[INIT:.+]] = linalg.fill ins(%{{.+}} : i32) outs(%{{.+}} : tensor<1x8x8x32xi32>)
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>
// CHECK-SAME:      ins(%[[XT]], %[[WT]] : tensor<1x8x8x64xi8>, tensor<1x1x64x32xi8>)
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x8x8x32xi32>)
//   sum_k(w), then bias - zx * sum_k(w) with zx = -128.
// CHECK:       %[[SUM:.+]] = linalg.generic {{.*}}iterator_types = ["reduction", "reduction", "reduction", "parallel"]
// CHECK-SAME:      ins(%[[WT]] : tensor<1x1x64x32xi8>)
// CHECK:         arith.extsi
// CHECK:       %[[BIAS:.+]] = linalg.generic
// CHECK-SAME:      ins(%{{.+}}, %[[SUM]] : tensor<32xi32>, tensor<32xi32>)
// CHECK:         arith.muli %{{.+}}, %[[ZP]]
// CHECK:         arith.subi
//   The canonical requantization.
// CHECK:       %[[Q:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %[[BIAS]], %[[CS]], %[[SCALE]], %[[ZP]], %[[LO]], %[[HI]] : tensor<1x8x8x32xi32>, tensor<32xi32>, tensor<32xf32>, f32, i32, f32, f32)
// CHECK:         arith.addi
// CHECK:         arith.sitofp
// CHECK:         arith.mulf
// CHECK:         arith.mulf
// CHECK:         math.roundeven
// CHECK:         arith.addf
// CHECK:         arith.maximumf
// CHECK:         arith.minimumf
// CHECK:         arith.fptosi
//   Back to NCHW on i8. No encoding shift for signed codes.
// CHECK-NOT:   arith.addi %{{.+}}, %c-128_i8
// CHECK:       %[[OUT:.+]] = linalg.transpose ins(%[[Q]] : tensor<1x8x8x32xi8>)
// CHECK-SAME:      permutation = [0, 3, 1, 2]
// CHECK:       return %[[OUT]]
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_conv_s8s8(%x: tensor<1x64x8x8xi8>) -> tensor<1x32x8x8xi8> {
  %wq = arith.constant dense<3> : tensor<32x64x1x1xi8>
  %bq = arith.constant dense<1000> : tensor<32xi32>
  %sx = arith.constant 2.000000e-02 : f32
  %sw = arith.constant 4.000000e-03 : f32
  %sb = arith.constant 8.000000e-05 : f32
  %sy = arith.constant 5.000000e-02 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -128 : i64
  %e0 = tensor.empty() : tensor<1x64x8x8xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x64x8x8xi8>, f32, i64) outs(%e0 : tensor<1x64x8x8xf32>) -> tensor<1x64x8x8xf32>
  %e1 = tensor.empty() : tensor<32x64x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<32x64x1x1xi8>, f32) outs(%e1 : tensor<32x64x1x1xf32>) -> tensor<32x64x1x1xf32>
  %e2 = tensor.empty() : tensor<32xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #scalar1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<32xi32>, f32) outs(%e2 : tensor<32xf32>) -> tensor<32xf32>
  %e3 = tensor.empty() : tensor<1x32x8x8xf32>
  %bb = linalg.broadcast ins(%bf : tensor<32xf32>) outs(%e3 : tensor<1x32x8x8xf32>) dimensions = [0, 2, 3]
  %e4 = tensor.empty() : tensor<1x8x8x64xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x64x8x8xf32>) outs(%e4 : tensor<1x8x8x64xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x64x32xf32>
  %wt = linalg.transpose ins(%wf : tensor<32x64x1x1xf32>) outs(%e5 : tensor<1x1x64x32xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x8x8x32xf32>
  %init = linalg.transpose ins(%bb : tensor<1x32x8x8xf32>) outs(%e6 : tensor<1x8x8x32xf32>) permutation = [0, 2, 3, 1]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x8x8x64xf32>, tensor<1x1x64x32xf32>) outs(%init : tensor<1x8x8x32xf32>) -> tensor<1x8x8x32xf32>
  %e7 = tensor.empty() : tensor<1x32x8x8xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x8x8x32xf32>) outs(%e7 : tensor<1x32x8x8xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x32x8x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy, %zy : tensor<1x32x8x8xf32>, f32, i64) outs(%e8 : tensor<1x32x8x8xi8>) -> tensor<1x32x8x8xi8>
  return %q : tensor<1x32x8x8xi8>
}

// -----

// Unsigned activations (U8S8), a 3x3 convolution with "same" padding in the
// rank-5 expand/pad/collapse spelling the channels-last conversion gives a
// padded NCHW input, and no bias. The codes shift into the signed encoding
// first, the pad fills with the input zero point in that encoding
// (u8 0 -> -128, which `rocket-fold-conv-pad` can hand to the CNA), and the
// result shifts back. A zero point of 0 in the signed encoding would need no
// correction; -128 does, so the folded bias is `0 - (-128) * sum_k(w)`.
//
// The rank-5 round trip comes out as one rank-4 NHWC pad: that is the form
// the int8 pad1 requantized template claims, and a rank-5 pad would leave
// the convolution to the int8_accumulator path (measured: it did).

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>

// CHECK-LABEL: func.func @qdq_conv_u8s8_padded_no_bias
//   Output zero point 10 (ui8) is -118 signed.
// CHECK-DAG:   %[[ZP:.+]] = arith.constant -118 : i32
// CHECK-DAG:   %[[SHIFT:.+]] = arith.constant -128 : i8
// CHECK:       %[[XS:.+]] = linalg.generic
// CHECK-SAME:      ins(%{{.+}} : tensor<1x16x8x8xi8>)
// CHECK:         arith.addi %{{.+}}, %[[SHIFT]]
// CHECK:       %[[XT:.+]] = linalg.transpose ins(%[[XS]] : tensor<1x16x8x8xi8>)
// CHECK-NOT:   tensor.expand_shape
// CHECK:       %[[XP:.+]] = tensor.pad %[[XT]] low[0, 1, 1, 0] high[0, 1, 1, 0]
// CHECK:         tensor.yield %[[SHIFT]] : i8
// CHECK-NEXT:  } : tensor<1x8x8x16xi8> to tensor<1x10x10x16xi8>
// CHECK-NOT:   tensor.collapse_shape
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      ins(%[[XP]], %{{.+}} : tensor<1x10x10x16xi8>, tensor<3x3x16x16xi8>)
// CHECK:       %[[SUM:.+]] = linalg.generic {{.*}}iterator_types = ["reduction", "reduction", "reduction", "parallel"]
// CHECK:       %[[BIAS:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[SUM]] : tensor<16xi32>)
// CHECK:       %[[Q:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %[[BIAS]], %{{.+}}, %{{.+}}, %[[ZP]]
// CHECK:       %[[QS:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[Q]] : tensor<1x8x8x16xi8>)
// CHECK:         arith.addi %{{.+}}, %[[SHIFT]]
// CHECK:       linalg.transpose ins(%[[QS]] : tensor<1x8x8x16xi8>)
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_conv_u8s8_padded_no_bias(%x: tensor<1x16x8x8xi8>) -> tensor<1x16x8x8xi8> {
  %wq = arith.constant dense<-2> : tensor<16x16x3x3xi8>
  %sx = arith.constant 2.000000e-02 : f32
  %sw = arith.constant 4.000000e-03 : f32
  %sy = arith.constant 5.000000e-02 : f32
  %zx = arith.constant 0 : i64
  %zy = arith.constant 10 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x16x8x8xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], input_unsigned>
      ins(%x, %sx, %zx : tensor<1x16x8x8xi8>, f32, i64) outs(%e0 : tensor<1x16x8x8xf32>) -> tensor<1x16x8x8xf32>
  %e1 = tensor.empty() : tensor<16x16x3x3xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x16x3x3xi8>, f32) outs(%e1 : tensor<16x16x3x3xf32>) -> tensor<16x16x3x3xf32>
  %e4 = tensor.empty() : tensor<1x8x8x16xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x16x8x8xf32>) outs(%e4 : tensor<1x8x8x16xf32>) permutation = [0, 2, 3, 1]
  %xe = tensor.expand_shape %xt [[0], [1, 2], [3], [4]] output_shape [1, 1, 8, 8, 16] : tensor<1x8x8x16xf32> into tensor<1x1x8x8x16xf32>
  %xp = tensor.pad %xe low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index, %e: index):
    tensor.yield %zero : f32
  } : tensor<1x1x8x8x16xf32> to tensor<1x1x10x10x16xf32>
  %xc = tensor.collapse_shape %xp [[0], [1, 2], [3], [4]] : tensor<1x1x10x10x16xf32> into tensor<1x10x10x16xf32>
  %e5 = tensor.empty() : tensor<3x3x16x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x16x3x3xf32>) outs(%e5 : tensor<3x3x16x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x8x8x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e6 : tensor<1x8x8x16xf32>) -> tensor<1x8x8x16xf32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xc, %wt : tensor<1x10x10x16xf32>, tensor<3x3x16x16xf32>) outs(%init : tensor<1x8x8x16xf32>) -> tensor<1x8x8x16xf32>
  %e7 = tensor.empty() : tensor<1x16x8x8xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x8x8x16xf32>) outs(%e7 : tensor<1x16x8x8xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x8x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = 0, quant_max = 255, storage_unsigned>
      ins(%nchw, %sy, %zy : tensor<1x16x8x8xf32>, f32, i64) outs(%e8 : tensor<1x16x8x8xi8>) -> tensor<1x16x8x8xi8>
  return %q : tensor<1x16x8x8xi8>
}

// -----

// Input zero point 0 in the signed encoding: no correction term, so no
// filter reduction, and the bias goes to the requantization as it is.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>

// CHECK-LABEL: func.func @qdq_conv_zero_input_zero_point
// CHECK:       %[[BQ:.+]] = arith.constant dense<-7> : tensor<16xi32>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-NOT:   "reduction"
// CHECK:       linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %[[BQ]],
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_conv_zero_input_zero_point(%x: tensor<1x8x4x4xi8>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %bq = arith.constant dense<-7> : tensor<16xi32>
  %sx = arith.constant 2.500000e-01 : f32
  %sw = arith.constant 5.000000e-01 : f32
  %sb = arith.constant 1.250000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, f32) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e2 = tensor.empty() : tensor<16xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #scalar1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<16xi32>, f32) outs(%e2 : tensor<16xf32>) -> tensor<16xf32>
  %e3 = tensor.empty() : tensor<1x16x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<16xf32>) outs(%e3 : tensor<1x16x4x4xf32>) dimensions = [0, 2, 3]
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %init = linalg.transpose ins(%bb : tensor<1x16x4x4xf32>) outs(%e6 : tensor<1x4x4x16xf32>) permutation = [0, 2, 3, 1]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// Declined: per-channel weight scales that are not constants (a function
// argument here). The per-channel factors are compile-time data: the
// per-tensor `output_scale` is their maximum.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>

// CHECK-LABEL: func.func @qdq_conv_per_channel_declined
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x4x4x16xf32>
// CHECK:       iree_linalg_ext.quantize_affine
func.func @qdq_conv_per_channel_declined(%x: tensor<1x8x4x4xi8>, %sw: tensor<16xf32>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, tensor<16xf32>) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e6 : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// Per-channel weight scales (ORT's per_channel=True) and the per-channel
// bias scale `sx * sw[c]` that goes with them. The ratios `sx * sw[c] / sy`
// are 0.001 to 0.004; the per-tensor scale is the largest, 0.004, and each
// channel's factor is its ratio over that, 1/4 to 1.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>
#map1 = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @qdq_conv_per_channel
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 4.000000e-03 : f32
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, 2.500000e-01, {{.*}}]> : tensor<16xf32>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<1x4x4x8xi8>, tensor<1x1x8x16xi8>)
// CHECK:       linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %{{.+}}, %[[CS]], %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x4x4x16xi32>, tensor<16xi32>, tensor<16xf32>, f32, i32, f32, f32)
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_conv_per_channel(%x: tensor<1x8x4x4xi8>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<16xf32>
  %bq = arith.constant dense<100> : tensor<16xi32>
  %sb = arith.constant dense<[1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03]> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, tensor<16xf32>) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %e2 = tensor.empty() : tensor<16xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<16xi32>, tensor<16xf32>) outs(%e2 : tensor<16xf32>) -> tensor<16xf32>
  %e3 = tensor.empty() : tensor<1x16x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<16xf32>) outs(%e3 : tensor<1x16x4x4xf32>) dimensions = [0, 2, 3]
  %init = linalg.transpose ins(%bb : tensor<1x16x4x4xf32>) outs(%e6 : tensor<1x4x4x16xf32>) permutation = [0, 2, 3, 1]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// One channel's factor is 1/400 of the largest: below what a lone 16-bit
// multiplier lane carries within a code, inside what the BS shift lane
// carries at 15 bits. The factor reaches the canonical form as it is.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>

// CHECK-LABEL: func.func @qdq_conv_per_channel_small_factor
// CHECK:       arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 0.00249999971, 2.500000e-01, {{.*}}]> : tensor<16xf32>
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x4x4x16xi32>
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_conv_per_channel_small_factor(%x: tensor<1x8x4x4xi8>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 4.000000e-05, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, tensor<16xf32>) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e6 : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// Declined: one channel's factor is 1e-15 of the largest, below
// `kMinChannelScale` (2^-49), past what the BS shift lane reaches. Nor is
// the channel dead: its conv term reaches 1e-5 * 8 * 128 = 0.01 codes, over
// `kDeadChannelTerm` (1/256). The convolution keeps its float form.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>

// CHECK-LABEL: func.func @qdq_conv_per_channel_tiny_factor_declined
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x4x4x16xf32>
// CHECK:       iree_linalg_ext.quantize_affine
func.func @qdq_conv_per_channel_tiny_factor_declined(%x: tensor<1x8x4x4xi8>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %sw = arith.constant dense<[4.000000e+10, 8.000000e+10, 1.200000e+10, 4.000000e-05, 4.000000e+10, 8.000000e+10, 1.200000e+10, 1.600000e+10, 4.000000e+10, 8.000000e+10, 1.200000e+10, 1.600000e+10, 4.000000e+10, 8.000000e+10, 1.200000e+10, 1.600000e+10]> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, tensor<16xf32>) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e6 : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// A dead channel: channel 3's factor is 2.5e-19 of the largest, past what
// the BS shift lane reaches, but its whole conv term is under
// 1e-21 * 8 * 128 codes, so its output is its bias alone:
// round(1e-21 * 3000000) = 0 codes. The fold zeroes its filter and gives it
// a factor of 1 and a bias of 0. The other channels are as they were.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>
#map1 = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @qdq_conv_per_channel_dead_channel_folded
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 4.000000e-03 : f32
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, 2.500000e-01, {{.*}}]> : tensor<16xf32>
// CHECK-DAG:   %[[BIAS:.+]] = arith.constant dense<[100, 100, 100, 0, 100, {{.*}}]> : tensor<16xi32>
// Channel 3 (bytes 24 to 31) zeroed, the rest the splat 1 they were:
// CHECK-DAG:   %[[W:.+]] = arith.constant dense<"0x0101010101010101010101010101010101010101010101010000000000000000010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101010101"> : tensor<16x8x1x1xi8>
// CHECK:       linalg.transpose ins(%[[W]]
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<1x4x4x8xi8>, tensor<1x1x8x16xi8>)
// CHECK:       linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %[[BIAS]], %[[CS]], %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x4x4x16xi32>, tensor<16xi32>, tensor<16xf32>, f32, i32, f32, f32)
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_conv_per_channel_dead_channel_folded(%x: tensor<1x8x4x4xi8>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 4.000000e-21, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<16xf32>
  %bq = arith.constant dense<[100, 100, 100, 3000000, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]> : tensor<16xi32>
  %sb = arith.constant dense<[1.000000e-03, 2.000000e-03, 3.000000e-03, 1.000000e-21, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03]> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, tensor<16xf32>) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %e2 = tensor.empty() : tensor<16xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<16xi32>, tensor<16xf32>) outs(%e2 : tensor<16xf32>) -> tensor<16xf32>
  %e3 = tensor.empty() : tensor<1x16x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<16xf32>) outs(%e3 : tensor<1x16x4x4xf32>) dimensions = [0, 2, 3]
  %init = linalg.transpose ins(%bb : tensor<1x16x4x4xf32>) outs(%e6 : tensor<1x4x4x16xf32>) permutation = [0, 2, 3, 1]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// Declined: a bias whose scale is not `sx * sw` (here 2x it). Folding it
// would need a rescale of the bias codes, which is not exact.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>

// CHECK-LABEL: func.func @qdq_conv_bias_scale_declined
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x4x4x16xf32>
// CHECK:       iree_linalg_ext.quantize_affine
func.func @qdq_conv_bias_scale_declined(%x: tensor<1x8x4x4xi8>) -> tensor<1x16x4x4xi8> {
  %wq = arith.constant dense<1> : tensor<16x8x1x1xi8>
  %bq = arith.constant dense<-7> : tensor<16xi32>
  %sx = arith.constant 2.500000e-01 : f32
  %sw = arith.constant 5.000000e-01 : f32
  %sb = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx : tensor<1x8x4x4xi8>, f32) outs(%e0 : tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
  %e1 = tensor.empty() : tensor<16x8x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8x1x1xi8>, f32) outs(%e1 : tensor<16x8x1x1xf32>) -> tensor<16x8x1x1xf32>
  %e2 = tensor.empty() : tensor<16xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #scalar1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<16xi32>, f32) outs(%e2 : tensor<16xf32>) -> tensor<16xf32>
  %e3 = tensor.empty() : tensor<1x16x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<16xf32>) outs(%e3 : tensor<1x16x4x4xf32>) dimensions = [0, 2, 3]
  %e4 = tensor.empty() : tensor<1x4x4x8xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x8x4x4xf32>) outs(%e4 : tensor<1x4x4x8xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x8x16xf32>
  %wt = linalg.transpose ins(%wf : tensor<16x8x1x1xf32>) outs(%e5 : tensor<1x1x8x16xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty() : tensor<1x4x4x16xf32>
  %init = linalg.transpose ins(%bb : tensor<1x16x4x4xf32>) outs(%e6 : tensor<1x4x4x16xf32>) permutation = [0, 2, 3, 1]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x4x4x8xf32>, tensor<1x1x8x16xf32>) outs(%init : tensor<1x4x4x16xf32>) -> tensor<1x4x4x16xf32>
  %e7 = tensor.empty() : tensor<1x16x4x4xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x4x4x16xf32>) outs(%e7 : tensor<1x16x4x4xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty() : tensor<1x16x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy : tensor<1x16x4x4xf32>, f32) outs(%e8 : tensor<1x16x4x4xi8>) -> tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// A depthwise convolution, which the channels-last conversion leaves in the
// importer's NCHW form: `depthwise_conv_2d_nchw_chw` over an NCHW pad of the
// dequantized activation, a collapsed [C, 1, kh, kw] filter, and the bias
// broadcast in NCHW. It comes out NHWC: transpose, then a rank-4 NHWC pad
// filled with the input zero point, an HWC filter, and the same
// requantization as the dense case, transposed back.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>

// CHECK-LABEL: func.func @qdq_depthwise_s2_pad1
// CHECK-DAG:   %[[FILL:.+]] = arith.constant -128 : i8
// CHECK:       %[[XT:.+]] = linalg.transpose ins(%{{.+}} : tensor<1x32x8x8xi8>)
// CHECK-SAME:      permutation = [0, 2, 3, 1]
// CHECK:       %[[XP:.+]] = tensor.pad %[[XT]] low[0, 1, 1, 0] high[0, 1, 1, 0]
// CHECK:         tensor.yield %[[FILL]] : i8
// CHECK-NEXT:  } : tensor<1x8x8x32xi8> to tensor<1x10x10x32xi8>
// CHECK:       %[[WC:.+]] = tensor.collapse_shape %{{.+}} {{\[}}[0, 1], [2], [3]] : tensor<32x1x3x3xi8> into tensor<32x3x3xi8>
// CHECK:       %[[WT:.+]] = linalg.transpose ins(%[[WC]] : tensor<32x3x3xi8>)
// CHECK-SAME:      permutation = [1, 2, 0]
// CHECK:       %[[ACC:.+]] = linalg.depthwise_conv_2d_nhwc_hwc
// CHECK-SAME:      dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>
// CHECK-SAME:      ins(%[[XP]], %[[WT]] : tensor<1x10x10x32xi8>, tensor<3x3x32xi8>)
// CHECK-SAME:      -> tensor<1x4x4x32xi32>
//   sum_k(w) over (kh, kw), per channel.
// CHECK:       %[[SUM:.+]] = linalg.generic {{.*}}iterator_types = ["reduction", "reduction", "parallel"]
// CHECK-SAME:      ins(%[[WT]] : tensor<3x3x32xi8>)
// CHECK:       %[[BIAS:.+]] = linalg.generic
// CHECK-SAME:      ins(%{{.+}}, %[[SUM]] : tensor<32xi32>, tensor<32xi32>)
// CHECK:       %[[Q:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %[[BIAS]],
// CHECK:       %[[OUT:.+]] = linalg.transpose ins(%[[Q]] : tensor<1x4x4x32xi8>)
// CHECK-SAME:      permutation = [0, 3, 1, 2]
// CHECK:       return %[[OUT]] : tensor<1x32x4x4xi8>
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_depthwise_s2_pad1(%x: tensor<1x32x8x8xi8>) -> tensor<1x32x4x4xi8> {
  %wq = arith.constant dense<5> : tensor<32x1x3x3xi8>
  %bq = arith.constant dense<-300> : tensor<32xi32>
  %sx = arith.constant 2.000000e-02 : f32
  %sw = arith.constant 4.000000e-03 : f32
  %sb = arith.constant 8.000000e-05 : f32
  %sy = arith.constant 5.000000e-02 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -128 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x32x8x8xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x32x8x8xi8>, f32, i64) outs(%e0 : tensor<1x32x8x8xf32>) -> tensor<1x32x8x8xf32>
  %xp = tensor.pad %xf low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %zero : f32
  } : tensor<1x32x8x8xf32> to tensor<1x32x10x10xf32>
  %e1 = tensor.empty() : tensor<32x1x3x3xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<32x1x3x3xi8>, f32) outs(%e1 : tensor<32x1x3x3xf32>) -> tensor<32x1x3x3xf32>
  %wc = tensor.collapse_shape %wf [[0, 1], [2], [3]] : tensor<32x1x3x3xf32> into tensor<32x3x3xf32>
  %e2 = tensor.empty() : tensor<32xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #scalar1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<32xi32>, f32) outs(%e2 : tensor<32xf32>) -> tensor<32xf32>
  %e3 = tensor.empty() : tensor<1x32x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<32xf32>) outs(%e3 : tensor<1x32x4x4xf32>) dimensions = [0, 2, 3]
  %acc = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%xp, %wc : tensor<1x32x10x10xf32>, tensor<32x3x3xf32>) outs(%bb : tensor<1x32x4x4xf32>) -> tensor<1x32x4x4xf32>
  %e8 = tensor.empty() : tensor<1x32x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%acc, %sy, %zy : tensor<1x32x4x4xf32>, f32, i64) outs(%e8 : tensor<1x32x4x4xi8>) -> tensor<1x32x4x4xi8>
  return %q : tensor<1x32x4x4xi8>
}

// -----

// The depthwise twin of @qdq_conv_per_channel: one weight scale per channel
// on the [C, 1, kh, kw] filter, which the collapse to [C, kh, kw] keeps on
// dimension 0, and a per-channel bias scale. Ratios 0.0016 to 0.0064, so
// the per-tensor scale is 0.0064 and the factors are 1/4 to 1.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>

// CHECK-LABEL: func.func @qdq_depthwise_per_channel
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 6.400000e-03 : f32
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, {{.*}}]> : tensor<32xf32>
// CHECK:       %[[ACC:.+]] = linalg.depthwise_conv_2d_nhwc_hwc
// CHECK:       linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %[[CS]], %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x4x4x32xi32>, tensor<32xi32>, tensor<32xf32>, f32, i32, f32, f32)
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_depthwise_per_channel(%x: tensor<1x32x8x8xi8>) -> tensor<1x32x4x4xi8> {
  %wq = arith.constant dense<5> : tensor<32x1x3x3xi8>
  %bq = arith.constant dense<-300> : tensor<32xi32>
  %sx = arith.constant 2.000000e-02 : f32
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<32xf32>
  %sb = arith.constant dense<[8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04]> : tensor<32xf32>
  %sy = arith.constant 5.000000e-02 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -128 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x32x8x8xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x32x8x8xi8>, f32, i64) outs(%e0 : tensor<1x32x8x8xf32>) -> tensor<1x32x8x8xf32>
  %xp = tensor.pad %xf low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %zero : f32
  } : tensor<1x32x8x8xf32> to tensor<1x32x10x10xf32>
  %e1 = tensor.empty() : tensor<32x1x3x3xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<32x1x3x3xi8>, tensor<32xf32>) outs(%e1 : tensor<32x1x3x3xf32>) -> tensor<32x1x3x3xf32>
  %wc = tensor.collapse_shape %wf [[0, 1], [2], [3]] : tensor<32x1x3x3xf32> into tensor<32x3x3xf32>
  %e2 = tensor.empty() : tensor<32xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<32xi32>, tensor<32xf32>) outs(%e2 : tensor<32xf32>) -> tensor<32xf32>
  %e3 = tensor.empty() : tensor<1x32x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<32xf32>) outs(%e3 : tensor<1x32x4x4xf32>) dimensions = [0, 2, 3]
  %acc = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%xp, %wc : tensor<1x32x10x10xf32>, tensor<32x3x3xf32>) outs(%bb : tensor<1x32x4x4xf32>) -> tensor<1x32x4x4xf32>
  %e8 = tensor.empty() : tensor<1x32x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%acc, %sy, %zy : tensor<1x32x4x4xf32>, f32, i64) outs(%e8 : tensor<1x32x4x4xi8>) -> tensor<1x32x4x4xi8>
  return %q : tensor<1x32x4x4xi8>
}

// -----

// The depthwise fold, on @qdq_depthwise_per_channel with channel 1's weight
// scale cut to 8e-24: a factor of 5e-22, past the BS shift lane's reach,
// but a dead channel, its conv term at most 3.2e-24 * 45 * 255 codes (the
// input zero point -128 lets |x - zx| reach 255). Its bias, -625000000 at a
// scale of 1.6e-25, is 0 codes, so the fold zeroes its taps (bytes 9 to 17
// of the [C, 1, 3, 3] filter) and gives it a bias of 0 and a factor of 1.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>
#chan4 = affine_map<(d0, d1, d2, d3) -> (d0)>

// CHECK-LABEL: func.func @qdq_depthwise_dead_channel_folded
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 6.400000e-03 : f32
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<[2.500000e-01, 1.000000e+00, 7.500000e-01, 1.000000e+00, {{.*}}]> : tensor<32xf32>
// CHECK-DAG:   %[[W:.+]] = arith.constant dense<"0x050505050505050505000000000000000000050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505"> : tensor<32x1x3x3xi8>
// CHECK-DAG:   %[[B:.+]] = arith.constant dense<[-300, 0, -300, -300, {{.*}}]> : tensor<32xi32>
// CHECK:       tensor.collapse_shape %[[W]]
// CHECK:       %[[ACC:.+]] = linalg.depthwise_conv_2d_nhwc_hwc
// CHECK:       linalg.generic {{.*}}ins(%[[B]], %{{.+}} : tensor<32xi32>, tensor<32xi32>)
// CHECK:       linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %[[CS]], %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x4x4x32xi32>, tensor<32xi32>, tensor<32xf32>, f32, i32, f32, f32)
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_depthwise_dead_channel_folded(%x: tensor<1x32x8x8xi8>) -> tensor<1x32x4x4xi8> {
  %wq = arith.constant dense<5> : tensor<32x1x3x3xi8>
  %bq = arith.constant dense<[-300, -625000000, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300, -300]> : tensor<32xi32>
  %sx = arith.constant 2.000000e-02 : f32
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-24, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<32xf32>
  %sb = arith.constant dense<[8.000000e-05, 1.600000e-25, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04, 8.000000e-05, 1.600000e-04, 2.400000e-04, 3.200000e-04]> : tensor<32xf32>
  %sy = arith.constant 5.000000e-02 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -128 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x32x8x8xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x32x8x8xi8>, f32, i64) outs(%e0 : tensor<1x32x8x8xf32>) -> tensor<1x32x8x8xf32>
  %xp = tensor.pad %xf low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %zero : f32
  } : tensor<1x32x8x8xf32> to tensor<1x32x10x10xf32>
  %e1 = tensor.empty() : tensor<32x1x3x3xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #chan4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<32x1x3x3xi8>, tensor<32xf32>) outs(%e1 : tensor<32x1x3x3xf32>) -> tensor<32x1x3x3xf32>
  %wc = tensor.collapse_shape %wf [[0, 1], [2], [3]] : tensor<32x1x3x3xf32> into tensor<32x3x3xf32>
  %e2 = tensor.empty() : tensor<32xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<32xi32>, tensor<32xf32>) outs(%e2 : tensor<32xf32>) -> tensor<32xf32>
  %e3 = tensor.empty() : tensor<1x32x4x4xf32>
  %bb = linalg.broadcast ins(%bf : tensor<32xf32>) outs(%e3 : tensor<1x32x4x4xf32>) dimensions = [0, 2, 3]
  %acc = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%xp, %wc : tensor<1x32x10x10xf32>, tensor<32x3x3xf32>) outs(%bb : tensor<1x32x4x4xf32>) -> tensor<1x32x4x4xf32>
  %e8 = tensor.empty() : tensor<1x32x4x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%acc, %sy, %zy : tensor<1x32x4x4xf32>, f32, i64) outs(%e8 : tensor<1x32x4x4xi8>) -> tensor<1x32x4x4xi8>
  return %q : tensor<1x32x4x4xi8>
}

// -----

// A QDQ fully-connected layer as stock `quantize_static` ResNet50's
// classifier arrives: `Gemm(transB = 1)` is a matmul of the DQ'd activation
// against the transposed DQ'd [N, K] weight, then a broadcast bias add.
// Per-channel weight scales 4e-3 to 1.6e-2 against sx 0.25 and sy 1 give
// ratios 1e-3 to 4e-3: scale 4e-3, factors 1/4 to 1. The layer becomes the
// 1x1 convolution `fc.rs` lowers an FC to -- [1, 1, M, K] image, [1, 1, K, N]
// filter -- with the canonical requantization, collapsed back to [M, N].

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>
#row2 = affine_map<(d0, d1) -> (d0)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @qdq_fc_per_channel
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 4.000000e-03 : f32
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, 2.500000e-01, {{.*}}]> : tensor<8xf32>
// CHECK:       %[[IMAGE:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0, 1, 2], [3]] output_shape [1, 1, 1, 16] : tensor<1x16xi8> into tensor<1x1x1x16xi8>
// CHECK:       %[[T:.+]] = linalg.transpose ins(%{{.+}} : tensor<8x16xi8>) outs(%{{.+}} : tensor<16x8xi8>) permutation = [1, 0]
// CHECK:       %[[FILTER:.+]] = tensor.expand_shape %[[T]] {{\[}}[0, 1, 2], [3]] output_shape [1, 1, 16, 8] : tensor<16x8xi8> into tensor<1x1x16x8xi8>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf {{.*}} ins(%[[IMAGE]], %[[FILTER]] : tensor<1x1x1x16xi8>, tensor<1x1x16x8xi8>) {{.*}} -> tensor<1x1x1x8xi32>
// CHECK:       %[[Q:.+]] = linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %[[CS]], %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x1x1x8xi32>, tensor<8xi32>, tensor<8xf32>, f32, i32, f32, f32)
// CHECK:       %[[OUT:.+]] = tensor.collapse_shape %[[Q]] {{\[}}[0, 1, 2], [3]] : tensor<1x1x1x8xi8> into tensor<1x8xi8>
// CHECK-NOT:   linalg.matmul
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK:       return %[[OUT]]
func.func @qdq_fc_per_channel(%x: tensor<1x16xi8>) -> tensor<1x8xi8> {
  %wq = arith.constant dense<3> : tensor<8x16xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bq = arith.constant dense<[100, -100, 7, 0, 1000, -1000, 3, 50]> : tensor<8xi32>
  %sb = arith.constant dense<[1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -70 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x16xi8>, f32, i64) outs(%e0 : tensor<1x16xf32>) -> tensor<1x16xf32>
  %e1 = tensor.empty() : tensor<8x16xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #row2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<8x16xi8>, tensor<8xf32>) outs(%e1 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e2 = tensor.empty() : tensor<16x8xf32>
  %wt = linalg.transpose ins(%wf : tensor<8x16xf32>) outs(%e2 : tensor<16x8xf32>) permutation = [1, 0]
  %e3 = tensor.empty() : tensor<1x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x8xf32>) -> tensor<1x8xf32>
  %y = linalg.matmul ins(%xf, %wt : tensor<1x16xf32>, tensor<16x8xf32>) outs(%init : tensor<1x8xf32>) -> tensor<1x8xf32>
  %e4 = tensor.empty() : tensor<8xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<8xi32>, tensor<8xf32>) outs(%e4 : tensor<8xf32>) -> tensor<8xf32>
  %yb = linalg.elementwise <add> indexing_maps = [#map2, #col2, #map2] ins(%y, %bf : tensor<1x8xf32>, tensor<8xf32>) outs(%e3 : tensor<1x8xf32>) -> tensor<1x8xf32>
  %e5 = tensor.empty() : tensor<1x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%yb, %sy, %zy : tensor<1x8xf32>, f32, i64) outs(%e5 : tensor<1x8xi8>) -> tensor<1x8xi8>
  return %q : tensor<1x8xi8>
}

// -----

// The same layer without a bias and with a per-tensor weight scale: the
// matmul feeds the quantization directly, the factors are all 1, and the
// input zero point alone makes the folded bias (`-zx * sum_k(w)`).

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// CHECK-LABEL: func.func @qdq_fc_per_tensor_no_bias
// CHECK-DAG:   arith.constant dense<1.000000e+00> : tensor<8xf32>
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x1x1x8xi32>
// CHECK:       tensor.collapse_shape {{.*}} : tensor<1x1x1x8xi8> into tensor<1x8xi8>
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_fc_per_tensor_no_bias(%x: tensor<1x16xi8>) -> tensor<1x8xi8> {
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
  %y = linalg.matmul ins(%xf, %wt : tensor<1x16xf32>, tensor<16x8xf32>) outs(%init : tensor<1x8xf32>) -> tensor<1x8xf32>
  %e5 = tensor.empty() : tensor<1x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%y, %sy, %zy : tensor<1x8xf32>, f32, i64) outs(%e5 : tensor<1x8xi8>) -> tensor<1x8xi8>
  return %q : tensor<1x8xi8>
}

// -----

// Declined: a [K, N] weight used as it is, with no transpose. Its scales
// would index K, not the output column, so it keeps its float form.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>
#row2 = affine_map<(d0, d1) -> (d0)>

// CHECK-LABEL: func.func @qdq_fc_untransposed_weight_declined
// CHECK:       linalg.matmul
// CHECK:       iree_linalg_ext.quantize_affine
func.func @qdq_fc_untransposed_weight_declined(%x: tensor<1x16xi8>) -> tensor<1x8xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<4.000000e-03> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -70 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x16xi8>, f32, i64) outs(%e0 : tensor<1x16xf32>) -> tensor<1x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #row2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<16xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e3 = tensor.empty() : tensor<1x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x8xf32>) -> tensor<1x8xf32>
  %y = linalg.matmul ins(%xf, %wf : tensor<1x16xf32>, tensor<16x8xf32>) outs(%init : tensor<1x8xf32>) -> tensor<1x8xf32>
  %e5 = tensor.empty() : tensor<1x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%y, %sy, %zy : tensor<1x8xf32>, f32, i64) outs(%e5 : tensor<1x8xi8>) -> tensor<1x8xi8>
  return %q : tensor<1x8xi8>
}

// -----

// An ONNX `MatMul` projection of a QDQ transformer (BERT) with a symbolic
// sequence length, as the spec hands it over: the [K, N] weight with its
// per-channel scales on dimension 1 (the output column), broadcast to the
// unit batch, and the batch-matmul fold's reshapes around a rank-2 matmul,
// whose result also has a shape query. No transpose: the weight codes are
// the HWCF filter as they stand. The image's width is the sequence length,
// sized from the codes, and the result collapses back to [1, ?, N].

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// CHECK-LABEL: func.func @qdq_matmul_symbolic_rows_kn_weight
// CHECK-SAME:    %[[X:.+]]: tensor<1x?x16xi8>
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 4.000000e-03 : f32
// CHECK-DAG:   %[[CS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, 2.500000e-01, {{.*}}]> : tensor<8xf32>
// CHECK-DAG:   %[[WQ:.+]] = arith.constant dense<3> : tensor<16x8xi8>
// CHECK:       %[[ROWS:.+]] = tensor.dim %[[X]], %c1
// CHECK:       %[[IMAGE:.+]] = tensor.expand_shape %[[X]] {{\[}}[0, 1], [2], [3]] output_shape [1, 1, %[[ROWS]], 16] : tensor<1x?x16xi8> into tensor<1x1x?x16xi8>
// CHECK-NOT:   linalg.transpose
// CHECK:       %[[FILTER:.+]] = tensor.expand_shape %[[WQ]] {{\[}}[0, 1, 2], [3]] output_shape [1, 1, 16, 8] : tensor<16x8xi8> into tensor<1x1x16x8xi8>
// CHECK:       %[[EMPTY:.+]] = tensor.empty(%[[ROWS]]) : tensor<1x1x?x8xi32>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf {{.*}} ins(%[[IMAGE]], %[[FILTER]] : tensor<1x1x?x16xi8>, tensor<1x1x16x8xi8>) {{.*}} -> tensor<1x1x?x8xi32>
// CHECK:       %[[Q:.+]] = linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %[[CS]], %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x1x?x8xi32>, tensor<8xi32>, tensor<8xf32>, f32, i32, f32, f32)
// CHECK:       %[[OUT:.+]] = tensor.collapse_shape %[[Q]] {{\[}}[0, 1], [2], [3]] : tensor<1x1x?x8xi8> into tensor<1x?x8xi8>
// CHECK-NOT:   linalg.matmul
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK:       return %[[OUT]]
func.func @qdq_matmul_symbolic_rows_kn_weight(%x: tensor<1x?x16xi8>) -> tensor<1x?x8xi8> {
  %c1 = arith.constant 1 : index
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -70 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %m = tensor.dim %x, %c1 : tensor<1x?x16xi8>
  %e0 = tensor.empty(%m) : tensor<1x?x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x?x16xi8>, f32, i64) outs(%e0 : tensor<1x?x16xf32>) -> tensor<1x?x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty(%m) : tensor<1x?x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x?x8xf32>) -> tensor<1x?x8xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x?x16xf32> into tensor<?x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x?x8xf32> into tensor<?x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<?x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<?x8xf32>) -> tensor<?x8xf32>
  %c0 = arith.constant 0 : index
  %rows = tensor.dim %y, %c0 : tensor<?x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, %rows, 8] : tensor<?x8xf32> into tensor<1x?x8xf32>
  %e5 = tensor.empty(%m) : tensor<1x?x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %sy, %zy : tensor<1x?x8xf32>, f32, i64) outs(%e5 : tensor<1x?x8xi8>) -> tensor<1x?x8xi8>
  return %q : tensor<1x?x8xi8>
}

// -----

// BERT's attention-output projection on a symbolic model: the context is
// reshaped through `tensor.reshape`, whose extents are values, so K arrives
// as `?` and a `tensor.cast` restores the weight's static K before the
// matmul. The codes take the same cast, then the same rewrite.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// CHECK-LABEL: func.func @qdq_matmul_computed_depth_cast
// CHECK-SAME:    %[[X:.+]]: tensor<1x?x?xi8>
// CHECK:       %[[CODES:.+]] = tensor.cast %[[X]] : tensor<1x?x?xi8> to tensor<1x?x16xi8>
// CHECK:       %[[IMAGE:.+]] = tensor.expand_shape %[[CODES]] {{\[}}[0, 1], [2], [3]] output_shape [1, 1, %{{.+}}, 16] : tensor<1x?x16xi8> into tensor<1x1x?x16xi8>
// CHECK:       linalg.conv_2d_nhwc_hwcf {{.*}} ins(%[[IMAGE]], %{{.+}} : tensor<1x1x?x16xi8>, tensor<1x1x16x8xi8>) {{.*}} -> tensor<1x1x?x8xi32>
// CHECK-NOT:   iree_linalg_ext.quantize_affine
func.func @qdq_matmul_computed_depth_cast(%x: tensor<1x?x?xi8>) -> tensor<1x?x8xi8> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<4.000000e-03> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %sy = arith.constant 1.000000e+00 : f32
  %zx = arith.constant 5 : i64
  %zy = arith.constant -70 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %m = tensor.dim %x, %c1 : tensor<1x?x?xi8>
  %k = tensor.dim %x, %c2 : tensor<1x?x?xi8>
  %e0 = tensor.empty(%m, %k) : tensor<1x?x?xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x?x?xi8>, f32, i64) outs(%e0 : tensor<1x?x?xf32>) -> tensor<1x?x?xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty(%m) : tensor<1x?x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x?x8xf32>) -> tensor<1x?x8xf32>
  %xk = tensor.cast %xf : tensor<1x?x?xf32> to tensor<1x?x16xf32>
  %xc = tensor.collapse_shape %xk [[0, 1], [2]] : tensor<1x?x16xf32> into tensor<?x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x?x8xf32> into tensor<?x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<?x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<?x8xf32>) -> tensor<?x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, %m, 8] : tensor<?x8xf32> into tensor<1x?x8xf32>
  %e5 = tensor.empty(%m) : tensor<1x?x8xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %sy, %zy : tensor<1x?x8xf32>, f32, i64) outs(%e5 : tensor<1x?x8xi8>) -> tensor<1x?x8xi8>
  return %q : tensor<1x?x8xi8>
}

// -----

// The S8S8 convolution above with symbolic height and width (a model
// imported with `--dim height=LO:HI`): every tensor is sized from
// `tensor.dim`, which the rewrite skips as a shape query rather than counting
// as a second reader of the accumulator, and every tensor it builds is sized
// with values. Same integer convolution and requantization, on `?` extents.

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#scalar1 = affine_map<(d0) -> ()>

// CHECK-LABEL: func.func @qdq_conv_s8s8_symbolic
// CHECK:       %[[XT:.+]] = linalg.transpose ins(%{{.+}} : tensor<1x64x?x?xi8>)
// CHECK:       %[[INIT:.+]] = linalg.fill ins(%{{.+}} : i32) outs(%{{.+}} : tensor<1x?x?x32xi32>)
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      ins(%[[XT]], %{{.+}} : tensor<1x?x?x64xi8>, tensor<1x1x64x32xi8>)
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x?x?x32xi32>)
// CHECK:       %[[Q:.+]] = linalg.generic {{.*}}ins(%[[ACC]], {{.+}} : tensor<1x?x?x32xi32>,
// CHECK:       %[[OUT:.+]] = linalg.transpose ins(%[[Q]] : tensor<1x?x?x32xi8>)
// CHECK:       return %[[OUT]]
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK-NOT:   tensor<1x?x?x32xf32>
func.func @qdq_conv_s8s8_symbolic(%x: tensor<1x64x?x?xi8>) -> tensor<1x32x?x?xi8> {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %h = tensor.dim %x, %c2 : tensor<1x64x?x?xi8>
  %w = tensor.dim %x, %c3 : tensor<1x64x?x?xi8>
  %wq = arith.constant dense<3> : tensor<32x64x1x1xi8>
  %bq = arith.constant dense<1000> : tensor<32xi32>
  %sx = arith.constant 2.000000e-02 : f32
  %sw = arith.constant 4.000000e-03 : f32
  %sb = arith.constant 8.000000e-05 : f32
  %sy = arith.constant 5.000000e-02 : f32
  %zx = arith.constant -128 : i64
  %zy = arith.constant -128 : i64
  %e0 = tensor.empty(%h, %w) : tensor<1x64x?x?xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x64x?x?xi8>, f32, i64) outs(%e0 : tensor<1x64x?x?xf32>) -> tensor<1x64x?x?xf32>
  %e1 = tensor.empty() : tensor<32x64x1x1xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<32x64x1x1xi8>, f32) outs(%e1 : tensor<32x64x1x1xf32>) -> tensor<32x64x1x1xf32>
  %e2 = tensor.empty() : tensor<32xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #scalar1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<32xi32>, f32) outs(%e2 : tensor<32xf32>) -> tensor<32xf32>
  %e3 = tensor.empty(%h, %w) : tensor<1x32x?x?xf32>
  %bb = linalg.broadcast ins(%bf : tensor<32xf32>) outs(%e3 : tensor<1x32x?x?xf32>) dimensions = [0, 2, 3]
  %e4 = tensor.empty(%h, %w) : tensor<1x?x?x64xf32>
  %xt = linalg.transpose ins(%xf : tensor<1x64x?x?xf32>) outs(%e4 : tensor<1x?x?x64xf32>) permutation = [0, 2, 3, 1]
  %e5 = tensor.empty() : tensor<1x1x64x32xf32>
  %wt = linalg.transpose ins(%wf : tensor<32x64x1x1xf32>) outs(%e5 : tensor<1x1x64x32xf32>) permutation = [2, 3, 1, 0]
  %e6 = tensor.empty(%h, %w) : tensor<1x?x?x32xf32>
  %init = linalg.transpose ins(%bb : tensor<1x32x?x?xf32>) outs(%e6 : tensor<1x?x?x32xf32>) permutation = [0, 2, 3, 1]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%xt, %wt : tensor<1x?x?x64xf32>, tensor<1x1x64x32xf32>) outs(%init : tensor<1x?x?x32xf32>) -> tensor<1x?x?x32xf32>
  %c1 = arith.constant 1 : index
  %oh = tensor.dim %acc, %c1 : tensor<1x?x?x32xf32>
  %ow = tensor.dim %acc, %c2 : tensor<1x?x?x32xf32>
  %e7 = tensor.empty(%oh, %ow) : tensor<1x32x?x?xf32>
  %nchw = linalg.transpose ins(%acc : tensor<1x?x?x32xf32>) outs(%e7 : tensor<1x32x?x?xf32>) permutation = [0, 3, 1, 2]
  %e8 = tensor.empty(%oh, %ow) : tensor<1x32x?x?xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%nchw, %sy, %zy : tensor<1x32x?x?xf32>, f32, i64) outs(%e8 : tensor<1x32x?x?xi8>) -> tensor<1x32x?x?xi8>
  return %q : tensor<1x32x?x?xi8>
}

// -----

// A QDQ transformer's Q projection and head split (P14 lever 5): the
// projection's output Q/DQ round trip, the f32 bias added after it, the
// reshape to heads, the transpose and the 1/sqrt(sqrt(head_dim)) scale, then
// the quantization the attention reads. The fold drops the round trip, puts
// the bias on the accumulator's grid (round(b / (sx * sw[n])), a DQ'd i32 the
// matmul rewrite then folds into its bias), and quantizes once at s2 / c =
// 0.25 / 0.5. The head split is left as an i8 expand and transpose.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>

// CHECK-LABEL: func.func @qdq_projection_head_split
// CHECK-SAME:    %[[X:.+]]: tensor<1x4x16xi8>
//   max_c(sx * sw[c] / (s2 / c)) = 0.25 * 0.016 / 0.5
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 8.000000e-03 : f32
//   b / (sx * sw[n]), rounded half to even (62.5 -> 62).
// CHECK-DAG:   arith.constant dense<[10, -10, 1, 1, 0, 500, -167, 62]> : tensor<8xi32>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x1x4x8xi32>
// CHECK:       %[[Q:.+]] = linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %{{.+}}, %[[SCALE]], %{{.+}}, %{{.+}}, %{{.+}} : tensor<1x1x4x8xi32>, tensor<8xi32>, tensor<8xf32>, f32, i32, f32, f32)
// CHECK:       %[[ROWS:.+]] = tensor.collapse_shape %[[Q]] {{\[}}[0, 1], [2], [3]] : tensor<1x1x4x8xi8> into tensor<1x4x8xi8>
// CHECK:       %[[HEADS:.+]] = tensor.expand_shape %[[ROWS]] {{\[}}[0], [1], [2, 3]] output_shape [1, 4, 2, 4] : tensor<1x4x8xi8> into tensor<1x4x2x4xi8>
// CHECK:       %[[SPLIT:.+]] = linalg.transpose ins(%[[HEADS]] : tensor<1x4x2x4xi8>) outs(%{{.+}} : tensor<1x2x4x4xi8>) permutation = [0, 2, 1, 3]
// CHECK-NOT:   linalg.matmul
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK-NOT:   linalg.elementwise
// CHECK:       return %[[SPLIT]]
func.func @qdq_projection_head_split(%x: tensor<1x4x16xi8>) -> tensor<1x2x4x4xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bias = arith.constant dense<[1.000000e-02, -2.000000e-02, 3.000000e-03, 4.500000e-03, 0.000000e+00, 1.000000e+00, -5.000000e-01, 2.500000e-01]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 2.500000e-01 : f32
  %c = arith.constant dense<5.000000e-01> : tensor<f32>
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant 3 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<4x8xf32>) -> tensor<4x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e5 = tensor.empty() : tensor<1x4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x8xi8>, f32, i64) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %h = tensor.expand_shape %a [[0], [1], [2, 3]] output_shape [1, 4, 2, 4] : tensor<1x4x8xf32> into tensor<1x4x2x4xf32>
  %e6 = tensor.empty() : tensor<1x2x4x4xf32>
  %t = linalg.transpose ins(%h : tensor<1x4x2x4xf32>) outs(%e6 : tensor<1x2x4x4xf32>) permutation = [0, 2, 1, 3]
  %m = linalg.elementwise <mul> indexing_maps = [#map4, #scalar4, #map4] ins(%t, %c : tensor<1x2x4x4xf32>, tensor<f32>) outs(%e6 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %e7 = tensor.empty() : tensor<1x2x4x4xi8>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%m, %s2, %z2 : tensor<1x2x4x4xf32>, f32, i64) outs(%e7 : tensor<1x2x4x4xi8>) -> tensor<1x2x4x4xi8>
  return %q2 : tensor<1x2x4x4xi8>
}

// -----

// The V projection of a symbolic-length import: the heads split through a
// `tensor.reshape` to run-time extents, and no scale before the quantization.
// The reshape is rebuilt on the i8 codes with the same shape operand, and
// the output scale is s2 itself.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>

// CHECK-LABEL: func.func @qdq_projection_reshape_heads
// CHECK-SAME:    %[[X:.+]]: tensor<1x4x16xi8>, %[[SHAPE:.+]]: tensor<4xi64>
//   max_c(sx * sw[c] / s2) = 0.25 * 0.016 / 0.25
// CHECK-DAG:   %[[SCALE:.+]] = arith.constant 1.600000e-02 : f32
// CHECK:       linalg.conv_2d_nhwc_hwcf
// CHECK:       %[[Q:.+]] = linalg.generic {{.*}}ins(%{{.+}}, %{{.+}}, %{{.+}}, %[[SCALE]],
// CHECK:       %[[ROWS:.+]] = tensor.collapse_shape %[[Q]]
// CHECK:       %[[HEADS:.+]] = tensor.reshape %[[ROWS]](%[[SHAPE]]) : (tensor<1x4x8xi8>, tensor<4xi64>) -> tensor<1x?x?x4xi8>
// CHECK:       %[[SPLIT:.+]] = linalg.transpose ins(%[[HEADS]] : tensor<1x?x?x4xi8>)
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK:       return %[[SPLIT]]
func.func @qdq_projection_reshape_heads(%x: tensor<1x4x16xi8>, %shape: tensor<4xi64>) -> tensor<1x?x?x4xi8> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bias = arith.constant dense<[1.000000e-02, -2.000000e-02, 3.000000e-03, 4.500000e-03, 0.000000e+00, 1.000000e+00, -5.000000e-01, 2.500000e-01]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 2.500000e-01 : f32
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant 3 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<4x8xf32>) -> tensor<4x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e5 = tensor.empty() : tensor<1x4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x8xi8>, f32, i64) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %h = tensor.reshape %a(%shape) : (tensor<1x4x8xf32>, tensor<4xi64>) -> tensor<1x?x?x4xf32>
  %d1h = tensor.dim %h, %c1 : tensor<1x?x?x4xf32>
  %d2h = tensor.dim %h, %c2 : tensor<1x?x?x4xf32>
  %e6 = tensor.empty(%d2h, %d1h) : tensor<1x?x?x4xf32>
  %t = linalg.transpose ins(%h : tensor<1x?x?x4xf32>) outs(%e6 : tensor<1x?x?x4xf32>) permutation = [0, 2, 1, 3]
  %e7 = tensor.empty(%d2h, %d1h) : tensor<1x?x?x4xi8>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%t, %s2, %z2 : tensor<1x?x?x4xf32>, f32, i64) outs(%e7 : tensor<1x?x?x4xi8>) -> tensor<1x?x?x4xi8>
  return %q2 : tensor<1x?x?x4xi8>
}

// -----

// The same chain in a build without the NPU (`rocket.no_npu`, `--cpu` /
// `--no-offload`): the fold stands down, since on the CPU the int8
// transpose would fuse into the projection's dispatch and cost it the
// data-tiled ukernel. The projection's own round trip is still fused.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>

// CHECK-LABEL: func.func @qdq_projection_head_split_no_npu
// CHECK:       linalg.conv_2d_nhwc_hwcf
// CHECK:       iree_linalg_ext.dequantize_affine
// CHECK:       linalg.elementwise <add>
// CHECK:       linalg.transpose {{.*}} : tensor<1x4x2x4xf32>)
// CHECK:       linalg.elementwise <mul>
// CHECK:       iree_linalg_ext.quantize_affine
module attributes {rocket.no_npu} {
func.func @qdq_projection_head_split_no_npu(%x: tensor<1x4x16xi8>) -> tensor<1x2x4x4xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bias = arith.constant dense<[1.000000e-02, -2.000000e-02, 3.000000e-03, 4.500000e-03, 0.000000e+00, 1.000000e+00, -5.000000e-01, 2.500000e-01]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 2.500000e-01 : f32
  %c = arith.constant dense<5.000000e-01> : tensor<f32>
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant 3 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<4x8xf32>) -> tensor<4x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e5 = tensor.empty() : tensor<1x4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x8xi8>, f32, i64) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %h = tensor.expand_shape %a [[0], [1], [2, 3]] output_shape [1, 4, 2, 4] : tensor<1x4x8xf32> into tensor<1x4x2x4xf32>
  %e6 = tensor.empty() : tensor<1x2x4x4xf32>
  %t = linalg.transpose ins(%h : tensor<1x4x2x4xf32>) outs(%e6 : tensor<1x2x4x4xf32>) permutation = [0, 2, 1, 3]
  %m = linalg.elementwise <mul> indexing_maps = [#map4, #scalar4, #map4] ins(%t, %c : tensor<1x2x4x4xf32>, tensor<f32>) outs(%e6 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %e7 = tensor.empty() : tensor<1x2x4x4xi8>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%m, %s2, %z2 : tensor<1x2x4x4xf32>, f32, i64) outs(%e7 : tensor<1x2x4x4xi8>) -> tensor<1x2x4x4xi8>
  return %q2 : tensor<1x2x4x4xi8>
}
}

// -----

// A head dimension that is a whole number of 8-byte words, with the
// innermost dimension kept in place (Q and V): the i8 head split is moved as
// i64 words, between two `iree_tensor_ext.bitcast`s, since IREE's CPU codegen
// moves an i8 transpose a byte at a time.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>

// CHECK-LABEL: func.func @qdq_projection_head_split_words
// CHECK:       %[[HEADS:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0], [1], [2, 3]] output_shape [1, 4, 2, 8] : tensor<1x4x16xi8> into tensor<1x4x2x8xi8>
// CHECK:       %[[WORDS:.+]] = iree_tensor_ext.bitcast %[[HEADS]] : tensor<1x4x2x8xi8> -> tensor<1x4x2x1xi64>
// CHECK:       %[[MOVED:.+]] = linalg.transpose ins(%[[WORDS]] : tensor<1x4x2x1xi64>) outs(%{{.+}} : tensor<1x2x4x1xi64>) permutation = [0, 2, 1, 3]
// CHECK:       %[[SPLIT:.+]] = iree_tensor_ext.bitcast %[[MOVED]] : tensor<1x2x4x1xi64> -> tensor<1x2x4x8xi8>
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK:       return %[[SPLIT]]
func.func @qdq_projection_head_split_words(%x: tensor<1x4x16xi8>) -> tensor<1x2x4x8xi8> {
  %wq = arith.constant dense<3> : tensor<16x16xi8>
  %sw = arith.constant dense<4.000000e-03> : tensor<16xf32>
  %bias = arith.constant dense<1.000000e-02> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 2.500000e-01 : f32
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant 3 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x16xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x16xi8>, tensor<16xf32>) outs(%e1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e2 = tensor.empty() : tensor<1x16x16xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x16xf32>) outs(%e2 : tensor<1x16x16xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x16xf32> into tensor<16x16xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x16xf32>) outs(%ic : tensor<4x16xf32>) -> tensor<4x16xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 16] : tensor<4x16xf32> into tensor<1x4x16xf32>
  %e5 = tensor.empty() : tensor<1x4x16xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x16xf32>, f32, i64) outs(%e5 : tensor<1x4x16xi8>) -> tensor<1x4x16xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x16xi8>, f32, i64) outs(%e3 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<16xf32>, tensor<1x4x16xf32>) outs(%e3 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %h = tensor.expand_shape %a [[0], [1], [2, 3]] output_shape [1, 4, 2, 8] : tensor<1x4x16xf32> into tensor<1x4x2x8xf32>
  %e6 = tensor.empty() : tensor<1x2x4x8xf32>
  %t = linalg.transpose ins(%h : tensor<1x4x2x8xf32>) outs(%e6 : tensor<1x2x4x8xf32>) permutation = [0, 2, 1, 3]
  %e7 = tensor.empty() : tensor<1x2x4x8xi8>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%t, %s2, %z2 : tensor<1x2x4x8xf32>, f32, i64) outs(%e7 : tensor<1x2x4x8xi8>) -> tensor<1x2x4x8xi8>
  return %q2 : tensor<1x2x4x8xi8>
}

// -----

// The same, with the innermost dimension moved (K, transposed for Q.K^T): a
// real byte transpose, which stays i8.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>

// CHECK-LABEL: func.func @qdq_projection_head_split_bytes
// CHECK-NOT:   iree_tensor_ext.bitcast
// CHECK:       %[[SPLIT:.+]] = linalg.transpose ins(%{{.+}} : tensor<1x4x2x8xi8>) outs(%{{.+}} : tensor<1x2x8x4xi8>) permutation = [0, 2, 3, 1]
// CHECK:       return %[[SPLIT]]
func.func @qdq_projection_head_split_bytes(%x: tensor<1x4x16xi8>) -> tensor<1x2x8x4xi8> {
  %wq = arith.constant dense<3> : tensor<16x16xi8>
  %sw = arith.constant dense<4.000000e-03> : tensor<16xf32>
  %bias = arith.constant dense<1.000000e-02> : tensor<16xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 2.500000e-01 : f32
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant 3 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x16xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x16xi8>, tensor<16xf32>) outs(%e1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e2 = tensor.empty() : tensor<1x16x16xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x16xf32>) outs(%e2 : tensor<1x16x16xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x16xf32> into tensor<16x16xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x16xf32>) outs(%ic : tensor<4x16xf32>) -> tensor<4x16xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 16] : tensor<4x16xf32> into tensor<1x4x16xf32>
  %e5 = tensor.empty() : tensor<1x4x16xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x16xf32>, f32, i64) outs(%e5 : tensor<1x4x16xi8>) -> tensor<1x4x16xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x16xi8>, f32, i64) outs(%e3 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<16xf32>, tensor<1x4x16xf32>) outs(%e3 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %h = tensor.expand_shape %a [[0], [1], [2, 3]] output_shape [1, 4, 2, 8] : tensor<1x4x16xf32> into tensor<1x4x2x8xf32>
  %e6 = tensor.empty() : tensor<1x2x8x4xf32>
  %t = linalg.transpose ins(%h : tensor<1x4x2x8xf32>) outs(%e6 : tensor<1x2x8x4xf32>) permutation = [0, 2, 3, 1]
  %e7 = tensor.empty() : tensor<1x2x8x4xi8>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map4, #scalar4, #scalar4, #map4], quant_min = -128, quant_max = 127>
      ins(%t, %s2, %z2 : tensor<1x2x8x4xf32>, f32, i64) outs(%e7 : tensor<1x2x8x4xi8>) -> tensor<1x2x8x4xi8>
  return %q2 : tensor<1x2x8x4xi8>
}

// -----

// A QDQ transformer's FFN up and the GELU after it (P14 lever 2b): the
// projection's Q/DQ round trip, the f32 bias, the exported GELU's five ops,
// the quantization FFN down reads. The fold drops the round trip and puts
// the bias on the accumulator's grid as lever 5 does; the matmul rewrite
// then emits the requantization with GELU between the scale and the
// rounding: unit = sx * max sw = 0.25 * 0.016, the factors sw / max sw, and
// the GELU output's own scale 1/32.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>

// CHECK-LABEL: func.func @qdq_ffn_up_gelu
// CHECK-DAG:   %[[UNIT:.+]] = arith.constant 4.000000e-03 : f32
// CHECK-DAG:   %[[ROOT2:.+]] = arith.constant 1.41421354 : f32
// CHECK-DAG:   %[[S2:.+]] = arith.constant 3.125000e-02 : f32
// CHECK-DAG:   %[[ZP:.+]] = arith.constant -123 : i32
// CHECK-DAG:   %[[FACTORS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, 2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00]> : tensor<8xf32>
// CHECK-DAG:   arith.constant dense<[10, -10, 1, 1, 0, 500, -167, 62]> : tensor<8xi32>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x1x4x8xi32>
// CHECK:       %[[Q:.+]] = linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %[[FACTORS]], %[[UNIT]], %[[ROOT2]], %{{.+}}, %{{.+}}, %[[S2]], %[[ZP]], %{{.+}}, %{{.+}} : tensor<1x1x4x8xi32>, tensor<8xi32>, tensor<8xf32>, f32, f32, f32, f32, f32, i32, f32, f32)
// CHECK:         arith.mulf
// CHECK:         arith.mulf
// CHECK:         arith.divf
// CHECK:         math.erf
// CHECK:         math.roundeven
// CHECK:       %[[ROWS:.+]] = tensor.collapse_shape %[[Q]] {{\[}}[0, 1], [2], [3]] : tensor<1x1x4x8xi8> into tensor<1x4x8xi8>
// CHECK-NOT:   linalg.matmul
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK-NOT:   linalg.elementwise
// CHECK:       return %[[ROWS]]
func.func @qdq_ffn_up_gelu(%x: tensor<1x4x16xi8>) -> tensor<1x4x8xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bias = arith.constant dense<[1.000000e-02, -2.000000e-02, 3.000000e-03, 4.500000e-03, 0.000000e+00, 1.000000e+00, -5.000000e-01, 2.500000e-01]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 3.125000e-02 : f32
  %root2 = arith.constant dense<1.41421354> : tensor<f32>
  %one = arith.constant dense<1.000000e+00> : tensor<f32>
  %half = arith.constant dense<5.000000e-01> : tensor<f32>
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant -123 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<4x8xf32>) -> tensor<4x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e5 = tensor.empty() : tensor<1x4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x8xi8>, f32, i64) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %t = linalg.elementwise <div> indexing_maps = [#map3, #scalar3, #map3] ins(%a, %root2 : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %e = linalg.elementwise <erf> ins(%t : tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %p = linalg.elementwise <add> indexing_maps = [#map3, #scalar3, #map3] ins(%e, %one : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %m = linalg.elementwise <mul> ins(%a, %p : tensor<1x4x8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %g = linalg.elementwise <mul> indexing_maps = [#map3, #scalar3, #map3] ins(%m, %half : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%g, %s2, %z2 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  return %q2 : tensor<1x4x8xi8>
}

// -----

// The same chain without the NPU (`rocket.no_npu`): the fold stands down and
// the GELU keeps the round trip's codes, which lever 2's
// `rocket-tabulate-int8-elementwise` turns into a table. The projection's
// own round trip is still fused.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#bias3 = affine_map<(d0, d1, d2) -> (d2)>

// CHECK-LABEL: func.func @qdq_ffn_up_gelu_no_npu
// CHECK:       linalg.conv_2d_nhwc_hwcf
// CHECK:       iree_linalg_ext.dequantize_affine
// CHECK:       linalg.elementwise <add>
// CHECK:       linalg.elementwise <div>
// CHECK:       linalg.elementwise <erf>
// CHECK:       iree_linalg_ext.quantize_affine
// CHECK-NOT:   math.erf
module attributes {rocket.no_npu} {
func.func @qdq_ffn_up_gelu_no_npu(%x: tensor<1x4x16xi8>) -> tensor<1x4x8xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bias = arith.constant dense<[1.000000e-02, -2.000000e-02, 3.000000e-03, 4.500000e-03, 0.000000e+00, 1.000000e+00, -5.000000e-01, 2.500000e-01]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 3.125000e-02 : f32
  %root2 = arith.constant dense<1.41421354> : tensor<f32>
  %one = arith.constant dense<1.000000e+00> : tensor<f32>
  %half = arith.constant dense<5.000000e-01> : tensor<f32>
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant -123 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1x4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<1x4x16xi8>, f32, i64) outs(%e0 : tensor<1x4x16xf32>) -> tensor<1x4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %e2 = tensor.empty() : tensor<1x16x8xf32>
  %wb = linalg.broadcast ins(%wf : tensor<16x8xf32>) outs(%e2 : tensor<1x16x8xf32>) dimensions = [0]
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %xc = tensor.collapse_shape %xf [[0, 1], [2]] : tensor<1x4x16xf32> into tensor<4x16xf32>
  %wc = tensor.collapse_shape %wb [[0, 1], [2]] : tensor<1x16x8xf32> into tensor<16x8xf32>
  %ic = tensor.collapse_shape %init [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %y = linalg.matmul ins(%xc, %wc : tensor<4x16xf32>, tensor<16x8xf32>) outs(%ic : tensor<4x8xf32>) -> tensor<4x8xf32>
  %ye = tensor.expand_shape %y [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e5 = tensor.empty() : tensor<1x4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%ye, %s1, %z1 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<1x4x8xi8>, f32, i64) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %a = linalg.elementwise <add> indexing_maps = [#bias3, #map3, #map3] ins(%bias, %d1 : tensor<8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %t = linalg.elementwise <div> indexing_maps = [#map3, #scalar3, #map3] ins(%a, %root2 : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %e = linalg.elementwise <erf> ins(%t : tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %p = linalg.elementwise <add> indexing_maps = [#map3, #scalar3, #map3] ins(%e, %one : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %m = linalg.elementwise <mul> ins(%a, %p : tensor<1x4x8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %g = linalg.elementwise <mul> indexing_maps = [#map3, #scalar3, #map3] ins(%m, %half : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map3, #scalar3, #scalar3, #map3], quant_min = -128, quant_max = 127>
      ins(%g, %s2, %z2 : tensor<1x4x8xf32>, f32, i64) outs(%e5 : tensor<1x4x8xi8>) -> tensor<1x4x8xi8>
  return %q2 : tensor<1x4x8xi8>
}
}

// -----

// The same FFN up as @qdq_ffn_up_gelu in the other spelling a BERT export
// arrives in: ONNX Runtime's `MatMulAddFusion` writes it as `Reshape -> Gemm
// -> Reshape` (tools/export_onnx.py bert_base), so `quantize_static` gives the
// Gemm an int32 bias already on the accumulator's grid sx * sw[n] (here the
// codes the fold computes for @qdq_ffn_up_gelu), the round trip comes after
// the bias, and the GELU runs between an expand_shape and a collapse_shape.
// `FoldGemmGeluEpilogue` rebuilds the GELU at rank 2 on the sum; the matmul
// rewrite then emits the same requantization as for the MatMul spelling:
// unit 0.004, factors sw / max sw, the GELU output's scale 1/32.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#scalar2 = affine_map<(d0, d1) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// CHECK-LABEL: func.func @qdq_ffn_up_gelu_gemm
// CHECK-DAG:   %[[UNIT:.+]] = arith.constant 4.000000e-03 : f32
// CHECK-DAG:   %[[ROOT2:.+]] = arith.constant 1.41421354 : f32
// CHECK-DAG:   %[[S2:.+]] = arith.constant 3.125000e-02 : f32
// CHECK-DAG:   %[[ZP:.+]] = arith.constant -123 : i32
// CHECK-DAG:   %[[FACTORS:.+]] = arith.constant dense<[2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00, 2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00]> : tensor<8xf32>
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf {{.*}} -> tensor<1x1x4x8xi32>
// CHECK:       linalg.generic {{.*}}ins(%[[ACC]], %{{.+}}, %[[FACTORS]], %[[UNIT]], %[[ROOT2]], %{{.+}}, %{{.+}}, %[[S2]], %[[ZP]], %{{.+}}, %{{.+}} : tensor<1x1x4x8xi32>, tensor<8xi32>, tensor<8xf32>, f32, f32, f32, f32, f32, i32, f32, f32)
// CHECK:         math.erf
// CHECK:         math.roundeven
// CHECK-NOT:   linalg.matmul
// CHECK-NOT:   iree_linalg_ext.quantize_affine
// CHECK-NOT:   linalg.elementwise
// CHECK:       return
func.func @qdq_ffn_up_gelu_gemm(%x: tensor<4x16xi8>) -> tensor<4x8xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bq = arith.constant dense<[10, -10, 1, 1, 0, 500, -167, 62]> : tensor<8xi32>
  %sb = arith.constant dense<[1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 3.125000e-02 : f32
  %root2 = arith.constant dense<1.41421354> : tensor<f32>
  %one = arith.constant dense<1.000000e+00> : tensor<f32>
  %half = arith.constant dense<5.000000e-01> : tensor<f32>
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant -123 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<4x16xi8>, f32, i64) outs(%e0 : tensor<4x16xf32>) -> tensor<4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %eb = tensor.empty() : tensor<8xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<8xi32>, tensor<8xf32>) outs(%eb : tensor<8xf32>) -> tensor<8xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %y = linalg.matmul ins(%xf, %wf : tensor<4x16xf32>, tensor<16x8xf32>) outs(%init : tensor<4x8xf32>) -> tensor<4x8xf32>
  %s = linalg.elementwise <add> indexing_maps = [#map2, #col2, #map2] ins(%y, %bf : tensor<4x8xf32>, tensor<8xf32>) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %e5 = tensor.empty() : tensor<4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%s, %s1, %z1 : tensor<4x8xf32>, f32, i64) outs(%e5 : tensor<4x8xi8>) -> tensor<4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<4x8xi8>, f32, i64) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %a = tensor.expand_shape %d1 [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %t = linalg.elementwise <div> indexing_maps = [#map3, #scalar3, #map3] ins(%a, %root2 : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %e = linalg.elementwise <erf> ins(%t : tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %p = linalg.elementwise <add> indexing_maps = [#map3, #scalar3, #map3] ins(%e, %one : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %m = linalg.elementwise <mul> ins(%a, %p : tensor<1x4x8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %g = linalg.elementwise <mul> indexing_maps = [#map3, #scalar3, #map3] ins(%m, %half : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %gc = tensor.collapse_shape %g [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%gc, %s2, %z2 : tensor<4x8xf32>, f32, i64) outs(%e5 : tensor<4x8xi8>) -> tensor<4x8xi8>
  return %q2 : tensor<4x8xi8>
}

// -----

// The Gemm spelling without the NPU (`rocket.no_npu`): the fold stands down,
// the round trip and the rank-3 GELU stay for lever 2's table.

#map2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
#scalar2 = affine_map<(d0, d1) -> ()>
#map1 = affine_map<(d0) -> (d0)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// CHECK-LABEL: func.func @qdq_ffn_up_gelu_gemm_no_npu
// CHECK:       tensor.expand_shape
// CHECK:       linalg.elementwise <erf> ins(%{{.+}} : tensor<1x4x8xf32>)
// CHECK:       tensor.collapse_shape
// CHECK:       iree_linalg_ext.quantize_affine
// CHECK-NOT:   math.erf
module attributes {rocket.no_npu} {
func.func @qdq_ffn_up_gelu_gemm_no_npu(%x: tensor<4x16xi8>) -> tensor<4x8xi8> {
  %wq = arith.constant dense<3> : tensor<16x8xi8>
  %sw = arith.constant dense<[4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02, 4.000000e-03, 8.000000e-03, 1.200000e-02, 1.600000e-02]> : tensor<8xf32>
  %bq = arith.constant dense<[10, -10, 1, 1, 0, 500, -167, 62]> : tensor<8xi32>
  %sb = arith.constant dense<[1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03, 1.000000e-03, 2.000000e-03, 3.000000e-03, 4.000000e-03]> : tensor<8xf32>
  %sx = arith.constant 2.500000e-01 : f32
  %s1 = arith.constant 1.250000e-01 : f32
  %s2 = arith.constant 3.125000e-02 : f32
  %root2 = arith.constant dense<1.41421354> : tensor<f32>
  %one = arith.constant dense<1.000000e+00> : tensor<f32>
  %half = arith.constant dense<5.000000e-01> : tensor<f32>
  %zx = arith.constant -128 : i64
  %z1 = arith.constant 4 : i64
  %z2 = arith.constant -123 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<4x16xf32>
  %xf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%x, %sx, %zx : tensor<4x16xi8>, f32, i64) outs(%e0 : tensor<4x16xf32>) -> tensor<4x16xf32>
  %e1 = tensor.empty() : tensor<16x8xf32>
  %wf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #col2, #map2], quant_min = -128, quant_max = 127>
      ins(%wq, %sw : tensor<16x8xi8>, tensor<8xf32>) outs(%e1 : tensor<16x8xf32>) -> tensor<16x8xf32>
  %eb = tensor.empty() : tensor<8xf32>
  %bf = iree_linalg_ext.dequantize_affine <indexing_maps = [#map1, #map1, #map1], quant_min = -2147483648, quant_max = 2147483647>
      ins(%bq, %sb : tensor<8xi32>, tensor<8xf32>) outs(%eb : tensor<8xf32>) -> tensor<8xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %y = linalg.matmul ins(%xf, %wf : tensor<4x16xf32>, tensor<16x8xf32>) outs(%init : tensor<4x8xf32>) -> tensor<4x8xf32>
  %s = linalg.elementwise <add> indexing_maps = [#map2, #col2, #map2] ins(%y, %bf : tensor<4x8xf32>, tensor<8xf32>) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %e5 = tensor.empty() : tensor<4x8xi8>
  %q1 = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%s, %s1, %z1 : tensor<4x8xf32>, f32, i64) outs(%e5 : tensor<4x8xi8>) -> tensor<4x8xi8>
  %d1 = iree_linalg_ext.dequantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%q1, %s1, %z1 : tensor<4x8xi8>, f32, i64) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %a = tensor.expand_shape %d1 [[0, 1], [2]] output_shape [1, 4, 8] : tensor<4x8xf32> into tensor<1x4x8xf32>
  %e3 = tensor.empty() : tensor<1x4x8xf32>
  %t = linalg.elementwise <div> indexing_maps = [#map3, #scalar3, #map3] ins(%a, %root2 : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %e = linalg.elementwise <erf> ins(%t : tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %p = linalg.elementwise <add> indexing_maps = [#map3, #scalar3, #map3] ins(%e, %one : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %m = linalg.elementwise <mul> ins(%a, %p : tensor<1x4x8xf32>, tensor<1x4x8xf32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %g = linalg.elementwise <mul> indexing_maps = [#map3, #scalar3, #map3] ins(%m, %half : tensor<1x4x8xf32>, tensor<f32>) outs(%e3 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %gc = tensor.collapse_shape %g [[0, 1], [2]] : tensor<1x4x8xf32> into tensor<4x8xf32>
  %q2 = iree_linalg_ext.quantize_affine <indexing_maps = [#map2, #scalar2, #scalar2, #map2], quant_min = -128, quant_max = 127>
      ins(%gc, %s2, %z2 : tensor<4x8xf32>, f32, i64) outs(%e5 : tensor<4x8xi8>) -> tensor<4x8xi8>
  return %q2 : tensor<4x8xi8>
}
}
