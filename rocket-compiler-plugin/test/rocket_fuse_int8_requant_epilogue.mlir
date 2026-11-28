// RUN: iree-opt --pass-pipeline="builtin.module(func.func(rocket-fuse-int8-requant-epilogue))" %s | FileCheck %s

// The five-op requantization epilogue an ONNX QLinearConv arrives as, after
// iree-global-opt-quantized-conv-to-conv and the channels-last conversion.
// This is copied from mobilenetv2.static-int8.onnx rather than invented: the
// bias is the convolution's init, the zero-point correction reduces the
// convolution's own filter, the layout transpose sits on the i32 tensor, and
// the narrowing clamps to the ui8 range and uses arith.fptoui.

// CHECK-LABEL: func.func @qlinearconv_epilogue
//   The convolution keeps its operands and loses its bias to a zero init.
// CHECK:       %[[INIT:.+]] = linalg.fill ins(%{{.+}} : i32) outs(%{{.+}} : tensor<1x4x4x144xi32>)
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x4x4x144xi32>)
//   The zero-point correction is now a rank-1 expression over the bias and
//   the filter reduction, which constant evaluation folds to a literal.
// CHECK:       %[[BIAS:.+]] = linalg.generic {{.*}}iterator_types = ["parallel"]{{.*}}outs(%{{.+}} : tensor<144xi32>)
//   One elementwise generic, with the scale, zero point and clamp bounds as
//   operands rather than body constants -- the form the requantized matcher
//   is written against.
// CHECK:       linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %[[BIAS]]
// CHECK:         arith.addi
// CHECK:         arith.sitofp
// CHECK:         arith.mulf
// CHECK:         math.roundeven
// CHECK:         arith.addf
// CHECK:         arith.maximumf
// CHECK:         arith.minimumf
// CHECK:         arith.fptosi
//   The signed-to-unsigned shift the DPU's output range needs, then the
//   layout transpose -- now moving i8 rather than i32.
// CHECK:       linalg.generic
// CHECK:         arith.addi %{{.+}}, %c-128_i8
// CHECK:       linalg.transpose
// CHECK-SAME:      permutation = [0, 3, 1, 2]
//   Nothing of the original epilogue survives.
// CHECK-NOT:   arith.fptoui
func.func @qlinearconv_epilogue(
    %input: tensor<1x4x4x24xi8>,
    %filter: tensor<1x1x24x144xi8>,
    %bias: tensor<144xi32>) -> tensor<1x144x4x4xi8> {
  %c0_i32 = arith.constant 0 : i32
  %c-2_i32 = arith.constant -2 : i32
  %acc_scale = arith.constant 1.500000e-03 : f32
  %out_scale = arith.constant 2.500000e-02 : f32
  %out_zp = arith.constant 1.220000e+02 : f32
  %lo = arith.constant 0.000000e+00 : f32
  %hi = arith.constant 2.550000e+02 : f32

  // sum_k(w), reduced from this convolution's own filter.
  %sum_empty = tensor.empty() : tensor<144xi32>
  %sum_init = linalg.fill ins(%c0_i32 : i32) outs(%sum_empty : tensor<144xi32>) -> tensor<144xi32>
  %sum = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d1, d2, d3, d0)>,
                       affine_map<(d0, d1, d2, d3) -> (d0)>],
      iterator_types = ["parallel", "reduction", "reduction", "reduction"]}
      ins(%filter : tensor<1x1x24x144xi8>) outs(%sum_init : tensor<144xi32>) {
    ^bb0(%in: i8, %out: i32):
      %e = arith.extsi %in : i8 to i32
      %a = arith.addi %e, %out : i32
      linalg.yield %a : i32
  } -> tensor<144xi32>

  // The bias arrives as the convolution's accumulator init.
  %acc_empty = tensor.empty() : tensor<1x4x4x144xi32>
  %bias_bcast = linalg.broadcast ins(%bias : tensor<144xi32>)
      outs(%acc_empty : tensor<1x4x4x144xi32>) dimensions = [0, 1, 2]
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x4x4x24xi8>, tensor<1x1x24x144xi8>)
      outs(%bias_bcast : tensor<1x4x4x144xi32>) -> tensor<1x4x4x144xi32>

  // acc - sum_k(w) * x_zp
  %corr_empty = tensor.empty() : tensor<1x4x4x144xi32>
  %sum_bcast_empty = tensor.empty() : tensor<1x4x4x144xi32>
  %sum_bcast = linalg.broadcast ins(%sum : tensor<144xi32>)
      outs(%sum_bcast_empty : tensor<1x4x4x144xi32>) dimensions = [0, 1, 2]
  %corr = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %sum_bcast : tensor<1x4x4x144xi32>, tensor<1x4x4x144xi32>)
      outs(%corr_empty : tensor<1x4x4x144xi32>) {
    ^bb0(%in: i32, %in_sum: i32, %out: i32):
      %m = arith.muli %in_sum, %c-2_i32 : i32
      %s = arith.subi %in, %m : i32
      linalg.yield %s : i32
  } -> tensor<1x4x4x144xi32>

  // NHWC -> NCHW, on the i32 tensor.
  %t_empty = tensor.empty() : tensor<1x144x4x4xi32>
  %transposed = linalg.transpose ins(%corr : tensor<1x4x4x144xi32>)
      outs(%t_empty : tensor<1x144x4x4xi32>) permutation = [0, 3, 1, 2]

  // sitofp, multiply by x_scale * w_scale.
  %real_empty = tensor.empty() : tensor<1x144x4x4xf32>
  %real = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%transposed : tensor<1x144x4x4xi32>) outs(%real_empty : tensor<1x144x4x4xf32>) {
    ^bb0(%in: i32, %out: f32):
      %f = arith.sitofp %in : i32 to f32
      %m = arith.mulf %f, %acc_scale : f32
      linalg.yield %m : f32
  } -> tensor<1x144x4x4xf32>

  // Divide by y_scale, round, offset, clamp to the ui8 range, narrow.
  %out_empty = tensor.empty() : tensor<1x144x4x4xi8>
  %quantized = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%real : tensor<1x144x4x4xf32>) outs(%out_empty : tensor<1x144x4x4xi8>) {
    ^bb0(%in: f32, %out: i8):
      %d = arith.divf %in, %out_scale : f32
      %r = math.roundeven %d : f32
      %z = arith.addf %r, %out_zp : f32
      %l = arith.maximumf %z, %lo : f32
      %c = arith.minimumf %l, %hi : f32
      %n = arith.fptoui %c : f32 to i8
      linalg.yield %n : i8
  } -> tensor<1x144x4x4xi8>

  return %quantized : tensor<1x144x4x4xi8>
}

// A convolution whose accumulator has a second reader cannot be absorbed --
// the rewrite deletes the epilogue, and the other reader would lose its
// operand. Declined, and the original chain is left standing.

// CHECK-LABEL: func.func @accumulator_has_two_readers
// CHECK:       linalg.conv_2d_nhwc_hwcf
// CHECK:       arith.fptoui
func.func @accumulator_has_two_readers(
    %input: tensor<1x4x4x24xi8>,
    %filter: tensor<1x1x24x144xi8>,
    %bias: tensor<144xi32>) -> (tensor<1x4x4x144xi8>, tensor<1x4x4x144xi32>) {
  %c0_i32 = arith.constant 0 : i32
  %c-2_i32 = arith.constant -2 : i32
  %acc_scale = arith.constant 1.500000e-03 : f32
  %out_scale = arith.constant 2.500000e-02 : f32
  %out_zp = arith.constant 1.220000e+02 : f32
  %lo = arith.constant 0.000000e+00 : f32
  %hi = arith.constant 2.550000e+02 : f32

  %sum_empty = tensor.empty() : tensor<144xi32>
  %sum_init = linalg.fill ins(%c0_i32 : i32) outs(%sum_empty : tensor<144xi32>) -> tensor<144xi32>
  %sum = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d1, d2, d3, d0)>,
                       affine_map<(d0, d1, d2, d3) -> (d0)>],
      iterator_types = ["parallel", "reduction", "reduction", "reduction"]}
      ins(%filter : tensor<1x1x24x144xi8>) outs(%sum_init : tensor<144xi32>) {
    ^bb0(%in: i8, %out: i32):
      %e = arith.extsi %in : i8 to i32
      %a = arith.addi %e, %out : i32
      linalg.yield %a : i32
  } -> tensor<144xi32>

  %acc_empty = tensor.empty() : tensor<1x4x4x144xi32>
  %bias_bcast = linalg.broadcast ins(%bias : tensor<144xi32>)
      outs(%acc_empty : tensor<1x4x4x144xi32>) dimensions = [0, 1, 2]
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x4x4x24xi8>, tensor<1x1x24x144xi8>)
      outs(%bias_bcast : tensor<1x4x4x144xi32>) -> tensor<1x4x4x144xi32>

  %corr_empty = tensor.empty() : tensor<1x4x4x144xi32>
  %sum_bcast_empty = tensor.empty() : tensor<1x4x4x144xi32>
  %sum_bcast = linalg.broadcast ins(%sum : tensor<144xi32>)
      outs(%sum_bcast_empty : tensor<1x4x4x144xi32>) dimensions = [0, 1, 2]
  %corr = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %sum_bcast : tensor<1x4x4x144xi32>, tensor<1x4x4x144xi32>)
      outs(%corr_empty : tensor<1x4x4x144xi32>) {
    ^bb0(%in: i32, %in_sum: i32, %out: i32):
      %m = arith.muli %in_sum, %c-2_i32 : i32
      %s = arith.subi %in, %m : i32
      linalg.yield %s : i32
  } -> tensor<1x4x4x144xi32>

  %real_empty = tensor.empty() : tensor<1x4x4x144xf32>
  %real = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%corr : tensor<1x4x4x144xi32>) outs(%real_empty : tensor<1x4x4x144xf32>) {
    ^bb0(%in: i32, %out: f32):
      %f = arith.sitofp %in : i32 to f32
      %m = arith.mulf %f, %acc_scale : f32
      linalg.yield %m : f32
  } -> tensor<1x4x4x144xf32>

  %out_empty = tensor.empty() : tensor<1x4x4x144xi8>
  %quantized = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%real : tensor<1x4x4x144xf32>) outs(%out_empty : tensor<1x4x4x144xi8>) {
    ^bb0(%in: f32, %out: i8):
      %d = arith.divf %in, %out_scale : f32
      %r = math.roundeven %d : f32
      %z = arith.addf %r, %out_zp : f32
      %l = arith.maximumf %z, %lo : f32
      %c = arith.minimumf %l, %hi : f32
      %n = arith.fptoui %c : f32 to i8
      linalg.yield %n : i8
  } -> tensor<1x4x4x144xi8>

  return %quantized, %corr : tensor<1x4x4x144xi8>, tensor<1x4x4x144xi32>
}

// An input zero point of 0 in the signed encoding (`ui8` 128 -- what an
// image input calibrated on [-1, 1] gets) leaves quantized-conv-to-conv
// nothing to correct, so the convolution feeds the dequantization directly.
// ResNet's 7x7 stride-2 stem arrives this way; the rewrite has to take it
// with the bias as the whole folded bias, not decline it to the
// int8_accumulator path.
// CHECK-LABEL: func.func @zero_input_zero_point_stem
// CHECK:       %[[INIT:.+]] = linalg.fill ins(%{{.+}} : i32) outs(%{{.+}} : tensor<1x112x112x64xi32>)
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      strides = dense<2> : tensor<2xi64>
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x112x112x64xi32>)
// CHECK:       linalg.generic
// CHECK-SAME:      ins(%[[ACC]], %{{.+}} :
// CHECK:         arith.fptosi
// CHECK-NOT:   arith.fptoui
func.func @zero_input_zero_point_stem(
    %input: tensor<1x230x230x3xi8>,
    %filter: tensor<7x7x3x64xi8>,
    %bias: tensor<64xi32>) -> tensor<1x64x112x112xi8> {
  %acc_scale = arith.constant 1.500000e-03 : f32
  %out_scale = arith.constant 1.370000e-01 : f32
  %out_zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant 0.000000e+00 : f32
  %hi = arith.constant 2.550000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x112x112x64xi32>
  %bias_bcast = linalg.broadcast ins(%bias : tensor<64xi32>)
      outs(%acc_empty : tensor<1x112x112x64xi32>) dimensions = [0, 1, 2]
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%input, %filter : tensor<1x230x230x3xi8>, tensor<7x7x3x64xi8>)
      outs(%bias_bcast : tensor<1x112x112x64xi32>) -> tensor<1x112x112x64xi32>
  %t_empty = tensor.empty() : tensor<1x64x112x112xi32>
  %t = linalg.transpose ins(%acc : tensor<1x112x112x64xi32>) outs(%t_empty : tensor<1x64x112x112xi32>) permutation = [0, 3, 1, 2]
  %real_empty = tensor.empty() : tensor<1x64x112x112xf32>
  %real = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%t : tensor<1x64x112x112xi32>) outs(%real_empty : tensor<1x64x112x112xf32>) {
    ^bb0(%in: i32, %out: f32):
      %f = arith.sitofp %in : i32 to f32
      %s = arith.mulf %f, %acc_scale : f32
      linalg.yield %s : f32
  } -> tensor<1x64x112x112xf32>
  %q_empty = tensor.empty() : tensor<1x64x112x112xi8>
  %q = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%real : tensor<1x64x112x112xf32>) outs(%q_empty : tensor<1x64x112x112xi8>) {
    ^bb0(%in: f32, %out: i8):
      %d = arith.divf %in, %out_scale : f32
      %r = math.roundeven %d : f32
      %z = arith.addf %r, %out_zp : f32
      %l = arith.maximumf %z, %lo : f32
      %h = arith.minimumf %l, %hi : f32
      %n = arith.fptoui %h : f32 to i8
      linalg.yield %n : i8
  } -> tensor<1x64x112x112xi8>
  return %q : tensor<1x64x112x112xi8>
}

// The same epilogue with symbolic spatial extents. Every tensor the rewrite
// creates used to be a `tensor.empty` over the accumulator type's static
// shape -- no size operands for `?`, which fails verification. They are
// sized from the convolution's init now, and the transposed one by the
// permutation.
// CHECK-LABEL: func.func @qlinearconv_epilogue_symbolic
// CHECK:       %[[INIT:.+]] = linalg.fill ins(%{{.+}} : i32) outs(%{{.+}} : tensor<1x?x?x144xi32>)
// CHECK:       %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x?x?x144xi32>)
// CHECK:       tensor.empty(%{{.+}}, %{{.+}}) : tensor<1x?x?x144xi8>
// CHECK-NEXT:  linalg.generic {{.*}}ins(%[[ACC]],
// CHECK:         math.roundeven
// CHECK:       linalg.generic
// CHECK:         arith.addi %{{.+}}, %c-128_i8
// CHECK:       %[[TEMPTY:.+]] = tensor.empty(%{{.+}}, %{{.+}}) : tensor<1x144x?x?xi8>
// CHECK:       linalg.transpose
// CHECK-SAME:      outs(%[[TEMPTY]]
// CHECK-SAME:      permutation = [0, 3, 1, 2]
// CHECK-NOT:   arith.fptoui
func.func @qlinearconv_epilogue_symbolic(
    %input: tensor<1x?x?x24xi8>,
    %filter: tensor<1x1x24x144xi8>,
    %bias: tensor<144xi32>) -> tensor<1x144x?x?xi8> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0_i32 = arith.constant 0 : i32
  %c-2_i32 = arith.constant -2 : i32
  %acc_scale = arith.constant 1.500000e-03 : f32
  %out_scale = arith.constant 2.500000e-02 : f32
  %out_zp = arith.constant 1.220000e+02 : f32
  %lo = arith.constant 0.000000e+00 : f32
  %hi = arith.constant 2.550000e+02 : f32
  %h = tensor.dim %input, %c1 : tensor<1x?x?x24xi8>
  %w = tensor.dim %input, %c2 : tensor<1x?x?x24xi8>

  %sum_empty = tensor.empty() : tensor<144xi32>
  %sum_init = linalg.fill ins(%c0_i32 : i32) outs(%sum_empty : tensor<144xi32>) -> tensor<144xi32>
  %sum = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d1, d2, d3, d0)>,
                       affine_map<(d0, d1, d2, d3) -> (d0)>],
      iterator_types = ["parallel", "reduction", "reduction", "reduction"]}
      ins(%filter : tensor<1x1x24x144xi8>) outs(%sum_init : tensor<144xi32>) {
    ^bb0(%in: i8, %out: i32):
      %e = arith.extsi %in : i8 to i32
      %a = arith.addi %e, %out : i32
      linalg.yield %a : i32
  } -> tensor<144xi32>

  %acc_empty = tensor.empty(%h, %w) : tensor<1x?x?x144xi32>
  %bias_bcast = linalg.broadcast ins(%bias : tensor<144xi32>)
      outs(%acc_empty : tensor<1x?x?x144xi32>) dimensions = [0, 1, 2]
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x?x?x24xi8>, tensor<1x1x24x144xi8>)
      outs(%bias_bcast : tensor<1x?x?x144xi32>) -> tensor<1x?x?x144xi32>

  %corr_empty = tensor.empty(%h, %w) : tensor<1x?x?x144xi32>
  %sum_bcast_empty = tensor.empty(%h, %w) : tensor<1x?x?x144xi32>
  %sum_bcast = linalg.broadcast ins(%sum : tensor<144xi32>)
      outs(%sum_bcast_empty : tensor<1x?x?x144xi32>) dimensions = [0, 1, 2]
  %corr = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %sum_bcast : tensor<1x?x?x144xi32>, tensor<1x?x?x144xi32>)
      outs(%corr_empty : tensor<1x?x?x144xi32>) {
    ^bb0(%in: i32, %in_sum: i32, %out: i32):
      %m = arith.muli %in_sum, %c-2_i32 : i32
      %s = arith.subi %in, %m : i32
      linalg.yield %s : i32
  } -> tensor<1x?x?x144xi32>

  %t_empty = tensor.empty(%h, %w) : tensor<1x144x?x?xi32>
  %transposed = linalg.transpose ins(%corr : tensor<1x?x?x144xi32>)
      outs(%t_empty : tensor<1x144x?x?xi32>) permutation = [0, 3, 1, 2]

  %real_empty = tensor.empty(%h, %w) : tensor<1x144x?x?xf32>
  %real = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%transposed : tensor<1x144x?x?xi32>) outs(%real_empty : tensor<1x144x?x?xf32>) {
    ^bb0(%in: i32, %out: f32):
      %f = arith.sitofp %in : i32 to f32
      %m = arith.mulf %f, %acc_scale : f32
      linalg.yield %m : f32
  } -> tensor<1x144x?x?xf32>

  %out_empty = tensor.empty(%h, %w) : tensor<1x144x?x?xi8>
  %quantized = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%real : tensor<1x144x?x?xf32>) outs(%out_empty : tensor<1x144x?x?xi8>) {
    ^bb0(%in: f32, %out: i8):
      %d = arith.divf %in, %out_scale : f32
      %r = math.roundeven %d : f32
      %z = arith.addf %r, %out_zp : f32
      %l = arith.maximumf %z, %lo : f32
      %c = arith.minimumf %l, %hi : f32
      %n = arith.fptoui %c : f32 to i8
      linalg.yield %n : i8
  } -> tensor<1x144x?x?xi8>

  return %quantized : tensor<1x144x?x?xi8>
}
