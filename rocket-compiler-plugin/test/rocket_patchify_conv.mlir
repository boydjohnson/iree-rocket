// RUN: iree-opt %s --pass-pipeline='builtin.module(util.func(rocket-patchify-conv-to-matmul))' | FileCheck %s

// A ViT patch embedding: 16x16 stride 16 over a 224x224x3 image, which is a
// [196, 768] x [768, 768] matmul once the image is rearranged patch-major.
// CHECK-LABEL: util.func public @vit_patch_embedding
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
// CHECK: %[[PATCHES:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0], [1, 2], [3, 4], [5]] output_shape [1, 14, 16, 14, 16, 3]
// CHECK: %[[MAJOR:.+]] = linalg.transpose ins(%[[PATCHES]] : tensor<1x14x16x14x16x3xf16>) {{.+}} permutation = [0, 1, 3, 2, 4, 5]
// CHECK: %[[LHS:.+]] = tensor.collapse_shape %[[MAJOR]] {{\[\[}}0, 1, 2], [3, 4, 5]] : tensor<1x14x14x16x16x3xf16> into tensor<196x768xf16>
// CHECK: %[[RHS:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1, 2], [3]] : tensor<16x16x3x768xf16> into tensor<768x768xf16>
// CHECK: %[[ACC:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1, 2], [3]] : tensor<1x14x14x768xf32> into tensor<196x768xf32>
// CHECK: %[[PRODUCT:.+]] = linalg.matmul ins(%[[LHS]], %[[RHS]] : tensor<196x768xf16>, tensor<768x768xf16>) outs(%[[ACC]] : tensor<196x768xf32>)
// CHECK: tensor.expand_shape %[[PRODUCT]] {{\[\[}}0, 1, 2], [3]] output_shape [1, 14, 14, 768]
util.func public @vit_patch_embedding(%x: tensor<1x224x224x3xf16>, %w: tensor<16x16x3x768xf16>, %init: tensor<1x14x14x768xf32>) -> tensor<1x14x14x768xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<16> : tensor<2xi64>} ins(%x, %w : tensor<1x224x224x3xf16>, tensor<16x16x3x768xf16>) outs(%init : tensor<1x14x14x768xf32>) -> tensor<1x14x14x768xf32>
  util.return %0 : tensor<1x14x14x768xf32>
}

// A floor-mode remainder: 57 rows at stride 2 is 28 output rows, and the
// 57th row is never read, so it is cropped before the rearrangement.
// CHECK-LABEL: util.func public @downsample_with_remainder
// CHECK: tensor.extract_slice %{{.+}}[0, 0, 0, 0] [1, 56, 56, 96] [1, 1, 1, 1]
// CHECK: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<784x384xf16>, tensor<384x192xf16>)
util.func public @downsample_with_remainder(%x: tensor<1x57x57x96xf16>, %w: tensor<2x2x96x192xf16>, %init: tensor<1x28x28x192xf32>) -> tensor<1x28x28x192xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>} ins(%x, %w : tensor<1x57x57x96xf16>, tensor<2x2x96x192xf16>) outs(%init : tensor<1x28x28x192xf32>) -> tensor<1x28x28x192xf32>
  util.return %0 : tensor<1x28x28x192xf32>
}

// Overlapping windows (stride below the kernel), dilation, and a 1x1 are
// all left alone.
// CHECK-LABEL: util.func public @not_patchify
// CHECK-COUNT-3: linalg.conv_2d_nhwc_hwcf
// CHECK-NOT: linalg.matmul
util.func public @not_patchify(%x: tensor<1x16x16x8xf16>, %w3: tensor<3x3x8x8xf16>, %w1: tensor<1x1x8x8xf16>, %i7: tensor<1x7x7x8xf32>, %i4: tensor<1x4x4x8xf32>, %i16: tensor<1x16x16x8xf32>) -> (tensor<1x7x7x8xf32>, tensor<1x4x4x8xf32>, tensor<1x16x16x8xf32>) {
  %overlap = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>} ins(%x, %w3 : tensor<1x16x16x8xf16>, tensor<3x3x8x8xf16>) outs(%i7 : tensor<1x7x7x8xf32>) -> tensor<1x7x7x8xf32>
  %dilated = linalg.conv_2d_nhwc_hwcf {dilations = dense<2> : tensor<2xi64>, strides = dense<3> : tensor<2xi64>} ins(%x, %w3 : tensor<1x16x16x8xf16>, tensor<3x3x8x8xf16>) outs(%i4 : tensor<1x4x4x8xf32>) -> tensor<1x4x4x8xf32>
  %pointwise = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%x, %w1 : tensor<1x16x16x8xf16>, tensor<1x1x8x8xf16>) outs(%i16 : tensor<1x16x16x8xf32>) -> tensor<1x16x16x8xf32>
  util.return %overlap, %dilated, %pointwise : tensor<1x7x7x8xf32>, tensor<1x4x4x8xf32>, tensor<1x16x16x8xf32>
}

// A patch embedding at a symbolic resolution (BLIP imported with
// `--dim height=LO:HI`): every spatial size is a value from the init, the
// crop to `OH*16 x OW*16` is unconditional, and the matmul has `OH*OW` rows.
// CHECK-LABEL: util.func public @symbolic_patch_embedding
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK: %[[OH:.+]] = tensor.dim %[[INIT:.+]], %[[C1]] : tensor<1x?x?x768xf32>
// CHECK: %[[OW:.+]] = tensor.dim %[[INIT]], %[[C2]] : tensor<1x?x?x768xf32>
// CHECK: %[[RH:.+]] = arith.muli %[[OH]], %[[C16]] : index
// CHECK: %[[RW:.+]] = arith.muli %[[OW]], %[[C16]] : index
// CHECK: %[[CROP:.+]] = tensor.extract_slice %{{.+}}[0, 0, 0, 0] [1, %[[RH]], %[[RW]], 3] [1, 1, 1, 1] : tensor<1x?x?x3xf16> to tensor<1x?x?x3xf16>
// CHECK: %[[SPLIT:.+]] = tensor.expand_shape %[[CROP]] {{\[\[}}0], [1, 2], [3, 4], [5]] output_shape [1, %[[OH]], 16, %[[OW]], 16, 3] : tensor<1x?x?x3xf16> into tensor<1x?x16x?x16x3xf16>
// CHECK: %[[MAJOR:.+]] = linalg.transpose ins(%[[SPLIT]] : tensor<1x?x16x?x16x3xf16>) {{.+}} permutation = [0, 1, 3, 2, 4, 5]
// CHECK: %[[LHS:.+]] = tensor.collapse_shape %[[MAJOR]] {{\[\[}}0, 1, 2], [3, 4, 5]] : tensor<1x?x?x16x16x3xf16> into tensor<?x768xf16>
// CHECK: %[[RHS:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1, 2], [3]] : tensor<16x16x3x768xf16> into tensor<768x768xf16>
// CHECK: %[[ACC:.+]] = tensor.collapse_shape %[[INIT]] {{\[\[}}0, 1, 2], [3]] : tensor<1x?x?x768xf32> into tensor<?x768xf32>
// CHECK: %[[MM:.+]] = linalg.matmul ins(%[[LHS]], %[[RHS]] : tensor<?x768xf16>, tensor<768x768xf16>) outs(%[[ACC]] : tensor<?x768xf32>)
// CHECK: tensor.expand_shape %[[MM]] {{\[\[}}0, 1, 2], [3]] output_shape [1, %[[OH]], %[[OW]], 768] : tensor<?x768xf32> into tensor<1x?x?x768xf32>
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
util.func public @symbolic_patch_embedding(%x: tensor<1x?x?x3xf16>, %w: tensor<16x16x3x768xf16>, %init: tensor<1x?x?x768xf32>) -> tensor<1x?x?x768xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<16> : vector<2xi64>} ins(%x, %w : tensor<1x?x?x3xf16>, tensor<16x16x3x768xf16>) outs(%init : tensor<1x?x?x768xf32>) -> tensor<1x?x?x768xf32>
  util.return %0 : tensor<1x?x?x768xf32>
}

// A symbolic channel count is not a patch embedding this can regroup.
// CHECK-LABEL: util.func public @symbolic_channels_decline
// CHECK: linalg.conv_2d_nhwc_hwcf
util.func public @symbolic_channels_decline(%x: tensor<1x?x?x?xf16>, %w: tensor<16x16x3x768xf16>, %init: tensor<1x?x?x768xf32>) -> tensor<1x?x?x768xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<16> : vector<2xi64>} ins(%x, %w : tensor<1x?x?x?xf16>, tensor<16x16x3x768xf16>) outs(%init : tensor<1x?x?x768xf32>) -> tensor<1x?x?x768xf32>
  util.return %0 : tensor<1x?x?x768xf32>
}

// An int8 patch embedding, as `rocket-fuse-qdq-conv` leaves a QDQ one (i8 x
// i8 into i32, its requantization after): the same space-to-depth, then a
// 1x1 convolution over the [kh*kw*C] patches rather than a matmul, because
// the requantized int8 path claims a projection as a 1x1 convolution and has
// no int8 matmul matcher. The result keeps the convolution's type; a
// `rocket.*` mark carries over, linalg's own attributes do not.
// CHECK-LABEL: util.func public @int8_patch_embedding
// CHECK-NOT: linalg.matmul
// CHECK: %[[PATCHES:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0], [1, 2], [3, 4], [5]] output_shape [1, 14, 16, 14, 16, 3] : tensor<1x224x224x3xi8>
// CHECK: %[[MAJOR:.+]] = linalg.transpose ins(%[[PATCHES]] : tensor<1x14x16x14x16x3xi8>) {{.+}} permutation = [0, 1, 3, 2, 4, 5]
// CHECK: %[[DEPTH:.+]] = tensor.collapse_shape %[[MAJOR]] {{\[\[}}0], [1], [2], [3, 4, 5]] : tensor<1x14x14x16x16x3xi8> into tensor<1x14x14x768xi8>
// CHECK: %[[FLAT:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1, 2], [3]] : tensor<16x16x3x768xi8> into tensor<768x768xi8>
// CHECK: %[[POINT:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0, 1, 2], [3]] output_shape [1, 1, 768, 768] : tensor<768x768xi8> into tensor<1x1x768x768xi8>
// CHECK: linalg.conv_2d_nhwc_hwcf
// CHECK-SAME: rocket.mark = "kept"
// CHECK-SAME: strides = dense<1> : tensor<2xi64>
// CHECK-SAME: ins(%[[DEPTH]], %[[POINT]] : tensor<1x14x14x768xi8>, tensor<1x1x768x768xi8>) outs(%{{.+}} : tensor<1x14x14x768xi32>) -> tensor<1x14x14x768xi32>
util.func public @int8_patch_embedding(%x: tensor<1x224x224x3xi8>, %w: tensor<16x16x3x768xi8>, %init: tensor<1x14x14x768xi32>) -> tensor<1x14x14x768xi32> {
  %0 = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, rocket.mark = "kept", strides = dense<16> : tensor<2xi64>} ins(%x, %w : tensor<1x224x224x3xi8>, tensor<16x16x3x768xi8>) outs(%init : tensor<1x14x14x768xi32>) -> tensor<1x14x14x768xi32>
  util.return %0 : tensor<1x14x14x768xi32>
}
