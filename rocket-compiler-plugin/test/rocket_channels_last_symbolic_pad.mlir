// RUN: iree-opt %s --iree-preprocessing-convert-conv-to-channels-last \
// RUN:   | FileCheck %s

// ResNet50's stem imported with symbolic height and width: an NCHW
// convolution, a pad, then a max pool. The channels-last conversion pushes
// the convolution's unpack down through the pad
// (`PushDownUnPackThroughPadOp`, MLIR's data-layout propagation), and
// upstream sizes the new unpack's destination from the pad's *static* result
// shape -- a `tensor.empty` with no size operands for `?` extents, which
// fails verification ("incorrect number of dynamic sizes, has 0, expected
// 2"). Every padded convolution or pool in a symbolic-H/W ResNet50 or
// MobileNetV2 hit it, before any Rocket matcher ran. Fixed by
// iree-build/patches/third_party/llvm-project/0001-linalg-push-unpack-through-pad-dynamic-dims.patch;
// agent-docs/runtime-shapes-design.md, W1.

// CHECK-LABEL: util.func public @stem_conv_pad_pool_symbolic
// CHECK: linalg.conv_2d_nhwc_hwcf
// CHECK: tensor.pad
// CHECK: tensor.empty(%{{.+}}, %{{.+}}) : tensor<1x64x?x?xf16>
// CHECK: linalg.pooling_nchw_max
util.func public @stem_conv_pad_pool_symbolic(%x: tensor<1x3x?x?xf16>,
                                              %w: tensor<64x3x7x7xf16>)
    -> tensor<1x64x?x?xf16> {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %zero = arith.constant 0.000000e+00 : f16
  %ninf = arith.constant 0xFC00 : f16
  %h = tensor.dim %x, %c2 : tensor<1x3x?x?xf16>
  %wd = tensor.dim %x, %c3 : tensor<1x3x?x?xf16>
  %oh = affine.apply affine_map<()[s0] -> ((s0 - 7) floordiv 2 + 1)>()[%h]
  %ow = affine.apply affine_map<()[s0] -> ((s0 - 7) floordiv 2 + 1)>()[%wd]
  %e = tensor.empty(%oh, %ow) : tensor<1x64x?x?xf16>
  %f = linalg.fill ins(%zero : f16) outs(%e : tensor<1x64x?x?xf16>) -> tensor<1x64x?x?xf16>
  %conv = linalg.conv_2d_nchw_fchw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%x, %w : tensor<1x3x?x?xf16>, tensor<64x3x7x7xf16>)
      outs(%f : tensor<1x64x?x?xf16>) -> tensor<1x64x?x?xf16>
  %padded = tensor.pad %conv low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %ninf : f16
  } : tensor<1x64x?x?xf16> to tensor<1x64x?x?xf16>
  %ph = affine.apply affine_map<()[s0] -> (((s0 - 7) floordiv 2 + 1) floordiv 2)>()[%h]
  %pw = affine.apply affine_map<()[s0] -> (((s0 - 7) floordiv 2 + 1) floordiv 2)>()[%wd]
  %pe = tensor.empty(%ph, %pw) : tensor<1x64x?x?xf16>
  %pf = linalg.fill ins(%ninf : f16) outs(%pe : tensor<1x64x?x?xf16>) -> tensor<1x64x?x?xf16>
  %window = tensor.empty() : tensor<3x3xf16>
  %pool = linalg.pooling_nchw_max
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%padded, %window : tensor<1x64x?x?xf16>, tensor<3x3xf16>)
      outs(%pf : tensor<1x64x?x?xf16>) -> tensor<1x64x?x?xf16>
  util.return %pool : tensor<1x64x?x?xf16>
}
