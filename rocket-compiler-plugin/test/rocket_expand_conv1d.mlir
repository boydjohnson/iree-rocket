// RUN: iree-opt %s --split-input-file --pass-pipeline='builtin.module(util.func(rocket-expand-conv1d-to-conv2d))' | FileCheck %s
// RUN: iree-opt %s --split-input-file --pass-pipeline='builtin.module(util.func(rocket-expand-conv1d-to-conv2d,rocket-patchify-conv-to-matmul))' | FileCheck %s --check-prefix=PATCHIFY

// Whisper-tiny's first stem convolution as it reaches the pass: the ONNX pad
// of 1 is on a rank-2 `[W, C]` tensor three reshapes away (the channels-last
// conversion and the spec's unit-extent fold put it there). The kernel is
// squared -- the planner accepts 3x3 over 3 x 3002 at fp16 -- so the taps sit
// in the middle row of a 3x3 filter, and the input's pad gains one row above
// and below in the same `tensor.pad`. It is spelled the way the
// channels-last conversion pads a 2-D convolution -- a rank-5 `1x1xHxWxC`
// pad and a collapse -- because that is the form `rocket-fold-conv-pad`
// marks and the pad-1 templates claim. The strides are vectors, as a 2-D
// convolution's are after the same conversion.
// CHECK-LABEL: util.func public @whisper_stem
// CHECK: %[[VIEW:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0, 1, 2, 3], [4]] output_shape [1, 1, 1, 3000, 80] : tensor<3000x80xf32> into tensor<1x1x1x3000x80xf32>
// CHECK: %[[PAD:.+]] = tensor.pad %[[VIEW]] low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0]
// CHECK: } : tensor<1x1x1x3000x80xf32> to tensor<1x1x3x3002x80xf32>
// CHECK: %[[IN:.+]] = tensor.collapse_shape %[[PAD]] {{\[\[}}0], [1, 2], [3], [4]] : tensor<1x1x3x3002x80xf32> into tensor<1x3x3002x80xf32>
// CHECK: %[[W1:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] output_shape [1, 3, 80, 384] : tensor<3x80x384xf32> into tensor<1x3x80x384xf32>
// CHECK: %[[W:.+]] = tensor.pad %[[W1]] low[1, 0, 0, 0] high[1, 0, 0, 0]
// CHECK: } : tensor<1x3x80x384xf32> to tensor<3x3x80x384xf32>
// CHECK: %[[ACC:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0], [1, 2], [3]] output_shape [1, 1, 3000, 384] : tensor<1x3000x384xf32> into tensor<1x1x3000x384xf32>
// CHECK: %[[CONV:.+]] = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%[[IN]], %[[W]] : tensor<1x3x3002x80xf32>, tensor<3x3x80x384xf32>) outs(%[[ACC]] : tensor<1x1x3000x384xf32>)
// CHECK: tensor.collapse_shape %[[CONV]] {{\[\[}}0], [1, 2], [3]] : tensor<1x1x3000x384xf32> into tensor<1x3000x384xf32>
// CHECK-NOT: linalg.conv_1d_nwc_wcf
util.func public @whisper_stem(%x: tensor<3000x80xf32>, %w: tensor<3x80x384xf32>, %init: tensor<1x3000x384xf32>) -> tensor<1x3000x384xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %padded = tensor.pad %x low[1, 0] high[1, 0] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<3000x80xf32> to tensor<3002x80xf32>
  %expanded = tensor.expand_shape %padded [[0, 1, 2], [3]] output_shape [1, 1, 3002, 80] : tensor<3002x80xf32> into tensor<1x1x3002x80xf32>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2], [3]] : tensor<1x1x3002x80xf32> into tensor<1x3002x80xf32>
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : tensor<1xi64>, strides = dense<1> : tensor<1xi64>} ins(%collapsed, %w : tensor<1x3002x80xf32>, tensor<3x80x384xf32>) outs(%init : tensor<1x3000x384xf32>) -> tensor<1x3000x384xf32>
  util.return %0 : tensor<1x3000x384xf32>
}

// The second stem convolution: stride 2, an f16 rank-3 pad directly in
// front. The stride is written for both axes; along a height of one with
// one output row the vertical stride selects nothing.
// CHECK-LABEL: util.func public @whisper_stem_s2
// CHECK: %[[FLAT:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2]] : tensor<1x3000x384xf16> into tensor<3000x384xf16>
// CHECK: %[[VIEW:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0, 1, 2, 3], [4]] output_shape [1, 1, 1, 3000, 384]
// CHECK: tensor.pad %[[VIEW]] low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0]
// CHECK: linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%{{.+}}, %{{.+}} : tensor<1x3x3002x384xf16>, tensor<3x3x384x384xf16>) outs(%{{.+}} : tensor<1x1x1500x384xf32>)
// CHECK-NOT: linalg.conv_1d_nwc_wcf
util.func public @whisper_stem_s2(%x: tensor<1x3000x384xf16>, %w: tensor<3x384x384xf16>, %init: tensor<1x1500x384xf32>) -> tensor<1x1500x384xf32> {
  %cst = arith.constant 0.000000e+00 : f16
  %padded = tensor.pad %x low[0, 1, 0] high[0, 1, 0] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %cst : f16
  } : tensor<1x3000x384xf16> to tensor<1x3002x384xf16>
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<2> : vector<1xi64>} ins(%padded, %w : tensor<1x3002x384xf16>, tensor<3x384x384xf16>) outs(%init : tensor<1x1500x384xf32>) -> tensor<1x1500x384xf32>
  util.return %0 : tensor<1x1500x384xf32>
}

// No pad in front ("valid"): the rows the squared kernel needs are a pad of
// their own, on the height alone.
// CHECK-LABEL: util.func public @valid_k3
// CHECK: %[[VIEW:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0], [1, 2, 3], [4]] output_shape [1, 1, 1, 64, 32] : tensor<1x64x32xf16> into tensor<1x1x1x64x32xf16>
// CHECK: tensor.pad %[[VIEW]] low[0, 0, 1, 0, 0] high[0, 0, 1, 0, 0]
// CHECK: linalg.conv_2d_nhwc_hwcf {{.+}} ins(%{{.+}}, %{{.+}} : tensor<1x3x64x32xf16>, tensor<3x3x32x48xf16>) outs(%{{.+}} : tensor<1x1x62x48xf32>)
util.func public @valid_k3(%x: tensor<1x64x32xf16>, %w: tensor<3x32x48xf16>, %init: tensor<1x62x48xf32>) -> tensor<1x62x48xf32> {
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%x, %w : tensor<1x64x32xf16>, tensor<3x32x48xf16>) outs(%init : tensor<1x62x48xf32>) -> tensor<1x62x48xf32>
  util.return %0 : tensor<1x62x48xf32>
}

// A pointwise Conv1d is already square: a 1x1 over a unit height, no pad.
// CHECK-LABEL: util.func public @pointwise
// CHECK-NOT: tensor.pad
// CHECK: linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%{{.+}}, %{{.+}} : tensor<1x1x64x32xf16>, tensor<1x1x32x48xf16>) outs(%{{.+}} : tensor<1x1x64x48xf32>)
util.func public @pointwise(%x: tensor<1x64x32xf16>, %w: tensor<1x32x48xf16>, %init: tensor<1x64x48xf32>) -> tensor<1x64x48xf32> {
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%x, %w : tensor<1x64x32xf16>, tensor<1x32x48xf16>) outs(%init : tensor<1x64x48xf32>) -> tensor<1x64x48xf32>
  util.return %0 : tensor<1x64x48xf32>
}

// wav2vec2's first feature-extractor layer: 10 wide at stride 5. The squared
// 10x10 stride-5 problem has no capture backing, so it is not squared --
// the 1x10 form is what the planner then records, with its own reason. No
// limit moves here.
// CHECK-LABEL: util.func public @wav2vec2_k10_s5
// CHECK-NOT: tensor.pad
// CHECK: linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<5> : vector<2xi64>} ins(%{{.+}}, %{{.+}} : tensor<1x1x16000x1xf16>, tensor<1x10x1x512xf16>) outs(%{{.+}} : tensor<1x1x3199x512xf32>)
util.func public @wav2vec2_k10_s5(%x: tensor<1x16000x1xf16>, %w: tensor<10x1x512xf16>, %init: tensor<1x3199x512xf32>) -> tensor<1x3199x512xf32> {
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<5> : vector<1xi64>} ins(%x, %w : tensor<1x16000x1xf16>, tensor<10x1x512xf16>) outs(%init : tensor<1x3199x512xf32>) -> tensor<1x3199x512xf32>
  util.return %0 : tensor<1x3199x512xf32>
}

// A 1x2 window at stride 2 keeps its anisotropic `[1, 2]` stride, which is
// the form the patchify rewrite turns into a matmul (second RUN).
// CHECK-LABEL: util.func public @window_at_its_own_stride
// CHECK: linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<[1, 2]> : vector<2xi64>} ins(%{{.+}}, %{{.+}} : tensor<1x1x3199x512xf16>, tensor<1x2x512x512xf16>)
// PATCHIFY-LABEL: util.func public @window_at_its_own_stride
// PATCHIFY-NOT: linalg.conv_2d_nhwc_hwcf
// PATCHIFY: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<1599x1024xf16>, tensor<1024x512xf16>)
util.func public @window_at_its_own_stride(%x: tensor<1x3199x512xf16>, %w: tensor<2x512x512xf16>, %init: tensor<1x1599x512xf32>) -> tensor<1x1599x512xf32> {
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<2> : vector<1xi64>} ins(%x, %w : tensor<1x3199x512xf16>, tensor<2x512x512xf16>) outs(%init : tensor<1x1599x512xf32>) -> tensor<1x1599x512xf32>
  util.return %0 : tensor<1x1599x512xf32>
}

// A dilated Conv1d is expanded but not squared: the record then says the
// lowering does not express dilation, which is the true reason.
// CHECK-LABEL: util.func public @dilated
// CHECK-NOT: tensor.pad
// CHECK: linalg.conv_2d_nhwc_hwcf {dilations = dense<[1, 2]> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%{{.+}}, %{{.+}} : tensor<1x1x64x32xf16>, tensor<1x3x32x48xf16>)
util.func public @dilated(%x: tensor<1x64x32xf16>, %w: tensor<3x32x48xf16>, %init: tensor<1x60x48xf32>) -> tensor<1x60x48xf32> {
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<2> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%x, %w : tensor<1x64x32xf16>, tensor<3x32x48xf16>) outs(%init : tensor<1x60x48xf32>) -> tensor<1x60x48xf32>
  util.return %0 : tensor<1x60x48xf32>
}

// The bias as the channels-last conversion leaves it -- a broadcast into NCW
// and a transpose to NWC -- is rebuilt as one rank-4 broadcast along the
// channels, which `rocket-fuse-conv-relu6` lifts onto the BS plane.
// CHECK-LABEL: util.func public @bias_init
// CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<1x1x62x48xf32>
// CHECK: %[[BIAS:.+]] = linalg.broadcast ins(%{{.+}} : tensor<48xf32>) outs(%[[EMPTY]] : tensor<1x1x62x48xf32>) dimensions = [0, 1, 2]
// CHECK: linalg.conv_2d_nhwc_hwcf {{.+}} outs(%[[BIAS]] : tensor<1x1x62x48xf32>)
util.func public @bias_init(%x: tensor<1x64x32xf16>, %w: tensor<3x32x48xf16>, %b: tensor<48xf32>) -> tensor<1x62x48xf32> {
  %e = tensor.empty() : tensor<1x48x62xf32>
  %ncw = linalg.broadcast ins(%b : tensor<48xf32>) outs(%e : tensor<1x48x62xf32>) dimensions = [0, 2]
  %e2 = tensor.empty() : tensor<1x62x48xf32>
  %init = linalg.transpose ins(%ncw : tensor<1x48x62xf32>) outs(%e2 : tensor<1x62x48xf32>) permutation = [0, 2, 1]
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%x, %w : tensor<1x64x32xf16>, tensor<3x32x48xf16>) outs(%init : tensor<1x62x48xf32>) -> tensor<1x62x48xf32>
  util.return %0 : tensor<1x62x48xf32>
}

// -----

// The CPU-only build (`rocket.no_npu`) keeps the Conv1d as it was, so the
// baseline arm compiles exactly as before.
// CHECK-LABEL: util.func public @cpu_only
// CHECK: linalg.conv_1d_nwc_wcf
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
module attributes {rocket.no_npu} {
  util.func public @cpu_only(%x: tensor<1x64x32xf16>, %w: tensor<3x32x48xf16>, %init: tensor<1x62x48xf32>) -> tensor<1x62x48xf32> {
    %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%x, %w : tensor<1x64x32xf16>, tensor<3x32x48xf16>) outs(%init : tensor<1x62x48xf32>) -> tensor<1x62x48xf32>
    util.return %0 : tensor<1x62x48xf32>
  }
}
