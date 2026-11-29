// RUN: iree-compile %s \
// RUN:   --iree-preprocessing-transform-spec-filename=%S/../target/Rocket/rocket_conv2d_transform_spec.mlir \
// RUN:   --iree-hal-target-device=rocket_device=rocket \
// RUN:   --iree-hal-target-device=cpu_device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic \
// RUN:   --iree-hal-default-device=cpu_device \
// RUN:   --iree-hal-indirect-command-buffers=false \
// RUN:   --compile-to=preprocessing \
// RUN:   --mlir-print-op-generic=false \
// RUN:   -o - | FileCheck %s

// The whole spec on a Conv1d as an ONNX import writes it (ISSUES.md P12):
// NCW f16 data widened to f32, an explicit "same" pad of 1 on the width,
// the bias broadcast into the init, and an FCW filter. The channels-last
// conversion makes it a `linalg.conv_1d_nwc_wcf`, which no matcher reads;
// `rocket-expand-conv1d-to-conv2d` writes it as a 3x3 convolution of unit
// height with the taps in the middle row and the pad on both spatial axes in
// the channels-last spelling, and with its bias as a rank-4 broadcast. Then
// the existing path does the rest: `rocket-fuse-conv-relu6` lifts the bias
// onto the BS plane, `rocket-fold-conv-pad` marks the pad, and the pad-1
// executable claims the convolution, so the CNA pads: the dispatch reads the
// unpadded 64 x 1 input (its first two operands). The one `tensor.pad` left
// is the filter's zero rows, which in a model is a constant.

// CHECK-LABEL: util.func public @conv1d_same_claimed
// CHECK-NOT: linalg.conv_
// CHECK-NOT: tensor.pad %{{.+}} low[0, 0, 1, 1, 0]
// CHECK: tensor.pad %{{.+}} low[1, 0, 0, 0] high[1, 0, 0, 0]
// CHECK-NOT: linalg.conv_
// CHECK-NOT: tensor.pad
// CHECK: flow.dispatch @rocket_dynamic_pad1_executable::@{{.+}}(%c64_i32, %c1_i32, %c80_i32, %c48_i32, %c3_i32, %c3_i32,
// CHECK-NOT: tensor.pad
// CHECK-NOT: linalg.conv_
// CHECK: util.return
func.func @conv1d_same_claimed(%x: tensor<1x80x64xf16>, %w: tensor<48x80x3xf16>, %b: tensor<48xf16>) -> tensor<1x48x64xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %xe = arith.extf %x : tensor<1x80x64xf16> to tensor<1x80x64xf32>
  %we = arith.extf %w : tensor<48x80x3xf16> to tensor<48x80x3xf32>
  %be = arith.extf %b : tensor<48xf16> to tensor<48xf32>
  %padded = tensor.pad %xe low[0, 0, 1] high[0, 0, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %zero : f32
  } : tensor<1x80x64xf32> to tensor<1x80x66xf32>
  %empty = tensor.empty() : tensor<1x48x64xf32>
  %bias = linalg.broadcast ins(%be : tensor<48xf32>) outs(%empty : tensor<1x48x64xf32>) dimensions = [0, 2]
  %0 = linalg.conv_1d_ncw_fcw {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>}
      ins(%padded, %we : tensor<1x80x66xf32>, tensor<48x80x3xf32>)
      outs(%bias : tensor<1x48x64xf32>) -> tensor<1x48x64xf32>
  return %0 : tensor<1x48x64xf32>
}

// The same at stride 2, Whisper's second stem convolution: the stride-2
// pad-1 executable claims it.
// CHECK-LABEL: util.func public @conv1d_same_s2_claimed
// CHECK-NOT: linalg.conv_
// CHECK-NOT: tensor.pad %{{.+}} low[0, 0, 1, 1, 0]
// CHECK: tensor.pad %{{.+}} low[1, 0, 0, 0] high[1, 0, 0, 0]
// CHECK-NOT: tensor.pad
// CHECK: flow.dispatch @rocket_dynamic_pad1_executable_s2::@{{.+}}(%c64_i32, %c1_i32, %c48_i32, %c48_i32, %c3_i32, %c3_i32,
// CHECK-NOT: tensor.pad
// CHECK-NOT: linalg.conv_
// CHECK: util.return
func.func @conv1d_same_s2_claimed(%x: tensor<1x48x64xf16>, %w: tensor<48x48x3xf16>, %b: tensor<48xf16>) -> tensor<1x48x32xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %xe = arith.extf %x : tensor<1x48x64xf16> to tensor<1x48x64xf32>
  %we = arith.extf %w : tensor<48x48x3xf16> to tensor<48x48x3xf32>
  %be = arith.extf %b : tensor<48xf16> to tensor<48xf32>
  %padded = tensor.pad %xe low[0, 0, 1] high[0, 0, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %zero : f32
  } : tensor<1x48x64xf32> to tensor<1x48x66xf32>
  %empty = tensor.empty() : tensor<1x48x32xf32>
  %bias = linalg.broadcast ins(%be : tensor<48xf32>) outs(%empty : tensor<1x48x32xf32>) dimensions = [0, 2]
  %0 = linalg.conv_1d_ncw_fcw {dilations = dense<1> : vector<1xi64>, strides = dense<2> : vector<1xi64>}
      ins(%padded, %we : tensor<1x48x66xf32>, tensor<48x48x3xf32>)
      outs(%bias : tensor<1x48x32xf32>) -> tensor<1x48x32xf32>
  return %0 : tensor<1x48x32xf32>
}
