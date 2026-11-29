// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s

// Bias: int32, scale x_scale * w_scale[c], zero point 0, a float64 division
// rounded half to even (quantize_bias_static_impl), written as the int32
// DequantizeLinear on axis 0 that the script's per-channel respell writes.
// With x_scale 1 ([0, 255]):
//   channel 0: w_scale 1, bias 2.5 -> 2; channel 1: bias -3.5 -> -4.
//   channel 2: weight 1.27e-10 gives w_scale 1e-12, and bias 1.0 at that
//   scale overflows int32, so -- as ORT's _adjust_weight_scale_for_int32_bias
//   does -- the channel's weight scale is raised to
//   1.0001 * 2 * |bias| / (2^32 - 2) and the channel requantized (code 0).
// The expected bytes are ORT 1.28's on the same inputs.

// RANGES: {"version": 1, "fingerprint": "14bb9da23fe3e56e", "taps": [{"index": 0, "min": 0.0, "max": 255.0}, {"index": 1, "min": -1.0, "max": 1.0}]}

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[B:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_bias> : tensor<4xsi32>}
// CHECK: %[[BS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_bias_scale> : tensor<4xf32>}
// CHECK: %[[BZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<4xsi32>}
// CHECK: %[[DB:.+]] = torch.operator "onnx.DequantizeLinear"(%[[B]], %[[BS]], %[[BZ]]) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[4],si32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si32>) -> !torch.vtensor<[4],f32>
// CHECK: torch.operator "onnx.Conv"({{.*}}, %[[DB]])
// CHECK: rocket_quantize_conv0_bias: "0x0400000002000000FCFFFFFF15B9FC7F20000000"
// CHECK: rocket_quantize_conv0_bias_scale: "0x040000000000803F0000803F470300300402813B"
// CHECK: rocket_quantize_conv0_weight: "0x010000007F81007F"
// CHECK: rocket_quantize_conv0_weight_scale: "0x040000000000803F0000803F470300300402813B"

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,4,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[127.0]]], [[[-127.0]]], [[[1.27e-10]]], [[[0.5]]]]> : tensor<4x1x1x1xf32>} : () -> !torch.vtensor<[4,1,1,1],f32>
    %b = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[2.5, -3.5, 1.0, 0.125]> : tensor<4xf32>} : () -> !torch.vtensor<[4],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w, %b) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[4,1,1,1],f32>, !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,2,2],f32>
    return %0 : !torch.vtensor<[1,4,2,2],f32>
  }
}
