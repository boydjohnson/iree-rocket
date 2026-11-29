// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s

// Weights: int8, symmetric, one scale per output channel (axis 0), q range
// [-127, 127], zero point 0 -- ORT's quantize_data with the symmetric range.
// The codes are a float32 division rounded half to even:
//   channel 0, [127, 2.5]:   scale 1, codes [127, 2]   (2.5 -> 2, not 3)
//   channel 1, [-127, -3.5]: scale 1, codes [-127, -4]
//   channel 2, all zero:     scale below float32 tiny -> 1.0, codes [0, 0]
// The activation's zero point is rounded the same way: [-2.5, 252.5] is
// scale 1.0 and zero point round(2.5) = 2.

// RANGES: {"version": 1, "fingerprint": "0fc81f12f970136a", "taps": [{"index": 0, "min": -2.5, "max": 252.5}, {"index": 1, "min": -1.0, "max": 1.0}]}

// CHECK: {key = "Conv:0:input0", scale = "1", tap = 0 : i64, verdict = "quantized", zero_point = 2 : i64}
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[W:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_weight> : tensor<3x2x1x1xsi8>}
// CHECK: %[[WS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1.000000e+00> : tensor<3xf32>}
// CHECK: %[[WZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<3xsi8>}
// CHECK: torch.operator "onnx.DequantizeLinear"(%[[W]], %[[WS]], %[[WZ]]) {torch.onnx.axis = 0 : si64}
// CHECK: rocket_quantize_conv0_weight: "0x010000007F0281FC0000"

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,3,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[127.0]], [[2.5]]], [[[-127.0]], [[-3.5]]], [[[0.0]], [[0.0]]]]> : tensor<3x2x1x1xf32>} : () -> !torch.vtensor<[3,2,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,2,2,2],f32>, !torch.vtensor<[3,2,1,1],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    return %0 : !torch.vtensor<[1,3,2,2],f32>
  }
}
