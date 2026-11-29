// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s

// The Clip(0, 6) fold, MobileNetV2's ReLU6: like Relu, the convolution's
// QuantizeLinear takes the Clip output's range ([0, 6] -> scale 6/255, zero
// point 0) and the Clip is dropped; uint8 saturation at the top of the
// calibrated range is the upper clamp. The next convolution reads those
// codes directly, so the Conv -> Clip -> Conv edge is int8 throughout.

// RANGES: {"version": 1, "fingerprint": "b06aec13454161fc", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": 0.0, "max": 6.0}, {"index": 2, "min": -3.0, "max": 3.0}]}

// CHECK: {key = "Clip:0:result0", scale = "0.0235294122", tap = 1 : i64, verdict = "quantized", zero_point = 0 : i64}
// CHECK: {key = "Conv:1:result0", scale = "0.0235294122", tap = 2 : i64, verdict = "quantized", zero_point = 128 : i64}
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[S:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.0235294122> : tensor<f32>}
// CHECK: %[[Z:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<ui8>}
// CHECK: %[[Y0:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[Q0:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y0]], %[[S]], %[[Z]])
// CHECK-NOT: onnx.Clip
// CHECK: %[[X1:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q0]], %[[S]], %[[Z]])
// CHECK: torch.operator "onnx.Conv"(%[[X1]],
// CHECK-NOT: onnx.Clip
// CHECK: return

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
    %none = torch.constant.none
    %w0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.5> : tensor<1x1x1x1xf32>} : () -> !torch.vtensor<[1,1,1,1],f32>
    %w1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<-0.25> : tensor<1x1x1x1xf32>} : () -> !torch.vtensor<[1,1,1,1],f32>
    %lo = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.0> : tensor<f32>} : () -> !torch.vtensor<[],f32>
    %hi = torch.operator "onnx.Constant"() {torch.onnx.value = dense<6.0> : tensor<f32>} : () -> !torch.vtensor<[],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w0) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    %1 = torch.operator "onnx.Clip"(%0, %lo, %hi) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    %2 = torch.operator "onnx.Conv"(%1, %w1) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    return %2 : !torch.vtensor<[1,1,2,2],f32>
  }
}
