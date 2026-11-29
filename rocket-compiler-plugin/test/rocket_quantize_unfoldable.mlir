// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json exclude=my_relu})" %s \
// RUN:   | FileCheck %s

// A Relu/Clip folds only when the fold would really clamp; otherwise it
// stays a float op on the dequantized conv output, which keeps its own
// range. This is the script's `unfoldable_activations`: ORT's QOperator
// quantizer deletes every Relu/Clip on a quantized tensor but only makes the
// clamp real (adjust_tensor_ranges) for a single-consumer input, and a range
// always includes 0, so a Clip bound past 0 would be lost. Each case is
// reported, and --quantize-exclude (here by ONNX node name) reports itself.

// RANGES: {"version": 1, "fingerprint": "9e96f5a07bd361ac", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": -2.0, "max": 2.0}, {"index": 2, "min": -3.0, "max": 3.0}, {"index": 3, "min": -4.0, "max": 4.0}, {"index": 4, "min": -5.0, "max": 5.0}]}

// CHECK-DAG: {key = "Relu:0", reason = "its input has other consumers", verdict = "float"}
// CHECK-DAG: {key = "Clip:0", reason = "clamp bound not constant", verdict = "float"}
// CHECK-DAG: {key = "Clip:1", reason = "range excludes 0", verdict = "float"}
// CHECK-DAG: {key = "Relu:1", node = "my_relu", reason = "--quantize-exclude", verdict = "float"}
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Y0:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[Q0:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y0]],
// CHECK: %[[F0:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q0]],
// CHECK: torch.operator "onnx.Relu"(%[[F0]])
// CHECK: %[[Y1:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[Q1:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y1]],
// CHECK: %[[F1:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q1]],
// CHECK: torch.operator "onnx.Clip"(%[[F1]], %arg1,
// CHECK: %[[Y2:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[Q2:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y2]],
// CHECK: %[[F2:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q2]],
// CHECK: torch.operator "onnx.Clip"(%[[F2]],
// CHECK: %[[Y3:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[Q3:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y3]],
// CHECK: %[[F3:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q3]],
// CHECK: torch.operator "onnx.Relu"(%[[F3]])

!t = !torch.vtensor<[1,1,2,2],f32>
!w = !torch.vtensor<[1,1,1,1],f32>
module {
  func.func @main_graph(%arg0: !t, %arg1: !torch.vtensor<[],f32>) -> (!t, !t, !t, !t, !t) {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.5> : tensor<1x1x1x1xf32>} : () -> !w
    %lo = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1.0> : tensor<f32>} : () -> !torch.vtensor<[],f32>
    %hi = torch.operator "onnx.Constant"() {torch.onnx.value = dense<6.0> : tensor<f32>} : () -> !torch.vtensor<[],f32>
    // The conv output has a second consumer.
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!t, !w) -> !t
    %1 = torch.operator "onnx.Relu"(%0) : (!t) -> !t
    %s = torch.operator "onnx.Sigmoid"(%0) : (!t) -> !t
    // A bound that is a graph input, not a constant.
    %2 = torch.operator "onnx.Conv"(%arg0, %w) : (!t, !w) -> !t
    %3 = torch.operator "onnx.Clip"(%2, %arg1, %hi) : (!t, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>) -> !t
    // Clip(1, 6): the range always includes 0, so the bound at 1 would go.
    %4 = torch.operator "onnx.Conv"(%arg0, %w) : (!t, !w) -> !t
    %5 = torch.operator "onnx.Clip"(%4, %lo, %hi) : (!t, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>) -> !t
    %6 = torch.operator "onnx.Conv"(%arg0, %w) : (!t, !w) -> !t
    %7 = torch.operator "onnx.Relu"(%6) : (!t) -> !t loc("my_relu")
    return %s, %1, %3, %5, %7 : !t, !t, !t, !t, !t
  }
}
