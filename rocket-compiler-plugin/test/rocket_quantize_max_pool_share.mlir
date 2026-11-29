// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s

// MaxPool stays a float op between a DequantizeLinear and a QuantizeLinear,
// and that QuantizeLinear takes the pool *input's* scale and zero point
// (the script's `share_maxpool_quantization`): max commutes with a monotone
// dequantization, so the pair is exactly a max pool on the codes, which is
// what `rocket-fuse-int8-max-pool` claims.
//
// The pool output is still a tap: the next conv's int32 bias is quantized
// against the pool output's *own* scale (0.02 here) and dequantized with the
// shared one (0.01), because ORT computes the bias before the script
// rewrites the scale. The gated reference models carry exactly that, so it
// is reproduced: bias 1.0 / (0.02 * w_scale 1.0) = 50, bias scale 0.01.

// RANGES: {"version": 1, "fingerprint": "f11c510299125ca4", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": 0.0, "max": 2.549999952316284}, {"index": 2, "min": 0.0, "max": 5.099999904632568}, {"index": 3, "min": -1.0, "max": 1.0}]}

// CHECK: {key = "Relu:0:result0", scale = "0.00999999978", tap = 1 : i64, verdict = "quantized", zero_point = 0 : i64}
// CHECK: {key = "Conv:1:input0", reason = "MaxPool output: shares its input's scale and zero point", scale = "0.00999999978", tap = 2 : i64, verdict = "quantized", zero_point = 0 : i64}
// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: torch.operator "onnx.Constant"() {torch.onnx.value = dense<50> : tensor<1xsi32>}
// CHECK-DAG: torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.00999999977> : tensor<1xf32>}
// CHECK: %[[Y0:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[Q0:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y0]],
// CHECK: %[[F0:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q0]],
// CHECK: %[[P:.+]] = torch.operator "onnx.MaxPool"(%[[F0]])
// CHECK: %[[QP:.+]] = torch.operator "onnx.QuantizeLinear"(%[[P]],
// CHECK: %[[X1:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QP]],
// CHECK: torch.operator "onnx.Conv"(%[[X1]],

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
    %w0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.5> : tensor<1x1x1x1xf32>} : () -> !torch.vtensor<[1,1,1,1],f32>
    %w1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<127.0> : tensor<1x1x1x1xf32>} : () -> !torch.vtensor<[1,1,1,1],f32>
    %b1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1.0> : tensor<1xf32>} : () -> !torch.vtensor<[1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w0) : (!torch.vtensor<[1,1,4,4],f32>, !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,4,4],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,4,4],f32>
    %2 = torch.operator "onnx.MaxPool"(%1) {torch.onnx.kernel_shape = [2 : si64, 2 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    %3 = torch.operator "onnx.Conv"(%2, %w1, %b1) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,1,1],f32>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    return %3 : !torch.vtensor<[1,1,2,2],f32>
  }
}
