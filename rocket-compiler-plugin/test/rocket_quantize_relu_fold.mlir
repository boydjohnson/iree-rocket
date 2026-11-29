// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps)" %s -o /dev/null \
// RUN:   | FileCheck %s --check-prefix=TAPS
// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s
// RUN: iree-compile %s --iree-input-type=onnx --compile-to=input \
// RUN:   --iree-rocket-quantize-ranges=%t.ranges.json -o - \
// RUN:   | FileCheck %s --check-prefix=INPUT

// The Relu fold (agent-docs/quantize-in-compiler-design.md): the conv's
// QuantizeLinear takes the Relu *output's* range, zero point 0, and the Relu
// is dropped -- the uint8 saturation is the clamp. The ranges are ORT's
// float32 calibration minima and maxima; the expected scales are ORT 1.28's
// compute_scale_zp on them: [-1, 1] -> 2/255 with zero point 128, and the
// Relu's [0, 5.1] -> 0.02 with zero point 0.
//
// The tap list is what calibration fills in: the graph input (the conv's
// first quantized reader quantizes it) and the Relu output, by program
// order.
// TAPS: "fingerprint": "2f8d8f6136583701"
// TAPS: "op": "Conv",
// TAPS-NEXT: "ordinal": 0,
// TAPS-NEXT: "shape": [
// TAPS: "slot": "input0"
// TAPS: "op": "Relu",
// TAPS-NEXT: "ordinal": 0,
// TAPS: "slot": "result0"

// RANGES: {"version": 1, "fingerprint": "2f8d8f6136583701", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": 0.0, "max": 5.099999904632568}]}

// CHECK: rocket.quantize_decisions = [{key = "Conv:0:input0", scale = "0.00784313772", tap = 0 : i64, verdict = "quantized", zero_point = 128 : i64}, {key = "Relu:0:result0", scale = "0.0199999996", tap = 1 : i64, verdict = "quantized", zero_point = 0 : i64}]
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[XS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.00784313772> : tensor<f32>}
// CHECK: %[[XZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<128> : tensor<ui8>}
// CHECK: %[[QX:.+]] = torch.operator "onnx.QuantizeLinear"(%arg0, %[[XS]], %[[XZ]]) {{.*}} -> !torch.vtensor<[1,2,4,4],ui8>
// CHECK: %[[YS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<2.000000e-02> : tensor<f32>}
// CHECK: %[[YZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<ui8>}
// CHECK: %[[X:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QX]], %[[XS]], %[[XZ]])
// CHECK: %[[W:.+]] = torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 0 : si64} {{.*}} -> !torch.vtensor<[2,2,1,1],f32>
// CHECK: %[[B:.+]] = torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 0 : si64} {{.*}} -> !torch.vtensor<[2],f32>
// CHECK: %[[Y:.+]] = torch.operator "onnx.Conv"(%[[X]], %[[W]], %[[B]])
// CHECK: %[[QY:.+]] = torch.operator "onnx.QuantizeLinear"(%[[Y]], %[[YS]], %[[YZ]])
// CHECK: %[[OUT:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QY]], %[[YS]], %[[YZ]])
// CHECK-NOT: onnx.Relu
// CHECK: return %[[OUT]]

// The same through iree-compile's input-conversion hook, where
// rocket-compiler runs it: torch-mlir lowers the Q/DQ ops it wrote like any
// imported QDQ model's.
// INPUT: rocket.quantize_decisions
// INPUT-LABEL: util.func public @main_graph$async
// INPUT-NOT: torch.operator
// INPUT: arith.constant dense<{{\[\[\[\[}}127]], {{\[\[}}64]]], {{\[\[\[}}-16]], {{\[\[}}127]]]]> : tensor<2x2x1x1xi8>
// INPUT: arith.constant dense<[8096, -4048]> : tensor<2xi32>
// INPUT: iree_linalg_ext.quantize_affine
// INPUT: linalg.conv_2d_nchw_fchw
// INPUT: iree_linalg_ext.quantize_affine

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[1.0]], [[0.5]]], [[[-0.25]], [[2.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %b = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[0.5, -0.5]> : tensor<2xf32>} : () -> !torch.vtensor<[2],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w, %b) {torch.onnx.kernel_shape = [1 : si64, 1 : si64]} : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,4,4],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32>
    return %1 : !torch.vtensor<[1,2,4,4],f32>
  }
}
