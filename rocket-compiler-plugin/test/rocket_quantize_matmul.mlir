// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json matmul=true})" %s \
// RUN:   | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps{matmul=true})" %s \
// RUN:   | FileCheck %s --check-prefix=TAPS
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps)" %s \
// RUN:   | FileCheck %s --check-prefix=OFF

// --quantize-matmul writes MatMul and Gemm the way ORT's `quantize_static`
// does for a transformer (QDQ, S8S8, per-channel, op types MatMul and
// Gemm); agent-docs/int8-matmul-plan.md:
//
// - every activation input and output gets one int8 QuantizeLinear and one
//   DequantizeLinear, and *every* reader of the tensor reads that
//   DequantizeLinear, the float Add here included;
// - a quantized result read by another MatMul is not quantized again: both
//   operands of the second MatMul read the first one's DequantizeLinear;
// - a constant weight is int8 symmetric per channel, axis 1 of a MatMul's
//   [K, N], axis 0 of a Gemm's with transB;
// - a Gemm bias is int32 at x_scale * w_scale[n], behind a DequantizeLinear
//   on axis 0.
//
// The int8 activation parameters are ORT's compute_scale_zp with qmin -128:
// [-1, 3] gives scale 4 / 255 and zero point round(-128 + 63.75) = -64.

// RANGES: {"version": 1, "fingerprint": "dba92d8ca18ab789", "taps": [{"index": 0, "min": -1.0, "max": 3.0}, {"index": 1, "min": -2.0, "max": 2.0}, {"index": 2, "min": -4.0, "max": 4.0}, {"index": 3, "min": -1.0, "max": 3.0}, {"index": 4, "min": -2.0, "max": 2.0}]}

// TAPS: "matmul": true
// TAPS-COUNT-5: "index":
// OFF-NOT: "matmul"
// OFF: "taps": []

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: %[[ZP:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<-64> : tensor<si8>}
// CHECK-DAG: %[[SC:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.0156862754> : tensor<f32>}
// CHECK: %[[QX:.+]] = torch.operator "onnx.QuantizeLinear"(%arg0, %[[SC]], %[[ZP]]) : {{.*}} -> !torch.vtensor<[1,2,3],si8>
// CHECK: %[[DX:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QX]], %[[SC]], %[[ZP]])
// CHECK: %[[DW:.+]] = torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 1 : si64} : (!torch.vtensor<[3,2],si8>
// CHECK: %[[M0:.+]] = torch.operator "onnx.MatMul"(%[[DX]], %[[DW]])
// CHECK: %[[Q0:.+]] = torch.operator "onnx.QuantizeLinear"(%[[M0]], {{.*}}) -> !torch.vtensor<[1,2,2],si8>
// CHECK: %[[D0:.+]] = torch.operator "onnx.DequantizeLinear"(%[[Q0]],
// CHECK: %[[M1:.+]] = torch.operator "onnx.MatMul"(%[[D0]], %[[D0]])
// CHECK: torch.operator "onnx.QuantizeLinear"(%[[M1]], {{.*}}) -> !torch.vtensor<[1,2,2],si8>
// CHECK: torch.operator "onnx.Add"(%[[DX]], %[[DX]])
// CHECK: %[[DG:.+]] = torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[2,3],si8>
// CHECK: %[[DB:.+]] = torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[2],si32>
// CHECK: torch.operator "onnx.Gemm"({{.*}}, %[[DG]], %[[DB]])
// CHECK: rocket_quantize_matmul0_weight:
// CHECK: rocket_quantize_matmul1_weight:

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,2,3],f32>, %arg1: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[1,2,2],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[2,2],f32>) {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[1.0, -0.5], [0.25, 2.0], [-1.0, 0.5]]> : tensor<3x2xf32>} : () -> !torch.vtensor<[3,2],f32>
    %wg = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[0.5, -1.0, 0.25], [2.0, 0.125, -0.75]]> : tensor<2x3xf32>} : () -> !torch.vtensor<[2,3],f32>
    %bg = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[0.5, -0.25]> : tensor<2xf32>} : () -> !torch.vtensor<[2],f32>
    %0 = torch.operator "onnx.MatMul"(%arg0, %w) : (!torch.vtensor<[1,2,3],f32>, !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[1,2,2],f32>
    %1 = torch.operator "onnx.MatMul"(%0, %0) : (!torch.vtensor<[1,2,2],f32>, !torch.vtensor<[1,2,2],f32>) -> !torch.vtensor<[1,2,2],f32>
    %2 = torch.operator "onnx.Add"(%arg0, %arg0) : (!torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) -> !torch.vtensor<[1,2,3],f32>
    %3 = torch.operator "onnx.Gemm"(%arg1, %wg, %bg) {torch.onnx.transB = 1 : si64} : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[2,2],f32>
    return %1, %2, %3 : !torch.vtensor<[1,2,2],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[2,2],f32>
  }
}
