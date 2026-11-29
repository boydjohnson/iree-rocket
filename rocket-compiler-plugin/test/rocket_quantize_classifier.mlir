// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json classifier=true})" %s \
// RUN:   | FileCheck %s

// --quantize-classifier: the ResNet tail Relu(Add(conv, skip)) ->
// GlobalAveragePool -> Flatten -> Gemm, as the script writes it.
//   * The Add whose Relu only the pool reads is quantized (QLinearAdd,
//     expanded to DQ -> Add -> Q) with the Relu's range, and the Relu folds.
//   * The pool is DQ -> GlobalAveragePool -> Q with its own output range.
//   * Flatten runs on the codes (ORT's Direct8BitOp).
//   * The Gemm becomes a QLinearMatMul against transpose(B), its weight
//     quantized per tensor ([[1, 2], [-3, 4], [0.5, 127]]: scale 1, codes
//     transposed [[1, -3, 0], [2, 4, 127]], 0.5 -> 0 half to even), then
//     DequantizeLinear with the product's range and the float bias Add.

// RANGES: {"version": 1, "fingerprint": "aa1b4fa63f0e7c30", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": -2.0, "max": 2.0}, {"index": 2, "min": 0.0, "max": 3.0}, {"index": 3, "min": 0.0, "max": 1.5}, {"index": 4, "min": -8.0, "max": 8.0}]}

// CHECK: {key = "Relu:0:result0", {{.*}}tap = 2
// CHECK: {key = "GlobalAveragePool:0:result0", {{.*}}tap = 3
// CHECK: {key = "Gemm:0:product", {{.*}}tap = 4
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[QX:.+]] = torch.operator "onnx.QuantizeLinear"(%arg0,
// CHECK: %[[QC:.+]] = torch.operator "onnx.QuantizeLinear"
// CHECK: %[[A:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QC]],
// CHECK: %[[B:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QX]],
// CHECK: %[[SUM:.+]] = torch.operator "onnx.Add"(%[[A]], %[[B]])
// CHECK: %[[QS:.+]] = torch.operator "onnx.QuantizeLinear"(%[[SUM]],
// CHECK-NOT: onnx.Relu
// CHECK: %[[P:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QS]],
// CHECK: %[[POOL:.+]] = torch.operator "onnx.GlobalAveragePool"(%[[P]])
// CHECK: %[[QP:.+]] = torch.operator "onnx.QuantizeLinear"(%[[POOL]],
// CHECK: %[[FLAT:.+]] = torch.operator "onnx.Flatten"(%[[QP]]) {torch.onnx.axis = 1 : si64} : (!torch.vtensor<[1,2,1,1],ui8>) -> !torch.vtensor<[1,2],ui8>
// CHECK: %[[MM:.+]] = torch.operator "onnx.QLinearMatMul"(%[[FLAT]], {{.*}}) : (!torch.vtensor<[1,2],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>, !torch.vtensor<[2,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[1,3],ui8>
// CHECK: %[[LOGITS:.+]] = torch.operator "onnx.DequantizeLinear"(%[[MM]],
// CHECK: %[[OUT:.+]] = torch.operator "onnx.Add"(%[[LOGITS]], %{{.+}}) : (!torch.vtensor<[1,3],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[1,3],f32>
// CHECK-NOT: onnx.Gemm
// CHECK: return %[[OUT]]
// CHECK: rocket_quantize_classifier_weight: "0x0100000001FD0002047F"

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,3],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[0.5]], [[0.25]]], [[[-0.5]], [[1.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %fc = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[1.0, 2.0], [-3.0, 4.0], [0.5, 127.0]]> : tensor<3x2xf32>} : () -> !torch.vtensor<[3,2],f32>
    %fcb = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[0.1, 0.2, 0.3]> : tensor<3xf32>} : () -> !torch.vtensor<[3],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,2,2,2],f32>, !torch.vtensor<[2,2,1,1],f32>) -> !torch.vtensor<[1,2,2,2],f32>
    %1 = torch.operator "onnx.Add"(%0, %arg0) : (!torch.vtensor<[1,2,2,2],f32>, !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,2,2,2],f32>
    %2 = torch.operator "onnx.Relu"(%1) : (!torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,2,2,2],f32>
    %3 = torch.operator "onnx.GlobalAveragePool"(%2) : (!torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,2,1,1],f32>
    %4 = torch.operator "onnx.Flatten"(%3) {torch.onnx.axis = 1 : si64} : (!torch.vtensor<[1,2,1,1],f32>) -> !torch.vtensor<[1,2],f32>
    %5 = torch.operator "onnx.Gemm"(%4, %fc, %fcb) {torch.onnx.alpha = 1.000000e+00 : f32, torch.onnx.beta = 1.000000e+00 : f32, torch.onnx.transB = 1 : si64} : (!torch.vtensor<[1,2],f32>, !torch.vtensor<[3,2],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[1,3],f32>
    return %5 : !torch.vtensor<[1,3],f32>
  }
}
