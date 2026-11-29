// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json per-tensor=true})" %s \
// RUN:   | FileCheck %s

// per-tensor=true (`--quantize-per-tensor`, the script's --no-per-channel):
// each conv becomes the onnx.QLinearConv ORT 1.28's QOperator quantizer
// writes, codes in and codes out, with one symmetric int8 weight scale, an
// int32 bias with no scale operand, and no Q/DQ between the two convs.
//
// conv0's weight [2.54e-9, -1e-9, 5e-10] has scale 2e-11, so the int32 bias
// [1, -8.3194..., 2.5] at x_scale 1 overflows and ORT's
// _adjust_weight_scale_for_int32_bias raises the one scale against the
// bias's absmax, then requantizes the whole weight. Its per-tensor branch is
// float64 from the start; the per-channel branch's float32 epsilon would give
// 3.8744252e-9 here, not 3.87442478e-9. The bias value was picked so the two
// differ.
//
// Every expected byte below is ORT 1.28's own `quantize_static(...,
// QuantFormat.QOperator, per_channel=False)` on the same model, with these
// ranges pinned by TensorQuantOverrides.

// RANGES: {"version": 1, "fingerprint": "b7fe0bae42fe64fe", "taps": [{"index": 0, "min": 0.0, "max": 255.0}, {"index": 1, "min": 0.0, "max": 2.549999952316284}, {"index": 2, "min": -1.0, "max": 1.0}]}

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[XS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1.000000e+00> : tensor<f32>}
// CHECK: %[[XZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<ui8>}
// CHECK: %[[X:.+]] = torch.operator "onnx.QuantizeLinear"(%arg0, %[[XS]], %[[XZ]])
// CHECK: %[[W0:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_weight> : tensor<3x1x1x1xsi8>}
// CHECK: %[[WS0:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<3.87442478E-9> : tensor<f32>}
// CHECK: %[[WZ0:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<si8>}
// CHECK: %[[YS0:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.00999999977> : tensor<f32>}
// CHECK: %[[YZ0:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<ui8>}
// CHECK: %[[B0:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_bias> : tensor<3xsi32>}
// CHECK: %[[W1:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv1_weight> : tensor<2x3x1x1xsi8>}
// CHECK: %[[WS1:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.0236220472> : tensor<f32>}
// CHECK: %[[WZ1:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<si8>}
// CHECK: %[[YS1:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.00784313772> : tensor<f32>}
// CHECK: %[[YZ1:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<128> : tensor<ui8>}
// CHECK: %[[C0:.+]] = torch.operator "onnx.QLinearConv"(%[[X]], %[[XS]], %[[XZ]], %[[W0]], %[[WS0]], %[[WZ0]], %[[YS0]], %[[YZ0]], %[[B0]]) {torch.onnx.group = 1 : si64} : ({{.*}}) -> !torch.vtensor<[1,3,2,2],ui8>
// CHECK-NOT: onnx.Relu
// CHECK-NOT: onnx.DequantizeLinear
// CHECK: %[[C1:.+]] = torch.operator "onnx.QLinearConv"(%[[C0]], %[[YS0]], %[[YZ0]], %[[W1]], %[[WS1]], %[[WZ1]], %[[YS1]], %[[YZ1]]) : ({{.*}}) -> !torch.vtensor<[1,2,2,2],ui8>
// CHECK: %[[Y:.+]] = torch.operator "onnx.DequantizeLinear"(%[[C1]], %[[YS1]], %[[YZ1]])
// CHECK: return %[[Y]]
// CHECK: rocket_quantize_conv0_weight: "0x01000000010000"
// CHECK: rocket_quantize_conv0_bias: "0x040000002E56620F6F46038073D77526"
// CHECK: rocket_quantize_conv1_weight: "0x0100000015F5052A6A81"

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,2,2,2],f32> {
    %w0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[2.54e-9]]], [[[-1.0e-9]]], [[[0.5e-9]]]]> : tensor<3x1x1x1xf32>} : () -> !torch.vtensor<[3,1,1,1],f32>
    %b0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[1.0, -8.319432258605957, 2.5]> : tensor<3xf32>} : () -> !torch.vtensor<[3],f32>
    %w1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[0.5]], [[-0.25]], [[0.125]]], [[[1.0]], [[2.5]], [[-3.0]]]]> : tensor<2x3x1x1xf32>} : () -> !torch.vtensor<[2,3,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w0, %b0) {torch.onnx.group = 1 : si64} : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[3,1,1,1],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,3,2,2],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    %2 = torch.operator "onnx.Conv"(%1, %w1) : (!torch.vtensor<[1,3,2,2],f32>, !torch.vtensor<[2,3,1,1],f32>) -> !torch.vtensor<[1,2,2,2],f32>
    return %2 : !torch.vtensor<[1,2,2,2],f32>
  }
}
