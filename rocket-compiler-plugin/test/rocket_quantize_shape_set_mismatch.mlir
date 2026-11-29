// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s

// Shape-set bodies whose taps do not line up cannot share one ranges file.
// Here the second body also returns the conv's result, so its Relu does not
// fold and its second tap is Conv:0:result0, not Relu:0:result0.

// RANGES: {"version": 1, "fingerprint": "da16ff6772933152", "taps": [{"index": 0, "min": 0.0, "max": 255.0}, {"index": 1, "min": 0.0, "max": 2.549999952316284}]}

// CHECK: error: rocket-quantize: shape-set body @main_graph$4x6 has 2 taps that do not line up with @main_graph$2x2's 2

module {
  func.func @"main_graph$2x2"(%arg0: !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,3,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1.0> : tensor<3x2x1x1xf32>} : () -> !torch.vtensor<[3,2,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,2,2,2],f32>, !torch.vtensor<[3,2,1,1],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,3,2,2],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    return %1 : !torch.vtensor<[1,3,2,2],f32>
  }
  func.func @"main_graph$4x6"(%arg0: !torch.vtensor<[1,2,4,6],f32>) -> (!torch.vtensor<[1,3,4,6],f32>, !torch.vtensor<[1,3,4,6],f32>) {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1.0> : tensor<3x2x1x1xf32>} : () -> !torch.vtensor<[3,2,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,2,4,6],f32>, !torch.vtensor<[3,2,1,1],f32>) -> !torch.vtensor<[1,3,4,6],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,3,4,6],f32>) -> !torch.vtensor<[1,3,4,6],f32>
    return %0, %1 : !torch.vtensor<[1,3,4,6],f32>, !torch.vtensor<[1,3,4,6],f32>
  }
}
