// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps)" %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TAPS

// A shape set (`import_onnx.py --dim height=...,... --dim width=...,...`):
// one body per specialization. Every body is quantized from the same ranges.
// The file's fingerprint is the 4x6 body's -- the shape calibration ran at,
// here deliberately not the first body -- and the 2x2 body has the same taps
// at other extents. Both bodies' conv 0 quantize the same weight with the
// same scales, so they name one int8 resource, and the model's weights stay
// stored once.
//
// The tap list itself belongs to one shape, so rocket-quantize-taps refuses
// the set and points at the single-shape import.

// RANGES: {"version": 1, "fingerprint": "8b086d0b7c68adfa", "taps": [{"index": 0, "min": 0.0, "max": 255.0}, {"index": 1, "min": 0.0, "max": 2.549999952316284}]}

// CHECK: module attributes {rocket.quantize_decisions = [{key = "Conv:0:input0", scale = "1", tap = 0 : i64, verdict = "quantized", zero_point = 0 : i64}, {key = "Relu:0:result0", scale = "0.00999999978", tap = 1 : i64, verdict = "quantized", zero_point = 0 : i64}],
// CHECK-LABEL: func.func @main_graph$2x2
// CHECK: torch.operator "onnx.QuantizeLinear"(%arg0,
// CHECK: dense_resource<rocket_quantize_conv0_weight> : tensor<3x2x1x1xsi8>
// CHECK: torch.operator "onnx.Conv"
// CHECK-NOT: onnx.Relu
// CHECK-LABEL: func.func @main_graph$4x6
// CHECK: torch.operator "onnx.QuantizeLinear"(%arg0,
// CHECK: dense_resource<rocket_quantize_conv0_weight> : tensor<3x2x1x1xsi8>
// CHECK: torch.operator "onnx.Conv"
// CHECK-NOT: onnx.Relu
// CHECK: dialect_resources
// CHECK-NOT: rocket_quantize_conv0_weight_
// CHECK: rocket_quantize_conv0_weight: "0x010000007F0200007FC0"
// CHECK-NOT: rocket_quantize_conv0_weight_{{[0-9]}}

// TAPS: rocket-quantize-taps: 2 functions hold ONNX ops (a shape set); list the taps of the single-shape import

module attributes {rocket.shape_set = {entry = "main_graph", bodies = []}} {
  func.func @"main_graph$2x2"(%arg0: !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,3,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<w> : tensor<3x2x1x1xf32>} : () -> !torch.vtensor<[3,2,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,2,2,2],f32>, !torch.vtensor<[3,2,1,1],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,3,2,2],f32>) -> !torch.vtensor<[1,3,2,2],f32>
    return %1 : !torch.vtensor<[1,3,2,2],f32>
  }
  func.func @"main_graph$4x6"(%arg0: !torch.vtensor<[1,2,4,6],f32>) -> !torch.vtensor<[1,3,4,6],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<w> : tensor<3x2x1x1xf32>} : () -> !torch.vtensor<[3,2,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,2,4,6],f32>, !torch.vtensor<[3,2,1,1],f32>) -> !torch.vtensor<[1,3,4,6],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,3,4,6],f32>) -> !torch.vtensor<[1,3,4,6],f32>
    return %1 : !torch.vtensor<[1,3,4,6],f32>
  }
}

// Weights [[127, 2.5], [0, 0], [1, -0.5]]: per-channel codes [127, 2],
// [0, 0], [127, -64] (scale 1/127, -63.5 rounds to even).
{-#
  dialect_resources: {
    builtin: {
      w: "0x040000000000FE420000204000000000000000000000803F000000BF"
    }
  }
#-}
