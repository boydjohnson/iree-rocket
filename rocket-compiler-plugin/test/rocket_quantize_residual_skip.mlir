// RUN: sed -n 's|^// RANGES-SKIP: ||p' %s > %t.skip.json
// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.skip.json residual-skip=true})" %s \
// RUN:   | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s --check-prefix=FLOAT

// --quantize-residual-skip (the script's `quantize_residual_skips`): a
// residual Add's float operand that is also quantized for a convolution is
// read back through that quantization, so both Add operands are int8 -- the
// form Rocket's int8 EW add takes. The conv-output operand already is. The
// option is part of the tap list's fingerprint, so each run has its own
// ranges file.

// RANGES-SKIP: {"version": 1, "fingerprint": "ce3db7f44156e522", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": -2.0, "max": 2.0}]}
// RANGES: {"version": 1, "fingerprint": "7daf96bd0ca7d165", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": -2.0, "max": 2.0}]}

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[QX:.+]] = torch.operator "onnx.QuantizeLinear"(%arg0,
// CHECK: %[[SKIP:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QX]],
// CHECK: %[[C:.+]] = torch.operator "onnx.Conv"
// CHECK: %[[QY:.+]] = torch.operator "onnx.QuantizeLinear"(%[[C]],
// CHECK: %[[Y:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QY]],
// CHECK: torch.operator "onnx.Add"(%[[Y]], %[[SKIP]])

// FLOAT-LABEL: func.func @main_graph
// FLOAT: %[[C:.+]] = torch.operator "onnx.Conv"
// FLOAT: %[[QY:.+]] = torch.operator "onnx.QuantizeLinear"(%[[C]],
// FLOAT: %[[Y:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QY]],
// FLOAT: torch.operator "onnx.Add"(%[[Y]], %arg0)

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.5> : tensor<1x1x1x1xf32>} : () -> !torch.vtensor<[1,1,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    %1 = torch.operator "onnx.Add"(%0, %arg0) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    return %1 : !torch.vtensor<[1,1,2,2],f32>
  }
}
