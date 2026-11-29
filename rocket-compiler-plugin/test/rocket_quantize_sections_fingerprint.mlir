// RUN: sed -n 's|^// JSON1: ||p' %s > %t.one.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.one.json})" %s -o /dev/null
// RUN: sed 's|"/b/Conv" = "npu", "/b/Relu" = "npu"}|"/b/Conv" = "npu", "/b/Relu" = "npu", "/b/Add" = "npu"}|' %s > %t.wider.mlir
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps)" %t.wider.mlir -o /dev/null \
// RUN:   | FileCheck %s --check-prefix=SAME-TAPS
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.one.json})" %t.wider.mlir -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WIDER
// RUN: sed '/rocket.quantize_sections/d' %s > %t.whole.mlir
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.one.json})" %t.whole.mlir -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WHOLE
// RUN: sed 's|"/b/Conv" = "npu", "/b/Relu" = "npu"}|"/b/Conv" = "gpu", "/b/Relu" = "gpu"}|' %s > %t.gpu.mlir
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps)" %t.gpu.mlir -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GPU
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.one.json})" %t.gpu.mlir -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GPU

// The sections are in the ranges file's fingerprint
// (device-placement-design.md, Phase 3): `calibrate` and the compile must be
// given the same --place rules, and a file calibrated for other sections is
// refused, by the same check that refuses one from another import.

// JSON1: {"version": 1, "fingerprint": "46e38fc486691eb2", "taps": [{"index": 0, "min": 0.0, "max": 2.0}, {"index": 1, "min": 0.0, "max": 5.099999904632568}]}

// Adding /b/Add to the section moves no tap: it has no int8 form here. The
// fingerprint still changes, so the file is refused.
// SAME-TAPS: "fingerprint": "[[WIDE:[0-9a-f]+]]"
// SAME-TAPS: "ordinal": 1,
// SAME-TAPS: "slot": "input0"
// SAME-TAPS: "ordinal": 1,
// SAME-TAPS: "slot": "result0"
// SAME-TAPS-NOT: "slot":
// WIDER: rocket-quantize: '{{.*}}' was made for tap list 46e38fc486691eb2, but this module and these options give {{[0-9a-f]+}} (2 taps)

// Without the attribute the whole model is quantized: more taps, another
// fingerprint.
// WHOLE: was made for tap list 46e38fc486691eb2, but this module and these options give {{[0-9a-f]+}} (3 taps)

// The GPU is float-only (contract 2): an int8 section there is refused by
// both passes, before any tap is listed or range read. rocket-compiler
// refuses `gpu int8` itself; this is the plugin's own check.
// GPU: rocket-quantize: ONNX node '/b/Conv' is in an int8 section on the gpu, and the GPU is float-only

module attributes {
  rocket.quantize_sections = {"/b/Conv" = "npu", "/b/Relu" = "npu"}
} {
  func.func @main_graph(%arg0: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    %w0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[1.0]], [[0.5]]], [[[-0.125]], [[1.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %w1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[0.5]], [[0.25]]], [[[-0.5]], [[1.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %a = torch.operator "onnx.Conv"(%arg0, %w0) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/a/Conv")
    %ar = torch.operator "onnx.Relu"(%a) : (!torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/a/Relu")
    %b = torch.operator "onnx.Conv"(%ar, %w1) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/b/Conv")
    %br = torch.operator "onnx.Relu"(%b) : (!torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/b/Relu")
    %e = torch.operator "onnx.Add"(%br, %br) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/b/Add")
    return %e : !torch.vtensor<[1,2,4,4],f32>
  }
}
