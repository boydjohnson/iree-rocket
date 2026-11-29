// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize-taps)" %s -o /dev/null \
// RUN:   | FileCheck %s --check-prefix=TAPS
// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" \
// RUN:   --mlir-print-debuginfo --mlir-print-local-scope %s | FileCheck %s
// RUN: iree-compile %s --iree-input-type=onnx --compile-to=input \
// RUN:   --iree-rocket-quantize-ranges=%t.ranges.json -o - \
// RUN:   | FileCheck %s --check-prefix=INPUT

// An int8 section in a float model (device-placement-design.md, contract 2
// and Phase 3): `rocket-compiler --quantize-ranges r.json --place 'npu int8
// nodes: /b/*'` writes `rocket.quantize_sections` (node -> device) on the
// module, and rocket-quantize quantizes only the nodes it names. Here the
// section is /b/Conv, /b/Relu and /b/Add; /a/* and /c/Conv are left to the
// default policy and /d/Add is on the CPU (`rocket.sections`), all float.
//
// The tap list follows the section: /b/Conv's input (its first quantized
// reader quantizes it) and the folded /b/Relu's result. /a/Conv, the first
// onnx.Conv, gets none.
// TAPS: "fingerprint": "19441a338668aa16"
// TAPS: "op": "Conv",
// TAPS-NEXT: "ordinal": 1,
// TAPS: "slot": "input0"
// TAPS: "op": "Relu",
// TAPS-NEXT: "ordinal": 1,
// TAPS: "slot": "result0"
// TAPS-NOT: "op":

// RANGES: {"version": 1, "fingerprint": "19441a338668aa16", "taps": [{"index": 0, "min": 0.0, "max": 2.0}, {"index": 1, "min": 0.0, "max": 5.099999904632568}]}

// The report, per candidate and per node: the float convs say why, and every
// node of the body says what the pass did with it.
// CHECK-DAG: {key = "Conv:0", node = "/a/Conv", reason = "outside the int8 sections (--place)", verdict = "float"}
// CHECK-DAG: {key = "Conv:2", node = "/c/Conv", reason = "outside the int8 sections (--place)", verdict = "float"}
// CHECK-DAG: rocket.quantize_nodes = {"/a/Conv" = "float: outside the int8 sections (--place)", "/a/Relu" = "float: outside the int8 sections (--place)", "/b/Add" = "float: rocket-quantize has no int8 form for Add", "/b/Conv" = "int8", "/b/Relu" = "int8: folded into its producer's quantization", "/c/Conv" = "float: outside the int8 sections (--place)", "/d/Add" = "float: outside the int8 sections (--place)"}
// CHECK-LABEL: func.func @main_graph
//
// /a/* stays float: a float conv with float weights and a float Relu.
// CHECK: %[[A:.+]] = torch.operator "onnx.Conv"(%arg0, %{{.+}}) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) {{.*}} loc("/a/Conv")
// CHECK: %[[AR:.+]] = torch.operator "onnx.Relu"(%[[A]]) {{.*}} loc("/a/Relu")
//
// Into the section: the float tensor's QuantizeLinear is on the consumer's
// side, so it carries /b/Conv's location, not /a/Relu's.
// CHECK: %[[QX:.+]] = torch.operator "onnx.QuantizeLinear"(%[[AR]], {{.*}} -> !torch.vtensor<[1,2,4,4],ui8> loc("/b/Conv")
//
// The section's conv: int8 codes in, int8 weights, its Relu folded into the
// output quantization.
// CHECK: %[[X:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QX]], {{.*}} loc("/b/Conv")
// CHECK: %[[W:.+]] = torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 0 : si64} {{.*}} -> !torch.vtensor<[2,2,1,1],f32> loc("/b/Conv")
// CHECK: %[[B:.+]] = torch.operator "onnx.Conv"(%[[X]], %[[W]]) {{.*}} loc("/b/Conv")
// CHECK: %[[QB:.+]] = torch.operator "onnx.QuantizeLinear"(%[[B]], {{.*}} loc("/b/Conv")
//
// Out of the section: one DequantizeLinear per reading section, each on its
// readers' side. /b/Add, a float op inside the section, shares the one with
// the producer's (the folded Relu's) location; /c/Conv (default policy) and
// /d/Add (the CPU) get their own.
// CHECK-DAG: %[[DQIN:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QB]], {{.*}} loc("/b/Relu")
// CHECK-DAG: %[[DQC:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QB]], {{.*}} loc("/c/Conv")
// CHECK-DAG: %[[DQD:.+]] = torch.operator "onnx.DequantizeLinear"(%[[QB]], {{.*}} loc("/d/Add")
// CHECK-NOT: onnx.Relu
// CHECK: %[[C:.+]] = torch.operator "onnx.Conv"(%[[DQC]], %{{.+}}) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) {{.*}} loc("/c/Conv")
// CHECK: %[[D:.+]] = torch.operator "onnx.Add"(%[[DQD]], %[[C]]) {{.*}} loc("/d/Add")
// CHECK: %[[E:.+]] = torch.operator "onnx.Add"(%[[DQIN]], %[[DQIN]]) {{.*}} loc("/b/Add")
// CHECK: return %[[D]], %[[E]]

// Through iree-compile's input-conversion hook: one int8 conv (the section's)
// and two float ones.
// INPUT-LABEL: util.func public @main_graph$async
// INPUT-NOT: torch.operator
// INPUT: linalg.conv_2d_nchw_fchw {{.*}} tensor<1x2x4x4xf32>, tensor<2x2x1x1xf32>
// INPUT: iree_linalg_ext.quantize_affine
// INPUT: iree_linalg_ext.dequantize_affine
// INPUT: linalg.conv_2d_nchw_fchw
// INPUT: iree_linalg_ext.quantize_affine

module attributes {
  rocket.quantize_sections = {"/b/Conv" = "npu", "/b/Relu" = "npu", "/b/Add" = "npu"},
  rocket.sections = {"/b/Conv" = "npu", "/b/Relu" = "npu", "/b/Add" = "npu", "/d/Add" = "cpu"}
} {
  func.func @main_graph(%arg0: !torch.vtensor<[1,2,4,4],f32>) -> (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>) attributes {torch.onnx_meta.opset_version = 17 : si64} {
    %w0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[1.0]], [[0.5]]], [[[-0.125]], [[1.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %w1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[0.5]], [[0.25]]], [[[-0.5]], [[1.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %w2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[2.0]], [[0.0]]], [[[0.0]], [[2.0]]]]> : tensor<2x2x1x1xf32>} : () -> !torch.vtensor<[2,2,1,1],f32>
    %a = torch.operator "onnx.Conv"(%arg0, %w0) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/a/Conv")
    %ar = torch.operator "onnx.Relu"(%a) : (!torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/a/Relu")
    %b = torch.operator "onnx.Conv"(%ar, %w1) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/b/Conv")
    %br = torch.operator "onnx.Relu"(%b) : (!torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/b/Relu")
    %c = torch.operator "onnx.Conv"(%br, %w2) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2,2,1,1],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/c/Conv")
    %d = torch.operator "onnx.Add"(%br, %c) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/d/Add")
    %e = torch.operator "onnx.Add"(%br, %br) : (!torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> loc("/b/Add")
    return %d, %e : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>
  }
}
