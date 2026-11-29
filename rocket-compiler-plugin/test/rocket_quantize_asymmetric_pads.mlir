// RUN: sed -n 's|^// RANGES: ||p' %s > %t.ranges.json
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json per-tensor=true})" %s \
// RUN:   | FileCheck %s --check-prefix=TENSOR
// RUN: iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.ranges.json})" %s \
// RUN:   | FileCheck %s --check-prefix=CHANNEL

// A conv with asymmetric pads ([0, 0, 1, 1], TF-style SAME at stride 2) is
// quantized, not left float as `quantize_onnx_int8.py` does by default.
//
// The script's exclusion guards torch-mlir's QLinearConv lowering, which
// still segfaults on these (a null aten.pad value for a quantized dtype).
// Per-channel convs are QDQ already and import as a float onnx.Conv, so the
// rule is dropped there. Per-tensor, this one conv is written as
// DQ(x), DQ(w), DQ(b) -> Conv -> Q with scalar scales instead of as a
// QLinearConv: ORT computes the two spellings bit-identically, and the codes
// below are ORT 1.28's QOperator QLinearConv's (per_channel=False, ranges
// pinned with TensorQuantOverrides). The bias scale is x_scale * w_scale,
// QLinearConv's meaning of its int32 bias.

// RANGES: {"version": 1, "fingerprint": "3717bd9d5b155390", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": -2.0, "max": 2.0}]}

// TENSOR-LABEL: func.func @main_graph
// TENSOR-NOT: onnx.QLinearConv
// TENSOR: %[[W:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_weight> : tensor<2x1x3x3xsi8>}
// TENSOR: %[[WS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.00787401571> : tensor<f32>}
// TENSOR: %[[WZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<si8>}
// TENSOR: %[[B:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense_resource<rocket_quantize_conv0_bias> : tensor<2xsi32>}
// TENSOR: %[[BS:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<6.17569895E-5> : tensor<f32>}
// TENSOR: %[[BZ:.+]] = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<si32>}
// TENSOR: %[[DX:.+]] = torch.operator "onnx.DequantizeLinear"
// TENSOR: %[[DW:.+]] = torch.operator "onnx.DequantizeLinear"(%[[W]], %[[WS]], %[[WZ]]) :
// TENSOR: %[[DB:.+]] = torch.operator "onnx.DequantizeLinear"(%[[B]], %[[BS]], %[[BZ]]) :
// TENSOR: %[[C:.+]] = torch.operator "onnx.Conv"(%[[DX]], %[[DW]], %[[DB]]) {{{.*}}torch.onnx.pads = [0 : si64, 0 : si64, 1 : si64, 1 : si64]
// TENSOR: torch.operator "onnx.QuantizeLinear"(%[[C]],
// TENSOR: rocket_quantize_conv0_weight: "0x010000007F40C020815F0040E0C07F2040408110E07F"
// TENSOR: rocket_quantize_conv0_bias: "0x04000000A01F000030F0FFFF"

// CHANNEL-LABEL: func.func @main_graph
// CHANNEL: torch.operator "onnx.DequantizeLinear"({{.*}}) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[2,1,3,3],si8>
// CHANNEL: torch.operator "onnx.Conv"({{.*}}) {{{.*}}torch.onnx.pads = [0 : si64, 0 : si64, 1 : si64, 1 : si64]
// CHANNEL: torch.operator "onnx.QuantizeLinear"

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,2,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[[[[1.0, 0.5, -0.5], [0.25, -1.0, 0.75], [0.0, 0.5, -0.25]]], [[[-0.5, 1.0, 0.25], [0.5, 0.5, -1.0], [0.125, -0.25, 1.0]]]]> : tensor<2x1x3x3xf32>} : () -> !torch.vtensor<[2,1,3,3],f32>
    %b = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[0.5, -0.25]> : tensor<2xf32>} : () -> !torch.vtensor<[2],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w, %b) {torch.onnx.kernel_shape = [3 : si64, 3 : si64], torch.onnx.pads = [0 : si64, 0 : si64, 1 : si64, 1 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,1,4,4],f32>, !torch.vtensor<[2,1,3,3],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,2,2],f32>
    return %0 : !torch.vtensor<[1,2,2,2],f32>
  }
}
