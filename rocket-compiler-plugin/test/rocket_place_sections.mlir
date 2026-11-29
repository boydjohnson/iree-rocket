// RUN: iree-compile %s \
// RUN:   --iree-preprocessing-transform-spec-filename=%S/../target/Rocket/rocket_conv2d_transform_spec.mlir \
// RUN:   --iree-hal-target-device=rocket_device=rocket \
// RUN:   --iree-hal-target-device=cpu_device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic \
// RUN:   --iree-hal-default-device=cpu_device \
// RUN:   --iree-hal-indirect-command-buffers=false \
// RUN:   --compile-to=preprocessing \
// RUN:   --mlir-print-op-generic=false \
// RUN:   -o - | FileCheck %s

// `rocket-compiler --place` writes `rocket.sections` on the module: ONNX node
// name -> the device a placement rule chose (device-placement-design.md,
// Phase 2). `transform.rocket.match.admitted` and
// `transform.rocket.match.dim_bounds` decline an op whose location names a
// node placed off the NPU, so the CPU keeps it; a node placed on the NPU, or
// by no rule at all, is matched as before.
module attributes {rocket.sections = {"/cpu/MatMul" = "cpu", "/npu/MatMul" = "npu", "/cpu/MaxPool" = "cpu"}} {

// Through `admitted`: the same classifier matmul twice. The one a rule put on
// the CPU stays a linalg.matmul.
// CHECK-LABEL: util.func public @matmul_placed_on_cpu
// CHECK: linalg.matmul
// CHECK-NOT: flow.dispatch @rocket_matmul_executable
// CHECK: util.return
util.func public @matmul_placed_on_cpu(
    %lhs: tensor<1x1792xf32>,
    %rhs: tensor<1792x1001xf32>,
    %init: tensor<1x1001xf32>) -> tensor<1x1001xf32> {
  %result = linalg.matmul
      ins(%lhs, %rhs : tensor<1x1792xf32>, tensor<1792x1001xf32>)
      outs(%init : tensor<1x1001xf32>) -> tensor<1x1001xf32> loc("/cpu/MatMul")
  util.return %result : tensor<1x1001xf32>
}

// CHECK-LABEL: util.func public @matmul_placed_on_npu
// CHECK-NOT: linalg.matmul
// CHECK: flow.dispatch @rocket_matmul_executable
// CHECK: util.return
util.func public @matmul_placed_on_npu(
    %lhs: tensor<1x1792xf32>,
    %rhs: tensor<1792x1001xf32>,
    %init: tensor<1x1001xf32>) -> tensor<1x1001xf32> {
  %result = linalg.matmul
      ins(%lhs, %rhs : tensor<1x1792xf32>, tensor<1792x1001xf32>)
      outs(%init : tensor<1x1001xf32>) -> tensor<1x1001xf32> loc("/npu/MatMul")
  util.return %result : tensor<1x1001xf32>
}

// A node no rule names keeps the default policy: the NPU claims it.
// CHECK-LABEL: util.func public @matmul_unplaced
// CHECK: flow.dispatch @rocket_matmul_executable
// CHECK: util.return
util.func public @matmul_unplaced(
    %lhs: tensor<1x1792xf32>,
    %rhs: tensor<1792x1001xf32>,
    %init: tensor<1x1001xf32>) -> tensor<1x1001xf32> {
  %result = linalg.matmul
      ins(%lhs, %rhs : tensor<1x1792xf32>, tensor<1792x1001xf32>)
      outs(%init : tensor<1x1001xf32>) -> tensor<1x1001xf32> loc("/other/MatMul")
  util.return %result : tensor<1x1001xf32>
}

// Through `dim_bounds`: the pooling matchers carry no `admitted`. Without the
// rule this pool is claimed by @match_pooling_nhwc_max_s2_pad1
// (rocket_fp16_max_pool_pad.mlir).
// CHECK-LABEL: util.func public @max_pool_placed_on_cpu
// CHECK-NOT: flow.dispatch @rocket_pooling
// CHECK: util.return
util.func public @max_pool_placed_on_cpu(%x: tensor<1x112x112x64xf32>) -> tensor<1x64x56x56xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %e = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 1, 112, 112, 64] : tensor<1x112x112x64xf32> into tensor<1x1x112x112x64xf32>
  %p = tensor.pad %e low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index, %f: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x112x112x64xf32> to tensor<1x1x114x114x64xf32>
  %c = tensor.collapse_shape %p [[0], [1, 2], [3], [4]] : tensor<1x1x114x114x64xf32> into tensor<1x114x114x64xf32>
  %t_empty = tensor.empty() : tensor<1x64x114x114xf32>
  %t = linalg.transpose ins(%c : tensor<1x114x114x64xf32>) outs(%t_empty : tensor<1x64x114x114xf32>) permutation = [0, 3, 1, 2]
  %empty = tensor.empty() : tensor<1x64x56x56xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %w = tensor.empty() : tensor<3x3xf32>
  %r = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%t, %w : tensor<1x64x114x114xf32>, tensor<3x3xf32>) outs(%init : tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32> loc("/cpu/MaxPool")
  util.return %r : tensor<1x64x56x56xf32>
}

}
