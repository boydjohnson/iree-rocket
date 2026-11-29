// RUN: iree-opt %s --pass-pipeline='builtin.module(rocket-assign-sections{gpu-device=gpu_device cpu-device=cpu_device})' \
// RUN:   | FileCheck %s
// RUN: iree-compile %s \
// RUN:   --compile-to=preprocessing --mlir-print-debuginfo -o - \
// RUN:   | iree-opt --mlir-print-debuginfo --pass-pipeline='builtin.module(rocket-assign-sections{gpu-device=gpu_device cpu-device=cpu_device})' \
// RUN:   | iree-compile - \
// RUN:   --compile-from=preprocessing --compile-to=flow --mlir-print-debuginfo -o - \
// RUN:   | iree-opt --pass-pipeline='builtin.module(rocket-pin-unclaimed-dispatches{gpu-device=gpu_device})' \
// RUN:   | FileCheck %s --check-prefix=PINNED

// A GPU section beside a CPU fallback (`rocket-compiler --gpu --cpu --place
// 'gpu op: Softmax'`; device-placement-design.md, Phase 4). The softmax's
// node is on the GPU; the matmul before it and the add after it are not
// placed, so they fall back to the CPU. The section pass puts a transfer on
// each edge that crosses (one in, one out), links the two devices and puts
// the module's inputs and outputs on the GPU; the pin then puts the softmax's
// dispatch on the GPU and the rest on the CPU.
//
// The module declares its own two devices, a local llvm-cpu one and a local
// VMVX one: the passes read names, not backends, and this keeps the test off
// a Vulkan-enabled compiler. They have to differ, or iree-util-fold-globals
// merges the two globals into one. Each stage prints locations, which carry
// the node names.

// CHECK: module attributes
// CHECK-SAME: stream.topology = #hal.device.topology<links = [
// CHECK-SAME: (@gpu_device -> @cpu_device = {unified_memory = true, transparent_access = true})
// CHECK-SAME: (@cpu_device -> @gpu_device = {unified_memory = true, transparent_access = true})
module attributes {
    rocket.sections = {"/softmax/Softmax" = "gpu"},
    stream.affinity.default = #hal.device.affinity<@cpu_device>} {

util.global private @cpu_device = #hal.device.target<"local", [
  #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64">
]> : !hal.device
util.global private @gpu_device = #hal.device.target<"local", [
  #hal.executable.target<"vmvx", "vmvx-bytecode-fb">
]> : !hal.device

// CHECK-LABEL: util.func public @main
// CHECK: %[[MM:.+]] = linalg.matmul
// CHECK: %[[IN:.+]] = flow.tensor.transfer %[[MM]] : tensor<4x8xf32> to #hal.device.affinity<@gpu_device>
// CHECK: %[[SM:.+]] = linalg.softmax dimension(1) ins(%[[IN]] : tensor<4x8xf32>)
// CHECK: %[[OUT:.+]] = flow.tensor.transfer %[[SM]] : tensor<4x8xf32> to #hal.device.affinity<@cpu_device>
// CHECK: linalg.generic {{.+}} ins(%[[OUT]], %[[OUT]] :
// CHECK-NOT: flow.tensor.transfer
// CHECK: util.return

// The module's inputs and outputs go on the GPU, the lead device a caller
// allocates from.
// PINNED-LABEL: util.func public @main
// PINNED: hal.tensor.import on(#hal.device.affinity<@gpu_device>)
// PINNED: hal.tensor.import on(#hal.device.affinity<@gpu_device>)
// PINNED: flow.dispatch @{{.+}}matmul{{.+}} {stream.affinity = #hal.device.affinity<@cpu_device>}
// PINNED: flow.tensor.transfer {{.+}} to #hal.device.affinity<@gpu_device>
// PINNED: flow.dispatch @{{.+}}softmax{{.+}} {stream.affinity = #hal.device.affinity<@gpu_device>}
// PINNED: flow.tensor.transfer {{.+}} to #hal.device.affinity<@cpu_device>
// PINNED: flow.dispatch @{{.+}} {stream.affinity = #hal.device.affinity<@cpu_device>}
// PINNED: hal.tensor.export on(#hal.device.affinity<@gpu_device>)
util.func public @main(%lhs: tensor<4x16xf32>, %rhs: tensor<16x8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x8xf32>) -> tensor<4x8xf32>
  %mm = linalg.matmul
      ins(%lhs, %rhs : tensor<4x16xf32>, tensor<16x8xf32>)
      outs(%init : tensor<4x8xf32>) -> tensor<4x8xf32> loc("/fc/MatMul")
  // The softmax's `outs` is a tensor.empty: placed with its consumer, so it
  // gets no transfer.
  %softmax = linalg.softmax dimension(1)
      ins(%mm : tensor<4x8xf32>)
      outs(%empty : tensor<4x8xf32>) -> tensor<4x8xf32> loc("/softmax/Softmax")
  %sum = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%softmax, %softmax : tensor<4x8xf32>, tensor<4x8xf32>)
      outs(%empty : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %out: f32):
      %add = arith.addf %a, %b : f32
      linalg.yield %add : f32
  } -> tensor<4x8xf32> loc("/add/Add")
  util.return %sum : tensor<4x8xf32>
}

}
