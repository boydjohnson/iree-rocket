// RUN: iree-opt %s --pass-pipeline='builtin.module(rocket-keep-const-dispatches-at-runtime)' \
// RUN:   | FileCheck %s
// RUN: iree-opt %s --pass-pipeline='builtin.module(rocket-keep-const-dispatches-at-runtime, iree-util-hoist-into-globals)' \
// RUN:   | FileCheck %s --check-prefix=HOIST

// A Rocket dispatch whose operands are all constants is const-expr, and
// const-eval would JIT it for the host, where @rocket_device does not
// exist (`undefined global: @rocket_device`: SigLIP's pooling probe, DETR's
// object queries). The pass puts a util.optimization_barrier on its first
// tensor operand; nothing else changes. Under hoisting the constants are
// still hoisted and the Rocket dispatch is not.

#rocket_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "matmul", precision = "fp16"
}>
#cpu_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>

#layout = #hal.pipeline.layout<constants = 1, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

module {
  hal.executable private @rocket_exec {
    hal.executable.variant public @v1 target(#rocket_target) {
      hal.executable.export public @matmul ordinal(0) layout(#layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @matmul() {
          return
        }
      }
    }
  }
  hal.executable private @cpu_exec {
    hal.executable.variant public @v1 target(#cpu_target) {
      hal.executable.export public @matmul ordinal(0) layout(#layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @matmul() {
          return
        }
      }
    }
  }

  // Both operands constant: the first tensor operand gets the barrier.
  // CHECK-LABEL: util.func public @constant
  // CHECK: %[[PROBE:.+]] = arith.constant dense<1.000000e+00> : tensor<4x8xf16>
  // CHECK: %[[KEPT:.+]] = util.optimization_barrier %[[PROBE]] : tensor<4x8xf16>
  // CHECK: flow.dispatch @rocket_exec::@v1::@matmul(%{{.+}}, %[[KEPT]], %{{.+}})
  // HOIST-LABEL: util.func public @constant
  // HOIST: util.optimization_barrier
  // HOIST: flow.dispatch @rocket_exec::@v1::@matmul
  util.func public @constant(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %zero = arith.constant 0 : i32
    %probe = arith.constant dense<1.0> : tensor<4x8xf16>
    %weight = arith.constant dense<2.0> : tensor<8x8xf16>
    %q = flow.dispatch @rocket_exec::@v1::@matmul(%zero, %probe, %weight) {stream.affinity = #hal.device.affinity<@rocket_device>} : (i32, tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
    %sum = arith.addf %x, %q : tensor<4x8xf16>
    util.return %sum : tensor<4x8xf16>
  }

  // An argument operand: runtime work already, left alone.
  // CHECK-LABEL: util.func public @runtime
  // CHECK-NOT: util.optimization_barrier
  // CHECK: util.return
  util.func public @runtime(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %zero = arith.constant 0 : i32
    %weight = arith.constant dense<2.0> : tensor<8x8xf16>
    %q = flow.dispatch @rocket_exec::@v1::@matmul(%zero, %x, %weight) {stream.affinity = #hal.device.affinity<@rocket_device>} : (i32, tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
    util.return %q : tensor<4x8xf16>
  }

  // Two constant dispatches in a chain: only the first needs a barrier, the
  // second reads its result and is runtime work from then on.
  // CHECK-LABEL: util.func public @chain
  // CHECK: util.optimization_barrier
  // CHECK: %[[FIRST:.+]] = flow.dispatch @rocket_exec::@v1::@matmul
  // CHECK-NOT: util.optimization_barrier
  // CHECK: flow.dispatch @rocket_exec::@v1::@matmul(%{{.+}}, %[[FIRST]], %{{.+}})
  util.func public @chain(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %zero = arith.constant 0 : i32
    %probe = arith.constant dense<1.0> : tensor<4x8xf16>
    %weight = arith.constant dense<2.0> : tensor<8x8xf16>
    %q = flow.dispatch @rocket_exec::@v1::@matmul(%zero, %probe, %weight) {stream.affinity = #hal.device.affinity<@rocket_device>} : (i32, tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
    %k = flow.dispatch @rocket_exec::@v1::@matmul(%zero, %q, %weight) {stream.affinity = #hal.device.affinity<@rocket_device>} : (i32, tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
    %sum = arith.addf %x, %k : tensor<4x8xf16>
    util.return %sum : tensor<4x8xf16>
  }

  // A CPU dispatch over constants is const-eval's to fold, as before.
  // CHECK-LABEL: util.func public @cpu
  // CHECK-NOT: util.optimization_barrier
  // CHECK: util.return
  // HOIST-LABEL: util.func public @cpu
  // HOIST-NOT: flow.dispatch @cpu_exec
  // HOIST: util.return
  util.func public @cpu(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %zero = arith.constant 0 : i32
    %probe = arith.constant dense<1.0> : tensor<4x8xf16>
    %weight = arith.constant dense<2.0> : tensor<8x8xf16>
    %q = flow.dispatch @cpu_exec::@v1::@matmul(%zero, %probe, %weight) : (i32, tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
    %sum = arith.addf %x, %q : tensor<4x8xf16>
    util.return %sum : tensor<4x8xf16>
  }
}
