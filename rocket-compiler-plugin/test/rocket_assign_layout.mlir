// RUN: iree-opt %s --pass-pipeline='builtin.module(rocket-assign-layout)' \
// RUN:   | FileCheck %s

// The trailing layout push constant every Rocket target declares with
// `runtime_layout` is rewritten from the shim's literal 0 to
// `packed_inputs | (checked_inputs << 8) | (packed_readers << 16)`: bit i of
// the low byte set when input binding i reads its producer's cube in place,
// bit i of the next byte when that is decided again at dispatch, the high
// half the number of Rocket dispatches that read this result that way. Every edge
// and every reader count also lands in `rocket.layout_decisions` on the
// function, for the audit. COMPILER_ROADMAP.md 6.2.

#rocket_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "fp16",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#pooling_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 2 : i32, stride_y = 2 : i32,
  pad_left = 0 : i32, pad_top = 0 : i32, pad_right = 0 : i32, pad_bottom = 0 : i32,
  method = "max",
  precision = "fp16",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

#conv_layout = #hal.pipeline.layout<constants = 7, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>
#pool_layout = #hal.pipeline.layout<constants = 6, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

module {
  hal.executable private @conv_exec {
    hal.executable.variant public @v1 target(#rocket_target) {
      hal.executable.export public @conv ordinal(0) layout(#conv_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @conv() {
          return
        }
      }
    }
  }
  hal.executable private @pool_exec {
    hal.executable.variant public @v1 target(#pooling_target) {
      hal.executable.export public @pool ordinal(0) layout(#pool_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @pool() {
          return
        }
      }
    }
  }

  // conv A (16x16, 64 -> 64 fp16) -> reshape -> conv B (64 -> 128): B's
  // input reads A's cube (bit 0), and A's only reader takes it (count 1).
  // B's result is returned, so B's count is 0; B's input from A is packed.
  // CHECK-LABEL: util.func public @chain
  // CHECK-SAME: rocket.layout_decisions = [
  // CHECK-SAME: {binding = 0 : i64, edge = "input", kind = "conv2d", loc = {{.+}}, producer = "argument", reason = "the value is a function argument", site = "conv_exec::conv", verdict = "dense"}
  // CHECK-SAME: {binding = 0 : i64, edge = "input", kind = "conv2d", loc = {{.+}}, producer = "conv_exec::conv", reason = "geometries identical", site = "conv_exec::conv", verdict = "packed"}
  util.func public @chain(%input: tensor<1x16x16x64xf16>, %f1: tensor<1x1x64x64xf16>, %f2: tensor<1x1x64x128xf16>, %bias: tensor<64xf16>, %bias2: tensor<128xf16>) -> tensor<1x16x16x128xf16> {
    %c16 = arith.constant 16 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    // A: input is an argument (bit 0 clear); one packed reader -> 1 << 16.
    // CHECK: %[[A_WORD:.+]] = arith.constant 65536 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[A_WORD]],
    %a = flow.dispatch @conv_exec::@v1::@conv(%c16, %c16, %c64, %c64, %c1, %c1, %zero, %input, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x16x16x64xf16>, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x16x16x64xf16>
    %a_r = flow.tensor.reshape %a : tensor<1x16x16x64xf16> -> tensor<1x16x16x64xf16>
    // B: input packed (bit 0); returned, so no packed readers.
    // CHECK: %[[B_WORD:.+]] = arith.constant 1 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[B_WORD]],
    %b = flow.dispatch @conv_exec::@v1::@conv(%c16, %c16, %c64, %c128, %c1, %c1, %zero, %a_r, %f2, %bias2) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x16x16x64xf16>, tensor<1x1x64x128xf16>, tensor<128xf16>) -> tensor<1x16x16x128xf16>
    util.return %b : tensor<1x16x16x128xf16>
  }

  // A 7x7 max pool feeding a conv: the PPU strides its surfaces by 52, the
  // conv packs at 49, so the edge is dense with that reason, and the pool's
  // reader count is 0. The pool's own input from a conv on 14x14 (196
  // pixels, a multiple of four) is packed.
  // CHECK-LABEL: util.func public @stride_mismatch
  // CHECK-SAME: producer = "pool_exec::pool", reason = "producer surfaces 52 pixels apart, consumer packs at 49", site = "conv_exec::conv", verdict = "dense"
  util.func public @stride_mismatch(%input: tensor<1x14x14x64xf16>, %f1: tensor<1x1x64x64xf16>, %bias: tensor<64xf16>) -> tensor<1x7x7x64xf16> {
    %c14 = arith.constant 14 : i32
    %c7 = arith.constant 7 : i32
    %c64 = arith.constant 64 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    // CHECK: %[[C_WORD:.+]] = arith.constant 65536 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[C_WORD]],
    %c = flow.dispatch @conv_exec::@v1::@conv(%c14, %c14, %c64, %c64, %c1, %c1, %zero, %input, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x14x14x64xf16>, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x14x14x64xf16>
    // Pool: input packed (bit 0), no packed readers (the conv below cannot
    // take a 52-stride cube).
    // CHECK: %[[P_WORD:.+]] = arith.constant 1 : i32
    // CHECK: flow.dispatch @pool_exec::@v1::@pool(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[P_WORD]],
    %p = flow.dispatch @pool_exec::@v1::@pool(%c14, %c14, %c64, %c2, %c2, %zero, %c) : (i32, i32, i32, i32, i32, i32, tensor<1x14x14x64xf16>) -> tensor<1x7x7x64xf16>
    // CHECK: %[[D_WORD:.+]] = arith.constant 0 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[D_WORD]],
    %d = flow.dispatch @conv_exec::@v1::@conv(%c7, %c7, %c64, %c64, %c1, %c1, %zero, %p, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x7x7x64xf16>, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x7x7x64xf16>
    util.return %d : tensor<1x7x7x64xf16>
  }

  // Two Rocket readers of one result: both packed, count 2. A third reader
  // that is not a Rocket dispatch would make it 0.
  // CHECK-LABEL: util.func public @fan_out
  util.func public @fan_out(%input: tensor<1x8x8x64xf16>, %f1: tensor<1x1x64x64xf16>, %bias: tensor<64xf16>) -> (tensor<1x8x8x64xf16>, tensor<1x8x8x64xf16>) {
    %c8 = arith.constant 8 : i32
    %c64 = arith.constant 64 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    // CHECK: %[[E_WORD:.+]] = arith.constant 131072 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[E_WORD]],
    %e = flow.dispatch @conv_exec::@v1::@conv(%c8, %c8, %c64, %c64, %c1, %c1, %zero, %input, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x8x8x64xf16>, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x8x8x64xf16>
    %x = flow.dispatch @conv_exec::@v1::@conv(%c8, %c8, %c64, %c64, %c1, %c1, %zero, %e, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x8x8x64xf16>, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x8x8x64xf16>
    %y = flow.dispatch @conv_exec::@v1::@conv(%c8, %c8, %c64, %c64, %c1, %c1, %zero, %e, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x8x8x64xf16>, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x8x8x64xf16>
    util.return %x, %y : tensor<1x8x8x64xf16>, tensor<1x8x8x64xf16>
  }

  // Symbolic extents: the width and height push constants are computed (a
  // model imported with symbolic H/W), so no cube's pixel count is known.
  // conv -> conv still chains: both sides describe one buffer and their
  // pixel widths match, so their pixel counts do too. The record says why.
  // CHECK-LABEL: util.func public @symbolic_chain
  // CHECK-SAME: producer = "conv_exec::conv", reason = "geometries identical (symbolic extents: one buffer, equal pixel widths)", site = "conv_exec::conv", verdict = "packed"
  util.func public @symbolic_chain(%input: tensor<1x?x?x64xf16>, %h: index, %w: index, %f1: tensor<1x1x64x64xf16>, %f2: tensor<1x1x64x128xf16>, %bias: tensor<64xf16>, %bias2: tensor<128xf16>) -> tensor<1x?x?x128xf16> {
    %h32 = arith.index_cast %h : index to i32
    %w32 = arith.index_cast %w : index to i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    // CHECK: %[[SA_WORD:.+]] = arith.constant 65536 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[SA_WORD]],
    %a = flow.dispatch @conv_exec::@v1::@conv(%w32, %h32, %c64, %c64, %c1, %c1, %zero, %input, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x?x?x64xf16>{%h, %w}, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x?x?x64xf16>{%h, %w}
    // CHECK: %[[SB_WORD:.+]] = arith.constant 1 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[SB_WORD]],
    %b = flow.dispatch @conv_exec::@v1::@conv(%w32, %h32, %c64, %c128, %c1, %c1, %zero, %a, %f2, %bias2) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x?x?x64xf16>{%h, %w}, tensor<1x1x64x128xf16>, tensor<128xf16>) -> tensor<1x?x?x128xf16>{%h, %w}
    util.return %b : tensor<1x?x?x128xf16>
  }

  // A symbolic max pool feeding a conv: the PPU rounds its surface stride up
  // to four pixels and the conv packs at the exact count, and with symbolic
  // extents nothing proves the count a multiple of four. The two agree
  // whenever it is one, so the edge is packed *if matching*: the conv's word
  // sets bit 0 and its checked bit 8 (257), and the pool counts the conv as
  // a packed reader (1 << 16). The driver compares the real geometries at
  // dispatch and repacks when they differ.
  // CHECK-LABEL: util.func public @symbolic_pool_stride_checked_at_dispatch
  // CHECK-SAME: producer = "pool_exec::pool", reason = "packed if the pixel count is a multiple of four, checked at dispatch (symbolic extents: producer surfaces 4 pixels apart, consumer packs at 1 at 1x1)", site = "conv_exec::conv", verdict = "packed"
  util.func public @symbolic_pool_stride_checked_at_dispatch(%input: tensor<1x?x?x64xf16>, %h: index, %w: index, %ph: index, %pw: index, %f1: tensor<1x1x64x64xf16>, %bias: tensor<64xf16>) -> tensor<1x?x?x64xf16> {
    %h32 = arith.index_cast %h : index to i32
    %w32 = arith.index_cast %w : index to i32
    %ph32 = arith.index_cast %ph : index to i32
    %pw32 = arith.index_cast %pw : index to i32
    %c64 = arith.constant 64 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    // CHECK: %[[SP_WORD:.+]] = arith.constant 65536 : i32
    // CHECK: flow.dispatch @pool_exec::@v1::@pool(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[SP_WORD]],
    %p = flow.dispatch @pool_exec::@v1::@pool(%w32, %h32, %c64, %c2, %c2, %zero, %input) : (i32, i32, i32, i32, i32, i32, tensor<1x?x?x64xf16>{%h, %w}) -> tensor<1x?x?x64xf16>{%ph, %pw}
    // CHECK: %[[SD_WORD:.+]] = arith.constant 257 : i32
    // CHECK: flow.dispatch @conv_exec::@v1::@conv(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[SD_WORD]],
    %d = flow.dispatch @conv_exec::@v1::@conv(%pw32, %ph32, %c64, %c64, %c1, %c1, %zero, %p, %f1, %bias) : (i32, i32, i32, i32, i32, i32, i32, tensor<1x?x?x64xf16>{%ph, %pw}, tensor<1x1x64x64xf16>, tensor<64xf16>) -> tensor<1x?x?x64xf16>{%ph, %pw}
    util.return %d : tensor<1x?x?x64xf16>
  }
}
