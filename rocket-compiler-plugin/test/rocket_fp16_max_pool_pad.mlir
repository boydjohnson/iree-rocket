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

// A ResNet stem's max pool as it arrives on the fp16 path: the -inf pad in
// the channels-last rank-5 form, collapsed, transposed back to NCHW for a
// `pooling_nchw_max`. rocket-fold-conv-pad turns it into the NHWC pool over
// the NHWC tensor and marks the pad, and @match_pooling_nhwc_max_s2_pad1
// hands the padding to the PPU: the dispatch reads the unpadded 112x112.
// CHECK-LABEL: util.func public @stem_pool
// CHECK-NOT: tensor.pad
// CHECK: flow.dispatch @rocket_pooling_max_pad1_executable_s2::{{.*}}(%c112_i32, %c112_i32, %c64_i32, %c3_i32, %c3_i32
// CHECK-NOT: tensor.pad
// CHECK: util.return
util.func public @stem_pool(%x: tensor<1x112x112x64xf32>) -> tensor<1x64x56x56xf32> {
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
  %r = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%t, %w : tensor<1x64x114x114xf32>, tensor<3x3xf32>) outs(%init : tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  util.return %r : tensor<1x64x56x56xf32>
}

// A zero pad is not a max pool's identity: left alone, so the CPU pads and
// the plain NCHW matcher claims the pool.
// CHECK-LABEL: util.func public @zero_pad_declines
// CHECK: tensor.pad
// CHECK-NOT: rocket_pooling_max_pad1_executable_s2
// CHECK: util.return
util.func public @zero_pad_declines(%x: tensor<1x112x112x64xf32>) -> tensor<1x64x56x56xf32> {
  %zero = arith.constant 0.0 : f32
  %neg_inf = arith.constant 0xFF800000 : f32
  %e = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 1, 112, 112, 64] : tensor<1x112x112x64xf32> into tensor<1x1x112x112x64xf32>
  %p = tensor.pad %e low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index, %f: index):
    tensor.yield %zero : f32
  } : tensor<1x1x112x112x64xf32> to tensor<1x1x114x114x64xf32>
  %c = tensor.collapse_shape %p [[0], [1, 2], [3], [4]] : tensor<1x1x114x114x64xf32> into tensor<1x114x114x64xf32>
  %t_empty = tensor.empty() : tensor<1x64x114x114xf32>
  %t = linalg.transpose ins(%c : tensor<1x114x114x64xf32>) outs(%t_empty : tensor<1x64x114x114xf32>) permutation = [0, 3, 1, 2]
  %empty = tensor.empty() : tensor<1x64x56x56xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %w = tensor.empty() : tensor<3x3xf32>
  %r = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%t, %w : tensor<1x64x114x114xf32>, tensor<3x3xf32>) outs(%init : tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  util.return %r : tensor<1x64x56x56xf32>
}

// The stem pool of a model imported with ranged symbolic H/W (`--dim
// height=128:512`): the argument's extents are `util.assume.int`-bounded and
// tied on, every later extent is computed from them in i64, and the pool's
// pad is marked, its layout changed and its dispatch matched all the same.
// That takes rocket-fold-conv-pad's NCHW pool rewrite sizing its tensors
// with values, and `transform.rocket.match.dim_bounds` proving the
// pool's `umax = 8192` through the tie and the arithmetic -- which IREE's
// `dim_bounds`, without integer types, cannot.
// CHECK-LABEL: util.func public @stem_pool_bounded_symbolic
// CHECK-NOT: tensor.pad
// CHECK: flow.dispatch @rocket_pooling_max_pad1_executable_s2::
// CHECK-NOT: tensor.pad
// CHECK: util.return
util.func public @stem_pool_bounded_symbolic(%x: tensor<1x?x?x64xf32>) -> tensor<1x64x?x?xf32> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %neg_inf = arith.constant 0xFF800000 : f32
  %h0 = tensor.dim %x, %c1 : tensor<1x?x?x64xf32>
  %w0 = tensor.dim %x, %c2 : tensor<1x?x?x64xf32>
  %h = util.assume.int %h0<umin = 32, umax = 128> : index
  %w = util.assume.int %w0<umin = 32, umax = 128> : index
  %xt = flow.tensor.tie_shape %x : tensor<1x?x?x64xf32>{%h, %w}
  // Torch computes every extent in i64 (`aten.size.int`), with arithmetic
  // that does not fold away -- here `(x * 2) floordiv 2`, standing in for
  // the stem conv's output-extent formula -- so the bound reaches the pool
  // only through i64 values. IREE's `dim_bounds` rejects those outright;
  // the plugin's matcher follows them.
  %c2_i64x = arith.constant 2 : i64
  %hs = arith.index_cast %h : index to i64
  %ws = arith.index_cast %w : index to i64
  %h2 = arith.muli %hs, %c2_i64x : i64
  %w2 = arith.muli %ws, %c2_i64x : i64
  %hm = arith.floordivsi %h2, %c2_i64x : i64
  %wm = arith.floordivsi %w2, %c2_i64x : i64
  %hx = arith.index_cast %hm : i64 to index
  %wx = arith.index_cast %wm : i64 to index
  %act_empty = tensor.empty(%hx, %wx) : tensor<1x?x?x64xf32>
  %act = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%xt : tensor<1x?x?x64xf32>) outs(%act_empty : tensor<1x?x?x64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %zero = arith.constant 0.000000e+00 : f32
    %m = arith.maximumf %in, %zero : f32
    linalg.yield %m : f32
  } -> tensor<1x?x?x64xf32>
  %e = tensor.expand_shape %act [[0], [1, 2], [3], [4]] output_shape [1, 1, %hx, %wx, 64] : tensor<1x?x?x64xf32> into tensor<1x1x?x?x64xf32>
  %p = tensor.pad %e low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index, %f: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x?x?x64xf32> to tensor<1x1x?x?x64xf32>
  %cl = tensor.collapse_shape %p [[0], [1, 2], [3], [4]] : tensor<1x1x?x?x64xf32> into tensor<1x?x?x64xf32>
  // Torch computes extents in i64 (`aten.size.int`), so the padded extent is
  // index -> i64 -> add -> index, which only the plugin's matcher follows.
  %h64 = arith.index_cast %h : index to i64
  %w64 = arith.index_cast %w : index to i64
  %c2_i64 = arith.constant 2 : i64
  %ph64 = arith.addi %h64, %c2_i64 : i64
  %pw64 = arith.addi %w64, %c2_i64 : i64
  %ph = arith.index_cast %ph64 : i64 to index
  %pw = arith.index_cast %pw64 : i64 to index
  %t_empty = tensor.empty(%ph, %pw) : tensor<1x64x?x?xf32>
  %t = linalg.transpose ins(%cl : tensor<1x?x?x64xf32>) outs(%t_empty : tensor<1x64x?x?xf32>) permutation = [0, 3, 1, 2]
  %oh64 = arith.floordivsi %h64, %c2_i64 : i64
  %ow64 = arith.floordivsi %w64, %c2_i64 : i64
  %oh = arith.index_cast %oh64 : i64 to index
  %ow = arith.index_cast %ow64 : i64 to index
  %empty = tensor.empty(%oh, %ow) : tensor<1x64x?x?xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x64x?x?xf32>) -> tensor<1x64x?x?xf32>
  %win = tensor.empty() : tensor<3x3xf32>
  %r = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%t, %win : tensor<1x64x?x?xf32>, tensor<3x3xf32>) outs(%init : tensor<1x64x?x?xf32>) -> tensor<1x64x?x?xf32>
  util.return %r : tensor<1x64x?x?xf32>
}

// The same pool with no range: nothing bounds the extents, so the matcher's
// `umax = 8192` cannot be proven and the pool stays on the CPU.
// CHECK-LABEL: util.func public @stem_pool_unbounded_symbolic
// CHECK-NOT: flow.dispatch @rocket_pooling
// CHECK: util.return
util.func public @stem_pool_unbounded_symbolic(%x: tensor<1x?x?x64xf32>) -> tensor<1x64x?x?xf32> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %neg_inf = arith.constant 0xFF800000 : f32
  %h = tensor.dim %x, %c1 : tensor<1x?x?x64xf32>
  %w = tensor.dim %x, %c2 : tensor<1x?x?x64xf32>
  %e = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 1, %h, %w, 64] : tensor<1x?x?x64xf32> into tensor<1x1x?x?x64xf32>
  %p = tensor.pad %e low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index, %f: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x?x?x64xf32> to tensor<1x1x?x?x64xf32>
  %cl = tensor.collapse_shape %p [[0], [1, 2], [3], [4]] : tensor<1x1x?x?x64xf32> into tensor<1x?x?x64xf32>
  %ph = arith.addi %h, %c2 : index
  %pw = arith.addi %w, %c2 : index
  %t_empty = tensor.empty(%ph, %pw) : tensor<1x64x?x?xf32>
  %t = linalg.transpose ins(%cl : tensor<1x?x?x64xf32>) outs(%t_empty : tensor<1x64x?x?xf32>) permutation = [0, 3, 1, 2]
  %oh = arith.divui %h, %c2 : index
  %ow = arith.divui %w, %c2 : index
  %empty = tensor.empty(%oh, %ow) : tensor<1x64x?x?xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x64x?x?xf32>) -> tensor<1x64x?x?xf32>
  %win = tensor.empty() : tensor<3x3xf32>
  %r = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%t, %win : tensor<1x64x?x?xf32>, tensor<3x3xf32>) outs(%init : tensor<1x64x?x?xf32>) -> tensor<1x64x?x?xf32>
  util.return %r : tensor<1x64x?x?xf32>
}

// The same stem pool from a model imported in f16 (the fp16 ONNX exports):
// @match_pooling_nhwc_max_s2_pad1_f16 claims it. The tensor is already the
// PPU's precision, so the dispatch reads the unpadded f16 input with no
// narrowing in front of it and no widening after it.
// CHECK-LABEL: util.func public @stem_pool_f16
// CHECK-NOT: tensor.pad
// CHECK-NOT: arith.truncf
// CHECK: flow.dispatch @rocket_pooling_max_pad1_executable_s2::{{.*}}(%c112_i32, %c112_i32, %c64_i32, %c3_i32, %c3_i32, %c0_i32, %{{.+}}) {{.*}} tensor<1x?x?x?xf16>{%c112, %c112, %c64}) -> tensor<1x?x?x?xf16>
// CHECK-NOT: arith.extf
// CHECK-NOT: tensor.pad
// CHECK: util.return
util.func public @stem_pool_f16(%x: tensor<1x112x112x64xf16>) -> tensor<1x64x56x56xf16> {
  %neg_inf = arith.constant 0xFC00 : f16
  %e = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 1, 112, 112, 64] : tensor<1x112x112x64xf16> into tensor<1x1x112x112x64xf16>
  %p = tensor.pad %e low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index, %f: index):
    tensor.yield %neg_inf : f16
  } : tensor<1x1x112x112x64xf16> to tensor<1x1x114x114x64xf16>
  %c = tensor.collapse_shape %p [[0], [1, 2], [3], [4]] : tensor<1x1x114x114x64xf16> into tensor<1x114x114x64xf16>
  %t_empty = tensor.empty() : tensor<1x64x114x114xf16>
  %t = linalg.transpose ins(%c : tensor<1x114x114x64xf16>) outs(%t_empty : tensor<1x64x114x114xf16>) permutation = [0, 3, 1, 2]
  %empty = tensor.empty() : tensor<1x64x56x56xf16>
  %init = linalg.fill ins(%neg_inf : f16) outs(%empty : tensor<1x64x56x56xf16>) -> tensor<1x64x56x56xf16>
  %w = tensor.empty() : tensor<3x3xf16>
  %r = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%t, %w : tensor<1x64x114x114xf16>, tensor<3x3xf16>) outs(%init : tensor<1x64x56x56xf16>) -> tensor<1x64x56x56xf16>
  util.return %r : tensor<1x64x56x56xf16>
}
