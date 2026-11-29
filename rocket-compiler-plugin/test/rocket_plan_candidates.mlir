// RUN: iree-opt %s --pass-pipeline='builtin.module(util.func(rocket-plan-candidates))' 2>/dev/null \
// RUN:   | FileCheck %s
// RUN: iree-opt %s --pass-pipeline='builtin.module(util.func(rocket-plan-candidates))' 2>&1 >/dev/null \
// RUN:   | FileCheck %s --check-prefix=REMARK

// The shared planner's verdict on each candidate, recorded on the function
// (first RUN) and, for refusals and deferrals, as a remark on the op
// (second RUN; diagnostics precede the module, so they are checked apart).
// The shapes sit on the matcher boundaries so this doubles as the parity
// corpus for COMPILER_ROADMAP.md section 2: a shape the matchers claim must
// be one the planner accepts, and here it is.
//
// Each record also carries what section 3's report prints: the precision
// rung the decision was reached on, a `limit` class saying whether a refusal
// is the shape, the semantics, a hardware bound or an unmeasured
// configuration, and the hardware-job and column counts of an accepted plan
// -- one dispatch site, `jobs` standalone hardware jobs.

// The channel ceiling itself is accepted; at 7x7 the coefficient working
// set splits the CBUF 4/8 and the rows tile. The split was 5/7 while this
// case sat at Cin 3584 -- a wider Cin charges more coefficient residency, so
// the partition moving is the expected consequence of the 2026-09-09 raise
// and not a regression.
// CHECK-LABEL: util.func public @pointwise_at_the_channel_ceiling
// CHECK-SAME: rocket.plan_decisions = [{columns = 1 : i64, decision = "tiled", detail = "cbuf 4/8, tiles {{[0-9]+}}, columns 1", jobs = {{[0-9]+}} : i64, kind = "dense_conv2d", layout = "nhwc", limit = "none", loc = #loc{{[0-9]*}}, precision = "fp16", shape = "7x7 Cin 4096 Cout 4096 k1x1 s1", status = "ok"}]
util.func public @pointwise_at_the_channel_ceiling(
    %input: tensor<1x7x7x4096xf16>,
    %filter: tensor<1x1x4096x4096xf16>,
    %init: tensor<1x7x7x4096xf32>) -> tensor<1x7x7x4096xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x7x7x4096xf16>, tensor<1x1x4096x4096xf16>)
      outs(%init : tensor<1x7x7x4096xf32>) -> tensor<1x7x7x4096xf32>
  util.return %0 : tensor<1x7x7x4096xf32>
}

// A small pointwise conv is one job.
// CHECK-LABEL: util.func public @pointwise_is_direct
// CHECK-SAME: decision = "direct", detail = "cbuf {{[0-9]+}}/{{[0-9]+}}"
// CHECK-SAME: jobs = 1 : i64
// CHECK-SAME: limit = "none"
// CHECK-SAME: precision = "fp16", shape = "14x14 Cin 88 Cout 528 k1x1 s1"
util.func public @pointwise_is_direct(
    %input: tensor<1x14x14x88xf16>,
    %filter: tensor<1x1x88x528xf16>,
    %init: tensor<1x14x14x528xf32>) -> tensor<1x14x14x528xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x14x14x88xf16>, tensor<1x1x88x528xf16>)
      outs(%init : tensor<1x14x14x528xf32>) -> tensor<1x14x14x528xf32>
  util.return %0 : tensor<1x14x14x528xf32>
}

// One past the ceiling: register-representable, no capture backing. The
// matchers' dim_bounds decline it too; that agreement is the point.
// REMARK: remark: rocket-plan: cpu [unvalidated_configuration] dense_conv2d 7x7 Cin 4097 Cout 64 k1x1 s1: input channels must be 1..=4096
// CHECK-LABEL: util.func public @pointwise_past_the_channel_ceiling
// CHECK-SAME: decision = "cpu"
// CHECK-SAME: limit = "validation"
// CHECK-SAME: status = "unvalidated_configuration"
util.func public @pointwise_past_the_channel_ceiling(
    %input: tensor<1x7x7x4097xf16>,
    %filter: tensor<1x1x4097x64xf16>,
    %init: tensor<1x7x7x64xf32>) -> tensor<1x7x7x64xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x7x7x4097xf16>, tensor<1x1x4097x64xf16>)
      outs(%init : tensor<1x7x7x64xf32>) -> tensor<1x7x7x64xf32>
  util.return %0 : tensor<1x7x7x64xf32>
}

// A stride-2 3x3 over an explicitly padded 225x225 stem input: several row
// tiles, so the decision is "tiled" with the split spelled out.
// CHECK-LABEL: util.func public @strided_stem_is_tiled
// CHECK-SAME: decision = "tiled", detail = "cbuf {{[0-9]+}}/{{[0-9]+}}, tiles {{[0-9]+}}, columns 1"
// CHECK-SAME: shape = "225x225 Cin 3 Cout 32 k3x3 s2"
util.func public @strided_stem_is_tiled(
    %input: tensor<1x225x225x3xf16>,
    %filter: tensor<3x3x3x32xf16>,
    %init: tensor<1x112x112x32xf32>) -> tensor<1x112x112x32xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%input, %filter : tensor<1x225x225x3xf16>, tensor<3x3x3x32xf16>)
      outs(%init : tensor<1x112x112x32xf32>) -> tensor<1x112x112x32xf32>
  util.return %0 : tensor<1x112x112x32xf32>
}

// The stride-dropping bug's signature: a 225x225 input whose op claims a
// 112x112 output at stride 1. linalg's verifier only checks the input is
// large enough, so it passes; the planner derives 223x223 and disputes it.
// REMARK: remark: rocket-plan: cpu [invalid_shape] dense_conv2d 225x225 Cin 32 Cout 32 k3x3 s1: output extent 112x112 disagrees with the 223x223 the planner derives
// CHECK-LABEL: util.func public @output_extent_disagrees
// CHECK-SAME: decision = "cpu"
// CHECK-SAME: limit = "shape"
// CHECK-SAME: status = "invalid_shape"
util.func public @output_extent_disagrees(
    %input: tensor<1x225x225x32xf16>,
    %filter: tensor<3x3x32x32xf16>,
    %init: tensor<1x112x112x32xf32>) -> tensor<1x112x112x32xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x225x225x32xf16>, tensor<3x3x32x32xf16>)
      outs(%init : tensor<1x112x112x32xf32>) -> tensor<1x112x112x32xf32>
  util.return %0 : tensor<1x112x112x32xf32>
}

// A symbolic spatial extent is the runtime's to plan, once everything that
// does not need the extents has passed: the record names the admitted rung,
// and the shape prints `?` rather than ShapedType::kDynamic.
// REMARK: remark: rocket-plan: deferred [dynamic] dense_conv2d ?x? Cin 3 Cout 16 k3x3 s2: dynamic extents; admitted, the runtime plans this at dispatch
// CHECK-LABEL: util.func public @dynamic_is_deferred
// CHECK-SAME: decision = "deferred"
// CHECK-SAME: precision = "fp16"
// CHECK-SAME: shape = "?x? Cin 3 Cout 16 k3x3 s2"
util.func public @dynamic_is_deferred(
    %input: tensor<1x?x?x3xf16>,
    %filter: tensor<3x3x3x16xf16>,
    %init: tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%input, %filter : tensor<1x?x?x3xf16>, tensor<3x3x3x16xf16>)
      outs(%init : tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32>
  util.return %0 : tensor<1x?x?x16xf32>
}

// A symbolic batch is a form refusal, not deferred work: no matcher claims
// it (`dims_equal %batch, [1]`). Untagged -- the record reports what the
// matchers already do rather than changing it.
// REMARK: remark: rocket-plan: cpu [form] dense_conv2d ?x? Cin 3 Cout 16 k3x3 s2: symbolic batch; the Rocket ABI fixes batch at one
// CHECK-LABEL: util.func public @symbolic_batch_is_a_form_refusal
// CHECK-SAME: decision = "cpu"
// CHECK-SAME: status = "form"
// CHECK-NOT: rocket.plan_refused
util.func public @symbolic_batch_is_a_form_refusal(
    %input: tensor<?x?x?x3xf16>,
    %filter: tensor<3x3x3x16xf16>,
    %init: tensor<?x?x?x16xf32>) -> tensor<?x?x?x16xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%input, %filter : tensor<?x?x?x3xf16>, tensor<3x3x3x16xf16>)
      outs(%init : tensor<?x?x?x16xf32>) -> tensor<?x?x?x16xf32>
  util.return %0 : tensor<?x?x?x16xf32>
}

// A symbolic channel count with no upper bound cannot be checked against
// the admission envelope, which `match.admitted` declines with the same
// words.
// REMARK: remark: rocket-plan: cpu [dynamic] dense_conv2d ?x? Cin ? Cout 16 k1x1 s1: a symbolic channel count, row count or kernel extent with no upper bound: the admission envelope cannot be checked (bound the dim at import with --dim NAME=LO:HI)
// CHECK-LABEL: util.func public @symbolic_channels_are_not_admitted
// CHECK-SAME: decision = "cpu"
// CHECK-SAME: status = "dynamic"
util.func public @symbolic_channels_are_not_admitted(
    %input: tensor<1x?x?x?xf16>,
    %filter: tensor<1x1x?x16xf16>,
    %init: tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x?x?x?xf16>, tensor<1x1x?x16xf16>)
      outs(%init : tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32>
  util.return %0 : tensor<1x?x?x16xf32>
}

// The same convolution with its channel count bounded, the way an import
// with `--dim channels=1:512` arrives: `util.assume.int` on the argument's
// dim, tied back on with `flow.tensor.tie_shape` (IREE's BindSymbolicShapes).
// The range reaches admission through the tie (RocketValueBounds.cpp), both
// corners are inside the fp16 1x1 envelope, and the op is deferred like any
// symbolic-spatial one -- with the range it was admitted on in its shape.
// REMARK: remark: rocket-plan: deferred [dynamic] dense_conv2d ?x? Cin ?[1..512] Cout 16 k1x1 s1
// CHECK-LABEL: util.func public @bounded_symbolic_channels_are_admitted
// CHECK-SAME: decision = "deferred"
// CHECK-SAME: precision = "fp16"
// CHECK-SAME: shape = "?x? Cin ?[1..512] Cout 16 k1x1 s1"
util.func public @bounded_symbolic_channels_are_admitted(
    %input: tensor<1x?x?x?xf16>,
    %filter: tensor<1x1x?x16xf16>,
    %init: tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %h = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
  %w = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
  %c = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
  %cb = util.assume.int %c<umin = 1, umax = 512> : index
  %tied = flow.tensor.tie_shape %input : tensor<1x?x?x?xf16>{%h, %w, %cb}
  %ftied = flow.tensor.tie_shape %filter : tensor<1x1x?x16xf16>{%cb}
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%tied, %ftied : tensor<1x?x?x?xf16>, tensor<1x1x?x16xf16>)
      outs(%init : tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32>
  util.return %0 : tensor<1x?x?x16xf32>
}

// A bound that crosses a ceiling is refused at its high corner: Cin up to
// 8192 is past every fp16 1x1 input-channel ceiling, although Cin 1 is not.
// REMARK: remark: rocket-plan: cpu [unvalidated_configuration] dense_conv2d ?x? Cin ?[1..8192] Cout 16 k1x1 s1
// CHECK-LABEL: util.func public @bounded_channels_past_the_ceiling_are_cpu
// CHECK-SAME: decision = "cpu"
util.func public @bounded_channels_past_the_ceiling_are_cpu(
    %input: tensor<1x?x?x?xf16>,
    %filter: tensor<1x1x?x16xf16>,
    %init: tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %h = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
  %w = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
  %c = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
  %cb = util.assume.int %c<umin = 1, umax = 8192> : index
  %tied = flow.tensor.tie_shape %input : tensor<1x?x?x?xf16>{%h, %w, %cb}
  %ftied = flow.tensor.tie_shape %filter : tensor<1x1x?x16xf16>{%cb}
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%tied, %ftied : tensor<1x?x?x?xf16>, tensor<1x1x?x16xf16>)
      outs(%init : tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32>
  util.return %0 : tensor<1x?x?x16xf32>
}

// A matmul's row count is an admission axis (M <= 4096). A transformer with
// a symbolic sequence length reaches here with M computed from it -- in i64,
// through index_cast, the way torch spells an extent -- and is admitted on
// the bound rather than declined as a "dynamic channel count".
// REMARK: remark: rocket-plan: deferred [dynamic] matmul ?[1..512]x768 x 768x3072
// CHECK-LABEL: util.func public @bounded_sequence_matmul_is_admitted
// CHECK-SAME: decision = "deferred"
// CHECK-SAME: shape = "?[1..512]x768 x 768x3072"
util.func public @bounded_sequence_matmul_is_admitted(
    %x: tensor<?x768xf16>, %w: tensor<768x3072xf16>) -> tensor<?x3072xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.000000e+00 : f32
  %m = tensor.dim %x, %c0 : tensor<?x768xf16>
  %mb = util.assume.int %m<umin = 1, umax = 512> : index
  %xt = flow.tensor.tie_shape %x : tensor<?x768xf16>{%mb}
  %m64 = arith.index_cast %mb : index to i64
  %rows = arith.index_cast %m64 : i64 to index
  %e = tensor.empty(%rows) : tensor<?x3072xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<?x3072xf32>) -> tensor<?x3072xf32>
  %0 = linalg.matmul ins(%xt, %w : tensor<?x768xf16>, tensor<768x3072xf16>)
      outs(%f : tensor<?x3072xf32>) -> tensor<?x3072xf32>
  util.return %0 : tensor<?x3072xf32>
}

// BERT's attention output projection: its input is an ONNX Reshape whose
// target is computed (`Shape`/`Gather`/`Concat`), which lowers to a
// `tensor.reshape` over `tensor.from_elements` of i64 extents. The row count
// is element 1 of that shape, derived from the sequence length; the bound
// reaches admission through the reshape (RocketValueBounds.cpp). Without it,
// one projection per layer stayed on the CPU on a symbolic-length BERT.
// REMARK: remark: rocket-plan: deferred [dynamic] matmul ?[1..512]x768 x 768x768
// CHECK-LABEL: util.func public @bounded_rows_through_a_computed_reshape
// CHECK-SAME: decision = "deferred"
util.func public @bounded_rows_through_a_computed_reshape(
    %x: tensor<1x?x768xf16>, %w: tensor<768x768xf16>) -> tensor<?x768xf32> {
  %c1 = arith.constant 1 : index
  %c768 = arith.constant 768 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %s = tensor.dim %x, %c1 : tensor<1x?x768xf16>
  %sb = util.assume.int %s<umin = 1, umax = 512> : index
  %xt = flow.tensor.tie_shape %x : tensor<1x?x768xf16>{%sb}
  %s64 = arith.index_cast %sb : index to i64
  %shape = tensor.from_elements %s64, %c768 : tensor<2xi64>
  %rows = tensor.reshape %xt(%shape) : (tensor<1x?x768xf16>, tensor<2xi64>) -> tensor<?x768xf16>
  %m = arith.index_cast %s64 : i64 to index
  %e = tensor.empty(%m) : tensor<?x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<?x768xf32>) -> tensor<?x768xf32>
  %0 = linalg.matmul ins(%rows, %w : tensor<?x768xf16>, tensor<768x768xf16>)
      outs(%f : tensor<?x768xf32>) -> tensor<?x768xf32>
  util.return %0 : tensor<?x768xf32>
}

// `--dim NAME=?` writes 2^53 - 1, BindSymbolicShapes' "no maximum". That is
// no bound: the record says so, rather than refusing on a 2^53-row corner.
// REMARK: remark: rocket-plan: cpu [dynamic] matmul ?x768 x 768x3072: a symbolic channel count, row count or kernel extent with no upper bound
// CHECK-LABEL: util.func public @the_no_maximum_sentinel_is_no_bound
// CHECK-SAME: decision = "cpu"
util.func public @the_no_maximum_sentinel_is_no_bound(
    %x: tensor<?x768xf16>, %w: tensor<768x3072xf16>) -> tensor<?x3072xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.000000e+00 : f32
  %m = tensor.dim %x, %c0 : tensor<?x768xf16>
  %mb = util.assume.int %m<umin = 1, umax = 9007199254740991> : index
  %xt = flow.tensor.tie_shape %x : tensor<?x768xf16>{%mb}
  %e = tensor.empty(%mb) : tensor<?x3072xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<?x3072xf32>) -> tensor<?x3072xf32>
  %0 = linalg.matmul ins(%xt, %w : tensor<?x768xf16>, tensor<768x3072xf16>)
      outs(%f : tensor<?x3072xf32>) -> tensor<?x3072xf32>
  util.return %0 : tensor<?x3072xf32>
}

// Past the 4096-row ceiling at the high corner: CPU, with the planner's reason.
// REMARK: remark: rocket-plan: cpu [{{[a-z_]+}}] matmul ?[1..8192]x768 x 768x3072
// CHECK-LABEL: util.func public @bounded_sequence_past_the_row_ceiling_is_cpu
// CHECK-SAME: decision = "cpu"
util.func public @bounded_sequence_past_the_row_ceiling_is_cpu(
    %x: tensor<?x768xf16>, %w: tensor<768x3072xf16>) -> tensor<?x3072xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.000000e+00 : f32
  %m = tensor.dim %x, %c0 : tensor<?x768xf16>
  %mb = util.assume.int %m<umin = 1, umax = 8192> : index
  %xt = flow.tensor.tie_shape %x : tensor<?x768xf16>{%mb}
  %e = tensor.empty(%mb) : tensor<?x3072xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<?x3072xf32>) -> tensor<?x3072xf32>
  %0 = linalg.matmul ins(%xt, %w : tensor<?x768xf16>, tensor<768x3072xf16>)
      outs(%f : tensor<?x3072xf32>) -> tensor<?x3072xf32>
  util.return %0 : tensor<?x3072xf32>
}

// A symbolic spatial extent does not exempt a candidate from the envelope:
// Cin 8192 is over every fp16 ceiling, so this is `cpu`, not deferred.
// REMARK: remark: rocket-plan: cpu [{{[a-z_]+}}] dense_conv2d ?x? Cin 8192 Cout 16 k1x1 s1
// CHECK-LABEL: util.func public @symbolic_extent_over_the_envelope_is_cpu
// CHECK-SAME: decision = "cpu"
util.func public @symbolic_extent_over_the_envelope_is_cpu(
    %input: tensor<1x?x?x8192xf16>,
    %filter: tensor<1x1x8192x16xf16>,
    %init: tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x?x?x8192xf16>, tensor<1x1x8192x16xf16>)
      outs(%init : tensor<1x?x?x16xf32>) -> tensor<1x?x?x16xf32>
  util.return %0 : tensor<1x?x?x16xf32>
}

// An f32 op the demotion left alone is a form problem, not a planner one.
// REMARK: remark: rocket-plan: cpu [form] depthwise_conv2d 113x113 Cin 96 Cout 96 k3x3 s2: f32 operands
// CHECK-LABEL: util.func public @f32_depthwise_is_a_form_problem
// CHECK-SAME: decision = "cpu"
// CHECK-SAME: limit = "semantics"
// A form problem is caught before any rung is named, so there is none to
// record.
// CHECK-SAME: precision = ""
// CHECK-SAME: status = "form"
util.func public @f32_depthwise_is_a_form_problem(
    %input: tensor<1x96x113x113xf32>,
    %filter: tensor<96x3x3xf32>,
    %init: tensor<1x96x56x56xf32>) -> tensor<1x96x56x56xf32> {
  %0 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%input, %filter : tensor<1x96x113x113xf32>, tensor<96x3x3xf32>)
      outs(%init : tensor<1x96x56x56xf32>) -> tensor<1x96x56x56xf32>
  util.return %0 : tensor<1x96x56x56xf32>
}

// An f16 depthwise is planned like any other convolution.
// CHECK-LABEL: util.func public @f16_depthwise_is_planned
// CHECK-SAME: decision = "{{direct|tiled}}"
// CHECK-SAME: kind = "depthwise_conv2d"
// CHECK-SAME: shape = "113x113 Cin 96 Cout 96 k3x3 s2"
util.func public @f16_depthwise_is_planned(
    %input: tensor<1x96x113x113xf16>,
    %filter: tensor<96x3x3xf16>,
    %init: tensor<1x96x56x56xf32>) -> tensor<1x96x56x56xf32> {
  %0 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%input, %filter : tensor<1x96x113x113xf16>, tensor<96x3x3xf16>)
      outs(%init : tensor<1x96x56x56xf32>) -> tensor<1x96x56x56xf32>
  util.return %0 : tensor<1x96x56x56xf32>
}

// ViT's projection: M past the sweep's 32 splits into column tiles under
// the 11-bit slab-base bound (ISSUES.md C10), which the planner reports.
// CHECK-LABEL: util.func public @vit_projection_matmul
// CHECK-SAME: decision = "tiled", detail = "cbuf {{[0-9]+}}/{{[0-9]+}}, tiles {{[0-9]+}}, columns {{[2-9]}}"
// CHECK-SAME: kind = "matmul", layout = "row_major"
// CHECK-SAME: shape = "197x768 x 768x768"
util.func public @vit_projection_matmul(
    %lhs: tensor<197x768xf16>,
    %rhs: tensor<768x768xf16>,
    %init: tensor<197x768xf32>) -> tensor<197x768xf32> {
  %0 = linalg.matmul
      ins(%lhs, %rhs : tensor<197x768xf16>, tensor<768x768xf16>)
      outs(%init : tensor<197x768xf32>) -> tensor<197x768xf32>
  util.return %0 : tensor<197x768xf32>
}

// A transposed matmul is outside the FC lowering's form.
// REMARK: remark: rocket-plan: cpu [form] matmul {{.*}}: user-defined indexing maps
// CHECK-LABEL: util.func public @transposed_matmul_is_a_form_problem
// CHECK-SAME: status = "form"
util.func public @transposed_matmul_is_a_form_problem(
    %lhs: tensor<1x1792xf16>,
    %rhs: tensor<1001x1792xf16>,
    %init: tensor<1x1001xf32>) -> tensor<1x1001xf32> {
  %0 = linalg.matmul
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1)>]
      ins(%lhs, %rhs : tensor<1x1792xf16>, tensor<1001x1792xf16>)
      outs(%init : tensor<1x1001xf32>) -> tensor<1x1001xf32>
  util.return %0 : tensor<1x1001xf32>
}

// The gap section 3 closed. `ConvPlan` plans an fp16 depthwise convolution
// to Cin 1792, but the admission envelope stops at 1536 -- the extent the
// compiled end-to-end gate proves -- so every matcher will decline this and
// it stays on the CPU. Recorded as "direct" before the envelope was asked
// here, which is how six of MobileNetV2's candidates read as offloaded
// while the module held no dispatch for them.
//
// It must NOT be tagged `rocket.plan_refused`: the tag makes *every* matcher
// decline, and the envelope is indexed by the rung the matcher claims for,
// which this pass can only guess at. Only planner and form refusals tag.
// REMARK: remark: rocket-plan: cpu [unvalidated_configuration] depthwise_conv2d 7x7 Cin 1792 Cout 1792 k3x3 s1
// CHECK-LABEL: util.func public @depthwise_past_the_measured_envelope
// CHECK-SAME: decision = "cpu"
// CHECK-SAME: limit = "validation"
// CHECK-SAME: status = "unvalidated_configuration"
// CHECK-NOT: rocket.plan_refused
util.func public @depthwise_past_the_measured_envelope(
    %input: tensor<1x1792x7x7xf16>,
    %filter: tensor<1792x3x3xf16>,
    %init: tensor<1x1792x5x5xf32>) -> tensor<1x1792x5x5xf32> {
  %0 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x1792x7x7xf16>, tensor<1792x3x3xf16>)
      outs(%init : tensor<1x1792x5x5xf32>) -> tensor<1x1792x5x5xf32>
  util.return %0 : tensor<1x1792x5x5xf32>
}

// An `i8 x i8 -> i32` convolution is on whichever int8 rung the matcher that
// claims it says, and the two rungs have separate envelopes: at 3x3 the
// accumulator stops at Cout 512 and the requantized path reaches 768. The
// operand types name the accumulator, so asking only that rung would report
// this as CPU. Both are tried, and the rung that admits is the one recorded.
// CHECK-LABEL: util.func public @int8_admitted_only_on_the_requant_rung
// CHECK-SAME: decision = "{{direct|tiled}}"
// CHECK-SAME: precision = "int8_requant"
// CHECK-SAME: shape = "14x14 Cin 512 Cout 640 k3x3 s1"
// CHECK-SAME: status = "ok"
util.func public @int8_admitted_only_on_the_requant_rung(
    %input: tensor<1x14x14x512xi8>,
    %filter: tensor<3x3x512x640xi8>,
    %init: tensor<1x12x12x640xi32>) -> tensor<1x12x12x640xi32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x14x14x512xi8>, tensor<3x3x512x640xi8>)
      outs(%init : tensor<1x12x12x640xi32>) -> tensor<1x12x12x640xi32>
  util.return %0 : tensor<1x12x12x640xi32>
}

// A fill beside the candidates has one input and must simply be skipped.
// CHECK-LABEL: util.func public @fill_is_not_a_candidate
// CHECK-NOT: rocket.plan_decisions
util.func public @fill_is_not_a_candidate(%init: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %zero = arith.constant 0.0 : f32
  %0 = linalg.fill ins(%zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  util.return %0 : tensor<4x4xf32>
}

// A ViT-style token count: `h * w + 1` patches, an `affine.apply` of a
// product of two symbols, each bounded at import (BLIP's vision tower at
// `--dim height=224:448`, a 14..28 patch grid). The linear analysis cannot
// bound a product; the interval fallback in RocketValueBounds.cpp can, from
// each factor's own range: 14 * 14 + 1 = 197 to 28 * 28 + 1 = 785.
// REMARK: remark: rocket-plan: deferred [dynamic] matmul ?[197..785]x768 x 768x768
// CHECK-LABEL: util.func public @bounded_token_count_matmul_is_admitted
// CHECK-SAME: decision = "deferred"
// CHECK-SAME: shape = "?[197..785]x768 x 768x768"
util.func public @bounded_token_count_matmul_is_admitted(
    %x: tensor<?x768xf16>, %w: tensor<768x768xf16>, %gh: index, %gw: index) -> tensor<?x768xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %ghb = util.assume.int %gh<umin = 14, umax = 28> : index
  %gwb = util.assume.int %gw<umin = 14, umax = 28> : index
  %tokens = affine.apply affine_map<()[s0, s1] -> (s0 * s1 + 1)>()[%ghb, %gwb]
  %xt = flow.tensor.tie_shape %x : tensor<?x768xf16>{%tokens}
  %e = tensor.empty(%tokens) : tensor<?x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<?x768xf32>) -> tensor<?x768xf32>
  %0 = linalg.matmul ins(%xt, %w : tensor<?x768xf16>, tensor<768x768xf16>)
      outs(%f : tensor<?x768xf32>) -> tensor<?x768xf32>
  util.return %0 : tensor<?x768xf32>
}

// The same product with one factor unbounded has no bound either way.
// REMARK: remark: rocket-plan: cpu [dynamic] matmul ?x768 x 768x768
// CHECK-LABEL: util.func public @half_bounded_token_count_matmul_is_cpu
// CHECK-SAME: decision = "cpu"
util.func public @half_bounded_token_count_matmul_is_cpu(
    %x: tensor<?x768xf16>, %w: tensor<768x768xf16>, %gh: index, %gw: index) -> tensor<?x768xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %ghb = util.assume.int %gh<umin = 14, umax = 28> : index
  %tokens = affine.apply affine_map<()[s0, s1] -> (s0 * s1 + 1)>()[%ghb, %gw]
  %xt = flow.tensor.tie_shape %x : tensor<?x768xf16>{%tokens}
  %e = tensor.empty(%tokens) : tensor<?x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<?x768xf32>) -> tensor<?x768xf32>
  %0 = linalg.matmul ins(%xt, %w : tensor<?x768xf16>, tensor<768x768xf16>)
      outs(%f : tensor<?x768xf32>) -> tensor<?x768xf32>
  util.return %0 : tensor<?x768xf32>
}

// Contraction-shaped ops that are not candidates (ISSUES.md P12): a Conv1d
// no rewrite lowered, an attention `batch_matmul` and a contraction written
// as a `linalg.generic` are each named in `rocket.plan_uncovered`, with a
// remark, so a report cannot read as total coverage when they are on the
// CPU. A sum pool has the convolution's indexing but no multiply, and an
// elementwise generic is no contraction: neither is listed. Nothing is
// tagged.
// REMARK: remark: rocket-plan: not a candidate [no_matcher] conv_1d_nwc_wcf 1x3002x80 x 3x80x384 -> 1x3000x384: no matcher reads linalg.conv_1d_nwc_wcf
// REMARK: remark: rocket-plan: not a candidate [no_matcher] batch_matmul 6x1500x64 x 6x64x1500 -> 6x1500x1500: no matcher reads linalg.batch_matmul; --batch-matmul splits
// REMARK: remark: rocket-plan: not a candidate [no_matcher] generic_contraction 64x32 x 48x32 -> 64x48: a contraction written as linalg.generic
// REMARK: remark: rocket-plan-candidates: 3 contraction-shaped op(s) no matcher reads
// CHECK-LABEL: util.func public @contractions_no_matcher_reads
// CHECK-SAME: rocket.plan_uncovered = [
// CHECK-SAME: {decision = "cpu", detail = "no matcher reads linalg.conv_1d_nwc_wcf; {{.+}}", kind = "conv_1d_nwc_wcf", limit = "semantics", loc = #loc{{[0-9]*}}, shape = "1x3002x80 x 3x80x384 -> 1x3000x384", status = "no_matcher"},
// CHECK-SAME: {decision = "cpu", detail = "no matcher reads linalg.batch_matmul; {{.+}}", kind = "batch_matmul", limit = "semantics", loc = #loc{{[0-9]*}}, shape = "6x1500x64 x 6x64x1500 -> 6x1500x1500", status = "no_matcher"},
// CHECK-SAME: {decision = "cpu", detail = "a contraction written as linalg.generic; {{.+}}", kind = "generic_contraction", limit = "semantics", loc = #loc{{[0-9]*}}, shape = "64x32 x 48x32 -> 64x48", status = "no_matcher"}]
// CHECK-NOT: rocket.plan_decisions
// CHECK-NOT: rocket.plan_refused
// CHECK: util.return
util.func public @contractions_no_matcher_reads(
    %x: tensor<1x3002x80xf16>, %w: tensor<3x80x384xf16>, %init: tensor<1x3000x384xf32>,
    %q: tensor<6x1500x64xf16>, %k: tensor<6x64x1500xf16>, %s: tensor<6x1500x1500xf32>,
    %a: tensor<64x32xf16>, %b: tensor<48x32xf16>, %c: tensor<64x48xf32>,
    %image: tensor<1x8x8x4xf32>, %window: tensor<2x2xf32>, %pooled: tensor<1x4x4x4xf32>)
    -> (tensor<1x3000x384xf32>, tensor<6x1500x1500xf32>, tensor<64x48xf32>, tensor<1x4x4x4xf32>, tensor<64x48xf32>) {
  %0 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>}
      ins(%x, %w : tensor<1x3002x80xf16>, tensor<3x80x384xf16>)
      outs(%init : tensor<1x3000x384xf32>) -> tensor<1x3000x384xf32>
  %1 = linalg.batch_matmul ins(%q, %k : tensor<6x1500x64xf16>, tensor<6x64x1500xf16>)
      outs(%s : tensor<6x1500x1500xf32>) -> tensor<6x1500x1500xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<64x32xf16>, tensor<48x32xf16>) outs(%c : tensor<64x48xf32>) {
  ^bb0(%l: f16, %r: f16, %acc: f32):
    %lw = arith.extf %l : f16 to f32
    %rw = arith.extf %r : f16 to f32
    %p = arith.mulf %lw, %rw : f32
    %sum = arith.addf %acc, %p : f32
    linalg.yield %sum : f32
  } -> tensor<64x48xf32>
  %3 = linalg.pooling_nhwc_sum {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%image, %window : tensor<1x8x8x4xf32>, tensor<2x2xf32>)
      outs(%pooled : tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
  %4 = linalg.generic {
      indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%c : tensor<64x48xf32>) outs(%c : tensor<64x48xf32>) {
  ^bb0(%v: f32, %o: f32):
    %sq = arith.mulf %v, %v : f32
    linalg.yield %sq : f32
  } -> tensor<64x48xf32>
  util.return %0, %1, %2, %3, %4 : tensor<1x3000x384xf32>, tensor<6x1500x1500xf32>, tensor<64x48xf32>, tensor<1x4x4x4xf32>, tensor<64x48xf32>
}
