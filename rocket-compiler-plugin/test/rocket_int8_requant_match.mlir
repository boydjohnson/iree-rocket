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

// The requantized int8 path claims a convolution *and* its requantization
// epilogue, replacing both with one dispatch that returns i8. This pins the
// canonical form that match is written against, which is also the form the
// ONNX QLinearConv fusion has to produce: a plain i8 x i8 -> i32 convolution
// over a zero init, then a single elementwise generic that adds the
// per-channel bias, scales, rounds, offsets by the output zero point, clamps
// and narrows.
//
// Two details of that form are load-bearing rather than stylistic, and the
// negative cases below are what stop them regressing silently:
//
//   * The per-channel requantization factor is a rank-1 operand indexed by
//     the channel, multiplied in ahead of the per-tensor scale; the
//     hardware applies it on the BS plane's multiplier lane. A per-tensor
//     convolution carries a factor of 1 on every channel.
//   * The scale, the zero point and the int8 clamp bounds are *operands* of
//     the generic. `transform.iree.match.cast_compatible_dag_from_root`
//     compares regions under a value mapping built only from the ops it
//     walked, so a value captured from the enclosing region can never match,
//     and a constant written into the body does not stay there -- the
//     canonicalizer hoists it out before the matcher runs.
//   * `Cin` goes to 512 at both kernel sizes, well past the int8_accumulator
//     matchers' 352 (1x1) and 32 (3x3). Those caps are a property of that
//     mode's 384-coefficient-bytes-per-output-channel DPU limit, and this
//     path does not have it.

// CHECK-LABEL: util.func public @requant_1x1_cin512_matched
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
//   The 64 per-channel factors are their own binding after the bias
//   (Conv2DDef.per_channel_scale).
// CHECK: flow.dispatch @rocket_dynamic_int8_requant_executable
// CHECK-SAME: tensor<?xi32>{%c64}, tensor<?xf32>{%c64})
func.func @requant_1x1_cin512_matched(
    %input: tensor<1x4x4x512xi8>,
    %filter: tensor<1x1x512x64xi8>,
    %bias: tensor<64xi32>) -> tensor<1x4x4x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %cscale = arith.constant dense<5.000000e-01> : tensor<64xf32>
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x4x4x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x4x4x512xi8>, tensor<1x1x512x64xi8>)
      outs(%acc_init : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %out_empty = tensor.empty() : tensor<1x4x4x64xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x4x4x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x4x4x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x4x4x64xi8>
  return %out : tensor<1x4x4x64xi8>
}

// CHECK-LABEL: util.func public @requant_3x3_cin512_matched
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
// CHECK: flow.dispatch @rocket_dynamic_int8_requant_executable
func.func @requant_3x3_cin512_matched(
    %input: tensor<1x6x6x512xi8>,
    %filter: tensor<3x3x512x64xi8>,
    %bias: tensor<64xi32>) -> tensor<1x4x4x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 5.000000e-04 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x4x4x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x6x6x512xi8>, tensor<3x3x512x64xi8>)
      outs(%acc_init : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %out_empty = tensor.empty() : tensor<1x4x4x64xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x4x4x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x4x4x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x4x4x64xi8>
  return %out : tensor<1x4x4x64xi8>
}

// Stride 2 goes to its own executable: stride is a static attribute of the
// executable target. ResNet50-224 int8 left every one of its dense stride-2
// convolutions on the CPU before these existed.
// CHECK-LABEL: util.func public @requant_1x1_s2_matched
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
// CHECK: flow.dispatch @rocket_dynamic_int8_requant_s2_executable
func.func @requant_1x1_s2_matched(
    %input: tensor<1x8x8x512xi8>,
    %filter: tensor<1x1x512x64xi8>,
    %bias: tensor<64xi32>) -> tensor<1x4x4x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x4x4x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x8x8x512xi8>, tensor<1x1x512x64xi8>)
      outs(%acc_init : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %out_empty = tensor.empty() : tensor<1x4x4x64xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x4x4x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x4x4x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x4x4x64xi8>
  return %out : tensor<1x4x4x64xi8>
}


// CHECK-LABEL: util.func public @requant_3x3_s2_matched
// CHECK-NOT: linalg.conv_2d_nhwc_hwcf
// CHECK: flow.dispatch @rocket_dynamic_int8_requant_s2_executable
func.func @requant_3x3_s2_matched(
    %input: tensor<1x9x9x512xi8>,
    %filter: tensor<3x3x512x64xi8>,
    %bias: tensor<64xi32>) -> tensor<1x4x4x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 5.000000e-04 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x4x4x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x9x9x512xi8>, tensor<3x3x512x64xi8>)
      outs(%acc_init : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %out_empty = tensor.empty() : tensor<1x4x4x64xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x4x4x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x4x4x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x4x4x64xi8>
  return %out : tensor<1x4x4x64xi8>
}

// Cin 3088 is one atom past the requantized 1x1 ceiling of 3072 -- raised
// from 1344 (MobileNetV2-static-int8's widest, 2026-09-06) to ResNet50-224
// int8's layer4 bottleneck input (2048) on 2026-11-24, then to QDQ
// BERT-base's FFN projections (3072) on 2026-11-28 -- so the requantized loop
// must decline it. This case pins one thing only: that exceeding the bound leaves the
// *requantized* path alone. Where the convolution lands afterwards is the
// accumulator matchers' business, and `rocket_int8_match_boundaries.mlir` is
// where that bound is pinned.
//
// Since 2026-09-09 the two envelopes are one table in `rocket-core`'s
// `admission` module rather than two `dim_bounds` lines, and this path asks
// it with `precision = "int8_requant"` on its
// `transform.rocket.match.admitted` line. That attribute is the *only*
// thing separating the two rungs: both convolutions are `i8 x i8 -> i32` in
// the IR, so without it the requantized matcher would inherit the
// accumulator's 3584 and claim this one.
//
// It lands on the accumulator path since 2026-09-06, when
// `MAX_INT8_INPUT_CHANNELS` went to 3584 and `@match_dynamic_conv2d_int8`
// followed it: this convolution used to fall out of both loops and stay on
// the CPU. The positive check is the accumulator dispatch rather than a
// surviving `linalg.conv_2d_nhwc_hwcf` for exactly that reason -- the
// assertion here is about which of the two int8 loops claims it, not about
// whether anything does.
// CHECK-LABEL: util.func public @requant_1x1_cin3088_declined
// CHECK-NOT: @rocket_dynamic_int8_requant_executable
// CHECK: flow.dispatch @rocket_dynamic_int8_executable
func.func @requant_1x1_cin3088_declined(
    %input: tensor<1x4x4x3088xi8>,
    %filter: tensor<1x1x3088x64xi8>,
    %bias: tensor<64xi32>) -> tensor<1x4x4x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x4x4x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x4x4x3088xi8>, tensor<1x1x3088x64xi8>)
      outs(%acc_init : tensor<1x4x4x64xi32>) -> tensor<1x4x4x64xi32>
  %out_empty = tensor.empty() : tensor<1x4x4x64xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x4x4x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x4x4x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x4x4x64xi8>
  return %out : tensor<1x4x4x64xi8>
}

// The depthwise twin, which is where the model's remaining i32 epilogues
// were. Same canonical form, a `linalg.depthwise_conv_2d_nhwc_hwc` producer
// and a rank-3 filter.
//
// This case exists because the first version of the depthwise matcher checked
// for a 1x1 kernel and every depthwise convolution in MobileNetV2 is 3x3. It
// declined the entire model and the accumulator matchers claimed the
// convolutions straight back, which is indistinguishable from the matcher not
// existing -- nothing failed, placement just did not move. A matched-case test
// is the only thing that catches that.

// CHECK-LABEL: util.func public @requant_depthwise_3x3_matched
// CHECK-NOT: linalg.depthwise_conv_2d_nhwc_hwc
// CHECK: flow.dispatch @rocket_dynamic_depthwise_int8_requant_executable
func.func @requant_depthwise_3x3_matched(
    %input: tensor<1x6x6x48xi8>,
    %filter: tensor<3x3x48xi8>,
    %bias: tensor<48xi32>) -> tensor<1x4x4x48xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<48xf32>
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x4x4x48xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x4x4x48xi32>) -> tensor<1x4x4x48xi32>
  %acc = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x6x6x48xi8>, tensor<3x3x48xi8>)
      outs(%acc_init : tensor<1x4x4x48xi32>) -> tensor<1x4x4x48xi32>
  %out_empty = tensor.empty() : tensor<1x4x4x48xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x4x4x48xi32>, tensor<48xi32>, tensor<48xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x4x4x48xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x4x4x48xi8>
  return %out : tensor<1x4x4x48xi8>
}

// ConvNeXt's 7x7 stride-1 depthwise, at its last stage (13x13x768 padded):
// admitted only requantized (`depthwise_7x7_int8_requant_convnext`), and the
// 7x7 matcher has to exist for it -- the 3x3 one's kernel check declines it
// and no accumulator matcher takes it back.

// CHECK-LABEL: util.func public @requant_depthwise_7x7_matched
// CHECK-NOT: linalg.depthwise_conv_2d_nhwc_hwc
// CHECK: flow.dispatch @rocket_dynamic_depthwise_int8_requant_executable
func.func @requant_depthwise_7x7_matched(
    %input: tensor<1x13x13x768xi8>,
    %filter: tensor<7x7x768xi8>,
    %bias: tensor<768xi32>) -> tensor<1x7x7x768xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<768xf32>
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x7x7x768xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x7x7x768xi32>) -> tensor<1x7x7x768xi32>
  %acc = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x13x13x768xi8>, tensor<7x7x768xi8>)
      outs(%acc_init : tensor<1x7x7x768xi32>) -> tensor<1x7x7x768xi32>
  %out_empty = tensor.empty() : tensor<1x7x7x768xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x7x7x768xi32>, tensor<768xi32>, tensor<768xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x7x7x768xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x7x7x768xi8>
  return %out : tensor<1x7x7x768xi8>
}

// 5x5 is measured exact requantized at two stages only and is not admitted
// in either int8 form, so the convolution stays on the CPU.

// CHECK-LABEL: util.func public @requant_depthwise_5x5_declined
// CHECK-NOT: flow.dispatch @rocket_dynamic_depthwise
// CHECK: linalg.depthwise_conv_2d_nhwc_hwc
func.func @requant_depthwise_5x5_declined(
    %input: tensor<1x13x13x96xi8>,
    %filter: tensor<5x5x96xi8>,
    %bias: tensor<96xi32>) -> tensor<1x9x9x96xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %cscale = arith.constant dense<1.000000e+00> : tensor<96xf32>
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x9x9x96xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x9x9x96xi32>) -> tensor<1x9x9x96xi32>
  %acc = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x13x13x96xi8>, tensor<5x5x96xi8>)
      outs(%acc_init : tensor<1x9x9x96xi32>) -> tensor<1x9x9x96xi32>
  %out_empty = tensor.empty() : tensor<1x9x9x96xi8>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %cscale, %scale, %zp, %int8_min, %int8_max
          : tensor<1x9x9x96xi32>, tensor<96xi32>, tensor<96xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x9x9x96xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %m: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %m : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x9x9x96xi8>
  return %out : tensor<1x9x9x96xi8>
}
