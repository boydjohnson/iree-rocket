// Rocket conv2d dispatch, generic over runtime shape. Previously this file
// also carried three fixed-shape per-MobileNet-layer executables
// (rocket_target_0/1/2, rocket_executable_0/1/2, @match_conv2d_0/1/2) as a
// literal-shape fast path ahead of the dynamic fallback below. They are
// retired: the dynamic path (@match_dynamic_conv2d/_3x3 and their depthwise
// counterparts) claims the same shapes through the identical
// runtime-dimension ABI, so the fixed-shape specializations added a second
// code path without adding coverage. Developed and hardware-validated
// against the RK3588 in iree-rocket-design-spike (see that repo's
// DESIGN_NOTES.md for the full derivation, including the two
// rocket-hal-driver bugs the depthwise path exposed: a skipped weight-
// packing branch and a tap-major layout formula only ever checked inside
// one 32-channel coefficient group).
//
// **Where the shape ceilings live.** Until 2026-09-09 every convolution and
// matmul matcher below carried two or three
// `transform.iree.match.dim_bounds` lines naming its channel ceilings, and
// the numbers drifted apart between matchers describing the same hardware
// path -- a stride-2 1x1 convolution was admitted to Cin 3584 with a ReLU
// after it and to 512 with nothing after it. Those ceilings are now one
// table in `rocket-core`'s `admission` module, which carries the evidence
// that set each one, and each matcher asks it through the single line
// `transform.rocket.match.admitted`. That op also declines an operation the
// planner refused at its real extents, which `rocket-plan-candidates`
// records ahead of the match loop. So a claim needs three things: the
// matcher's own form predicates here (op name, operand types, kernel,
// stride, dilation, batch, and the fused epilogue's shape), the admission
// envelope, and a plannable shape. See COMPILER_ROADMAP.md section 2.
//
// The pooling and element-wise matchers keep their `dim_bounds`: neither
// has a planner in `rocket-core` yet, so there is no table for them to ask.

#rocket_dynamic_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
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
  // The six settable dimensions. output_width/output_height are absent
  // because the runtime always derives them from these plus stride and
  // padding -- their wire values are retired, see
  // rocket-schema/schema/rocket_executable_def.fbs.
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Same wire format as #rocket_dynamic_target with depthwise = true. Kept as
// a separate attr (rather than a runtime-settable bool) because it gates a
// different register program at the driver (CNA_CONV_CON1.CONV_MODE=3,
// CORE_MISC_CFG.DW_EN=1, etc. -- see DESIGN_NOTES.md "Depthwise: Mesa's
// channel rule is wrong") and a different weight layout
// (tensor_layout::pack_depthwise_to_rocket_weights, tap-major with a
// padded-channel stride, not pack_hwcf_to_rocket_weights). output_channels
// is still carried on the wire even though the depthwise matchers below only
// ever bind it equal to input_channels -- Conv2DDef's depthwise field
// (rocket-schema) already exists for this and the driver
// (executable_cache.rs) already reads it, so this is genuinely just a
// dispatch-selection gap, not a runtime one.
#rocket_dynamic_depthwise_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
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

#rocket_dynamic_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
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

#rocket_dynamic_target_s3 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 3 : i32,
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

#rocket_dynamic_target_s4 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 4 : i32,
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

#rocket_dynamic_depthwise_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = true,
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

#rocket_dynamic_depthwise_target_s3 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 3 : i32,
  depthwise = true,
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

#rocket_dynamic_depthwise_target_s4 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 4 : i32,
  depthwise = true,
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


// int8 counterparts of the fp16 targets above, for ONNX models quantized
// with ORT's quantize_dynamic (onnx.ConvInteger). Everything is identical
// apart from `precision`, which selects the DPU's int8-in/int32-out
// accumulator mode: the requantization stage (BS, CPEND, and the
// out-convert scale/shift/offset) is bypassed and the raw i32 accumulator
// is written straight out -- see iree-rocket-hal's
// int8_accumulator_output_uses_the_hardware_validated_bypasses.
//
// The zero points stay 0 here, and that is a hard requirement, not a
// placeholder: Shape::with_precision panics on a non-zero zero point in
// this mode, and RocketTarget.cpp rejects it at serialization time, because
// only the zero-zero-point bypass path is hardware-validated. Real ONNX
// activations are asymmetric (DynamicQuantizeLinear emits a non-zero ui8
// zero point), so getting here at all depends on
// iree-global-opt-quantized-conv-to-conv having already folded the zero
// point out of the convolution and into a separate CPU-side correction
// term -- an exact i32 identity, not an approximation. See
// @__transform_main's own comment.
//
// The scales stay 1.0 for the same reason they do in the fp16 targets: this
// mode does no rescaling at all, so the driver's bias normalization
// (pack_int8_bias_to_bs divides by input_scale * weights_scale) is the
// identity and the zero bias below passes through untouched.

#rocket_dynamic_int8_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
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
  precision = "int8_accumulator",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Stride-2 twin of the dense int8-accumulator target, for the 7x7 image stem
// of a quantized ResNet: its requantization epilogue (`divf`, `fptoui`)
// is not the canonical requantized form, so it takes the accumulator path and
// the CPU keeps the cheap elementwise tail.
#rocket_dynamic_int8_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8_accumulator",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#rocket_dynamic_depthwise_int8_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8_accumulator",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#rocket_dynamic_depthwise_int8_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8_accumulator",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// The indexing maps of an untransposed row-major matmul: A[m,k], B[k,n],
// C[m,n]. `linalg.matmul` expresses a transpose or a broadcast by overriding
// these rather than by being a different op, so pinning them is what keeps
// @match_rocket_matmul from claiming an operand layout the lowering cannot
// pack.
#rocket_matmul_lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rocket_matmul_rhs = affine_map<(d0, d1, d2) -> (d2, d1)>
#rocket_matmul_out = affine_map<(d0, d1, d2) -> (d0, d1)>

// The PPU pooling engine, driven per dispatch. MLIR's linalg dialect has no
// average pool: an ONNX AveragePool or GlobalAveragePool arrives as
// linalg.pooling_*_sum followed by a separate divide, and the PPU has no sum
// mode of its own (its average is a multiply by fp16(65536/k), which cannot
// encode a divisor of one). So the hardware computes the *average* and
// @call_rocket_pooling_avg_nchw multiplies it back up by kh*kw, leaving the
// model's own divide to do what it was already going to do. That is one
// elementwise pass over the pooled result -- 1792 values on MobileNetV2 --
// and it costs nothing to keep the matcher a single-op match rather than a
// two-op DAG.
//
// Stride and padding are baked: every measured model pools with stride 1 or
// with stride equal to the kernel, and the PPU's padding is a 3-bit field
// whose meaning depends on the method. Kernel extent, channels and the input
// extent arrive as push constants.
#rocket_pooling_avg_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 1 : i32, stride_y = 1 : i32,
  pad_left = 0 : i32, pad_top = 0 : i32, pad_right = 0 : i32, pad_bottom = 0 : i32,
  method = "avg",
  precision = "fp16",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

// Max pooling: the same PPU engine, a different reduction. Everything the
// average above has to correct for, this does not -- the hardware computes
// the maximum directly, so the shim only widens f16 back to f32 and folds in
// the accumulator initialiser, which linalg defines into the reduction
// itself (`O = max(O, I)`, confirmed by generalizing the named op).
//
// Padding stays baked at zero here: model-level padding arrives as a
// separate tensor.pad the CPU runs. A padded max or min would be exact on the
// PPU -- it ignores the pad fill and clamps the window to the image, at both
// precisions (`*_pad_fill_probe`, pooling_oracle_hw.rs) -- and the int8 pad1
// target below is the one place that is used so far.
//
// Stride is baked, one executable per value, matching the convolution
// variants. Both exist here because -- unlike the average pool, where every
// measured model pools with stride 1 -- a max pool is overwhelmingly stride
// 2. Stride 2 is measured against the oracle in `pooling_oracle_hw.rs`.
// Nothing above 2 is, so there is deliberately no s3/s4 target.
#rocket_pooling_max_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 1 : i32, stride_y = 1 : i32,
  pad_left = 0 : i32, pad_top = 0 : i32, pad_right = 0 : i32, pad_bottom = 0 : i32,
  method = "max",
  precision = "fp16",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

// The int8 twin of #rocket_pooling_max_target_s2, for the max pool a
// quantized model runs on its codes (rocket-fuse-int8-max-pool). Unpadded,
// for a pool whose padding the pad1 twin below cannot take. Hardware:
// `max_pooling_matches_oracle`, exact at ResNet's 114x114x64 3x3 stride 2.
#rocket_pooling_max_int8_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 2 : i32, stride_y = 2 : i32,
  pad_left = 0 : i32, pad_top = 0 : i32, pad_right = 0 : i32, pad_bottom = 0 : i32,
  method = "max",
  precision = "int8",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

// The same pool with its padding on the PPU: the -128-filled pad
// `rocket-fold-conv-pad` marks on an int8 max pool. The PPU's int8 max never
// lets a padded tap win, whatever the fill (`int8_max_pad_fill_probe`), and a
// -128 pad never wins a max either, so the two agree exactly wherever every
// window holds an image pixel -- pad < kernel, which the marking checks.
// Hardware: `padded_max_pooling_matches_oracle`, exact at ResNet's
// 112x112x64 3x3 stride 2 pad 1.
#rocket_pooling_max_int8_pad1_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 2 : i32, stride_y = 2 : i32,
  pad_left = 1 : i32, pad_top = 1 : i32, pad_right = 1 : i32, pad_bottom = 1 : i32,
  method = "max",
  precision = "int8",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

// #rocket_pooling_max_target_s2 with its padding on the PPU: the -inf pad
// `rocket-fold-conv-pad` marks on an fp16-path max pool (ResNet's stem pool).
// The PPU's fp16 max ignores the fill and clamps windows to the image
// (`fp16_max_pad_fill_probe`), the same answer a -inf pad gives while
// pad < kernel. Hardware: `padded_max_pooling_matches_oracle`.
#rocket_pooling_max_pad1_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 2 : i32, stride_y = 2 : i32,
  pad_left = 1 : i32, pad_top = 1 : i32, pad_right = 1 : i32, pad_bottom = 1 : i32,
  method = "max",
  precision = "fp16",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

#rocket_pooling_max_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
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

// Min pooling: the third PPU reduction. Unpadded like the others; a padded
// min is clamp-to-image on the PPU (`*_pad_fill_probe`), but no model pads
// one.
//
// NHWC only, and that is linalg's asymmetry rather than a choice here: the
// dialect defines pooling_nchw_max but no pooling_nchw_min, so there is no
// NCHW min op for a matcher to claim. ONNX has no MinPool operator at all,
// which is presumably why.
//
// `pooling_nhwc_min_unsigned` is also unclaimed: it is the unsigned-integer
// reduction, and this path is f32 in, fp16 on the hardware.
#rocket_pooling_min_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 1 : i32, stride_y = 1 : i32,
  pad_left = 0 : i32, pad_top = 0 : i32, pad_right = 0 : i32, pad_bottom = 0 : i32,
  method = "min",
  precision = "fp16",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

#rocket_pooling_min_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "pooling",
  runtime_layout = true,
  input_width = 0 : i32, input_height = 0 : i32, channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32,
  kernel_width = 0 : i32, kernel_height = 0 : i32,
  stride_x = 2 : i32, stride_y = 2 : i32,
  pad_left = 0 : i32, pad_top = 0 : i32, pad_right = 0 : i32, pad_bottom = 0 : i32,
  method = "min",
  precision = "fp16",
  runtime_dimensions = ["input_width", "input_height", "channels",
                        "kernel_width", "kernel_height"]
}>

// The matmul engine. There is no matmul *hardware*: `fc::Shape` lowers
// [M,K] x [K,N] to a height-one 1x1 convolution, with M the convolution
// width, K the input channels and N the output channels -- a mapping
// established over 160 captured ONNX `Linear` models. What is new is that
// the wire format now names the operation the input dialect actually has.
// "Fully connected" is not an op in linalg, which is why FullyConnectedDef
// sat unused since the day it was written.
//
// M, K and N all arrive as push constants, so one executable serves every
// matmul shape inside the channel ceilings.
#rocket_matmul_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "matmul",
  runtime_layout = true,
  m = 0 : i32, k = 0 : i32, n = 0 : i32,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "fp16",
  runtime_dimensions = ["m", "k", "n"]
}>

// Input, weights, bias, output -- the convolution binding convention, since
// that is what this lowers to. The bias is zero-filled by the caller.
#matmul_pipeline_layout = #hal.pipeline.layout<constants = 4, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// A pool has no weights and no bias: input and output only.
// Two-tensor element-wise, one target per operator. Everything but `op` is
// identical, and all three extents arrive as push constants -- an
// element-wise op has no weights and no reduction, so geometry is the only
// thing that varies per dispatch.
//
// fp16 only. `EwAddShape` has an int8 branch but its EW_CVT_SCALE and
// OUT_CVT_SCALE ratio semantics are inferred rather than confirmed, so the
// wire format carries no precision field at all and there is nothing to
// state here.
#rocket_elementwise_add_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "elementwise_binary",
  runtime_layout = true,
  width = 0 : i32, height = 0 : i32, channels = 0 : i32,
  op = "add",
  runtime_dimensions = ["width", "height", "channels"]
}>

#rocket_elementwise_sub_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "elementwise_binary",
  runtime_layout = true,
  width = 0 : i32, height = 0 : i32, channels = 0 : i32,
  op = "sub",
  runtime_dimensions = ["width", "height", "channels"]
}>

#rocket_elementwise_mul_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "elementwise_binary",
  runtime_layout = true,
  width = 0 : i32, height = 0 : i32, channels = 0 : i32,
  op = "mul",
  runtime_dimensions = ["width", "height", "channels"]
}>

// Three push constants (width, height, channels) and three bindings: the
// primary operand, the second tensor, and the output. Every other Rocket
// kernel has two bindings; this is the only one that reads two tensors.
#elementwise_binary_pipeline_layout = #hal.pipeline.layout<constants = 4, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// The int8 element-wise add: three dimensions, six quantization fields, the
// layout word.
#elementwise_binary_int8_pipeline_layout = #hal.pipeline.layout<constants = 10, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// A quantized residual block's tail, `Q(relu(DQ(a) + DQ(b)))`, on two int8
// tensors: what `rocket-fuse-int8-residual-add` canonicalizes and
// @match_elementwise_add_int8_relu claims. The six scales and zero points are
// per-dispatch calibration data, so they are push constants; the arithmetic
// is measured in iree-rocket-hal's tests/ew_int8_add_hw.rs (exact apart from
// rounding ties).
#rocket_elementwise_add_int8_relu_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "elementwise_binary",
  runtime_layout = true,
  width = 0 : i32, height = 0 : i32, channels = 0 : i32,
  op = "add",
  precision = "int8",
  relu = true,
  runtime_dimensions = ["width", "height", "channels"],
  runtime_quantization = ["a_scale", "a_zero_point", "b_scale", "b_zero_point",
                          "output_scale", "output_zero_point"]
}>

#pooling_pipeline_layout = #hal.pipeline.layout<constants = 6, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// Requantized int8: the DPU's own BS/CPEND/out-convert stages run, so the
// dispatch returns quantized i8 and no CPU epilogue requantizes behind it.
//
// This is the path that lifts the dense channel caps. The int8_accumulator
// target above is exact only while a convolution stays under 384 coefficient
// bytes per output channel -- past that the DPU writes one pixel stripe of
// the tile and stops, measured on RK3588 2026-09-03 and independent of
// tiling, Cout, geometry and the CBUF split, so there is nothing left to
// program around. Plain requantized int8 has no such limit and is
// hardware-exact at every Cin measured through 512 at both 1x1 and 3x3.
//
// Fused ReLU6, the fp16 activation MobileNetV2 puts after 18 of its
// offloaded convolutions.
//
// `activation_cmp` is the f32 bit pattern of the ceiling -- 6.0 is
// `0x40C00000` -- because the fp16 accumulator is float and the BN stage
// compares against it in the accumulator's own units, before `OUT_CVT`
// narrows. That is `Activation::clamped_fp16` in the HAL, confirmed there at
// three ceilings.
//
// **The ceiling is static here, and `rocket-fuse-conv-relu6` is what makes
// that sound.** A transform matcher matches structure, not constant values,
// so nothing below can tell a ceiling of 6.0 from any other. What guarantees
// this attribute is right is that the pass only ever produces the canonical
// form this target's matchers claim when the ceiling is exactly 6.0. Widening
// the pass without making `activation_cmp` a runtime push constant --
// `runtime_quantization` is the mechanism, it already carries `output_scale`
// -- would compile every other ceiling as 6.0.
//
// The bias is a real binding here rather than the zero fill every other fp16
// conv target passes, and it has to be: the hardware order is accumulate ->
// BS (bias) -> BN (activation) -> OUT_CVT, so the clamp sees the biased
// value only when the bias is on the BS plane. Measured in
// `conv_fp16_bias_activation_hw` -- bias alone, bias + ReLU and bias + ReLU6
// are each exact over 1024 outputs with `acc + bias` crossing both ends of
// the range.
// Convolution with the model's "same" padding done by the CNA, stride 1.
//
// A model's padding arrives as an explicit `tensor.pad` and IREE forms it as
// its own dispatch -- `slow_memcpy` in an `audit` listing. On ResNet50 fp16
// that is 16 dispatch sites feeding offloaded convolutions, ~12 MB per
// inference to copy a tensor into one two rows and columns larger. The CNA
// pads for free: `CNA_PAD_CON0` costs no cycles and no DMA.
//
// **`pad = 1` is baked, and it is the only value worth baking.** The
// hardware's pad fields are 4 bits, but the matchers stop at 3x3, and 3x3
// "same" padding is pad 1; pad 2 and 3 belong to 5x5 and 7x7, which no
// matcher claims. `rocket-fold-conv-pad` records the amount it verified on
// the convolution and the matchers below pin it to 1 twice over -- in the
// `rocket.pad_top`/`rocket.pad_left` attributes they compare, and in the
// `tensor.pad` amounts in the DAG template.
//
// **Symmetric only, and that is the hardware, not the wire.** `CNA_PAD_CON0`
// has `pad_top` and `pad_left` and nothing else, and each applies to *both*
// sides: `Shape::output_width` is `(w + 2 * pad_left - kw) / stride + 1`,
// matched against all 150 strided programs in the vendor corpus. A
// `low[0] high[1]` pad -- ONNX's `auto_pad = SAME_UPPER` at stride 2 -- has
// no expression here and stays materialized.
#rocket_dynamic_pad1_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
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
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Convolution with the model's "same" padding done by the CNA, stride 2.
//
// A model's padding arrives as an explicit `tensor.pad` and IREE forms it as
// its own dispatch -- `slow_memcpy` in an `audit` listing. On ResNet50 fp16
// that is 16 dispatch sites feeding offloaded convolutions, ~12 MB per
// inference to copy a tensor into one two rows and columns larger. The CNA
// pads for free: `CNA_PAD_CON0` costs no cycles and no DMA.
//
// **`pad = 1` is baked, and it is the only value worth baking.** The
// hardware's pad fields are 4 bits, but the matchers stop at 3x3, and 3x3
// "same" padding is pad 1; pad 2 and 3 belong to 5x5 and 7x7, which no
// matcher claims. `rocket-fold-conv-pad` records the amount it verified on
// the convolution and the matchers below pin it to 1 twice over -- in the
// `rocket.pad_top`/`rocket.pad_left` attributes they compare, and in the
// `tensor.pad` amounts in the DAG template.
//
// **Symmetric only, and that is the hardware, not the wire.** `CNA_PAD_CON0`
// has `pad_top` and `pad_left` and nothing else, and each applies to *both*
// sides: `Shape::output_width` is `(w + 2 * pad_left - kw) / stride + 1`,
// matched against all 150 strided programs in the vendor corpus. A
// `low[0] high[1]` pad -- ONNX's `auto_pad = SAME_UPPER` at stride 2 -- has
// no expression here and stays materialized.
#rocket_dynamic_pad1_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// ReLU twins of the plain and pad-1 fp16 targets (ISSUES.md P2, sized on
// ResNet50). `activation = "relu"` runs the BN stage as max(x, 0) on the
// biased accumulator; the bias reaches the BS plane through the fused
// epilogue's bias operand exactly as the ReLU6 targets do. A bias with no
// activation needs no new target: the plain executables always carried a
// bias binding, they were just handed zeros.

#rocket_dynamic_relu_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relu", activation_cmp = 0 : i32,
  precision = "fp16",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#rocket_dynamic_relu_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relu", activation_cmp = 0 : i32,
  precision = "fp16",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#rocket_dynamic_pad1_relu_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relu", activation_cmp = 0 : i32,
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#rocket_dynamic_pad1_relu_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relu", activation_cmp = 0 : i32,
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// `relu(conv(x) + skip)`: the conv's own tiles, then one EW task in the
// same dispatch adding the fourth binding to the conv's cube with the EW
// core's ReLU (ISSUES.md P2 step 3). The conv's BN stage stays off; the
// activation after the sum is `epilogue_activation`.
#rocket_dynamic_residual_relu_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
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
  epilogue_add = true, epilogue_activation = "relu",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// `conv(x) + skip`, the linear twin of #rocket_dynamic_residual_relu_target:
// the same conv tiles + one EW task, with the EW core's ReLU off
// (`build_add_regcmd_with_relu(.., false)`; `conv_residual_add_hw` runs both
// settings exact). MobileNetV2's linear bottlenecks: the 1x1 projection adds
// the block input and stops. `rocket-fuse-conv-relu6`'s
// FuseConvResidualLinear builds the form @match_dynamic_conv2d_residual*
// claim.
#rocket_dynamic_residual_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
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
  epilogue_add = true, epilogue_activation = "none",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

#rocket_dynamic_relu6_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Pad-1 twin of #rocket_dynamic_relu6_target, stride 1: a dense 3x3
// convolution, its model "same" padding done by the CNA and its ReLU6 by BN.
// `rocket-fold-conv-pad` marks a ReLU6 dense convolution only in the form
// @match_dynamic_conv2d_3x3_pad1_relu6* claim (3x3, pad 1, stride 1/2), so
// pad, convolution and clamp go to the NPU together. MobileNetV2's stem is
// the stride-2 case. Hardware: `stem_3x3_pad1_matches_oracle` in
// conv2d_oracle_hw.rs runs the 224x224 Cin 3 -> 32 stem with the CNA padding
// (dense ARGB input, 5 tiles) at stride 1 and 2, exact.
#rocket_dynamic_pad1_relu6_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Pad-1 twin of #rocket_dynamic_relu6_target, stride 2: a dense 3x3
// convolution, its model "same" padding done by the CNA and its ReLU6 by BN.
// `rocket-fold-conv-pad` marks a ReLU6 dense convolution only in the form
// @match_dynamic_conv2d_3x3_pad1_relu6* claim (3x3, pad 1, stride 1/2), so
// pad, convolution and clamp go to the NPU together. MobileNetV2's stem is
// the stride-2 case. Hardware: `stem_3x3_pad1_matches_oracle` in
// conv2d_oracle_hw.rs runs the 224x224 Cin 3 -> 32 stem with the CNA padding
// (dense ARGB input, 5 tiles) at stride 1 and 2, exact.
#rocket_dynamic_pad1_relu6_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Depthwise twin of #rocket_dynamic_relu6_target, stride 1. Same reasoning
// throughout -- the ceiling is static and `rocket-fuse-conv-relu6` is what
// makes that sound, and the bias is a real binding because BN clamps after
// BS. Depthwise is a *different register program* (`CNA_CONV_CON1.CONV_MODE
// = 3`, `CORE_MISC_CFG.DW_EN = 1`, tap-major coefficients), so "the dense
// path works" is not evidence for it: `conv_fp16_bias_activation_hw` runs
// bias alone, bias + ReLU and bias + ReLU6 under both programs and all six
// are exact.
#rocket_dynamic_depthwise_relu6_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Pad-1 twin of #rocket_dynamic_depthwise_relu6_target: the CNA does the
// model's 3x3 "same" padding instead of a CPU `tensor.pad` copy, stride 1.
// `rocket-fold-conv-pad` moves the pad below the depthwise convolution's NCHW
// transpose and marks it; @match_dynamic_depthwise_conv2d_nchw_pad1_relu6* claim
// pad, convolution and clamp together. Hardware: `depthwise_pad1_hw` runs all
// ten distinct MobileNetV2 depthwise shapes, and C12..152 off the model,
// bit-exactly against an f32 reference with the CNA padding.
#rocket_dynamic_depthwise_pad1_relu6_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Depthwise twin of #rocket_dynamic_relu6_target, stride 2. Same reasoning
// throughout -- the ceiling is static and `rocket-fuse-conv-relu6` is what
// makes that sound, and the bias is a real binding because BN clamps after
// BS. Depthwise is a *different register program* (`CNA_CONV_CON1.CONV_MODE
// = 3`, `CORE_MISC_CFG.DW_EN = 1`, tap-major coefficients), so "the dense
// path works" is not evidence for it: `conv_fp16_bias_activation_hw` runs
// bias alone, bias + ReLU and bias + ReLU6 under both programs and all six
// are exact.
#rocket_dynamic_depthwise_relu6_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// Pad-1 twin of #rocket_dynamic_depthwise_relu6_target_s2: the CNA does the
// model's 3x3 "same" padding instead of a CPU `tensor.pad` copy, stride 2.
// `rocket-fold-conv-pad` moves the pad below the depthwise convolution's NCHW
// transpose and marks it; @match_dynamic_depthwise_conv2d_nchw_pad1_relu6* claim
// pad, convolution and clamp together. Hardware: `depthwise_pad1_hw` runs all
// ten distinct MobileNetV2 depthwise shapes, and C12..152 off the model,
// bit-exactly against an f32 reference with the CNA padding.
#rocket_dynamic_depthwise_pad1_relu6_target_s2 = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 1.0 : f32,
  truncate_bits = 0 : i32,
  activation = "relux", activation_cmp = 1086324736 : i32,   // 0x40C00000, f32 6.0
  precision = "fp16",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ]
}>

// The scales here are not the model's. `pack_int8_bias_to_bs` normalizes the
// i32 bias by `input_scale * weights_scale`, and a QLinearConv bias is
// already in accumulator units, so holding both at 1.0 passes it through
// untouched and leaves `output_scale` carrying the whole requantization
// ratio: pass `y_scale / (x_scale * w_scale)`, and the driver derives
// `multiplier = 1 * 1 / output_scale`.
//
// `output_scale` and `output_zero_point` are zero here and listed in
// `runtime_quantization` because they are per-convolution calibration data
// while this executable is shared by every convolution that imports it --
// they arrive as push constants after the six dimensions. Zero is not a
// legal scale, which is what makes it a usable sentinel; see Conv2DQuantParam
// in rocket_executable_def.fbs for the bit-pattern convention.
//
// `input_zero_point` stays static at zero and is deliberately *not* a runtime
// parameter: it only reaches the hardware as CNA_PAD_CON1.pad_value, and
// this target is unpadded -- a padded int8 convolution either takes
// #rocket_dynamic_int8_requant_pad1_target, which bakes its fill, or keeps
// its `tensor.pad` materialized ahead of the convolution. The input zero
// point's real contribution, `-x_zp * sum_k(w)`, is folded into the bias at
// compile time instead.
#rocket_dynamic_int8_requant_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

// The requantized dense target with GELU in its DPU pass (P14 lever 2b,
// Conv2DDef.lut_function): BS hands on `m[c] * (acc + bias)`, BN maps it by
// `lut_input_scale` into the LUT's fixed domain, the LUT returns GELU, and
// the output conversion requantizes by `output_scale` -- here the GELU
// output's *real* scale, not a ratio. The runtime builds the table from the
// two scales and admits it on the requantized matmul line only (a 1x1 of
// input height 1): `rocket-fuse-qdq-conv` writes it for a QDQ
// transformer's FFN up and nothing else. Hardware-gated by
// `iree-rocket-hal/tests/conv_lut_epilogue_hw.rs`.
#rocket_dynamic_int8_requant_gelu_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point", "lut_input_scale"],
  per_channel_scale = true,
  lut_function = "gelu", lut_input_scale = 0.0 : f32
}>

// The stride-2 twin of the requantized dense target. Stride is a static
// attribute on the executable target, so a second target is the only way to
// carry it; everything else is identical. Hardware-gated by
// `conv2d_oracle_hw::int8_requant_stride2_matches_oracle` at ResNet50's own
// stride-2 shapes (1x1 Cin 256 -> 512 and 512 -> 1024, 3x3 Cin 128, 256 and
// 512), which were every dense int8 convolution that model left on the CPU.
#rocket_dynamic_int8_requant_s2_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

// Requantized int8 with the model's "same" padding done by the CNA: the
// int8 twin of #rocket_dynamic_pad1_target, stride 1 and stride 2.
//
// An int8 convolution pads with its *input zero point*, not zero: the
// correction `-x_zp * sum_k(w)` folded into the bias counts every tap, so an
// out-of-image tap must contribute `x_zp * w`. `input_zero_point` is the
// fill, and it reaches the hardware only as `CNA_PAD_CON1.pad_value` (the
// correction itself is the bias's job). It is **static at -128** -- the
// signed encoding of a `ui8` zero point of 0, which is what every ReLU
// output carries once the quantizer folds the ReLU into the conv -- and
// `rocket-fold-conv-pad` marks only pads filled with exactly that, so the
// two cannot disagree. Mesa's and rocket-userspace's int8 encoders write the
// same register value, `(zp_u8 & 0xff) - 0x80`.
//
// Before this existed every int8 3x3 in a QDQ ResNet had its pad
// materialized as three CPU dispatches (transpose to NCHW, pad copy,
// transpose back) and could not chain from the 1x1 conv in front of it.
#rocket_dynamic_int8_requant_pad1_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = -128 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

#rocket_dynamic_int8_requant_pad1_s2_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = false,
  runtime_layout = true,
  input_zero_point = -128 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

// Requantized int8 depthwise: the same trade the dense requantized target
// makes, for the op that needs it most. All 13 of MobileNetV2's offloaded
// depthwise convolutions were on `int8_accumulator`, so each returned `i32`
// and had its requantization run as a CPU pass over a full activation tensor
// -- one `elementwise_i32xi32xi32xi8` per layer, the largest single category
// of CPU dispatch left in the model after the dense path was converted.
//
// Hardware-validated before any of this was written
// (`conv_depthwise_requant_hw.rs`): bit-exact at Cin 64 and 128 and at
// MobileNetV2's own 48, 144, 192 and 288, 884736 elements with none wrong.
// That test also settles the output layout question -- a requantized
// depthwise writes 16-byte atoms, not the 256-byte ones the accumulator
// path's depthwise uses.
//
// Stride 1 only. That is what the 13 offloaded depthwise convolutions used
// when this was written. Every depthwise layer in MobileNetV2 is padded,
// and its stride-2 ones now take
// #rocket_dynamic_depthwise_int8_requant_pad1_s2_target below, so an
// unpadded stride-2 twin would still claim nothing measured.
#rocket_dynamic_depthwise_int8_requant_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

// Requantized int8 depthwise with the model's "same" padding done by the
// CNA: the depthwise twin of #rocket_dynamic_int8_requant_pad1_target, at
// stride 1 and stride 2, baking the same fill. `input_zero_point = -128` is
// the signed encoding of a `ui8` zero point of 0, which every expand conv's
// output carries once the quantizer folds its ReLU6 (`Clip`) into the conv,
// and it reaches the hardware only as `CNA_PAD_CON1.pad_value`.
//
// Before these existed every 3x3 depthwise input in an int8 MobileNetV2
// went through a CPU NCHW pad copy and a transpose, so no expand ->
// depthwise edge could chain NPU-to-NPU. `rocket-transpose-quantized-conv-
// to-nhwc` moves the pad to the NHWC side and `rocket-fold-conv-pad` marks
// it, exactly as for the dense pad1 path.
//
// The stride-2 target is also the model's first *requantized* stride-2
// depthwise: before it, those four layers took the int8 accumulator path
// (#rocket_dynamic_depthwise_int8_target_s2) and a CPU i32 -> i8
// requantization behind each.
#rocket_dynamic_depthwise_int8_requant_pad1_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = -128 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

// ConvNeXt's 7x7 stride-1 depthwise with its pad 3 done by the CNA. Unlike
// the pad1 targets the fill is not baked: every ConvNeXt depthwise input
// carries its own zero point (the block's residual stream, not a ReLU
// output), so `input_zero_point` is a runtime push constant, between the
// output scale and output zero point in the order listed, and reaches the
// hardware only as `CNA_PAD_CON1.pad_value` (the zero-point correction is
// already in the bias). `depthwise_7x7_int8_probe_hw` with `ROCKET_DW_PAD=3`
// measures the CNA pad exact at fills -2, 37, -128 and 0.
#rocket_dynamic_depthwise_int8_requant_pad3_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 1 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = 0 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  pad_top = 3 : i32, pad_left = 3 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "input_zero_point", "output_zero_point"],
  per_channel_scale = true
}>

#rocket_dynamic_depthwise_int8_requant_pad1_s2_target = #hal.executable.target<"rocket", "rocket-flatbuffer-v1", {
  kernel = "conv2d",
  input_width = 0 : i32, input_height = 0 : i32, input_channels = 0 : i32,
  output_width = 0 : i32, output_height = 0 : i32, output_channels = 0 : i32,
  weights_width = 0 : i32, weights_height = 0 : i32, stride = 2 : i32,
  depthwise = true,
  runtime_layout = true,
  input_zero_point = -128 : i32, output_zero_point = 0 : i32, weights_zero_point = 0 : i32,
  input_scale = 1.0 : f32, weights_scale = 1.0 : f32, output_scale = 0.0 : f32,
  truncate_bits = 0 : i32,
  activation = "none", activation_cmp = 0 : i32,
  precision = "int8",
  pad_top = 1 : i32, pad_left = 1 : i32,
  runtime_dimensions = [
    "input_width", "input_height", "input_channels",
    "output_channels", "weights_width", "weights_height"
  ],
  runtime_quantization = ["output_scale", "output_zero_point"],
  per_channel_scale = true
}>

#dynamic_pipeline_layout = #hal.pipeline.layout<constants = 7, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// Six dimensions plus the two runtime quantization parameters, plus the one
// trailing layout word every Rocket target declares with `runtime_layout`
// (see below). The count has to match the target's lists exactly --
// RocketTarget.cpp checks it and the driver reads the constants in the same
// order, dimensions first.
//
// The layout word is the only push constant a shim does not compute from
// its operands: every shim passes a literal 0 ("every input dense, always
// write the dense output") and `rocket-assign-layout`, which rocket-compiler
// runs at the flow phase, replaces it per dispatch once the program is
// final: bits 0..15 say which input bindings read their producer's NC1HWC2
// cube in place (the compiler proved the geometries identical), bits 16..31
// how many Rocket dispatches read this result that way. The driver chains
// only the declared inputs and skips the dense output write when exactly
// that many consumers on its command buffer chained -- ISSUES.md P2 and
// COMPILER_ROADMAP.md 6.2, the first form.
// A residual epilogue's dispatch takes one more read-only binding: the
// skip tensor, in the output's own geometry, between the bias and the
// output (`Conv2DDef.epilogue_add`).
#dynamic_residual_pipeline_layout = #hal.pipeline.layout<constants = 7, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// Input, weights, bias, the per-channel requantization factors
// (Conv2DDef.per_channel_scale), output.
#dynamic_requant_pipeline_layout = #hal.pipeline.layout<constants = 9, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// The GELU target's: one more push constant, `lut_input_scale`.
#dynamic_requant_gelu_pipeline_layout = #hal.pipeline.layout<constants = 10, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// The pad-3 depthwise target's: one more push constant, `input_zero_point`.
#dynamic_requant_zero_point_pipeline_layout = #hal.pipeline.layout<constants = 10, bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

module attributes {transform.with_named_sequence} {

  hal.executable private @rocket_dynamic_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_matmul_executable {
    hal.executable.variant public @rocket_matmul_v1 target(#rocket_matmul_target) {
      hal.executable.export public @rocket_matmul ordinal(0) layout(#matmul_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_matmul() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_executable {
    hal.executable.variant public @rocket_pooling_avg_v1 target(#rocket_pooling_avg_target) {
      hal.executable.export public @rocket_pooling_avg ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_avg() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_elementwise_add_int8_relu_executable {
    hal.executable.variant public @rocket_elementwise_add_v1 target(#rocket_elementwise_add_int8_relu_target) {
      hal.executable.export public @rocket_elementwise_add ordinal(0) layout(#elementwise_binary_int8_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_elementwise_add() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_elementwise_add_executable {
    hal.executable.variant public @rocket_elementwise_add_v1 target(#rocket_elementwise_add_target) {
      hal.executable.export public @rocket_elementwise_add ordinal(0) layout(#elementwise_binary_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_elementwise_add() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_elementwise_sub_executable {
    hal.executable.variant public @rocket_elementwise_sub_v1 target(#rocket_elementwise_sub_target) {
      hal.executable.export public @rocket_elementwise_sub ordinal(0) layout(#elementwise_binary_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_elementwise_sub() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_elementwise_mul_executable {
    hal.executable.variant public @rocket_elementwise_mul_v1 target(#rocket_elementwise_mul_target) {
      hal.executable.export public @rocket_elementwise_mul ordinal(0) layout(#elementwise_binary_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_elementwise_mul() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_max_executable {
    hal.executable.variant public @rocket_pooling_max_v1 target(#rocket_pooling_max_target) {
      hal.executable.export public @rocket_pooling_max ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_max() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_max_int8_executable_s2 {
    hal.executable.variant public @rocket_pooling_max_v1 target(#rocket_pooling_max_int8_target_s2) {
      hal.executable.export public @rocket_pooling_max ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_max() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_max_int8_pad1_executable_s2 {
    hal.executable.variant public @rocket_pooling_max_v1 target(#rocket_pooling_max_int8_pad1_target_s2) {
      hal.executable.export public @rocket_pooling_max ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_max() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_max_pad1_executable_s2 {
    hal.executable.variant public @rocket_pooling_max_v1 target(#rocket_pooling_max_pad1_target_s2) {
      hal.executable.export public @rocket_pooling_max ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_max() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_max_executable_s2 {
    hal.executable.variant public @rocket_pooling_max_v1 target(#rocket_pooling_max_target_s2) {
      hal.executable.export public @rocket_pooling_max ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_max() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_min_executable {
    hal.executable.variant public @rocket_pooling_min_v1 target(#rocket_pooling_min_target) {
      hal.executable.export public @rocket_pooling_min ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_min() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_pooling_min_executable_s2 {
    hal.executable.variant public @rocket_pooling_min_v1 target(#rocket_pooling_min_target_s2) {
      hal.executable.export public @rocket_pooling_min ordinal(0) layout(#pooling_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_pooling_min() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_pad1_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_pad1_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_pad1_executable_s2 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_pad1_target_s2) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_relu_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_relu_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_relu_executable_s2 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_relu_target_s2) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_pad1_relu_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_pad1_relu_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_pad1_relu_executable_s2 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_pad1_relu_target_s2) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_residual_relu_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_residual_relu_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_residual_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_residual_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_residual_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_residual_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_relu6_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_relu6_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_pad1_relu6_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_pad1_relu6_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_pad1_relu6_executable_s2 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_pad1_relu6_target_s2) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_relu6_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_relu6_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_pad1_relu6_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_pad1_relu6_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_relu6_executable_s2 {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_relu6_target_s2) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_pad1_relu6_executable_s2 {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_pad1_relu6_target_s2) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_executable_s2 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_target_s2) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_executable_s3 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_target_s3) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_executable_s4 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_target_s4) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_executable_s2 {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_target_s2) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_executable_s3 {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_target_s3) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_executable_s4 {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_target_s4) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }


  hal.executable private @rocket_dynamic_int8_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_int8_executable_s2 {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_target_s2) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_int8_requant_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_requant_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_int8_requant_gelu_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_requant_gelu_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_requant_gelu_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_int8_requant_s2_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_requant_s2_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_int8_requant_pad1_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_requant_pad1_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_int8_requant_pad1_s2_executable {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(#rocket_dynamic_int8_requant_pad1_s2_target) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_int8_requant_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_int8_requant_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_int8_requant_pad1_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_int8_requant_pad1_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_int8_requant_pad3_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_int8_requant_pad3_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_requant_zero_point_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_int8_requant_pad1_s2_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_int8_requant_pad1_s2_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_requant_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_int8_executable {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_int8_target) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }

  hal.executable private @rocket_dynamic_depthwise_int8_executable_s2 {
    hal.executable.variant public @rocket_dynamic_depthwise_conv2d_v1 target(#rocket_dynamic_depthwise_int8_target_s2) {
      hal.executable.export public @rocket_dynamic_depthwise_conv2d ordinal(0) layout(#dynamic_pipeline_layout) count(%device: !hal.device, %workload: index) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @rocket_dynamic_depthwise_conv2d() {
          return
        }
      }
    }
  }


  // The zero bias of every Rocket dispatch whose op has none: the bias-less
  // matmul and convolutions below slice [0, N) out of one of these.
  //
  // They used to build it with a linalg.fill over tensor.empty(N). N is
  // dynamic inside these never-inlined functions, so that fill ran on every
  // inference into a fresh transient buffer. The runtime's packed-bias cache
  // is keyed on the bias binding's buffer, so each new buffer missed it, and
  // a fill recorded in the same command buffer as its readers made it refuse
  // to cache at all: Qwen3 prefill repacked about 60 bias blocks a call.
  // A global is materialized once, at a stable address.
  //
  // #util.inline.never keeps util-fold-globals from turning the loads back
  // into per-call splats. The sizes are the admission ceilings, so every
  // slice is in bounds: N <= MAX_ADMITTED_MATMUL_N (262144) for an fp16
  // matmul or convolution, Cout <= conv::MAX_OUTPUT_CHANNELS (4096) for
  // an int8 one. Raise these with those constants.
  util.global private @rocket_zero_bias_f16 <inlining_policy = #util.inline.never> = dense<0.0> : tensor<262144xf16>
  util.global private @rocket_zero_bias_i32 <inlining_policy = #util.inline.never> = dense<0> : tensor<4096xi32>

  // The replacement for a matched linalg.matmul.
  //
  // No reshaping: the dispatch's operands are the 2-D matrices as they
  // stand. The tensor types here only fix each binding's size, and the
  // runtime derives the geometry from the M/K/N push constants -- it is
  // `fc::Shape` that knows M is a convolution width and K its input
  // channels, not this file. A is [M,K] row-major and B is [K,N], which is
  // already a 1x1 HWCF filter; the matcher pins the indexing maps so a
  // transposed operand cannot arrive here claiming to be one.
  //
  // The bias binding is zero-filled. MobileNetV2's bias add is a separate
  // linalg.generic and stays on the CPU: folding it would cost a matcher
  // that claims two ops for one elementwise pass over 1001 floats.
  //
  // Both matrix operands arrive already f16: RocketDemoteConvInputsPass
  // narrows a matmul exactly as it narrows a convolution, and
  // @match_rocket_matmul requires the result. This function used to do the
  // narrowing itself, which looked equivalent and was not -- it is never
  // inlined (every dispatch formed inside it is named
  // `call_rocket_matmul_dispatch_N`), so a truncf here is invisible to
  // const-expr hoisting and re-narrows the *constant* classifier weights on
  // every inference: 1.79M elements of CPU work into a fresh transient
  // buffer, which then misses the runtime's packed-coefficient cache every
  // time as well. Demoted in the caller instead, const-eval folds it into an
  // initializer, as it already did for every convolution's weights.
  util.func private @call_rocket_matmul(
      %lhs: tensor<?x?xf16>,
      %rhs: tensor<?x?xf16>,
      %init: tensor<?x?xf32>) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index

    %m = tensor.dim %lhs, %c0 : tensor<?x?xf16>
    %k = tensor.dim %lhs, %c1 : tensor<?x?xf16>
    %n = tensor.dim %rhs, %c1 : tensor<?x?xf16>

    %m_i32 = arith.index_cast %m : index to i32
    %k_i32 = arith.index_cast %k : index to i32
    %n_i32 = arith.index_cast %n : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%n] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_matmul_executable::@rocket_matmul_v1::@rocket_matmul(
          %m_i32, %k_i32, %n_i32, %layout_i32,
          %lhs, %rhs, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32,
           tensor<?x?xf16>{%m, %k},
           tensor<?x?xf16>{%k, %n},
           tensor<?xf16>{%n})
        -> tensor<?x?xf16>{%m, %n}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(%m, %n) : tensor<?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1) -> (d0, d1)>,
          affine_map<(d0, d1) -> (d0, d1)>,
          affine_map<(d0, d1) -> (d0, d1)>
        ],
        iterator_types = ["parallel", "parallel"]
      } ins(%raw_f16, %init : tensor<?x?xf16>, tensor<?x?xf32>)
        outs(%final_empty : tensor<?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<?x?xf32>

    util.return %final : tensor<?x?xf32>
  }

  // The replacement for a matched linalg.pooling_nchw_sum.
  //
  // Three things happen around the dispatch, and each is here because the
  // hardware and the input dialect disagree about something:
  //
  //   * NCHW -> NHWC and back. The PPU reads and writes NC1HWC2 cubes built
  //     from NHWC, and pooling arrives NCHW because that is what
  //     torch-mlir emits and, unlike dense convolution, nothing upstream
  //     converts it (the same reason the depthwise NCHW shim above exists).
  //   * f32 -> f16 and back. Nothing demotes pooling inputs the way
  //     RocketDemoteConvInputsPass demotes convolution and matmul ones, so the
  //     truncation is explicit here.
  //   * a multiply by kh*kw. The op is a *sum* pool and the hardware
  //     computes an *average*, so the result is scaled back up to the sum
  //     the consumer expects. The model's own divide then produces the
  //     average it was always going to.
  //
  // The `outs` operand is an accumulator initialiser, so it is added rather
  // than ignored -- the same contract the convolution shims honour.
  util.func private @call_rocket_pooling_avg_nchw(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2/3 are the spatial extent.
    %channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf32>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input_nhwc : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %averaged = flow.dispatch
        @rocket_pooling_executable::@rocket_pooling_avg_v1::@rocket_pooling_avg(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // %init arrives NCHW too; line it up with the NHWC result.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Undo the hardware's divide -- the matched op is a sum pool -- widen
    // back to f32, and add the accumulator initialiser.
    //
    // Explicitly a CPU dispatch, like the convolution shims' accumulate and
    // for the same reason: an op that consumes the Rocket result inherits
    // its affinity, gets formed into an executable for the rocket device,
    // and that executable has no conv2d config to serialize. The failure is
    // a serialization error naming a missing `input_width`, which is a long
    // way from the cause.
    %taps = arith.muli %kernel_height, %kernel_width : index

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %taps_i32 = arith.index_cast %taps : index to i32
    %taps_f32 = arith.sitofp %taps_i32 : i32 to f32
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%averaged, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%average: f16, %initial: f32, %out: f32):
        %average_f32 = arith.extf %average : f16 to f32
        %sum = arith.mulf %average_f32, %taps_f32 : f32
        %accumulated = arith.addf %sum, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W].
    %final_nchw_empty = tensor.empty(%channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // The f16 twin of the shim above, for a model imported already in f16.
  //
  // The executable is unchanged -- `#rocket_pooling_avg_target` is already
  // `precision = "fp16"`, so the hardware side of this was never the gap.
  // What the f32 shim does that this one must not is truncate on the way in
  // and widen on the way out: an f16 model's pool arrives f16 and its
  // consumer wants f16 back, so both conversions would be round trips that
  // only lose bits. Everything else -- the NCHW <-> NHWC transposes, the
  // multiply by kh*kw that turns the hardware's average back into the sum a
  // `linalg.pooling_nchw_sum` promises, and folding in the accumulator
  // initialiser -- is identical.
  //
  // **The correction arithmetic stays in f32 even though the tensors are
  // f16.** The hardware returns an average and the model divides by the same
  // kh*kw immediately after, so scaling up and back down in f16 would round
  // twice for nothing; on MobileNetV2's 7x7 pool that is a multiply by 49
  // into a range where f16's ulp is 0.25. Widening the two operands, doing
  // the multiply-add in f32, and truncating once at the end costs nothing
  // (the generic runs in f32 registers regardless) and rounds once.
  util.func private @call_rocket_pooling_avg_nchw_f16(
      %input: tensor<1x?x?x?xf16>,
      %window: tensor<?x?xf16>,
      %init: tensor<1x?x?x?xf16>) -> tensor<1x?x?x?xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2/3 are the spatial extent.
    %channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf16>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf16>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf16>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf16>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %averaged = flow.dispatch
        @rocket_pooling_executable::@rocket_pooling_avg_v1::@rocket_pooling_avg(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_nhwc)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // %init arrives NCHW too; line it up with the NHWC result.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %channels) : tensor<1x?x?x?xf16>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf16>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    // Undo the hardware's divide and add the accumulator initialiser. A
    // plain generic, not a pre-formed CPU dispatch, for the reason the f32
    // shim gives: rocket-pin-unclaimed-dispatches keeps it off the NPU.
    %taps = arith.muli %kernel_height, %kernel_width : index
    %taps_i32 = arith.index_cast %taps : index to i32
    %taps_f32 = arith.sitofp %taps_i32 : i32 to f32
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf16>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%averaged, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf16>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%average: f16, %initial: f16, %out: f16):
        %average_f32 = arith.extf %average : f16 to f32
        %sum = arith.mulf %average_f32, %taps_f32 : f32
        %initial_f32 = arith.extf %initial : f16 to f32
        %accumulated = arith.addf %sum, %initial_f32 : f32
        %narrowed = arith.truncf %accumulated : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W].
    %final_nchw_empty = tensor.empty(%channels, %output_height, %output_width) : tensor<1x?x?x?xf16>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf16>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf16>
  }


  // Two-tensor element-wise `add`, rank 3. The shape a compiled model
  // actually presents: ONNX `Add`/`Mul`/`Sub` reach the spec as a
  // `linalg.generic` over `1x?x?` with an `arith.addf` body (verified
  // by compiling a torch-onnx probe to `--compile-to=preprocessing`), not as
  // a `linalg.add` named op and not as `linalg.elementwise`.
  //
  // `1 x T x C` maps to the hardware cube as width = T, height = 1,
  // channels = C: the trailing dimension is innermost in memory and is what
  // NC1HWC2 packs into feature atoms, and the leading 1 is the batch the
  // matcher pins. For ViT that is 197 tokens of 768 (or 3072) channels.
  //
  // There is no init to fold in, unlike the pooling shims: `O = A add B`
  // writes every element, so the `outs` operand is a pure destination and
  // the CPU epilogue only has to widen f16 back to f32.
  // The int8 residual add. Arguments are the matched DAG's block arguments
  // in order: both NHWC operands, then the canonical generic's scalars --
  // scale, zero point for `a`, for `b`, for the output (zero points already
  // in the signed encoding), and the ReLU floor and int8 clamp bounds, which
  // the hardware applies itself and which are here only because the CPU form
  // names them.
  util.func private @call_rocket_elementwise_add_int8_relu(
      %a: tensor<1x?x?x?xi8>,
      %b: tensor<1x?x?x?xi8>,
      %a_scale: f32, %a_zero_point: i32,
      %b_scale: f32, %b_zero_point: i32,
      %output_scale: f32, %output_zero_point: i32,
      %floor: f32, %int8_min: f32, %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %height = tensor.dim %a, %c1 : tensor<1x?x?x?xi8>
    %width = tensor.dim %a, %c2 : tensor<1x?x?x?xi8>
    %channels = tensor.dim %a, %c3 : tensor<1x?x?x?xi8>
    %width_i32 = arith.index_cast %width : index to i32
    %height_i32 = arith.index_cast %height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    // Scales travel as their f32 bit patterns (ElementwiseQuantParam).
    %a_scale_i32 = arith.bitcast %a_scale : f32 to i32
    %b_scale_i32 = arith.bitcast %b_scale : f32 to i32
    %output_scale_i32 = arith.bitcast %output_scale : f32 to i32
    %layout_i32 = arith.constant 0 : i32
    %sum = flow.dispatch
        @rocket_elementwise_add_int8_relu_executable::@rocket_elementwise_add_v1::@rocket_elementwise_add(
          %width_i32, %height_i32, %channels_i32,
          %a_scale_i32, %a_zero_point, %b_scale_i32, %b_zero_point,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %a, %b)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%height, %width, %channels},
           tensor<1x?x?x?xi8>{%height, %width, %channels})
        -> tensor<1x?x?x?xi8>{%height, %width, %channels}
    util.return %sum : tensor<1x?x?x?xi8>
  }

  util.func private @call_rocket_elementwise_add(
      %lhs: tensor<1x?x?xf32>,
      %rhs: tensor<1x?x?xf32>,
      %init: tensor<1x?x?xf32>) -> tensor<1x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    %tokens = tensor.dim %lhs, %c1 : tensor<1x?x?xf32>
    %channels = tensor.dim %lhs, %c2 : tensor<1x?x?xf32>

    %width_i32 = arith.index_cast %tokens : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    // Height is 1: a rank-3 token tensor is one row of `tokens` pixels.
    %height_i32 = arith.constant 1 : i32

    // The EW datapath is fp16; the model's tensors are f32.
    %lhs_f16_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf16>
    %lhs_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%lhs : tensor<1x?x?xf32>)
        outs(%lhs_f16_empty : tensor<1x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?xf16>

    %rhs_f16_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf16>
    %rhs_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%rhs : tensor<1x?x?xf32>)
        outs(%rhs_f16_empty : tensor<1x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %combined = flow.dispatch
        @rocket_elementwise_add_executable::@rocket_elementwise_add_v1::@rocket_elementwise_add(
          %width_i32, %height_i32, %channels_i32, %layout_i32,
          %lhs_f16, %rhs_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32,
           tensor<1x?x?xf16>{%tokens, %channels},
           tensor<1x?x?xf16>{%tokens, %channels})
        -> tensor<1x?x?xf16>{%tokens, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%combined : tensor<1x?x?xf16>)
        outs(%final_empty : tensor<1x?x?xf32>) {
      ^bb0(%value: f16, %out: f32):
        %widened = arith.extf %value : f16 to f32
        linalg.yield %widened : f32
    } -> tensor<1x?x?xf32>

    util.return %final : tensor<1x?x?xf32>
  }

  // Two-tensor element-wise `subtract`, rank 3. The shape a compiled model
  // actually presents: ONNX `Add`/`Mul`/`Sub` reach the spec as a
  // `linalg.generic` over `1x?x?` with an `arith.subf` body (verified
  // by compiling a torch-onnx probe to `--compile-to=preprocessing`), not as
  // a `linalg.add` named op and not as `linalg.elementwise`.
  //
  // `1 x T x C` maps to the hardware cube as width = T, height = 1,
  // channels = C: the trailing dimension is innermost in memory and is what
  // NC1HWC2 packs into feature atoms, and the leading 1 is the batch the
  // matcher pins. For ViT that is 197 tokens of 768 (or 3072) channels.
  //
  // There is no init to fold in, unlike the pooling shims: `O = A subtract B`
  // writes every element, so the `outs` operand is a pure destination and
  // the CPU epilogue only has to widen f16 back to f32.
  util.func private @call_rocket_elementwise_sub(
      %lhs: tensor<1x?x?xf32>,
      %rhs: tensor<1x?x?xf32>,
      %init: tensor<1x?x?xf32>) -> tensor<1x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    %tokens = tensor.dim %lhs, %c1 : tensor<1x?x?xf32>
    %channels = tensor.dim %lhs, %c2 : tensor<1x?x?xf32>

    %width_i32 = arith.index_cast %tokens : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    // Height is 1: a rank-3 token tensor is one row of `tokens` pixels.
    %height_i32 = arith.constant 1 : i32

    // The EW datapath is fp16; the model's tensors are f32.
    %lhs_f16_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf16>
    %lhs_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%lhs : tensor<1x?x?xf32>)
        outs(%lhs_f16_empty : tensor<1x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?xf16>

    %rhs_f16_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf16>
    %rhs_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%rhs : tensor<1x?x?xf32>)
        outs(%rhs_f16_empty : tensor<1x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %combined = flow.dispatch
        @rocket_elementwise_sub_executable::@rocket_elementwise_sub_v1::@rocket_elementwise_sub(
          %width_i32, %height_i32, %channels_i32, %layout_i32,
          %lhs_f16, %rhs_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32,
           tensor<1x?x?xf16>{%tokens, %channels},
           tensor<1x?x?xf16>{%tokens, %channels})
        -> tensor<1x?x?xf16>{%tokens, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%combined : tensor<1x?x?xf16>)
        outs(%final_empty : tensor<1x?x?xf32>) {
      ^bb0(%value: f16, %out: f32):
        %widened = arith.extf %value : f16 to f32
        linalg.yield %widened : f32
    } -> tensor<1x?x?xf32>

    util.return %final : tensor<1x?x?xf32>
  }

  // Two-tensor element-wise `multiply`, rank 3. The shape a compiled model
  // actually presents: ONNX `Add`/`Mul`/`Sub` reach the spec as a
  // `linalg.generic` over `1x?x?` with an `arith.mulf` body (verified
  // by compiling a torch-onnx probe to `--compile-to=preprocessing`), not as
  // a `linalg.add` named op and not as `linalg.elementwise`.
  //
  // `1 x T x C` maps to the hardware cube as width = T, height = 1,
  // channels = C: the trailing dimension is innermost in memory and is what
  // NC1HWC2 packs into feature atoms, and the leading 1 is the batch the
  // matcher pins. For ViT that is 197 tokens of 768 (or 3072) channels.
  //
  // There is no init to fold in, unlike the pooling shims: `O = A multiply B`
  // writes every element, so the `outs` operand is a pure destination and
  // the CPU epilogue only has to widen f16 back to f32.
  util.func private @call_rocket_elementwise_mul(
      %lhs: tensor<1x?x?xf32>,
      %rhs: tensor<1x?x?xf32>,
      %init: tensor<1x?x?xf32>) -> tensor<1x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    %tokens = tensor.dim %lhs, %c1 : tensor<1x?x?xf32>
    %channels = tensor.dim %lhs, %c2 : tensor<1x?x?xf32>

    %width_i32 = arith.index_cast %tokens : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    // Height is 1: a rank-3 token tensor is one row of `tokens` pixels.
    %height_i32 = arith.constant 1 : i32

    // The EW datapath is fp16; the model's tensors are f32.
    %lhs_f16_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf16>
    %lhs_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%lhs : tensor<1x?x?xf32>)
        outs(%lhs_f16_empty : tensor<1x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?xf16>

    %rhs_f16_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf16>
    %rhs_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%rhs : tensor<1x?x?xf32>)
        outs(%rhs_f16_empty : tensor<1x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %combined = flow.dispatch
        @rocket_elementwise_mul_executable::@rocket_elementwise_mul_v1::@rocket_elementwise_mul(
          %width_i32, %height_i32, %channels_i32, %layout_i32,
          %lhs_f16, %rhs_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32,
           tensor<1x?x?xf16>{%tokens, %channels},
           tensor<1x?x?xf16>{%tokens, %channels})
        -> tensor<1x?x?xf16>{%tokens, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(%tokens, %channels) : tensor<1x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
          affine_map<(d0, d1, d2) -> (d0, d1, d2)>
        ],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%combined : tensor<1x?x?xf16>)
        outs(%final_empty : tensor<1x?x?xf32>) {
      ^bb0(%value: f16, %out: f32):
        %widened = arith.extf %value : f16 to f32
        linalg.yield %widened : f32
    } -> tensor<1x?x?xf32>

    util.return %final : tensor<1x?x?xf32>
  }

  // Max pool, NHWC, stride 1. NHWC is the hardware's own layout, so unlike the
  // average pool's NCHW shim there is nothing to transpose on either side.
  util.func private @call_rocket_pooling_max_nhwc(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NHWC: dims 1 and 2 are the spatial extent, dim 3 is channels.
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_executable::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.maximumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final_nhwc : tensor<1x?x?x?xf32>
  }

  // Max pool, NHWC, stride 2 -- the shape a real model actually has. Identical
  // to the stride-1 shim but for the executable it dispatches to; stride is
  // baked per executable, matching the convolution variants.
  // The int8 twin of @call_rocket_pooling_max_nhwc_s2: no narrowing on the
  // way in, and the accumulator initialiser folds back in with a signed max.
  // rocket-fold-neutral-init drops that when the init is a fill of -128 (the
  // int8 max's neutral element), which is what lets a following Rocket
  // dispatch read this one's cube in place.
  util.func private @call_rocket_pooling_max_nhwc_s2_i8(
      %input: tensor<1x?x?x?xi8>,
      %window: tensor<?x?xi8>,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xi8>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32
    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_int8_executable_s2::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %channels}
    %final_empty = tensor.empty(%output_height, %output_width, %channels)
        : tensor<1x?x?x?xi8>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init : tensor<1x?x?x?xi8>, tensor<1x?x?x?xi8>)
        outs(%final_empty : tensor<1x?x?x?xi8>) {
      ^bb0(%pooled_value: i8, %initial: i8, %out: i8):
        %accumulated = arith.maxsi %pooled_value, %initial : i8
        linalg.yield %accumulated : i8
    } -> tensor<1x?x?x?xi8>
    util.return %final : tensor<1x?x?x?xi8>
  }

  // The pad1 twin: %input is the *unpadded* tensor -- the PPU pads it -- so
  // the output extents come from %init rather than from the input.
  util.func private @call_rocket_pooling_max_nhwc_s2_i8_pad1(
      %input: tensor<1x?x?x?xi8>,
      %window: tensor<?x?xi8>,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xi8>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32
    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_int8_pad1_executable_s2::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %channels}
    %final_empty = tensor.empty(%output_height, %output_width, %channels)
        : tensor<1x?x?x?xi8>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init : tensor<1x?x?x?xi8>, tensor<1x?x?x?xi8>)
        outs(%final_empty : tensor<1x?x?x?xi8>) {
      ^bb0(%pooled_value: i8, %initial: i8, %out: i8):
        %accumulated = arith.maxsi %pooled_value, %initial : i8
        linalg.yield %accumulated : i8
    } -> tensor<1x?x?x?xi8>
    util.return %final : tensor<1x?x?x?xi8>
  }

  util.func private @call_rocket_pooling_max_nhwc_s2(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NHWC: dims 1 and 2 are the spatial extent, dim 3 is channels.
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_executable_s2::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.maximumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final_nhwc : tensor<1x?x?x?xf32>
  }

  // Max pool, NCHW, stride 1. ONNX imports max pools NCHW, and
  // iree-preprocessing-convert-conv-to-channels-last does not touch pooling
  // ops -- verified here: a linalg.pooling_nchw_max survives the spec's
  // preprocessing unchanged. So this layout needs its own shim rather than
  // being normalized into the NHWC one above.
  // The pad-1 twin of @call_rocket_pooling_max_nhwc_s2: %input_5d is the
  // *unpadded* rank-5 tensor the matched pad read, so the output extents come
  // from %init, not from the input.
  util.func private @call_rocket_pooling_max_nhwc_s2_pad1(
      %input_5d: tensor<1x1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    // The unpadded channels-last `1x1xHxWxC` tensor the matched pad read;
    // the PPU pads it (pad 1, the executable's own fields).
    %input = tensor.collapse_shape %input_5d [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf32> into tensor<1x?x?x?xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NHWC: dims 1 and 2 are the spatial extent, dim 3 is channels.
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_pad1_executable_s2::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.maximumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final_nhwc : tensor<1x?x?x?xf32>
  }

  // The f16 twin of @call_rocket_pooling_max_nhwc_s2_pad1, for a model
  // imported in f16 (the fp16 ONNX exports): the tensor is already the PPU's
  // precision, so there is nothing to narrow or widen. The init still folds
  // in with a max, which rocket-fold-neutral-init drops for the -inf fill,
  // so the next Rocket dispatch reads this one's cube in place.
  util.func private @call_rocket_pooling_max_nhwc_s2_pad1_f16(
      %input_5d: tensor<1x1x?x?x?xf16>,
      %window: tensor<?x?xf16>,
      %init: tensor<1x?x?x?xf16>) -> tensor<1x?x?x?xf16> {
    // The unpadded channels-last `1x1xHxWxC` tensor the matched pad read;
    // the PPU pads it (pad 1, the executable's own fields).
    %input = tensor.collapse_shape %input_5d [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf16>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf16>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf16>
    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32
    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_pad1_executable_s2::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}
    %final_empty = tensor.empty(%output_height, %output_width, %channels)
        : tensor<1x?x?x?xf16>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%pooled_value: f16, %initial: f16, %out: f16):
        %accumulated = arith.maximumf %pooled_value, %initial : f16
        linalg.yield %accumulated : f16
    } -> tensor<1x?x?x?xf16>
    util.return %final : tensor<1x?x?x?xf16>
  }

  // Max pool, NCHW, stride 1. ONNX imports max pools NCHW, and
  // iree-preprocessing-convert-conv-to-channels-last does not touch pooling
  // ops -- verified here: a linalg.pooling_nchw_max survives the spec's
  // preprocessing unchanged. So this layout needs its own shim rather than
  // being normalized into the NHWC one above.
  util.func private @call_rocket_pooling_max_nchw(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2 and 3 are the spatial extent.
    %channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf32>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input_nhwc : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_executable::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // %init arrives NCHW too; line it up with the NHWC result.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.maximumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W].
    %final_nchw_empty = tensor.empty(%channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Max pool, NCHW, stride 2.
  util.func private @call_rocket_pooling_max_nchw_s2(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2 and 3 are the spatial extent.
    %channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf32>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input_nhwc : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_max_executable_s2::@rocket_pooling_max_v1::@rocket_pooling_max(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // %init arrives NCHW too; line it up with the NHWC result.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.maximumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W].
    %final_nchw_empty = tensor.empty(%channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Min pool, NHWC, stride 1. Derived from the max shim above and identical
  // to it but for the reduction it dispatches and the `arith.minimumf` that
  // folds in the initialiser -- linalg defines a min pool as `O = min(O, I)`,
  // confirmed by generalizing the named op.
  util.func private @call_rocket_pooling_min_nhwc(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NHWC: dims 1 and 2 are the spatial extent, dim 3 is channels.
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_min_executable::@rocket_pooling_min_v1::@rocket_pooling_min(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.minimumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final_nhwc : tensor<1x?x?x?xf32>
  }

  // Min pool, NHWC, stride 2.
  util.func private @call_rocket_pooling_min_nhwc_s2(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NHWC: dims 1 and 2 are the spatial extent, dim 3 is channels.
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %pooled = flow.dispatch
        @rocket_pooling_min_executable_s2::@rocket_pooling_min_v1::@rocket_pooling_min(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%pooled, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%pooled_value: f16, %initial: f32, %out: f32):
        %pooled_f32 = arith.extf %pooled_value : f16 to f32
        %accumulated = arith.minimumf %pooled_f32, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final_nhwc : tensor<1x?x?x?xf32>
  }


  // Average pool, NHWC. The layout counterpart of @call_rocket_pooling_avg_nchw
  // above, and the same operation: run the hardware's *average* and multiply
  // it back up by kh*kw, because linalg has no average pool and the PPU has no
  // sum mode. What NHWC drops is the three transposes -- input, initialiser
  // and result -- since this is already the layout the hardware wants.
  //
  // It shares @rocket_pooling_executable with the NCHW shim rather than
  // getting one of its own: the executable takes NC1HWC2 cubes and knows
  // nothing about the logical layout its caller started from, so only the
  // shim differs.
  util.func private @call_rocket_pooling_avg_nhwc(
      %input: tensor<1x?x?x?xf32>,
      %window: tensor<?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NHWC: dims 1 and 2 are the spatial extent, dim 3 is channels.
    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf32>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf32>
    %channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf32>
    // The window operand carries no values, only [kh, kw].
    %kernel_height = tensor.dim %window, %c0 : tensor<?x?xf32>
    %kernel_width = tensor.dim %window, %c1 : tensor<?x?xf32>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %channels_i32 = arith.index_cast %channels : index to i32
    %kernel_width_i32 = arith.index_cast %kernel_width : index to i32
    %kernel_height_i32 = arith.index_cast %kernel_height : index to i32

    // The PPU pools in fp16; the model's tensor is f32.
    %input_f16_empty = tensor.empty(%input_height, %input_width, %channels) : tensor<1x?x?x?xf16>
    %input_f16 = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%input : tensor<1x?x?x?xf32>)
        outs(%input_f16_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %averaged = flow.dispatch
        @rocket_pooling_executable::@rocket_pooling_avg_v1::@rocket_pooling_avg(
          %input_width_i32, %input_height_i32, %channels_i32,
          %kernel_width_i32, %kernel_height_i32, %layout_i32,
          %input_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %channels}

    %taps = arith.muli %kernel_height, %kernel_width : index

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %taps_i32 = arith.index_cast %taps : index to i32
    %taps_f32 = arith.sitofp %taps_i32 : i32 to f32
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%averaged, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%average: f16, %initial: f32, %out: f32):
        %average_f32 = arith.extf %average : f16 to f32
        %sum = arith.mulf %average_f32, %taps_f32 : f32
        %accumulated = arith.addf %sum, %initial : f32
        linalg.yield %accumulated : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final_nhwc : tensor<1x?x?x?xf32>
  }

  // The padded-convolution shim, stride 1.
  //
  // Identical to @call_rocket_dynamic_conv2d except for what arrives: the
  // input is the **unpadded** tensor, because the DAG match claimed the
  // `tensor.pad` along with the convolution and yielded the pad's source as
  // the leaf. The CNA does the padding instead, from the target's static
  // `pad_top`/`pad_left`.
  //
  // It arrives rank 5 -- `1x1xHxWxC` -- because the channels-last conversion
  // pads in that form and collapses to rank 4 for the convolution, and the
  // collapse is inside the claimed subgraph. Collapsing here rather than
  // matching a rank-4 pad keeps the template to the shape models actually
  // produce.
  //
  // The dimensions pushed are the *unpadded* extents, which is what the
  // runtime wants: it derives the output extent itself from those plus the
  // stride and the pad it was given.
  util.func private @call_rocket_dynamic_conv2d_pad1(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // The padded-convolution shim, stride 2.
  //
  // Identical to @call_rocket_dynamic_conv2d except for what arrives: the
  // input is the **unpadded** tensor, because the DAG match claimed the
  // `tensor.pad` along with the convolution and yielded the pad's source as
  // the leaf. The CNA does the padding instead, from the target's static
  // `pad_top`/`pad_left`.
  //
  // It arrives rank 5 -- `1x1xHxWxC` -- because the channels-last conversion
  // pads in that form and collapses to rank 4 for the convolution, and the
  // collapse is inside the claimed subgraph. Collapsing here rather than
  // matching a rank-4 pad keeps the template to the shape models actually
  // produce.
  //
  // The dimensions pushed are the *unpadded* extents, which is what the
  // runtime wants: it derives the output extent itself from those plus the
  // stride and the pad it was given.
  util.func private @call_rocket_dynamic_conv2d_pad1_s2(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // The ReLU6 shim. Same dispatch as @call_rocket_dynamic_conv2d with two
  // differences, both of which are the point of the target:
  //
  //   * the bias binding carries the model's real per-channel bias instead
  //     of a zero fill, so the DPU's BS plane adds it before BN clamps; and
  //   * the CPU epilogue only widens f16 -> f32. It no longer adds the bias,
  //     because the hardware already did, and it no longer needs a separate
  //     clamp dispatch, which is the 43.8 MB of f32 traffic per inference
  //     this whole path exists to remove.
  //
  // `%low` and `%high` are unused. They are parameters because the DAG match
  // yields every leaf of the subgraph it claimed, and keeping them in the
  // signature documents where the ceiling went: into the target's static
  // `activation_cmp`, guaranteed to be 6.0 by `rocket-fuse-conv-relu6`.
  //
  // The bias is narrowed to f16 here because that is the binding type the
  // Conv2D ABI gives it; the driver widens it straight back to f32 for
  // BRDMA (`pack_fp16_bias_to_rocket`), so the round trip costs one f16
  // rounding per output channel and nothing per element.
  util.func private @call_rocket_dynamic_conv2d_relu(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_relu_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_relu_s2(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_relu_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_pad1_relu(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_relu_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_pad1_relu_s2(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_relu_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_bias(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_bias_s2(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_pad1_bias(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_pad1_bias_s2(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The wire binding is f16; the hardware widens it to f32 on the BS
    // plane, so this costs one f16 rounding per output channel.
    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // The widen is a plain generic, not a pre-formed dispatch, so that when
    // the model narrows straight back to f16 (every f16 import does) the
    // canonicaliser folds the pair away and the next Rocket dispatch reads
    // this one's result directly. That is the edge ISSUES.md P2's chaining
    // works on; a `flow.dispatch.workgroups` here would be opaque to it.
    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_residual_relu(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %skip: tensor<1x?x?x?xf16>,
      %low: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_residual_relu_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16, %skip)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels},
           tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  // Linear twins of @call_rocket_dynamic_conv2d_residual_relu, for
  // #rocket_dynamic_residual_target: no %low (nothing clamps the sum). The
  // `_wide` one takes an f32 skip, which is how an f32 import's residual add
  // arrives, and narrows it here.
  util.func private @call_rocket_dynamic_conv2d_residual(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %skip: tensor<1x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_residual_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16, %skip)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels},
           tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_residual_wide(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %skip_f32: tensor<1x?x?x?xf32>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    // The skip arrives f32 (an f32 import); the binding is f16. In a chain
    // the skip is the previous dispatch's widened result, and this truncf
    // cancels against that widen.
    %skip_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf16>
    %skip = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%skip_f32 : tensor<1x?x?x?xf32>)
        outs(%skip_empty : tensor<1x?x?x?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<1x?x?x?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_residual_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16, %skip)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels},
           tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    %final_empty = tensor.empty(%output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>
    util.return %final : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_conv2d_relu6(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_relu6_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // Pad-1 twin of @call_rocket_dynamic_conv2d_relu6, stride 1.
  // `%input` is the *unpadded* rank-5 channels-last tensor the matcher hands
  // over (the pad's source); the target has the CNA pad it, so the extents
  // passed are the unpadded ones, as @call_rocket_dynamic_conv2d_pad1_relu
  // does for the ReLU twin.
  util.func private @call_rocket_dynamic_conv2d_pad1_relu6(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_relu6_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // Pad-1 twin of @call_rocket_dynamic_conv2d_relu6, stride 2.
  // `%input` is the *unpadded* rank-5 channels-last tensor the matcher hands
  // over (the pad's source); the target has the CNA pad it, so the extents
  // passed are the unpadded ones, as @call_rocket_dynamic_conv2d_pad1_relu
  // does for the ReLU twin.
  util.func private @call_rocket_dynamic_conv2d_pad1_relu6_s2(
      %input: tensor<1x1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %input_nhwc = tensor.collapse_shape %input [[0], [1, 2], [3], [4]]
        : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>

    %input_height = tensor.dim %input_nhwc, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input_nhwc, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input_nhwc, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_pad1_relu6_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // Generic runtime-shape adapter. Batch remains statically one because it is
  // fixed by the Rocket Conv ABI. Every other logical Conv dimension is read
  // from the cast-compatible tensor operands and passed as an i32 push
  // constant in exactly the order declared by #rocket_dynamic_target.
  util.func private @call_rocket_dynamic_conv2d(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    // %output_height/%output_width stay index-typed: they still describe the
    // dispatch result shape, but they are not push constants -- the runtime
    // derives the output extent itself.
    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // Stride-2 counterpart of call_rocket_dynamic_conv2d -- byte-identical
  // apart from the executable it dispatches to (@rocket_dynamic_executable_s2,
  // whose #rocket_dynamic_target_s2 bakes stride=2: the wire format's
  // Conv2DDef.stride is a fixed per-variant attribute, not one of the
  // runtime-settable push constants above, so a distinct stride needs its
  // own executable rather than a runtime argument). Hardware-confirmed for
  // dense fp16 at stride 2/3/4, both 1x1 and 3x3 kernels
  // (conv_wide_shape_hw.rs::shape_generalised_convs_run_on_npu, all 40
  // combinations pass -- see DESIGN_NOTES.md "Stride and large-width
  // sweeps").
  util.func private @call_rocket_dynamic_conv2d_s2(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // Stride-3 counterpart of call_rocket_dynamic_conv2d -- byte-identical
  // apart from the executable it dispatches to (@rocket_dynamic_executable_s3,
  // whose #rocket_dynamic_target_s3 bakes stride=3: the wire format's
  // Conv2DDef.stride is a fixed per-variant attribute, not one of the
  // runtime-settable push constants above, so a distinct stride needs its
  // own executable rather than a runtime argument). Hardware-confirmed for
  // dense fp16 at stride 2/3/4, both 1x1 and 3x3 kernels
  // (conv_wide_shape_hw.rs::shape_generalised_convs_run_on_npu, all 40
  // combinations pass -- see DESIGN_NOTES.md "Stride and large-width
  // sweeps").
  util.func private @call_rocket_dynamic_conv2d_s3(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_executable_s3::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // Stride-4 counterpart of call_rocket_dynamic_conv2d -- byte-identical
  // apart from the executable it dispatches to (@rocket_dynamic_executable_s4,
  // whose #rocket_dynamic_target_s4 bakes stride=4: the wire format's
  // Conv2DDef.stride is a fixed per-variant attribute, not one of the
  // runtime-settable push constants above, so a distinct stride needs its
  // own executable rather than a runtime argument). Hardware-confirmed for
  // dense fp16 at stride 2/3/4, both 1x1 and 3x3 kernels
  // (conv_wide_shape_hw.rs::shape_generalised_convs_run_on_npu, all 40
  // combinations pass -- see DESIGN_NOTES.md "Stride and large-width
  // sweeps").
  util.func private @call_rocket_dynamic_conv2d_s4(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_executable_s4::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xf16>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }


  // Depthwise counterpart of call_rocket_dynamic_conv2d. The filter operand
  // drops its Cout dimension (HWC, not HWCF): Rocket's depthwise mode is
  // hardware-validated for a channel multiplier of one only
  // (ConvPlan::with_depthwise asserts this in conv.rs -- "depthwise capture
  // backing covers a channel multiplier of one only"), so output_channels
  // is always input_channels here, not an independent quantity. It is still
  // read off %init and sent as its own push constant, matching the wire
  // format #rocket_dynamic_depthwise_target declares, but the matchers below
  // never bind it to anything other than input_channels.
  util.func private @call_rocket_dynamic_depthwise_conv2d(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    // linalg.depthwise_conv_2d_nhwc_hwc's filter operand is [kh][kw][c] --
    // required by the op's own semantics, matched by the CPU reference
    // computation, and NOT what the driver's weight-packing path expects.
    // rocket-hal-driver's pack_depthwise_to_rocket_weights (the hardware-
    // derived tap-major packer, see its doc comment) takes a torch/ONNX-
    // style [c][kh][kw] buffer, matching how a real depthwise filter is
    // conventionally stored -- this op's HWC layout is a linalg-dialect
    // convention, not a hardware one. Transposing here, once, keeps that
    // packer's contract simple instead of teaching it a second input order.
    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xf16>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xf16>)
        outs(%filter_chw_empty : tensor<?x?x?xf16>)
        permutation = [2, 0, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter_chw, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    util.return %final : tensor<1x?x?x?xf32>
  }

  // NCHW counterpart of call_rocket_dynamic_depthwise_conv2d. A real model
  // imported from ONNX (torch-mlir's onnx.Conv legalization) never produces
  // linalg.depthwise_conv_2d_nhwc_hwc directly: it lowers to
  // linalg.depthwise_conv_2d_nchw_chw, and IREE's own
  // iree-preprocessing-convert-conv-to-channels-last pass explicitly
  // declines to transpose depthwise convs to channels-last
  // (ConvertConvToChannelsLast.cpp's transposeConvLikeLinalgOp bails
  // whenever ConvolutionDimensions::depth is non-empty), unlike the dense
  // path, which that same pass always converts first. So the NHWC-only
  // matcher above -- correct and hardware-confirmed on its own -- never
  // sees a real ONNX-imported depthwise conv at all; every one of
  // MobileNetV2's 17 depthwise layers fell back to CPU confirming this
  // (iree-dump-module on a real compiled mobilenet.vmfb: zero references to
  // rocket_dynamic_depthwise_executable).
  //
  // Handled here by transposing host-side instead of waiting on an upstream
  // fix to the shared preprocessing pass: Rocket's hardware ABI is NHWC-
  // native (every existing matcher in this file agrees), so the input and
  // output feature maps are transposed NCHW<->NHWC around the same
  // rocket_dynamic_depthwise_executable dispatch call_rocket_dynamic_depthwise_conv2d
  // already uses. The filter needs no transpose at all here -- unlike the
  // NHWC matcher, whose HWC filter has to be transposed to CHW before
  // dispatch, linalg.depthwise_conv_2d_nchw_chw's filter operand is already
  // [c][kh][kw] (confirmed against a real onnx-imported MobileNet dump:
  // `tensor<32x3x3xf16>` for a Cin=32 depthwise layer), exactly what
  // rocket-hal-driver's pack_depthwise_to_rocket_weights expects.
  // ReLU6 twin of @call_rocket_dynamic_depthwise_conv2d_nchw. Stride 1.
  //
  // Three differences from that shim, all the same trade the dense ReLU6
  // shim makes: the bias binding carries the model's real per-channel bias
  // rather than a zero fill, the CPU epilogue only widens f16 -> f32, and
  // the result stays NCHW because `rocket-fuse-conv-relu6` leaves the
  // model's own NCHW -> NHWC transpose downstream of the clamp it moved.
  //
  // `%low` and `%high` are unused: the ceiling lives in the target's static
  // `activation_cmp`, and the pass guarantees it is 6.0.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_relu6(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_relu6_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Pad-1 twin of @call_rocket_dynamic_depthwise_conv2d_nchw_relu6. `%input`
  // is the *unpadded* NCHW tensor -- the matcher hands over the pad's source --
  // and the pad-1 target has the CNA pad it, so the extents passed are the
  // unpadded ones and the output is the same size as the padded convolution's.
  // The transpose to NHWC below cancels against the model's NHWC -> NCHW one,
  // so the previous dispatch's cube reaches this one directly.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_pad1_relu6(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_pad1_relu6_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // ReLU6 twin of @call_rocket_dynamic_depthwise_conv2d_nchw_s2. Stride 2; the target bakes the stride, as every other strided executable here does.
  //
  // Three differences from that shim, all the same trade the dense ReLU6
  // shim makes: the bias binding carries the model's real per-channel bias
  // rather than a zero fill, the CPU epilogue only widens f16 -> f32, and
  // the result stays NCHW because `rocket-fuse-conv-relu6` leaves the
  // model's own NCHW -> NHWC transpose downstream of the clamp it moved.
  //
  // `%low` and `%high` are unused: the ceiling lives in the target's static
  // `activation_cmp`, and the pass guarantees it is 6.0.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_relu6_s2(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_relu6_executable_s2::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Pad-1 twin of @call_rocket_dynamic_depthwise_conv2d_nchw_relu6_s2. `%input`
  // is the *unpadded* NCHW tensor -- the matcher hands over the pad's source --
  // and the pad-1 target has the CNA pad it, so the extents passed are the
  // unpadded ones and the output is the same size as the padded convolution's.
  // The transpose to NHWC below cancels against the model's NHWC -> NCHW one,
  // so the previous dispatch's cube reaches this one directly.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %acc_init: tensor<1x?x?x?xf32>,
      %bias: tensor<?xf32>,
      %low: f32,
      %high: f32,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    %bias_empty = tensor.empty(%output_channels) : tensor<?xf16>
    %bias_f16 = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%bias : tensor<?xf32>) outs(%bias_empty : tensor<?xf16>) {
      ^bb0(%value: f32, %out: f16):
        %narrowed = arith.truncf %value : f32 to f16
        linalg.yield %narrowed : f16
    } -> tensor<?xf16>

    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_pad1_relu6_executable_s2::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %bias_f16)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16 : tensor<1x?x?x?xf16>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        linalg.yield %raw_f32 : f32
    } -> tensor<1x?x?x?xf32>

    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2/3 are the spatial extent.
    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    // Filter is [c][kh][kw]: dims 1/2 are the kernel extent.
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]],
    // so perm = [0, 2, 3, 1].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // %init also arrives NCHW; transpose it to NHWC too so it lines up with
    // %raw_f16 for the CPU-side accumulate below.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %output_channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W] back again: perm = [0, 3, 1, 2].
    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Stride-2 counterpart of call_rocket_dynamic_depthwise_conv2d_nchw --
  // same NCHW<->NHWC transpose shim, dispatching to
  // @rocket_dynamic_depthwise_executable_s2 (#rocket_dynamic_depthwise_target_s2
  // bakes stride=2, same reason call_rocket_dynamic_conv2d_s2 needs its own
  // executable -- see that comment). Hardware-confirmed for depthwise fp16
  // at stride 2/3/4, both 1x1 and 3x3 kernels, Cin/Cout 8 and 12
  // (conv_depthwise_stride_hw.rs::depthwise_strided_convs_run_on_npu, all
  // 12 combinations pass) -- the stride/DW_EN combination
  // call_rocket_dynamic_depthwise_conv2d_nchw's own doc comment notes as
  // untested is now covered; weight packing itself has no stride
  // dependence to re-check, so this reuses the same
  // pack_depthwise_to_rocket_weights path unchanged.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_s2(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2/3 are the spatial extent.
    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    // Filter is [c][kh][kw]: dims 1/2 are the kernel extent.
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]],
    // so perm = [0, 2, 3, 1].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_executable_s2::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // %init also arrives NCHW; transpose it to NHWC too so it lines up with
    // %raw_f16 for the CPU-side accumulate below.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %output_channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W] back again: perm = [0, 3, 1, 2].
    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Stride-3 counterpart of call_rocket_dynamic_depthwise_conv2d_nchw --
  // same NCHW<->NHWC transpose shim, dispatching to
  // @rocket_dynamic_depthwise_executable_s3 (#rocket_dynamic_depthwise_target_s3
  // bakes stride=3, same reason call_rocket_dynamic_conv2d_s3 needs its own
  // executable -- see that comment). Hardware-confirmed for depthwise fp16
  // at stride 2/3/4, both 1x1 and 3x3 kernels, Cin/Cout 8 and 12
  // (conv_depthwise_stride_hw.rs::depthwise_strided_convs_run_on_npu, all
  // 12 combinations pass) -- the stride/DW_EN combination
  // call_rocket_dynamic_depthwise_conv2d_nchw's own doc comment notes as
  // untested is now covered; weight packing itself has no stride
  // dependence to re-check, so this reuses the same
  // pack_depthwise_to_rocket_weights path unchanged.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_s3(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2/3 are the spatial extent.
    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    // Filter is [c][kh][kw]: dims 1/2 are the kernel extent.
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]],
    // so perm = [0, 2, 3, 1].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_executable_s3::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // %init also arrives NCHW; transpose it to NHWC too so it lines up with
    // %raw_f16 for the CPU-side accumulate below.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %output_channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W] back again: perm = [0, 3, 1, 2].
    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }

  // Stride-4 counterpart of call_rocket_dynamic_depthwise_conv2d_nchw --
  // same NCHW<->NHWC transpose shim, dispatching to
  // @rocket_dynamic_depthwise_executable_s4 (#rocket_dynamic_depthwise_target_s4
  // bakes stride=4, same reason call_rocket_dynamic_conv2d_s4 needs its own
  // executable -- see that comment). Hardware-confirmed for depthwise fp16
  // at stride 2/3/4, both 1x1 and 3x3 kernels, Cin/Cout 8 and 12
  // (conv_depthwise_stride_hw.rs::depthwise_strided_convs_run_on_npu, all
  // 12 combinations pass) -- the stride/DW_EN combination
  // call_rocket_dynamic_depthwise_conv2d_nchw's own doc comment notes as
  // untested is now covered; weight packing itself has no stride
  // dependence to re-check, so this reuses the same
  // pack_depthwise_to_rocket_weights path unchanged.
  util.func private @call_rocket_dynamic_depthwise_conv2d_nchw_s4(
      %input: tensor<1x?x?x?xf16>,
      %filter: tensor<?x?x?xf16>,
      %init: tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    // NCHW: dim 1 is channels, dims 2/3 are the spatial extent.
    %input_channels = tensor.dim %input, %c1 : tensor<1x?x?x?xf16>
    %input_height = tensor.dim %input, %c2 : tensor<1x?x?x?xf16>
    %input_width = tensor.dim %input, %c3 : tensor<1x?x?x?xf16>
    // Filter is [c][kh][kw]: dims 1/2 are the kernel extent.
    %weights_height = tensor.dim %filter, %c1 : tensor<?x?x?xf16>
    %weights_width = tensor.dim %filter, %c2 : tensor<?x?x?xf16>
    %output_channels = tensor.dim %init, %c1 : tensor<1x?x?x?xf32>
    %output_height = tensor.dim %init, %c2 : tensor<1x?x?x?xf32>
    %output_width = tensor.dim %init, %c3 : tensor<1x?x?x?xf32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The shared zero bias: see @rocket_zero_bias_f16.
    %zero_bias_all = util.global.load @rocket_zero_bias_f16 : tensor<262144xf16>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<262144xf16> to tensor<?xf16>

    // NCHW [1,C,H,W] -> NHWC [1,H,W,C]: out.shape[i] = in.shape[perm[i]],
    // so perm = [0, 2, 3, 1].
    %input_nhwc_empty = tensor.empty(%input_height, %input_width, %input_channels) : tensor<1x?x?x?xf16>
    %input_nhwc = linalg.transpose
        ins(%input : tensor<1x?x?x?xf16>)
        outs(%input_nhwc_empty : tensor<1x?x?x?xf16>)
        permutation = [0, 2, 3, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_f16 = flow.dispatch
        @rocket_dynamic_depthwise_executable_s4::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input_nhwc, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xf16>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xf16>{%input_channels, %weights_height, %weights_width},
           tensor<?xf16>{%output_channels})
        -> tensor<1x?x?x?xf16>{%output_height, %output_width, %output_channels}

    // %init also arrives NCHW; transpose it to NHWC too so it lines up with
    // %raw_f16 for the CPU-side accumulate below.
    %init_nhwc_empty = tensor.empty(%output_height, %output_width, %output_channels) : tensor<1x?x?x?xf32>
    %init_nhwc = linalg.transpose
        ins(%init : tensor<1x?x?x?xf32>)
        outs(%init_nhwc_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 2, 3, 1]

    // Widen back to f32 and fold in the accumulator initialiser: linalg
    // defines the op as an update of its init (`O += ...`, `O = max(O, ...)`),
    // so this is exact for any init. A plain generic, not a pre-formed CPU
    // dispatch: rocket-pin-unclaimed-dispatches keeps it off the NPU, and
    // rocket-fold-neutral-init drops the init term when it is the neutral
    // element, leaving a bare extf that fuses with the consumer's truncf
    // and cancels -- which is what lets the next Rocket dispatch read this
    // one's output cube in place (ISSUES.md P2).
    %final_nhwc_empty = tensor.empty(
        %output_height, %output_width, %output_channels)
        : tensor<1x?x?x?xf32>
    %final_nhwc = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_f16, %init_nhwc
          : tensor<1x?x?x?xf16>, tensor<1x?x?x?xf32>)
        outs(%final_nhwc_empty : tensor<1x?x?x?xf32>) {
      ^bb0(%raw: f16, %initial: f32, %out: f32):
        %raw_f32 = arith.extf %raw : f16 to f32
        %sum = arith.addf %raw_f32, %initial : f32
        linalg.yield %sum : f32
    } -> tensor<1x?x?x?xf32>

    // NHWC [1,H,W,C] -> NCHW [1,C,H,W] back again: perm = [0, 3, 1, 2].
    %final_nchw_empty = tensor.empty(%output_channels, %output_height, %output_width) : tensor<1x?x?x?xf32>
    %final_nchw = linalg.transpose
        ins(%final_nhwc : tensor<1x?x?x?xf32>)
        outs(%final_nchw_empty : tensor<1x?x?x?xf32>)
        permutation = [0, 3, 1, 2]

    util.return %final_nchw : tensor<1x?x?x?xf32>
  }


  // 1x1 kernel, spatial dims dynamic. Both channel counts must be provably
  // <= 512 (MAX_INPUT_CHANNELS/MAX_OUTPUT_CHANNELS in iree-rocket-hal's
  // conv.rs -- the 14-bit weight_kernels field's range): a convolution whose
  // channel count the compiler cannot bound must not be claimed here, since
  // the hardware rejects an out-of-range dispatch with no CPU fallback. The
  // input handle's dim 3 is Cin; the filter's dim 3 is Cout.

  // int8 counterpart of call_rocket_dynamic_conv2d. Same six push constants
  // in the same order, same three tensor bindings; the operands are i8 and
  // the result is the i32 accumulator int8_accumulator mode writes out, so
  // the CPU epilogue only has to add the convolution's own init operand
  // back in.
  util.func private @call_rocket_dynamic_conv2d_int8(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %init: tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The bias binding is i32 here, not i8: rocket-hal-driver validates it
    // as output_channels * 4 bytes for both int8 precisions and reads it as
    // i32 in pack_int8_bias_to_bs, whereas the fp16 path binds an f16
    // vector. It stays zero -- int8_accumulator bypasses the BS stage
    // entirely, so nothing here can be folded into a hardware bias; the
    // zero-point correction lives in a separate CPU op that
    // iree-global-opt-quantized-conv-to-conv already emitted next to this
    // convolution.
    // The shared zero bias: see @rocket_zero_bias_i32.
    %zero_bias_all = util.global.load @rocket_zero_bias_i32 : tensor<4096xi32>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<4096xi32> to tensor<?xi32>

    %layout_i32 = arith.constant 0 : i32
    %raw_i32 = flow.dispatch
        @rocket_dynamic_int8_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels})
        -> tensor<1x?x?x?xi32>{%output_height, %output_width, %output_channels}

    // The epilogue is a plain `linalg.generic`, not a hand-written
    // `flow.dispatch.workgroups`, and the `inline` pass at the end of
    // @__transform_main puts it in the caller. Both halves matter, and only
    // together: a pre-formed dispatch is opaque to dispatch-region formation,
    // so nothing downstream can fuse into it, and a `linalg.generic` left
    // inside a `util.func private` that is never inlined just becomes its own
    // dispatch anyway (the trap ISSUES.md P6 item 2 records for the
    // classifier matmul's truncf). Inlined and generic, IREE fuses this add
    // with the zero-point correction and requantization that follow it in
    // main_graph -- on MobileNetV2 int8 that is 265 dispatch sites down to
    // 145. It needs no `stream.affinity`: rocket-pin-unclaimed-dispatches
    // stamps the CPU default onto every dispatch this spec did not claim,
    // which is what the explicit @cpu_device annotation here used to be for.
    %final_empty_outer = tensor.empty(
        %output_height, %output_width, %output_channels) : tensor<1x?x?x?xi32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_i32, %init : tensor<1x?x?x?xi32>, tensor<1x?x?x?xi32>)
        outs(%final_empty_outer : tensor<1x?x?x?xi32>) {
      ^bb0(%raw: i32, %initial: i32, %out: i32):
        // No extend, unlike the fp16 epilogue: int8_accumulator mode
        // already hands back a full i32 accumulator.
        %sum = arith.addi %raw, %initial : i32
        linalg.yield %sum : i32
    } -> tensor<1x?x?x?xi32>

    util.return %final : tensor<1x?x?x?xi32>
  }

  // @call_rocket_dynamic_conv2d_int8 against the stride-2 executable.
  util.func private @call_rocket_dynamic_conv2d_int8_s2(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %init: tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The bias binding is i32 here, not i8: rocket-hal-driver validates it
    // as output_channels * 4 bytes for both int8 precisions and reads it as
    // i32 in pack_int8_bias_to_bs, whereas the fp16 path binds an f16
    // vector. It stays zero -- int8_accumulator bypasses the BS stage
    // entirely, so nothing here can be folded into a hardware bias; the
    // zero-point correction lives in a separate CPU op that
    // iree-global-opt-quantized-conv-to-conv already emitted next to this
    // convolution.
    // The shared zero bias: see @rocket_zero_bias_i32.
    %zero_bias_all = util.global.load @rocket_zero_bias_i32 : tensor<4096xi32>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<4096xi32> to tensor<?xi32>

    %layout_i32 = arith.constant 0 : i32
    %raw_i32 = flow.dispatch
        @rocket_dynamic_int8_executable_s2::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels})
        -> tensor<1x?x?x?xi32>{%output_height, %output_width, %output_channels}

    // The epilogue is a plain `linalg.generic`, not a hand-written
    // `flow.dispatch.workgroups`, and the `inline` pass at the end of
    // @__transform_main puts it in the caller. Both halves matter, and only
    // together: a pre-formed dispatch is opaque to dispatch-region formation,
    // so nothing downstream can fuse into it, and a `linalg.generic` left
    // inside a `util.func private` that is never inlined just becomes its own
    // dispatch anyway (the trap ISSUES.md P6 item 2 records for the
    // classifier matmul's truncf). Inlined and generic, IREE fuses this add
    // with the zero-point correction and requantization that follow it in
    // main_graph -- on MobileNetV2 int8 that is 265 dispatch sites down to
    // 145. It needs no `stream.affinity`: rocket-pin-unclaimed-dispatches
    // stamps the CPU default onto every dispatch this spec did not claim,
    // which is what the explicit @cpu_device annotation here used to be for.
    %final_empty_outer = tensor.empty(
        %output_height, %output_width, %output_channels) : tensor<1x?x?x?xi32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_i32, %init : tensor<1x?x?x?xi32>, tensor<1x?x?x?xi32>)
        outs(%final_empty_outer : tensor<1x?x?x?xi32>) {
      ^bb0(%raw: i32, %initial: i32, %out: i32):
        // No extend, unlike the fp16 epilogue: int8_accumulator mode
        // already hands back a full i32 accumulator.
        %sum = arith.addi %raw, %initial : i32
        linalg.yield %sum : i32
    } -> tensor<1x?x?x?xi32>

    util.return %final : tensor<1x?x?x?xi32>
  }

  // Requantized int8 dense conv. Unlike every other adapter here this one has
  // no CPU epilogue at all: the DPU's BS stage adds the bias, its out-convert
  // stage applies the multiplier and output zero point, and the dispatch
  // returns quantized i8 directly.
  //
  // Two push constants follow the usual six dimensions, in the order the
  // target's `runtime_quantization` lists them. The scale travels as its
  // IEEE-754 bit pattern because a push constant is a uint32 -- see
  // Conv2DQuantParam in rocket_executable_def.fbs, which is where that
  // convention is written down.
  //
  // `%channel_scale` is its own binding after the bias
  // (Conv2DDef.per_channel_scale): one f32 factor per output channel, which
  // the runtime writes into the BS plane's multiplier lanes, so channel c is
  // requantized by `channel_scale[c] * output_scale`. A per-tensor
  // convolution passes 1 on every channel, the unit lane it always had.
  //
  // The bias binding is i32 and, unlike the accumulator adapter's, it is not
  // zero: this is the real per-output-channel bias, already in accumulator
  // units (`bias / (input_scale * weights_scale)`, which is what a
  // QLinearConv bias already is) with the input zero point's
  // `-x_zp * sum_k(w)` correction folded in by the producer.
  //
  // The argument list is the matched DAG's inputs, in the order its block
  // arguments declare them -- including `%acc_init`, the convolution's zero
  // init, and the two int8 clamp bounds, which the hardware applies itself
  // and which are here only because the CPU form has to name them somewhere.
  util.func private @call_rocket_dynamic_conv2d_int8_requant(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32
    // The epilogue's operand is the requantization *multiplier*
    // `(x_scale * w_scale) / y_scale`, while the schema field is an output
    // scale that the driver divides into `input_scale * weights_scale` -- both
    // of which this target holds at 1.0. So what travels is the reciprocal.
    // Keeping the multiplier in the IR and inverting here means the canonical
    // form stays the one a reader of the convolution would write.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_int8_requant_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // @call_rocket_dynamic_conv2d_int8_requant with GELU in the DPU pass
  // (#rocket_dynamic_int8_requant_gelu_target). The DAG's GELU constants
  // (sqrt(2), 1, 1/2) arrive as arguments because the matcher maps scalars
  // as operands; the hardware's table is GELU itself, so they go no
  // further. `%unit` is the BS output's real unit, `sx * max sw`, and
  // `%output_scale` the GELU output's real scale: both travel as they are.
  util.func private @call_rocket_dynamic_conv2d_int8_requant_gelu(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %unit: f32,
      %sqrt2: f32,
      %one: f32,
      %half: f32,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32
    %output_scale_i32 = arith.bitcast %output_scale : f32 to i32
    %unit_i32 = arith.bitcast %unit : f32 to i32

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_int8_requant_gelu_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %unit_i32, %layout_i32,
          %input, %filter, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // @call_rocket_dynamic_conv2d_int8_requant against the stride-2 executable.
  util.func private @call_rocket_dynamic_conv2d_int8_requant_s2(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32
    // The epilogue's operand is the requantization *multiplier*
    // `(x_scale * w_scale) / y_scale`, while the schema field is an output
    // scale that the driver divides into `input_scale * weights_scale` -- both
    // of which this target holds at 1.0. So what travels is the reciprocal.
    // Keeping the multiplier in the IR and inverting here means the canonical
    // form stays the one a reader of the convolution would write.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_int8_requant_s2_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // @call_rocket_dynamic_conv2d_int8_requant against the pad1 executable:
  // `%input` is the *unpadded* tensor the matched `tensor.pad` read, and the
  // CNA pads it by one on every side with the target's baked fill. The output
  // extent comes from `%init`, which is the padded convolution's own, so
  // nothing here restates the padding arithmetic.
  util.func private @call_rocket_dynamic_conv2d_int8_requant_pad1(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32
    // The epilogue's operand is the requantization *multiplier*
    // `(x_scale * w_scale) / y_scale`, while the schema field is an output
    // scale that the driver divides into `input_scale * weights_scale` -- both
    // of which this target holds at 1.0. So what travels is the reciprocal.
    // Keeping the multiplier in the IR and inverting here means the canonical
    // form stays the one a reader of the convolution would write.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_int8_requant_pad1_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // @call_rocket_dynamic_conv2d_int8_requant_pad1 against the stride-2
  // executable.
  util.func private @call_rocket_dynamic_conv2d_int8_requant_pad1_s2(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32
    // The epilogue's operand is the requantization *multiplier*
    // `(x_scale * w_scale) / y_scale`, while the schema field is an output
    // scale that the driver divides into `input_scale * weights_scale` -- both
    // of which this target holds at 1.0. So what travels is the reciprocal.
    // Keeping the multiplier in the IR and inverting here means the canonical
    // form stays the one a reader of the convolution would write.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_int8_requant_pad1_s2_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?x?xi8>{%weights_height, %weights_width, %input_channels, %output_channels},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // Requantized depthwise. Unlike @call_rocket_dynamic_depthwise_conv2d_int8
  // there is no epilogue at all below the dispatch: the DPU's BS plane adds
  // the per-channel bias and its out-convert stage applies the multiplier and
  // output zero point, so what comes back is the final `i8` tensor. That
  // missing epilogue is the whole point -- it is one full-size `i32` pass per
  // depthwise layer that stops existing.
  //
  // The HWC -> CHW filter transpose stays, because it is the layout
  // `pack_depthwise_to_rocket_weights` reads and it const-evals away over a
  // constant filter.
  util.func private @call_rocket_dynamic_depthwise_conv2d_int8_requant(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // Same reciprocal convention as the dense requantized shim: the IR keeps
    // the multiplier a reader of the convolution would write, and the schema
    // field is the output scale the driver divides into `input_scale *
    // weights_scale`, both held at 1.0 by the target.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xi8>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xi8>)
        outs(%filter_chw_empty : tensor<?x?x?xi8>)
        permutation = [2, 0, 1]

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_depthwise_int8_requant_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter_chw, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xi8>{%input_channels, %weights_height, %weights_width},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // @call_rocket_dynamic_depthwise_conv2d_int8_requant against the pad1
  // executables: `%input` is the *unpadded* tensor the matched `tensor.pad`
  // read, and the CNA pads it by one on every side with the target's baked
  // fill. The output extent comes from `%init`, the padded convolution's own,
  // so nothing here restates the padding arithmetic.
  util.func private @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad1(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // Same reciprocal convention as the dense requantized shim: the IR keeps
    // the multiplier a reader of the convolution would write, and the schema
    // field is the output scale the driver divides into `input_scale *
    // weights_scale`, both held at 1.0 by the target.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xi8>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xi8>)
        outs(%filter_chw_empty : tensor<?x?x?xi8>)
        permutation = [2, 0, 1]

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_depthwise_int8_requant_pad1_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter_chw, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xi8>{%input_channels, %weights_height, %weights_width},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad1 against the pad-3
  // executable, with one more operand: `%pad_fill`, the constant the matched
  // `tensor.pad` yields, which the target takes as its runtime
  // `input_zero_point`. `%input` is again the unpadded tensor.
  util.func private @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad3(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>,
      %pad_fill: i8) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // Same reciprocal convention as the dense requantized shim: the IR keeps
    // the multiplier a reader of the convolution would write, and the schema
    // field is the output scale the driver divides into `input_scale *
    // weights_scale`, both held at 1.0 by the target.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xi8>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xi8>)
        outs(%filter_chw_empty : tensor<?x?x?xi8>)
        permutation = [2, 0, 1]

    // The pad's fill, the input zero point, as the runtime push constant.
    %input_zero_point = arith.extsi %pad_fill : i8 to i32
    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_depthwise_int8_requant_pad3_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %input_zero_point, %output_zero_point, %layout_i32,
          %input, %filter_chw, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xi8>{%input_channels, %weights_height, %weights_width},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }
  // The stride-2 twin.
  util.func private @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad1_s2(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?xi8>,
      %acc_init: tensor<1x?x?x?xi32>,
      %bias: tensor<?xi32>,
      %channel_scale: tensor<?xf32>,
      %output_scale: f32,
      %output_zero_point: i32,
      %int8_min: f32,
      %int8_max: f32,
      %init: tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi8>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi8>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi8>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // Same reciprocal convention as the dense requantized shim: the IR keeps
    // the multiplier a reader of the convolution would write, and the schema
    // field is the output scale the driver divides into `input_scale *
    // weights_scale`, both held at 1.0 by the target.
    %one = arith.constant 1.000000e+00 : f32
    %schema_output_scale = arith.divf %one, %output_scale : f32
    %output_scale_i32 = arith.bitcast %schema_output_scale : f32 to i32

    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xi8>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xi8>)
        outs(%filter_chw_empty : tensor<?x?x?xi8>)
        permutation = [2, 0, 1]

    %layout_i32 = arith.constant 0 : i32
    %quantized = flow.dispatch
        @rocket_dynamic_depthwise_int8_requant_pad1_s2_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32,
          %output_scale_i32, %output_zero_point, %layout_i32,
          %input, %filter_chw, %bias, %channel_scale)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xi8>{%input_channels, %weights_height, %weights_width},
           tensor<?xi32>{%output_channels},
           tensor<?xf32>{%output_channels})
        -> tensor<1x?x?x?xi8>{%output_height, %output_width, %output_channels}

    util.return %quantized : tensor<1x?x?x?xi8>
  }

  // int8 counterpart of call_rocket_dynamic_depthwise_conv2d.
  util.func private @call_rocket_dynamic_depthwise_conv2d_int8(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?xi8>,
      %init: tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The bias binding is i32 here, not i8: rocket-hal-driver validates it
    // as output_channels * 4 bytes for both int8 precisions and reads it as
    // i32 in pack_int8_bias_to_bs, whereas the fp16 path binds an f16
    // vector. It stays zero -- int8_accumulator bypasses the BS stage
    // entirely, so nothing here can be folded into a hardware bias; the
    // zero-point correction lives in a separate CPU op that
    // iree-global-opt-quantized-conv-to-conv already emitted next to this
    // convolution.
    // The shared zero bias: see @rocket_zero_bias_i32.
    %zero_bias_all = util.global.load @rocket_zero_bias_i32 : tensor<4096xi32>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<4096xi32> to tensor<?xi32>

    // Same HWC -> CHW filter transpose call_rocket_dynamic_depthwise_conv2d
    // does, and for the same reason: pack_depthwise_to_rocket_weights takes
    // a [c][kh][kw] buffer, while linalg.depthwise_conv_2d_nhwc_hwc's filter
    // operand is [kh][kw][c].
    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xi8>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xi8>)
        outs(%filter_chw_empty : tensor<?x?x?xi8>)
        permutation = [2, 0, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_i32 = flow.dispatch
        @rocket_dynamic_depthwise_int8_executable::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter_chw, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xi8>{%input_channels, %weights_height, %weights_width},
           tensor<?xi32>{%output_channels})
        -> tensor<1x?x?x?xi32>{%output_height, %output_width, %output_channels}

    // The epilogue is a plain `linalg.generic`, not a hand-written
    // `flow.dispatch.workgroups`, and the `inline` pass at the end of
    // @__transform_main puts it in the caller. Both halves matter, and only
    // together: a pre-formed dispatch is opaque to dispatch-region formation,
    // so nothing downstream can fuse into it, and a `linalg.generic` left
    // inside a `util.func private` that is never inlined just becomes its own
    // dispatch anyway (the trap ISSUES.md P6 item 2 records for the
    // classifier matmul's truncf). Inlined and generic, IREE fuses this add
    // with the zero-point correction and requantization that follow it in
    // main_graph -- on MobileNetV2 int8 that is 265 dispatch sites down to
    // 145. It needs no `stream.affinity`: rocket-pin-unclaimed-dispatches
    // stamps the CPU default onto every dispatch this spec did not claim,
    // which is what the explicit @cpu_device annotation here used to be for.
    %final_empty_outer = tensor.empty(
        %output_height, %output_width, %output_channels) : tensor<1x?x?x?xi32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_i32, %init : tensor<1x?x?x?xi32>, tensor<1x?x?x?xi32>)
        outs(%final_empty_outer : tensor<1x?x?x?xi32>) {
      ^bb0(%raw: i32, %initial: i32, %out: i32):
        // No extend, unlike the fp16 epilogue: int8_accumulator mode
        // already hands back a full i32 accumulator.
        %sum = arith.addi %raw, %initial : i32
        linalg.yield %sum : i32
    } -> tensor<1x?x?x?xi32>

    util.return %final : tensor<1x?x?x?xi32>
  }

  // Stride-2 int8 depthwise. The fp16 side reaches stride 2 only through
  // its NCHW adapters (call_rocket_dynamic_depthwise_conv2d_nchw_s2); there
  // is no fp16 NHWC stride-2 adapter because ONNX-imported fp16 depthwise
  // convs arrive NCHW and stay that way. An ONNX *int8* model is different:
  // torch-mlir lowers ConvInteger's grouped form straight to
  // linalg.depthwise_conv_2d_nhwc_hwc_q, so the NHWC layout is the one that
  // actually shows up (4 of MobileNetV2's 17 depthwise layers are stride 2).
  // This is a layout-plumbing addition, not a new hardware claim: it
  // dispatches to the same depthwise stride-2 executable shape the
  // hardware-confirmed NCHW s2 path already uses.
  util.func private @call_rocket_dynamic_depthwise_conv2d_int8_s2(
      %input: tensor<1x?x?x?xi8>,
      %filter: tensor<?x?x?xi8>,
      %init: tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %input_height = tensor.dim %input, %c1 : tensor<1x?x?x?xi8>
    %input_width = tensor.dim %input, %c2 : tensor<1x?x?x?xi8>
    %input_channels = tensor.dim %input, %c3 : tensor<1x?x?x?xi8>
    %weights_height = tensor.dim %filter, %c0 : tensor<?x?x?xi8>
    %weights_width = tensor.dim %filter, %c1 : tensor<?x?x?xi8>
    %output_height = tensor.dim %init, %c1 : tensor<1x?x?x?xi32>
    %output_width = tensor.dim %init, %c2 : tensor<1x?x?x?xi32>
    %output_channels = tensor.dim %init, %c3 : tensor<1x?x?x?xi32>

    %input_width_i32 = arith.index_cast %input_width : index to i32
    %input_height_i32 = arith.index_cast %input_height : index to i32
    %input_channels_i32 = arith.index_cast %input_channels : index to i32
    %output_channels_i32 = arith.index_cast %output_channels : index to i32
    %weights_width_i32 = arith.index_cast %weights_width : index to i32
    %weights_height_i32 = arith.index_cast %weights_height : index to i32

    // The bias binding is i32 here, not i8: rocket-hal-driver validates it
    // as output_channels * 4 bytes for both int8 precisions and reads it as
    // i32 in pack_int8_bias_to_bs, whereas the fp16 path binds an f16
    // vector. It stays zero -- int8_accumulator bypasses the BS stage
    // entirely, so nothing here can be folded into a hardware bias; the
    // zero-point correction lives in a separate CPU op that
    // iree-global-opt-quantized-conv-to-conv already emitted next to this
    // convolution.
    // The shared zero bias: see @rocket_zero_bias_i32.
    %zero_bias_all = util.global.load @rocket_zero_bias_i32 : tensor<4096xi32>
    %zero_bias = tensor.extract_slice %zero_bias_all[0] [%output_channels] [1]
        : tensor<4096xi32> to tensor<?xi32>

    // Same HWC -> CHW filter transpose call_rocket_dynamic_depthwise_conv2d
    // does, and for the same reason: pack_depthwise_to_rocket_weights takes
    // a [c][kh][kw] buffer, while linalg.depthwise_conv_2d_nhwc_hwc's filter
    // operand is [kh][kw][c].
    %filter_chw_empty = tensor.empty(%input_channels, %weights_height, %weights_width) : tensor<?x?x?xi8>
    %filter_chw = linalg.transpose
        ins(%filter : tensor<?x?x?xi8>)
        outs(%filter_chw_empty : tensor<?x?x?xi8>)
        permutation = [2, 0, 1]

    %layout_i32 = arith.constant 0 : i32
    %raw_i32 = flow.dispatch
        @rocket_dynamic_depthwise_int8_executable_s2::@rocket_dynamic_depthwise_conv2d_v1::@rocket_dynamic_depthwise_conv2d(
          %input_width_i32, %input_height_i32, %input_channels_i32,
          %output_channels_i32, %weights_width_i32, %weights_height_i32, %layout_i32,
          %input, %filter_chw, %zero_bias)
        {stream.affinity = #hal.device.affinity<@rocket_device>}
        : (i32, i32, i32, i32, i32, i32, i32,
           tensor<1x?x?x?xi8>{%input_height, %input_width, %input_channels},
           tensor<?x?x?xi8>{%input_channels, %weights_height, %weights_width},
           tensor<?xi32>{%output_channels})
        -> tensor<1x?x?x?xi32>{%output_height, %output_width, %output_channels}

    // The epilogue is a plain `linalg.generic`, not a hand-written
    // `flow.dispatch.workgroups`, and the `inline` pass at the end of
    // @__transform_main puts it in the caller. Both halves matter, and only
    // together: a pre-formed dispatch is opaque to dispatch-region formation,
    // so nothing downstream can fuse into it, and a `linalg.generic` left
    // inside a `util.func private` that is never inlined just becomes its own
    // dispatch anyway (the trap ISSUES.md P6 item 2 records for the
    // classifier matmul's truncf). Inlined and generic, IREE fuses this add
    // with the zero-point correction and requantization that follow it in
    // main_graph -- on MobileNetV2 int8 that is 265 dispatch sites down to
    // 145. It needs no `stream.affinity`: rocket-pin-unclaimed-dispatches
    // stamps the CPU default onto every dispatch this spec did not claim,
    // which is what the explicit @cpu_device annotation here used to be for.
    %final_empty_outer = tensor.empty(
        %output_height, %output_width, %output_channels) : tensor<1x?x?x?xi32>
    %final = linalg.generic {
        indexing_maps = [
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
          affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
        ],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%raw_i32, %init : tensor<1x?x?x?xi32>, tensor<1x?x?x?xi32>)
        outs(%final_empty_outer : tensor<1x?x?x?xi32>) {
      ^bb0(%raw: i32, %initial: i32, %out: i32):
        // No extend, unlike the fp16 epilogue: int8_accumulator mode
        // already hands back a full i32 accumulator.
        %sum = arith.addi %raw, %initial : i32
        linalg.yield %sum : i32
    } -> tensor<1x?x?x?xi32>

    util.return %final : tensor<1x?x?x?xi32>
  }

  // The matmul matcher.
  //
  // f16/f16/f32, like every convolution matcher here: a matmul reaches this
  // point already demoted by RocketDemoteConvInputsPass, and
  // RocketPromoteUnclaimedConvInputsPass gives f32 back to whatever this
  // declines. It used to match f32 and narrow inside @call_rocket_matmul --
  // see that function for why that was quietly expensive.
  //
  // `transform.iree.match.contraction` is the op that can check indexing
  // maps, which is the whole difficulty here: `linalg.matmul` carries a
  // transpose or a broadcast as an attribute rather than as a different op
  // name, and a transposed B is a different memory layout that the
  // height-one convolution lowering cannot pack. Pinning the three maps
  // declines those without having to enumerate them.
  //
  // The bounds are the HAL's, and they are the reason Phase 5 of the plan
  // ran before this matcher was written: K becomes the convolution's input
  // channels and N its output channels, so `MAX_INPUT_CHANNELS` and
  // `MAX_OUTPUT_CHANNELS` bound them -- at 1792 when this was written,
  // exactly MobileNetV2's classifier, measured at that shape rather than
  // inferred from the 14x14 sweep that already reached 1792 at a different
  // geometry. M becomes the convolution *width*, which no constant bounds.
  //
  // Both are **3584** since 2026-09-06, which is what puts a transformer's
  // MLP on the NPU: ViT-B/16 and Qwen3 are both K = N = 3072, and ViT's QKV
  // projection is N = 2304. The sweep behind the raise is in
  // `MAX_INPUT_CHANNELS`' doc comment and includes these shapes at this
  // geometry -- `197x1` with K 3072 N 768, and K 768 N 2304 and 3072 --
  // rather than only the 14x14 conv one.
  //
  // M was bounded at 32 -- where the vendor FC ladder stopped -- until
  // 2026-09-05, and for a while that was holding a hardware fault at bay: a
  // single input row wider than `(K/32 - 1) * M <= 2047` CBUF entries read
  // its last 32 channels from the wrong place (ISSUES.md C10). The planner
  // now bounds the row itself (`Shape::max_tile_input_width`) and splits a
  // wider matmul into column tiles, board-validated at M 90, 128, 197 and
  // 296 (K 768 and 256), 1035 (K 96) and 2000 (K 32). What bounds M now is
  // `CNA_DATA_SIZE0.datain_width`, an 11-bit field: 2047. ViT-B/16's M 197
  // at K 768 plans as three columns. Whether the tall `1 x M` geometry the
  // notes use is the better lowering above 32 is ISSUES.md D1.
  transform.named_sequence @match_rocket_matmul(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.matmul"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %m, %n, %k = transform.iree.match.contraction %root,
        lhs_type = f16, rhs_type = f16, output_type = f32,
        indexing_maps = [#rocket_matmul_lhs, #rocket_matmul_rhs, #rocket_matmul_out]
        : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // The average-pool matcher.
  //
  // `transform.iree.match.convolution` works on a pooling op -- they
  // implement `LinalgConvolutionOpInterface` too -- but it reports their
  // dimensions differently from a convolution, and guessing wrong is a
  // silent decline. Measured against a real `linalg.pooling_nchw_sum` with
  // `iree-opt` before this was written:
  //
  //   batch    [1, C]   the channel is a pure parallel dim, so it lands here
  //   out_img  [oh, ow]
  //   out_ch   []       a pool has no output-channel dimension at all
  //   in_ch    []
  //   depth    []       and no depth dimension either, unlike a depthwise conv
  //   filter   [kh, kw] from the shape-only window operand
  //
  // Bounds. The kernel must be 2..=8: 8 is `MAX_DIRECT_KERNEL`, which the
  // hardware confirms and a 16x16 window is rejected at, and 2 is the floor
  // because an fp16 average's reciprocal is `fp16(65536/k)` and `k = 1`
  // needs 65536, past fp16's ceiling. Extents and channels stop at the PPU's
  // 13-bit 8192. Stride is 1 because that is what the executable bakes.
  //
  // Wider images are not excluded: `PoolingPlan` splits them into tiles the
  // hardware is measured to run, including the narrow ones an overlapping
  // window needs (see `overlapping_window_width_limits`).

  // The max-pool matchers.
  //
  // Dimension buckets are @match_pooling_nchw_sum_avg's, unchanged: a pool's
  // channel is a pure parallel dimension, so it joins the *batch* group in
  // both layouts rather than becoming an out_ch, and `out_ch`/`in_ch`/`depth`
  // are all empty. That is a property of the reduction's shape, not of the
  // data layout, which is why NHWC and NCHW read identically here.
  //
  // The bounds are the average pool's too, including the kernel floor of 2.
  // For the average that floor is forced -- its reciprocal is fp16(65536/k)
  // and k=1 needs 65536, past fp16's 65504. A max pool computes no
  // reciprocal, so 1 would be programmable; it is excluded anyway because a
  // 1x1 stride-1 max pool is an identity, and claiming one would spend a
  // whole NPU dispatch, a pack and a compaction to copy a tensor.
  //
  // Stride 1 and 2 only: 2 is measured against the oracle in
  // `pooling_oracle_hw.rs`, and nothing above it is.


  // ONNX `Add` on a rank-3 token tensor, as it actually reaches this loop.
  //
  // The op form here is not obvious and was established by running a
  // torch-onnx probe through this very spec. The ONNX path produces a
  // `linalg.generic` with an `arith.addf` body -- but `@__transform_main`
  // runs `linalg-specialize-generic-ops` twice, with canonicalization
  // between, and by the time this loop runs the op has been specialized into
  // `linalg.elementwise <add>` (the named `linalg.add` until IREE 3.14, whose
  // LLVM removed the named elementwise ops). A matcher written against the
  // generic form matches nothing and says nothing about why.
  //
  // `transform.rocket.match.elementwise` checks the kind and that every map
  // is the identity, so no `cast_compatible_dag_from_root` is
  // needed: the kind already says the body is exactly this
  // arithmetic, so there is no subgraph to describe and none of that op's
  // silent-decline traps to fall into.
  // The int8 residual add, in the exact form rocket-fuse-int8-residual-add
  // emits. The scalars are block arguments, not body constants: the DAG match
  // cannot map a captured value, and the canonicaliser hoists constants out.
  transform.named_sequence @match_elementwise_add_int8_relu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    // The extents `ew_int8_add_hw` measured: NHWC `1 x H x W x C` up to
    // ResNet50's residuals, 56x56 at 256 channels and 7x7 at 2048. Both
    // operands share the result's geometry (the DAG below has one).
    %result = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %result[0], umin = 1, umax = 1 : !transform.any_value
    transform.rocket.match.dim_bounds %result[1], umin = 1, umax = 56 : !transform.any_value
    transform.rocket.match.dim_bounds %result[2], umin = 1, umax = 56 : !transform.any_value
    transform.rocket.match.dim_bounds %result[3], umin = 1, umax = 2048 : !transform.any_value
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%a: tensor<1x?x?x?xi8>, %b: tensor<1x?x?x?xi8>,
           %a_scale: f32, %a_zero_point: i32,
           %b_scale: f32, %b_zero_point: i32,
           %output_scale: f32, %output_zero_point: i32,
           %floor: f32, %int8_min: f32, %int8_max: f32,
           %init: tensor<1x?x?x?xi8>):
        %sum = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%a, %b, %a_scale, %a_zero_point, %b_scale, %b_zero_point,
                %output_scale, %output_zero_point, %floor, %int8_min, %int8_max
                : tensor<1x?x?x?xi8>, tensor<1x?x?x?xi8>, f32, i32, f32, i32,
                  f32, i32, f32, f32, f32)
            outs(%init : tensor<1x?x?x?xi8>) {
          ^bb1(%x: i8, %y: i8, %sa: f32, %za: i32, %sb: f32, %zb: i32,
               %so: f32, %zo: i32, %zero: f32, %low: f32, %high: f32,
               %unused: i8):
            %xw = arith.extsi %x : i8 to i32
            %xc = arith.subi %xw, %za : i32
            %xf = arith.sitofp %xc : i32 to f32
            %xs = arith.mulf %xf, %sa : f32
            %yw = arith.extsi %y : i8 to i32
            %yc = arith.subi %yw, %zb : i32
            %yf = arith.sitofp %yc : i32 to f32
            %ys = arith.mulf %yf, %sb : f32
            %added = arith.addf %xs, %ys : f32
            %positive = arith.cmpf ugt, %added, %zero : f32
            %rectified = arith.select %positive, %added, %zero : f32
            %scaled = arith.divf %rectified, %so : f32
            %rounded = math.roundeven %scaled : f32
            %zof = arith.sitofp %zo : i32 to f32
            %offset = arith.addf %rounded, %zof : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @cast_and_call_elementwise_add_int8_relu(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_elementwise_add_int8_relu_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_elementwise_add_int8_relu into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @match_elementwise_add_f32(
      %root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    transform.rocket.match.elementwise %root <{kind = "add"}> : !transform.any_op

    %lhs_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %rhs_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value

    // Rank 3, `1 x tokens x channels`, mapped to the hardware cube as
    // width = tokens, height = 1, channels = channels: the trailing
    // dimension is innermost in memory and is what NC1HWC2 packs into
    // feature atoms. Requiring the leading extent to be 1 is what makes
    // that mapping sound -- a real batch would need a fourth extent the
    // cube does not have.
    transform.rocket.match.dim_bounds %lhs_value[0], umin = 1, umax = 1 : !transform.any_value
    // Tokens. Board-measured to 197 (ViT's sequence length) by
    // `ew_binary_hw`; nothing wider has been run, so nothing wider is
    // admitted.
    transform.rocket.match.dim_bounds %lhs_value[1], umin = 1, umax = 197 : !transform.any_value
    // Channels. Board-measured to 3072, ViT-base's MLP hidden width -- 384
    // fp16 surfaces. That ladder's previous ceiling was 64 channels, which
    // would have been a careless bound to set this from.
    transform.rocket.match.dim_bounds %lhs_value[2], umin = 1, umax = 3072 : !transform.any_value

    // The second operand must be the same cube, not a broadcast: this kernel
    // has one geometry for both inputs and the result.
    transform.rocket.match.dim_bounds %rhs_value[0], umin = 1, umax = 1 : !transform.any_value
    transform.rocket.match.dim_bounds %rhs_value[1], umin = 1, umax = 197 : !transform.any_value
    transform.rocket.match.dim_bounds %rhs_value[2], umin = 1, umax = 3072 : !transform.any_value

    transform.yield %root : !transform.any_op
  }

  // ONNX `Sub` on a rank-3 token tensor, as it actually reaches this loop.
  //
  // The op form here is not obvious and was established by running a
  // torch-onnx probe through this very spec. The ONNX path produces a
  // `linalg.generic` with an `arith.subf` body -- but `@__transform_main`
  // runs `linalg-specialize-generic-ops` twice, with canonicalization
  // between, and by the time this loop runs the op has been specialized into
  // `linalg.elementwise <sub>` (the named `linalg.sub` until IREE 3.14, whose
  // LLVM removed the named elementwise ops). A matcher written against the
  // generic form matches nothing and says nothing about why.
  //
  // `transform.rocket.match.elementwise` checks the kind and that every map
  // is the identity, so no `cast_compatible_dag_from_root` is
  // needed: the kind already says the body is exactly this
  // arithmetic, so there is no subgraph to describe and none of that op's
  // silent-decline traps to fall into.
  transform.named_sequence @match_elementwise_sub_f32(
      %root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    transform.rocket.match.elementwise %root <{kind = "sub"}> : !transform.any_op

    %lhs_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %rhs_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value

    // Rank 3, `1 x tokens x channels`, mapped to the hardware cube as
    // width = tokens, height = 1, channels = channels: the trailing
    // dimension is innermost in memory and is what NC1HWC2 packs into
    // feature atoms. Requiring the leading extent to be 1 is what makes
    // that mapping sound -- a real batch would need a fourth extent the
    // cube does not have.
    transform.rocket.match.dim_bounds %lhs_value[0], umin = 1, umax = 1 : !transform.any_value
    // Tokens. Board-measured to 197 (ViT's sequence length) by
    // `ew_binary_hw`; nothing wider has been run, so nothing wider is
    // admitted.
    transform.rocket.match.dim_bounds %lhs_value[1], umin = 1, umax = 197 : !transform.any_value
    // Channels. Board-measured to 3072, ViT-base's MLP hidden width -- 384
    // fp16 surfaces. That ladder's previous ceiling was 64 channels, which
    // would have been a careless bound to set this from.
    transform.rocket.match.dim_bounds %lhs_value[2], umin = 1, umax = 3072 : !transform.any_value

    // The second operand must be the same cube, not a broadcast: this kernel
    // has one geometry for both inputs and the result.
    transform.rocket.match.dim_bounds %rhs_value[0], umin = 1, umax = 1 : !transform.any_value
    transform.rocket.match.dim_bounds %rhs_value[1], umin = 1, umax = 197 : !transform.any_value
    transform.rocket.match.dim_bounds %rhs_value[2], umin = 1, umax = 3072 : !transform.any_value

    transform.yield %root : !transform.any_op
  }

  // ONNX `Mul` on a rank-3 token tensor, as it actually reaches this loop.
  //
  // The op form here is not obvious and was established by running a
  // torch-onnx probe through this very spec. The ONNX path produces a
  // `linalg.generic` with an `arith.mulf` body -- but `@__transform_main`
  // runs `linalg-specialize-generic-ops` twice, with canonicalization
  // between, and by the time this loop runs the op has been specialized into
  // `linalg.elementwise <mul>` (the named `linalg.mul` until IREE 3.14, whose
  // LLVM removed the named elementwise ops). A matcher written against the
  // generic form matches nothing and says nothing about why.
  //
  // `transform.rocket.match.elementwise` checks the kind and that every map
  // is the identity, so no `cast_compatible_dag_from_root` is
  // needed: the kind already says the body is exactly this
  // arithmetic, so there is no subgraph to describe and none of that op's
  // silent-decline traps to fall into.
  transform.named_sequence @match_elementwise_mul_f32(
      %root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    transform.rocket.match.elementwise %root <{kind = "mul"}> : !transform.any_op

    %lhs_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %rhs_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value

    // Rank 3, `1 x tokens x channels`, mapped to the hardware cube as
    // width = tokens, height = 1, channels = channels: the trailing
    // dimension is innermost in memory and is what NC1HWC2 packs into
    // feature atoms. Requiring the leading extent to be 1 is what makes
    // that mapping sound -- a real batch would need a fourth extent the
    // cube does not have.
    transform.rocket.match.dim_bounds %lhs_value[0], umin = 1, umax = 1 : !transform.any_value
    // Tokens. Board-measured to 197 (ViT's sequence length) by
    // `ew_binary_hw`; nothing wider has been run, so nothing wider is
    // admitted.
    transform.rocket.match.dim_bounds %lhs_value[1], umin = 1, umax = 197 : !transform.any_value
    // Channels. Board-measured to 3072, ViT-base's MLP hidden width -- 384
    // fp16 surfaces. That ladder's previous ceiling was 64 channels, which
    // would have been a careless bound to set this from.
    transform.rocket.match.dim_bounds %lhs_value[2], umin = 1, umax = 3072 : !transform.any_value

    // The second operand must be the same cube, not a broadcast: this kernel
    // has one geometry for both inputs and the result.
    transform.rocket.match.dim_bounds %rhs_value[0], umin = 1, umax = 1 : !transform.any_value
    transform.rocket.match.dim_bounds %rhs_value[1], umin = 1, umax = 197 : !transform.any_value
    transform.rocket.match.dim_bounds %rhs_value[2], umin = 1, umax = 3072 : !transform.any_value

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @cast_and_call_elementwise_add(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_elementwise_add_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_elementwise_add into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_elementwise_sub(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_elementwise_sub_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_elementwise_sub into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_elementwise_mul(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_elementwise_mul_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_elementwise_mul into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @match_pooling_nhwc_max(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_pooling_nhwc_max_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  // The int8 max pool rocket-fuse-int8-max-pool produces. Bounded to what
  // `max_pooling_matches_oracle` measured at int8: ResNet's stem pool,
  // 114x114x64 3x3 stride 2 on a pre-padded input.
  transform.named_sequence @match_pooling_nhwc_max_s2_i8(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i8
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 114 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 114 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 64 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 3 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 3 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @cast_and_call_pooling_max_nhwc_s2_i8(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_int8_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nhwc_s2_i8 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  // The int8 max pool with its -128 pad marked by `rocket-fold-conv-pad`:
  // the pair, claimed together, so the PPU pads and the CPU `tensor.pad`
  // disappears. Same bounds as @match_pooling_nhwc_max_s2_i8, on the padded
  // extent; hardware-checked at ResNet's stem (112x112x64 + pad 1).
  transform.named_sequence @match_pooling_nhwc_max_s2_i8_pad1(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i8
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 114 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 114 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 64 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 3 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 3 : !transform.any_value

    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %window: tensor<?x?xi8>,
           %init: tensor<1x?x?x?xi8>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region. The inline constant pins it to -128.
        %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index):
            %fill = arith.constant -128 : i8
            tensor.yield %fill : i8
        } : tensor<1x?x?x?xi8> to tensor<1x?x?x?xi8>
        %pooled = linalg.pooling_nhwc_max
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%padded, %window : tensor<1x?x?x?xi8>, tensor<?x?xi8>)
            outs(%init : tensor<1x?x?x?xi8>) -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @cast_and_call_pooling_max_nhwc_s2_i8_pad1(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_int8_pad1_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nhwc_s2_i8_pad1 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @match_pooling_nchw_max(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nchw_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_pooling_nchw_max_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nchw_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_pooling_nchw_sum_avg(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nchw_sum"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  // The f16 twin of the matcher above. Same op, same dimension buckets, same
  // bounds; only the element types differ, and they are the whole gap -- an
  // already-f16 import's pool declines on typing alone and lands on the CPU
  // as a `reduction_<C>x<HW>_f16` dispatch. `@call_rocket_pooling_avg_nchw_f16`
  // is what claims it; the executable is shared, since it was always fp16.
  transform.named_sequence @match_pooling_nchw_sum_avg_f16(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nchw_sum"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f16
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }



  // The NHWC average matcher. Same bounds and same dimension buckets as
  // @match_pooling_nchw_sum_avg -- a pool's channel is a pure parallel
  // dimension in either layout, so the buckets do not move -- differing only
  // in the op name and in which shim claims it.
  //
  // Stride 1 only, matching its NCHW counterpart. Stride 2 *is* measured for
  // the average (`avg 2x2s2` in pooling_oracle_hw.rs) and max and min both
  // carry it, so this is the one remaining asymmetry in the pooling matchers;
  // it needs a second executable and is deliberately left for its own change.
  transform.named_sequence @match_pooling_nhwc_sum_avg(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nhwc_sum"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  // The min-pool matchers. Bounds are the max ones exactly -- the reduction
  // does not change any geometric limit -- and there is no NCHW pair because
  // linalg has no pooling_nchw_min to match.

  transform.named_sequence @match_pooling_nhwc_min(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nhwc_min"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_pooling_nhwc_min_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.pooling_nhwc_min"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_dynamic_conv2d(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Same fallback for 3x3, which the hardware handles natively through the
  // identical demand-based CBUF partition as 1x1. Spelled as its own
  // matcher (rather than widening the filter check to 1..=3) so 2x2 and
  // non-square combinations, which route through different ConvPlan
  // partitions, are never silently claimed.
  transform.named_sequence @match_dynamic_conv2d_3x3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    // The CBUF-split hazard this matcher used to carry is closed (ISSUES.md
    // C12, 2026-09-08). An early planner granted Cin=256/Cout=256/3x3 a
    // single coefficient bank at every extent from 26x26 to 48x48 and those
    // jobs came back all-zero. That was a starved coefficient grant killed
    // by the watchdog and read as a shape result before C3 existed: forcing
    // the same 11/1 (or 10/2) back today with ROCKET_CBUF_SPLIT is a device
    // timeout with the output unwritten, while 9/3 and 8/4 are exact. The
    // planner has granted the streamed working set -- five banks here, 7/5
    // at every extent from 20 to 58 -- since streamed_weight_bank_preference
    // landed, the shape is exact on planck at every one of those extents at
    // fp16 and int8 under the selectors and dense patterns, and
    // dense_k3_plan_never_starves_the_streamed_coefficient_working_set pins
    // the grant on the host. No wire field can force a split, so a compiled
    // model can only reach ConvPlan::new.
    transform.yield %root : !transform.any_op
  }

  // The 4x4 twin of @match_dynamic_conv2d_3x3, for the fp16 7x7 stride-2 stem after
  // `rocket-space-to-depth-stem` folds it into a 4x4 stride-1 convolution
  // over 4x the channels. Admission keeps it to that grid (`Cin` <= 16,
  // `Cout` <= 128).
  transform.named_sequence @match_dynamic_conv2d_4x4(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    // The CBUF-split hazard this matcher used to carry is closed (ISSUES.md
    // C12, 2026-09-08). An early planner granted Cin=256/Cout=256/3x3 a
    // single coefficient bank at every extent from 26x26 to 48x48 and those
    // jobs came back all-zero. That was a starved coefficient grant killed
    // by the watchdog and read as a shape result before C3 existed: forcing
    // the same 11/1 (or 10/2) back today with ROCKET_CBUF_SPLIT is a device
    // timeout with the output unwritten, while 9/3 and 8/4 are exact. The
    // planner has granted the streamed working set -- five banks here, 7/5
    // at every extent from 20 to 58 -- since streamed_weight_bank_preference
    // landed, the shape is exact on planck at every one of those extents at
    // fp16 and int8 under the selectors and dense patterns, and
    // dense_k3_plan_never_starves_the_streamed_coefficient_working_set pins
    // the grant on the host. No wire field can force a split, so a compiled
    // model can only reach ConvPlan::new.
    transform.yield %root : !transform.any_op
  }

  // Stride-2 counterpart of @match_dynamic_conv2d -- same 1x1 kernel and the
  // same channel bounds (the CBUF-split caveat that used to be cross-referenced
  // here is closed, ISSUES.md C12).
  // What's new is `%strides` = [2, 2] instead of [1, 1] -- hardware-
  // confirmed dense fp16 at stride 2 by conv_wide_shape_hw.rs (see
  // DESIGN_NOTES.md "Stride and large-width sweeps").
  transform.named_sequence @match_dynamic_conv2d_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-2 counterpart of @match_dynamic_conv2d_3x3 -- same 3x3 kernel and Cout/Cin
  // <= 512 bound (see that matcher's own doc comment for the
  // full CBUF-split correctness caveat, which applies identically here: it
  // is a property of channel count and coefficient footprint, not stride).
  // What's new is `%strides` = [2, 2] instead of [1, 1] -- hardware-
  // confirmed dense fp16 at stride 2 by conv_wide_shape_hw.rs (see
  // DESIGN_NOTES.md "Stride and large-width sweeps").
  transform.named_sequence @match_dynamic_conv2d_3x3_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-3 counterpart of @match_dynamic_conv2d -- same 1x1 kernel and Cout/Cin
  // <= 512 bound (see that matcher's own doc comment for the
  // full CBUF-split correctness caveat, which applies identically here: it
  // is a property of channel count and coefficient footprint, not stride).
  // What's new is `%strides` = [3, 3] instead of [1, 1] -- hardware-
  // confirmed dense fp16 at stride 3 by conv_wide_shape_hw.rs (see
  // DESIGN_NOTES.md "Stride and large-width sweeps").
  transform.named_sequence @match_dynamic_conv2d_s3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-3 counterpart of @match_dynamic_conv2d_3x3 -- same 3x3 kernel and Cout/Cin
  // <= 512 bound (see that matcher's own doc comment for the
  // full CBUF-split correctness caveat, which applies identically here: it
  // is a property of channel count and coefficient footprint, not stride).
  // What's new is `%strides` = [3, 3] instead of [1, 1] -- hardware-
  // confirmed dense fp16 at stride 3 by conv_wide_shape_hw.rs (see
  // DESIGN_NOTES.md "Stride and large-width sweeps").
  transform.named_sequence @match_dynamic_conv2d_3x3_s3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-4 counterpart of @match_dynamic_conv2d -- same 1x1 kernel and Cout/Cin
  // <= 512 bound (see that matcher's own doc comment for the
  // full CBUF-split correctness caveat, which applies identically here: it
  // is a property of channel count and coefficient footprint, not stride).
  // What's new is `%strides` = [4, 4] instead of [1, 1] -- hardware-
  // confirmed dense fp16 at stride 4 by conv_wide_shape_hw.rs (see
  // DESIGN_NOTES.md "Stride and large-width sweeps").
  transform.named_sequence @match_dynamic_conv2d_s4(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-4 counterpart of @match_dynamic_conv2d_3x3 -- same 3x3 kernel and Cout/Cin
  // <= 512 bound (see that matcher's own doc comment for the
  // full CBUF-split correctness caveat, which applies identically here: it
  // is a property of channel count and coefficient footprint, not stride).
  // What's new is `%strides` = [4, 4] instead of [1, 1] -- hardware-
  // confirmed dense fp16 at stride 4 by conv_wide_shape_hw.rs (see
  // DESIGN_NOTES.md "Stride and large-width sweeps").
  transform.named_sequence @match_dynamic_conv2d_3x3_s4(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }


  // Depthwise counterpart of @match_dynamic_conv2d. linalg.depthwise_conv_2d_nhwc_hwc
  // (not the _hwcm variant) is the only depthwise op family Rocket claims:
  // ConvPlan::with_depthwise hard-asserts a channel multiplier of one, so a
  // real channel-multiplier dimension (_hwcm) has never been captured or
  // validated and must stay on CPU. transform.iree.match.convolution's
  // dimension inference (LinalgInterfaces.cpp inferConvolutionDimsImpl)
  // puts the shared input/output channel dim in depth_dims for this op
  // family, not output_channel_dims/input_channel_dims (both empty here,
  // unlike the dense matcher above) -- confirmed against
  // mlir/unittests/Dialect/Linalg/InferConvolutionDimsTest.cpp, which
  // exercises exactly this op and asserts depth is non-empty. Cout is
  // therefore never an independent quantity to bound: it is always Cin,
  // read off %init the same way call_rocket_dynamic_depthwise_conv2d's
  // %output_channels already is.
  //
  // Runtime support (packing, register fields, CBUF allocation) is
  // hardware-validated -- see DESIGN_NOTES.md "Depthwise: Mesa's channel
  // rule is wrong" and conv_phase1_validation_hw.rs (8/8 passing, including
  // the int8 Cin=12 tap-major layout check) -- but that validation never
  // exceeded one 32-channel coefficient group
  // (WEIGHT_INPUT_GROUP_CHANNELS), so this matcher originally shipped
  // capped at 128, not the dense matcher's 512, to avoid the exact mistake
  // DESIGN_NOTES.md documents for dense conv (a coarse capture ladder
  // hiding a formula bug between measured points). A boundary probe
  // (rocket_conv_harness.py, single fixed-shape depthwise dispatches)
  // through the real compiled dispatch path -- not the isolated hardware
  // captures above -- found exactly that: `pack_depthwise_to_rocket_weights`
  // used a single global tap-major stride instead of grouping channels by
  // 32, invisible below one group. Fixed in `tensor_layout.rs`
  // (`pack_depthwise_to_rocket_weights`'s doc comment has the full
  // derivation) and confirmed clean at every ladder point from 128 through
  // 512, both kernel sizes, so the cap now matches the dense matcher's.
  transform.named_sequence @match_dynamic_depthwise_conv2d(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Same fallback for 3x3, mirroring @match_dynamic_conv2d_3x3's rationale:
  // ConvPlan routes depthwise through the identical demand-based CBUF
  // partition for kernel extents 1 and 3 (conv.rs), and MobileNet-style
  // depthwise-separable models overwhelmingly use 3x3 for the depthwise
  // stage, so this is the practically load-bearing case.
  transform.named_sequence @match_dynamic_depthwise_conv2d_3x3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  // NCHW counterpart of @match_dynamic_depthwise_conv2d -- see
  // call_rocket_dynamic_depthwise_conv2d_nchw's doc comment for why real
  // ONNX-imported models need this instead of (not in addition to reaching)
  // the NHWC matcher above. Same dims_equal shape as the NHWC matcher --
  // depthwise's dimension inference doesn't depend on operand layout, only
  // on which axes are batch/channel/spatial -- except the channel dim to
  // bound is input dim 1 here (NCHW), not dim 3 (NHWC).
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Same fallback for 3x3, mirroring @match_dynamic_depthwise_conv2d_3x3's
  // rationale -- this is the practically load-bearing case, since a real
  // ONNX-imported depthwise-separable model's spatial stage is
  // overwhelmingly 3x3, arriving in exactly this NCHW form.
  //
  // Cin bound kept at 512 despite `MAX_INPUT_CHANNELS`/`MAX_OUTPUT_CHANNELS`
  // in conv.rs being raised to 960: MobileNetV2's Cin=576 (14x14) and
  // Cin=960 (7x7) depthwise stages are hardware-validated correct at that
  // width
  // (iree-rocket-hal/tests/conv_mobilenetv2_depthwise_wide_hw.rs), but
  // routing them to Rocket measured as a net *regression* end to end
  // (161-163ms -> 165-170ms on real hardware) -- the layers are spatially
  // too small (14x14, 7x7) to amortize the per-dispatch NC1HWC2 pack/unpack
  // tax every Rocket dispatch pays (see
  // rocket-hal-driver/src/command_buffer.rs; no propagation across chained
  // dispatches exists). So this stays CPU-routed on purpose. Revisit once
  // that repack-propagation work exists, or raise this bound again for a
  // model whose >512-channel depthwise layers are large enough to be worth
  // it.
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_3x3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // The 7x7 twin of @match_dynamic_depthwise_conv2d_nchw_3x3: ConvNeXt's
  // depthwise convolutions. Admission keeps it to stride 1 and the measured
  // channel grid (`depthwise_7x7_convnext_probe`), and it only sees an op
  // the depthwise demotion made f16.
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_7x7(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [7, 7] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-2 counterpart of @match_dynamic_depthwise_conv2d_nchw -- same 1x1 kernel and Cin <= 512
  // bound (Cout is always Cin here, see that matcher's own doc comment).
  // `%strides` = [2, 2] instead of [1, 1] -- hardware-confirmed depthwise
  // fp16 at stride 2 by conv_depthwise_stride_hw.rs (see DESIGN_NOTES.md
  // "Depthwise stride hardware confirmation").
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-2 counterpart of @match_dynamic_depthwise_conv2d_nchw_3x3 -- same 3x3 kernel and Cin <= 512
  // bound (Cout is always Cin here, see that matcher's own doc comment).
  // `%strides` = [2, 2] instead of [1, 1] -- hardware-confirmed depthwise
  // fp16 at stride 2 by conv_depthwise_stride_hw.rs (see DESIGN_NOTES.md
  // "Depthwise stride hardware confirmation").
  //
  // Deliberately NOT raised to 960 alongside @match_dynamic_depthwise_conv2d_nchw_3x3
  // above. MobileNetV2's Cin=576, 14x14->7x7 stride-2 block is the matcher
  // this would newly claim, and `ConvPlan::new` hard-panics for it today
  // ("convolution needs horizontal tiling, which is only capture-backed at
  // stride 1", conv.rs:~1909) -- at 16-wide input, 576 channels' coefficient
  // demand forces horizontal (column) tiling, which has never been
  // implemented for stride > 1. Confirmed with the pure-planning
  // `dump_conv_plan` example (no hardware involved): 96..512 channels at
  // this width plan cleanly, 576 panics immediately. Raising this bound
  // would make the compiler route the shape to Rocket and then hard-crash
  // the HAL driver at first inference, which is strictly worse than today's
  // CPU fallback. Needs horizontal-tiling-at-stride>1 support in ConvPlan
  // before this bound can move; tracked as follow-up, not done here.
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_3x3_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-3 counterpart of @match_dynamic_depthwise_conv2d_nchw -- same 1x1 kernel and Cin <= 512
  // bound (Cout is always Cin here, see that matcher's own doc comment).
  // `%strides` = [3, 3] instead of [1, 1] -- hardware-confirmed depthwise
  // fp16 at stride 3 by conv_depthwise_stride_hw.rs (see DESIGN_NOTES.md
  // "Depthwise stride hardware confirmation").
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_s3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-3 counterpart of @match_dynamic_depthwise_conv2d_nchw_3x3 -- same 3x3 kernel and Cin <= 512
  // bound (Cout is always Cin here, see that matcher's own doc comment).
  // `%strides` = [3, 3] instead of [1, 1] -- hardware-confirmed depthwise
  // fp16 at stride 3 by conv_depthwise_stride_hw.rs (see DESIGN_NOTES.md
  // "Depthwise stride hardware confirmation").
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_3x3_s3(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-4 counterpart of @match_dynamic_depthwise_conv2d_nchw -- same 1x1 kernel and Cin <= 512
  // bound (Cout is always Cin here, see that matcher's own doc comment).
  // `%strides` = [4, 4] instead of [1, 1] -- hardware-confirmed depthwise
  // fp16 at stride 4 by conv_depthwise_stride_hw.rs (see DESIGN_NOTES.md
  // "Depthwise stride hardware confirmation").
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_s4(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // Stride-4 counterpart of @match_dynamic_depthwise_conv2d_nchw_3x3 -- same 3x3 kernel and Cin <= 512
  // bound (Cout is always Cin here, see that matcher's own doc comment).
  // `%strides` = [4, 4] instead of [1, 1] -- hardware-confirmed depthwise
  // fp16 at stride 4 by conv_depthwise_stride_hw.rs (see DESIGN_NOTES.md
  // "Depthwise stride hardware confirmation").
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_3x3_s4(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }


  transform.named_sequence @cast_and_call_rocket_matmul(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_matmul_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_matmul into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }




  transform.named_sequence @cast_and_call_pooling_avg_nhwc(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_avg_nhwc into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_min_nhwc(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_min_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_min_nhwc into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_min_nhwc_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_min_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_min_nhwc_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_max_nhwc(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nhwc into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_max_nhwc_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nhwc_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  // The fp16-path max pool with its -inf pad marked by `rocket-fold-conv-pad`,
  // in the rank-5 form a ResNet stem pool arrives in after the channels-last
  // conversion: pad and pool claimed together, so the PPU pads. Bounded like
  // @match_pooling_nhwc_max_s2_i8_pad1 on the padded extent; a rank-4 pad has
  // no twin yet and keeps the CPU pad under @match_pooling_nhwc_max_s2.
  transform.named_sequence @match_pooling_nhwc_max_s2_pad1(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f32, rhs_type = f32, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value

    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf32>, %window: tensor<?x?xf32>,
           %init: tensor<1x?x?x?xf32>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region. The inline constant pins it to -inf.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %fill = arith.constant 0xFF800000 : f32
            tensor.yield %fill : f32
        } : tensor<1x1x?x?x?xf32> to tensor<1x1x?x?x?xf32>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf32> into tensor<1x?x?x?xf32>
        %pooled = linalg.pooling_nhwc_max
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %window : tensor<1x?x?x?xf32>, tensor<?x?xf32>)
            outs(%init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @cast_and_call_pooling_max_nhwc_s2_pad1(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_pad1_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nhwc_s2_pad1 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  // The f16 twin of @match_pooling_nhwc_max_s2_pad1: the same pad and pool,
  // from a model imported in f16. The PPU pools in fp16 either way, so the
  // hardware answer is the f32 path's, without the narrow and widen.
  transform.named_sequence @match_pooling_nhwc_max_s2_pad1_f16(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    // A placement rule can keep this op on the CPU (--place); pooling and
    // element-wise matchers check it here, since they carry no `admitted`.
    transform.rocket.match.npu_section %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f16
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    %input_value = transform.get_operand %root[0] : (!transform.any_op) -> !transform.any_value
    %window_value = transform.get_operand %root[1] : (!transform.any_op) -> !transform.any_value
    transform.rocket.match.dim_bounds %input_value[1], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[2], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 8192 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[0], umin = 2, umax = 8 : !transform.any_value
    transform.rocket.match.dim_bounds %window_value[1], umin = 2, umax = 8 : !transform.any_value

    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %window: tensor<?x?xf16>,
           %init: tensor<1x?x?x?xf16>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region. The inline constant pins it to -inf.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %fill = arith.constant 0xFC00 : f16
            tensor.yield %fill : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %pooled = linalg.pooling_nhwc_max
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %window : tensor<1x?x?x?xf16>, tensor<?x?xf16>)
            outs(%init : tensor<1x?x?x?xf16>) -> tensor<1x?x?x?xf16>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @cast_and_call_pooling_max_nhwc_s2_pad1_f16(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_pad1_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nhwc_s2_pad1_f16 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_max_nchw(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nchw into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_max_nchw_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_max_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_max_nchw_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_avg_nchw(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_avg_nchw into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_pooling_avg_nchw_f16(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_pooling_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_pooling_avg_nchw_f16 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_s3(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_executable_s3 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_s3 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_s4(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_executable_s4 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_s4 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }


  transform.named_sequence @cast_and_call_dynamic_conv2d(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    // Declare truthfully that rocket_device and cpu_device share unified,
    // transparently-accessible memory (real RK3588 hardware fact) so
    // ResolveTopologyQueriesPass can resolve the cross-device buffer Stream
    // forms for values flowing directly from the rocket dispatch into
    // CPU-side compute. Must be set on the REAL target module (%module),
    // not this transform-spec file's own module. Idempotent: fires once per
    // matched conv, each time just overwriting the same value.
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_s3(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_executable_s3 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_s3 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_s4(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_executable_s4 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_s4 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }



  //===--------------------------------------------------------------------===//
  // int8 matchers
  //
  // Structurally these are the fp16 matchers above with `lhs_type = i8,
  // rhs_type = i8, output_type = i32` -- the shape predicates are identical
  // and their rationale is not repeated here, so read the fp16 matcher of
  // the same name for the CBUF-split correctness caveat behind the channel
  // bounds. What reaches them is an ONNX ConvInteger model after
  // @__transform_main's two dequantization passes: an ordinary named conv on
  // i8 operands with an i32 accumulator, its zero point already folded into
  // a separate CPU-side correction.
  //
  // The dense int8 Cin bounds were 352 (1x1) and 32 (3x3), containment for a
  // silent near-all-zero result first measured on 2026-08-31. **That cause is
  // found and fixed (2026-09-03)**, and both bounds became the HAL's own
  // `MAX_INT8_INPUT_CHANNELS`, 512 at the time. The channel numbers in this
  // block's prose are that day's: since 2026-09-09 the ceilings live in
  // `rocket-core/src/admission.rs` (`conv_ceilings`), and for the
  // accumulator path they are 1x1 Cin/Cout 4096, 3x3 Cin 1152 / Cout 512 and
  // depthwise 1344.
  //
  // The cause was never ConvPlan's int8 modelling, which is why every
  // candidate ruled out at the time -- coefficient stream order, the CBUF
  // bank split across all eleven splits, `feature_grains` swept 1..40,
  // `data_entries`, the packed feature width -- came back clean. It was the
  // DPU *output writer*: the dense int8 accumulator drove `mc_surf_out = 1`,
  // the "2/4 surface serial" writer, which stops emitting once it runs out of
  // surfaces, and the host read it back as 32-channel 128-byte blocks to
  // match. Both are now the geometry `rocket-userspace`'s validated
  // int8 -> int32 program uses: `mc_surf_out = 0`, `size_e = 7`,
  // `surf_add = dataout_w * dataout_h * 8` per tile, read back as the C2=4
  // cube (16-byte atoms of four int32 lanes). See `Shape::bs_ow_size_e` and
  // `Shape::output_channel_block_bytes` in `iree-rocket-hal`.
  //
  // The old 352 boundary is explained exactly by that: "353 is also where
  // ConvPlan changes from one output tile to two" -- one tile fits inside the
  // surfaces the serial writer manages, two do not.
  //
  // Hardware after the fix, shipped path, `Dense` (non-degenerate) pattern,
  // 0 mismatches at every point: 1x1 at Cin 385, 512 (and 704 with the HAL
  // ceiling lifted), Cout 64 and 256, odd extents, one to three tiles; 3x3 at
  // Cin 33 and 256 (2304 coefficient bytes per output channel); and a 3x3
  // output extent with a 3x3 kernel, which used to be refused outright.
  // There is no coefficient-per-channel ceiling left to contain.
  //
  // 512 was the ceiling then because `MAX_INT8_INPUT_CHANNELS` was 512 (it is
  // 4096 now, with the measurements in its doc comment) -- above it
  // the *channel padding* rules were unmeasured, and separately ConvPlan's
  // CBUF split is known to diverge from vendor captures for dense shapes
  // above Cin 384. Both are questions about planning, not about this writer.
  // Raising past 512 needs that split's sawtooth reset rule; see
  // `MAX_INPUT_CHANNELS`' doc comment in `conv.rs`.
  //
  // The Cout bound remains 512. It is now hardware-validated in isolation by
  // tools/e2e_conv_regression.py's exact compiled differentials: both 1x1 and
  // 3x3 at Cin=16, Cout=512, 32x32 output and non-zero input zero points
  // matched all 524288 i32 accumulators exactly on RK3588 (2026-08-31). This
  // does not weaken either Cin cap above or claim unmeasured high-Cin/high-Cout
  // interactions are safe; it establishes that Cout=512 itself is not a
  // failure trigger at a low, independently safe Cin.
  //
  // The depthwise int8 matchers keep umax = 512 and are correct across it.
  // They briefly were not: Cin whose *atom* count (ceil(Cin/16)) was one
  // short of a multiple of four -- 33..48, 97..112, 225..240 and every 64
  // thereafter -- lost its last output rows, because `data_bank_demand`
  // billed the CBUF with `weight_atoms` instead of `cbuf_atoms`. Fixed in
  // `conv.rs`; verified at Cin 33, 44..47, 112, 176, 240, 304, 368, 432 and
  // 496. The dense caps above are a *different* bug and that fix does not
  // move them, which is consistent with their atom counts already being
  // whole multiples of four.
  //===--------------------------------------------------------------------===//

  transform.named_sequence @match_dynamic_conv2d_int8(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_int8(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  // The 7x7 stride-2 image stem on the int8-accumulator path. Admission keeps
  // it to the dense feature path (`Cin` <= 4); the call adds the conv's own
  // init (a quantized ResNet folds its bias there) back on the CPU.
  transform.named_sequence @match_dynamic_conv2d_7x7_int8_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [7, 7] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_int8(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_3x3_int8(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_int8_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_3x3_int8_s2(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %root ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %root <{precision = "int8_accumulator"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>

    transform.yield %root : !transform.any_op
  }

  //===--------------------------------------------------------------------===//
  // Requantized int8 matchers
  //
  // These claim a convolution *and* its requantization epilogue, and hand
  // both to a dispatch that returns i8. That is the whole point: the
  // int8_accumulator path below returns the raw i32 accumulator and leaves a
  // CPU pass to requantize it, and it is capped at 384 coefficient bytes per
  // output channel by a DPU limitation with no programmable workaround, which
  // is what holds its dense matchers at Cin 352 (1x1) and 32 (3x3).
  //
  // The channel bounds here are the *plain* int8 measurements instead:
  // hardware-exact at every Cin through 512 at both kernel sizes, 14/14 at
  // 3x3 28x28 Cout 256 and through the compiled path at 1x1. Cout keeps the
  // 768 the vendor corpus and the Cout sweep support.
  //
  // The matched DAG is the canonical form: a plain i8 x i8 -> i32
  // convolution over a zero init, then one elementwise generic that adds the
  // per-channel bias, scales, rounds, offsets by the output zero point,
  // clamps to int8 and truncates. The int8 clamp bounds are *operands* of
  // that generic rather than constants in its body, and that is not a
  // stylistic choice: the DAG matcher compares regions under a value mapping
  // built only from the ops it walked, so a value captured from outside the
  // region can never match -- and a constant written inside the body does not
  // stay there, because the canonicalizer hoists it out before this loop
  // runs. Operands are the only form that survives both. Everything about it maps onto a hardware
  // stage -- the bias and the BS plane, the scale and OUT_CVT, the zero point
  // and OUT_CVT_OFFSET -- which is why the dispatch can replace the whole
  // subgraph rather than just the convolution. The scale and zero point are
  // *operands* of the generic rather than constants captured into its region,
  // so the DAG match yields them as inputs and they can travel to the
  // dispatch as push constants.
  //===--------------------------------------------------------------------===//

  //===--------------------------------------------------------------------===//
  // Padded convolution matchers
  //
  // These claim a convolution *and* the `tensor.pad` in front of it, so the
  // CNA does the padding instead of IREE materializing it as a full-tensor
  // copy. On ResNet50 fp16 that is 16 dispatch sites and ~12 MB per
  // inference; MobileNetV2 has almost none to give (17 of its 18 pads feed
  // depthwise convolutions that stay on the CPU, and the one that does not is
  // asymmetric).
  //
  // The matched DAG is what `rocket-fold-conv-pad` has certified: a
  // zero-filled, spatial-only, symmetric `tensor.pad` of exactly 1 in the
  // rank-5 channels-last form, collapsed to rank 4, feeding the convolution.
  // The pad amount is pinned twice -- by the `rocket.pad_top`/`_left`
  // attributes in the convolution's dictionary, which the DAG matcher
  // compares exactly, and by the `low`/`high` amounts on the template's own
  // `tensor.pad`. The *fill value* is pinned only by the pass, because the
  // DAG matcher compares attribute dictionaries and operands but never
  // regions -- a `tensor.pad` yielding something other than zero would match
  // this template. That is why the pass exists rather than the whole thing
  // being a matcher.
  //
  // Each stride needs two spellings, with and without `rocket.f16_demoted`,
  // and that is not redundancy. The marker is added by
  // `RocketDemoteConvInputsPass` only to convolutions it *narrowed*: a model
  // imported at f32 carries it, and one imported already f16 -- ResNet50's
  // fp16 export, where this lever actually pays -- does not. Since the DAG
  // matcher compares whole dictionaries, one spelling silently covers only
  // half the models.
  //===--------------------------------------------------------------------===//

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %init: tensor<1x?x?x?xf32>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region, because this matcher compares regions
        // structurally and one yielding a value defined outside it can never
        // match. The inline constant is also what pins the fill to zero.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %convolution = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>,
             rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %init: tensor<1x?x?x?xf32>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region, because this matcher compares regions
        // structurally and one yielding a value defined outside it can never
        // match. The inline constant is also what pins the fill to zero.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %convolution = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted,
             rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %init: tensor<1x?x?x?xf32>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region, because this matcher compares regions
        // structurally and one yielding a value defined outside it can never
        // match. The inline constant is also what pins the fill to zero.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %convolution = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>,
             rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %root : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %root,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %init: tensor<1x?x?x?xf32>):
        // Self-contained by construction: `rocket-fold-conv-pad` sinks the
        // fill into the region, because this matcher compares regions
        // structurally and one yielding a value defined outside it can never
        // match. The inline constant is also what pins the fill to zero.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %convolution = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted,
             rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  //===--------------------------------------------------------------------===//
  // Fused ReLU6 matchers
  //
  // These claim a convolution *and* the ReLU6 that follows it, and hand both
  // to a dispatch that clamps in the DPU's own BN stage. On MobileNetV2 fp16
  // that removes 18 standalone CPU dispatches -- 43.8 MB of f32 read and
  // written per inference to do three instructions per element -- because
  // nothing fuses across a Rocket dispatch boundary (ISSUES.md P8).
  //
  // The matched DAG is the canonical form `rocket-fuse-conv-relu6` produces:
  // a plain f16 x f16 -> f32 convolution over a zero init, then one
  // elementwise generic that adds the per-channel bias, clamps at 0 and
  // clamps at the ceiling. Every piece of it maps onto a hardware stage --
  // the bias and BS, the clamp and BN -- which is why the dispatch can
  // replace both ops rather than just the convolution.
  //
  // Three things about the form are load-bearing rather than stylistic, and
  // all three are the pass's doing:
  //
  //   * The bias and the bounds are *operands* of the generic. A value
  //     captured from outside the region can never match, because
  //     `cast_compatible_dag_from_root` builds its value mapping only from
  //     the ops it walked, and a constant written inside the body does not
  //     stay there -- the canonicaliser hoists it out.
  //   * The channels-last `tensor.expand_shape` is moved *after* the clamp.
  //     Its output shape is a static attribute that differs at every site,
  //     and the DAG matcher compares whole attribute dictionaries, so a
  //     template spanning one could match at most a single convolution.
  //   * The ceiling is not checked here and cannot be: a matcher matches
  //     structure, not constants. The pass only produces this form for a
  //     ceiling of exactly 6.0, which is what makes the target's static
  //     `activation_cmp` correct.
  //
  // Channel bounds are the plain fp16 ones -- this path changes what the BS
  // and BN stages do, not how wide the convolution may be.
  //===--------------------------------------------------------------------===//

  // ==========================================================================
  // Fused fp16 epilogues: bias on the BS plane, ReLU on the BN stage
  // (ISSUES.md P2, sized on ResNet50). Each form has a spelling with and
  // without `rocket.f16_demoted`, because the DAG matcher compares whole
  // attribute dictionaries and an f16 import carries no such marker. The
  // pad-1 forms claim the `tensor.pad` too, as the plain pad-1 matchers do.
  // The 3x3 bounds follow @match_dynamic_conv2d_3x3 and the pad-1 matchers;
  // the 1x1 ones follow @match_dynamic_conv2d.
  // ==========================================================================

  transform.named_sequence @match_dynamic_conv2d_relu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_relu_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_relu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The 4x4 twin of @match_dynamic_conv2d_3x3_relu, for the fp16 7x7 stride-2 stem after
  // `rocket-space-to-depth-stem` folds it into a 4x4 stride-1 convolution
  // over 4x the channels. Admission keeps it to that grid (`Cin` <= 16,
  // `Cout` <= 128).
  transform.named_sequence @match_dynamic_conv2d_4x4_relu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_relu_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The 4x4 twin of @match_dynamic_conv2d_3x3_relu_demoted, for the fp16 7x7 stride-2 stem after
  // `rocket-space-to-depth-stem` folds it into a 4x4 stride-1 convolution
  // over 4x the channels. Admission keeps it to that grid (`Cin` <= 16,
  // `Cout` <= 128).
  transform.named_sequence @match_dynamic_conv2d_4x4_relu_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [4, 4] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_relu_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_relu_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_relu_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_relu_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low : tensor<1x?x?x?xf32>, tensor<?xf32>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %clamped = arith.maximumf %biased, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_bias(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_bias_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_bias(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_bias_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_bias_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_bias_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_bias_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_bias_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_bias(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_bias_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_bias_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_bias_demoted_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb1(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias : tensor<1x?x?x?xf32>, tensor<?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            linalg.yield %biased : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // relu(conv(x) + skip), 1x1 stride 1: the residual block's tail on the
  // NPU (ISSUES.md P2 step 3). Cout is a whole number of 16-byte atoms,
  // which is all the driver's EW cube handles; the pass enforces it too.

  transform.named_sequence @match_dynamic_conv2d_residual_relu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %skip: tensor<1x?x?x?xf16>, %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %skip, %low
                : tensor<1x?x?x?xf32>, tensor<?xf32>, tensor<1x?x?x?xf16>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %residual: f16, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %wide = arith.extf %residual : f16 to f32
            %summed = arith.addf %biased, %wide : f32
            %clamped = arith.maximumf %summed, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_residual_relu_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %skip: tensor<1x?x?x?xf16>, %low: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %skip, %low
                : tensor<1x?x?x?xf32>, tensor<?xf32>, tensor<1x?x?x?xf16>, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %residual: f16, %lo: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %wide = arith.extf %residual : f16 to f32
            %summed = arith.addf %biased, %wide : f32
            %clamped = arith.maximumf %summed, %lo : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // Linear twins of the two residual ReLU matchers: `conv + bias + skip`
  // with nothing after it, as `FuseConvResidualLinear` builds it. Each comes
  // with an f16 skip (an f16 import, widened in the body) and an f32 one (an
  // f32 import, `_wide`, added as is) -- the epilogue's operand type is part
  // of what the DAG compares -- and plain and demoted spellings of the conv.

  transform.named_sequence @match_dynamic_conv2d_residual(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %skip: tensor<1x?x?x?xf16>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %skip
                : tensor<1x?x?x?xf32>, tensor<?xf32>, tensor<1x?x?x?xf16>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %residual: f16, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %wide = arith.extf %residual : f16 to f32
            %summed = arith.addf %biased, %wide : f32
            linalg.yield %summed : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_residual_demoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %skip: tensor<1x?x?x?xf16>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %skip
                : tensor<1x?x?x?xf32>, tensor<?xf32>, tensor<1x?x?x?xf16>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %residual: f16, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %wide = arith.extf %residual : f16 to f32
            %summed = arith.addf %biased, %wide : f32
            linalg.yield %summed : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_residual_wide(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %skip: tensor<1x?x?x?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %skip
                : tensor<1x?x?x?xf32>, tensor<?xf32>, tensor<1x?x?x?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %residual: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %summed = arith.addf %biased, %residual : f32
            linalg.yield %summed : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_residual_demoted_wide(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %skip: tensor<1x?x?x?xf32>,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted, strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %epilogue = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %skip
                : tensor<1x?x?x?xf32>, tensor<?xf32>, tensor<1x?x?x?xf32>)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb2(%raw: f32, %channel_bias: f32, %residual: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %summed = arith.addf %biased, %residual : f32
            linalg.yield %summed : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_relu6(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // `rocket.f16_demoted` is on the payload convolution --
        // RocketDemoteConvInputsPass marks every convolution it narrows --
        // and `cast_compatible_dag_from_root` compares whole attribute
        // dictionaries, so leaving it out of the template makes every
        // convolution decline.
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted,
             strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The 3x3 twin. Spelled separately for the same reason every other conv
  // matcher here is: 2x2 and non-square filters route through different
  // ConvPlan partitions and must never be claimed by widening a bound. The
  // Cin ceiling is @match_dynamic_conv2d_3x3's own 1152, not the 1x1 3584.
  transform.named_sequence @match_dynamic_conv2d_3x3_relu6(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // `rocket.f16_demoted` is on the payload convolution --
        // RocketDemoteConvInputsPass marks every convolution it narrows --
        // and `cast_compatible_dag_from_root` compares whole attribute
        // dictionaries, so leaving it out of the template makes every
        // convolution decline.
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted,
             strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // Depthwise ReLU6, stride 1. Roots at the clamp and claims the depthwise
  // convolution with it. stride 1
  //
  // The canonical form differs from the dense one in exactly one place: the
  // bias map is `(d1)`, not `(d3)`. The channels-last conversion leaves a
  // depthwise convolution in NCHW and puts the layout change on its *result*,
  // so the clamp `rocket-fuse-conv-relu6` moves in front of that transpose is
  // NCHW too, and the channel is dimension 1.
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_relu6(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted,
             strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // Depthwise ReLU6, stride 2. Roots at the clamp and claims the depthwise
  // convolution with it. stride 2
  //
  // The canonical form differs from the dense one in exactly one place: the
  // bias map is `(d1)`, not `(d3)`. The channels-last conversion leaves a
  // depthwise convolution in NCHW and puts the layout change on its *result*,
  // so the clamp `rocket-fuse-conv-relu6` moves in front of that transpose is
  // NCHW too, and the channel is dimension 1.
  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_relu6_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>, rocket.f16_demoted,
             strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  //===--------------------------------------------------------------------===//
  // Undemoted twins of the four ReLU6 matchers above.
  //
  // `rocket.f16_demoted` is added by `RocketDemoteConvInputsPass` only to the
  // convolutions it actually *narrowed*, so a model imported at f32 carries it
  // and one imported already f16 does not. Since `cast_compatible_dag_from_root`
  // compares whole attribute dictionaries, a single spelling silently covers
  // only half the models -- the same reason the padded matchers above already
  // come in pairs.
  //
  // These four are what let an already-f16 import fuse ReLU6 at all, and they
  // are only reachable because `rocket-fuse-conv-relu6` walks through the
  // narrowing generic such an import puts between the convolution and its
  // clamp. Fixing either half alone changes nothing: without the pass the
  // canonical form is never produced for these to match, and without these
  // the pass produces a form no matcher claims. Both halves landed together.
  //===--------------------------------------------------------------------===//

  transform.named_sequence @match_dynamic_conv2d_relu6_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // The marker is deliberately absent from this template: it is added
        // only to convolutions RocketDemoteConvInputsPass narrowed, and an
        // already-f16 import narrowed nothing. See the header above.
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>,
             strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_relu6_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // The marker is deliberately absent from this template: it is added
        // only to convolutions RocketDemoteConvInputsPass narrowed, and an
        // already-f16 import narrowed nothing. See the header above.
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>,
             strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // Pad-1 twins of the dense 3x3 ReLU6 matchers, stride 1 and 2, demoted and
  // undemoted: the model's `tensor.pad` (rank-5 channels-last, then the
  // collapse) in front of the convolution, which `rocket-fold-conv-pad`
  // marks `rocket.pad_top`/`rocket.pad_left`. `%input` binds the pad's
  // source, so the CNA pads. Before these existed a ReLU6 dense convolution
  // kept its pad on the CPU -- and the stride-2 ones (MobileNetV2's stem) had
  // no ReLU6 matcher at all, so the clamp ran on the CPU too.

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu6(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // `rocket.f16_demoted` is on the payload convolution --
        // RocketDemoteConvInputsPass marks every convolution it narrows --
        // and `cast_compatible_dag_from_root` compares whole attribute
        // dictionaries, so leaving it out of the template makes every
        // convolution decline.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, rocket.f16_demoted,
             strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu6_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // `rocket.f16_demoted` is on the payload convolution --
        // RocketDemoteConvInputsPass marks every convolution it narrows --
        // and `cast_compatible_dag_from_root` compares whole attribute
        // dictionaries, so leaving it out of the template makes every
        // convolution decline.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, rocket.f16_demoted,
             strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu6_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // The marker is deliberately absent from this template: it is added
        // only to convolutions RocketDemoteConvInputsPass narrowed, and an
        // already-f16 import narrowed nothing. See the header above.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<1> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_relu6_s2_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x1x?x?x?xf16>, %weights: tensor<?x?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        // The marker is deliberately absent from this template: it is added
        // only to convolutions RocketDemoteConvInputsPass narrowed, and an
        // already-f16 import narrowed nothing. See the header above.
        %padded = tensor.pad %input low[0, 0, 1, 1, 0] high[0, 0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index, %i4: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x1x?x?x?xf16> to tensor<1x1x?x?x?xf16>
        %collapsed = tensor.collapse_shape %padded [[0], [1, 2], [3], [4]]
            : tensor<1x1x?x?x?xf16> into tensor<1x?x?x?xf16>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<2> : vector<2xi64>}
            ins(%collapsed, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_relu6_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>,
             strides = dense<1> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_relu6_s2_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>,
             strides = dense<2> : vector<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // Pad-1 twins of the four depthwise ReLU6 matchers above: the same DAG with
  // the model's `tensor.pad` in front of the convolution, which
  // `rocket-fold-conv-pad` has moved there (from above the NCHW transpose) and
  // recorded as `rocket.pad_top`/`rocket.pad_left`. `%input` binds the pad's
  // source, so the CNA pads and the CPU copy is gone. Pad 1, 3x3 and stride
  // 1/2 are pinned three ways: the attributes, the template's pad amounts, and
  // the pass, which marks a ReLU6 depthwise convolution only in this form.

  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_pad1_relu6(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1] high[0, 0, 1, 1] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x?x?x?xf16> to tensor<1x?x?x?xf16>
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, rocket.f16_demoted,
             strides = dense<1> : vector<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1] high[0, 0, 1, 1] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x?x?x?xf16> to tensor<1x?x?x?xf16>
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, rocket.f16_demoted,
             strides = dense<2> : vector<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_pad1_relu6_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1] high[0, 0, 1, 1] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x?x?x?xf16> to tensor<1x?x?x?xf16>
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<1> : vector<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2_undemoted(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nchw_chw"] : !transform.any_op
    transform.rocket.match.admitted %conv : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = f16, rhs_type = f16, output_type = f32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xf16>, %weights: tensor<?x?x?xf16>,
           %acc_init: tensor<1x?x?x?xf32>, %bias: tensor<?xf32>,
           %low: f32, %high: f32,
           %out_init: tensor<1x?x?x?xf32>):
        %padded = tensor.pad %input low[0, 0, 1, 1] high[0, 0, 1, 1] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %zero = arith.constant 0.000000e+00 : f16
            tensor.yield %zero : f16
        } : tensor<1x?x?x?xf16> to tensor<1x?x?x?xf16>
        %accumulator = linalg.depthwise_conv_2d_nchw_chw
            {dilations = dense<1> : vector<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64,
             strides = dense<2> : vector<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xf16>, tensor<?x?x?xf16>)
            outs(%acc_init : tensor<1x?x?x?xf32>) -> tensor<1x?x?x?xf32>
        %activated = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d1)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %low, %high
                : tensor<1x?x?x?xf32>, tensor<?xf32>, f32, f32)
            outs(%out_init : tensor<1x?x?x?xf32>) {
          ^bb1(%raw: f32, %channel_bias: f32, %lo: f32, %hi: f32, %unused: f32):
            %biased = arith.addf %raw, %channel_bias : f32
            %low_clamped = arith.maximumf %biased, %lo : f32
            %clamped = arith.minimumf %low_clamped, %hi : f32
            linalg.yield %clamped : f32
        } -> tensor<1x?x?x?xf32>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }


  transform.named_sequence @match_dynamic_conv2d_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // @match_dynamic_conv2d_int8_requant with GELU between the scale and the
  // rounding: `rocket-fuse-qdq-conv`'s form of a QDQ FFN up
  // (emitGeluRequantTail). A 1x1 only; the runtime further admits it on
  // input height 1, which is what that pass writes.
  transform.named_sequence @match_dynamic_conv2d_int8_requant_gelu(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %unit: f32, %sqrt2: f32, %one: f32, %half: f32,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %unit, %sqrt2, %one, %half,
                %output_scale, %output_zero_point, %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, f32, f32, f32,
                  f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %unit_scale: f32,
               %root_two: f32, %unity: f32, %one_half: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %x = arith.mulf %channel_scaled, %unit_scale : f32
            %t = arith.divf %x, %root_two : f32
            %e = math.erf %t : f32
            %p = arith.addf %e, %unity : f32
            %m = arith.mulf %x, %p : f32
            %g = arith.mulf %m, %one_half : f32
            %scaled = arith.divf %g, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The stride-2 twin of @match_dynamic_conv2d_int8_requant.
  transform.named_sequence @match_dynamic_conv2d_int8_requant_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  transform.named_sequence @match_dynamic_conv2d_3x3_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The stride-2 twin of @match_dynamic_conv2d_3x3_int8_requant.
  transform.named_sequence @match_dynamic_conv2d_3x3_int8_requant_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The 3x3 requantized matcher with the `tensor.pad` in front of the
  // convolution claimed too, once `rocket-fold-conv-pad` has marked the pair.
  // The template pins the fill to -128 (the region constant) and the amount
  // to 1 (the pad and the `rocket.pad_*` attributes), which is exactly what
  // #rocket_dynamic_int8_requant_pad1_target bakes.
  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %fill = arith.constant -128 : i8
            tensor.yield %fill : i8
        } : tensor<1x?x?x?xi8> to tensor<1x?x?x?xi8>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<1> : tensor<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The stride-2 twin of @match_dynamic_conv2d_3x3_pad1_int8_requant.
  transform.named_sequence @match_dynamic_conv2d_3x3_pad1_int8_requant_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %fill = arith.constant -128 : i8
            tensor.yield %fill : i8
        } : tensor<1x?x?x?xi8> to tensor<1x?x?x?xi8>
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : tensor<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The 7x7 twin of @match_dynamic_conv2d_3x3_int8_requant_s2: ResNet's stride-2 image stem. Admission
  // (`conv_ceilings`, kernel 7) keeps it to the dense path, `Cin` <= 4.
  transform.named_sequence @match_dynamic_conv2d_7x7_int8_requant_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.conv_2d_nhwc_hwcf"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [7, 7] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.conv_2d_nhwc_hwcf
            {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The depthwise twin of @match_dynamic_conv2d_int8_requant. Same epilogue,
  // same canonical form, a different convolution op and a rank-3 filter.
  //
  // `Cout` carries no lower bound here, unlike the dense requantized
  // matchers. That bound exists because dense `Cout` 24 is wrong on hardware;
  // a depthwise convolution's `Cout` is its `Cin`, and
  // `conv_depthwise_requant_hw.rs` measures 48 exact, which is the narrowest
  // MobileNetV2 asks for. The upper bound is the depthwise coefficient
  // model's own 1344, shared with the accumulator depthwise matchers.
  transform.named_sequence @match_dynamic_depthwise_conv2d_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.depthwise_conv_2d_nhwc_hwc
            {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // 3x3 counterpart, spelled out as its own matcher rather than widening the
  // kernel check to 1..=3, matching how every other kernel variant in this
  // file is written -- 2x2 and non-square combinations route through
  // different ConvPlan partitions and must never be claimed by accident.
  //
  // This is the one that matters for a real model: every depthwise
  // convolution in MobileNetV2 is 3x3. Writing only the 1x1 variant first was
  // a silent no-op -- the matcher declined every convolution in the model and
  // the accumulator matchers picked them up again, which looks exactly like
  // the matcher not existing.
  //
  // `Cout` carries no lower bound here, unlike the dense requantized
  // matchers. That bound exists because dense `Cout` 24 is wrong on hardware;
  // a depthwise convolution's `Cout` is its `Cin`, and
  // `conv_depthwise_requant_hw.rs` measures 48 exact, which is the narrowest
  // MobileNetV2 asks for. The upper bound is the depthwise coefficient
  // model's own 1344, shared with the accumulator depthwise matchers.
  transform.named_sequence @match_dynamic_depthwise_conv2d_3x3_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.depthwise_conv_2d_nhwc_hwc
            {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // 7x7 counterpart: ConvNeXt's eighteen depthwise convolutions, stride 1,
  // their pad 3 left as a CPU `tensor.pad` filled with the input zero point.
  // Only the requantized form: `depthwise_7x7_int8_probe_hw` measures it
  // bit-exact at all four ConvNeXt stages (62x62x96 .. 13x13x768), while an
  // accumulator 7x7 depthwise writes only 16 output pixels per task
  // whenever the DPU output is wider than int8, so there is no accumulator
  // twin. Admission bounds it at 768 channels.
  transform.named_sequence @match_dynamic_depthwise_conv2d_7x7_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [7, 7] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.depthwise_conv_2d_nhwc_hwc
            {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The 7x7 matcher with the pad claimed too, once `rocket-fold-conv-pad`
  // has marked the convolution `rocket.pad_* = 3`. The pad is not in the DAG
  // template: its fill is a different zero point at every ConvNeXt layer,
  // and a template can only pin a region's constant, not bind it. So the
  // template claims the convolution and epilogue exactly as the unpadded
  // matcher does (the marks are compared as attributes), this checks the
  // input is the pad, and the action swaps the pad's source in for it and
  // appends its fill.
  transform.named_sequence @match_dynamic_depthwise_conv2d_7x7_pad3_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [7, 7] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>
    // The input is the marked `tensor.pad` itself; the action reads its
    // source and fill.
    %pad = transform.get_producer_of_operand %conv[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %pad ["tensor.pad"] : !transform.any_op


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %accumulator = linalg.depthwise_conv_2d_nhwc_hwc
            {dilations = dense<1> : tensor<2xi64>, rocket.pad_left = 3 : i64, rocket.pad_top = 3 : i64, strides = dense<1> : tensor<2xi64>}
            ins(%input, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }
  // The 3x3 requantized depthwise matcher with the `tensor.pad` in front of
  // the convolution claimed too, once `rocket-fold-conv-pad` has marked the
  // pair: the depthwise twin of @match_dynamic_conv2d_3x3_pad1_int8_requant.
  // The template pins the fill to -128 (the region constant) and the amount
  // to 1 (the pad and the `rocket.pad_*` attributes), which is exactly what
  // #rocket_dynamic_depthwise_int8_requant_pad1_target bakes.
  transform.named_sequence @match_dynamic_depthwise_conv2d_3x3_pad1_int8_requant(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [1, 1] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %fill = arith.constant -128 : i8
            tensor.yield %fill : i8
        } : tensor<1x?x?x?xi8> to tensor<1x?x?x?xi8>
        %accumulator = linalg.depthwise_conv_2d_nhwc_hwc
            {dilations = dense<1> : tensor<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<1> : tensor<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The stride-2 twin of @match_dynamic_depthwise_conv2d_3x3_pad1_int8_requant.
  transform.named_sequence @match_dynamic_depthwise_conv2d_3x3_pad1_int8_requant_s2(
      %root: !transform.any_op {transform.readonly})
      -> (!transform.any_value, !transform.any_value) {
    transform.match.operation_name %root ["linalg.generic"] : !transform.any_op
    %conv = transform.get_producer_of_operand %root[0]
        : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %conv ["linalg.depthwise_conv_2d_nhwc_hwc"] : !transform.any_op
    transform.rocket.match.admitted %conv <{precision = "int8_requant"}> : !transform.any_op
    %batch, %out_img, %out_ch, %filter, %in_ch, %depth, %strides, %dilations =
        transform.iree.match.convolution %conv,
          lhs_type = i8, rhs_type = i8, output_type = i32
          : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch, [1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_img, [-1, -1] : !transform.param<i64>
    transform.iree.match.dims_equal %out_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %filter, [3, 3] : !transform.param<i64>
    transform.iree.match.dims_equal %in_ch, [] : !transform.param<i64>
    transform.iree.match.dims_equal %depth, [-1] : !transform.param<i64>
    transform.iree.match.dims_equal %strides, [2, 2] : !transform.param<i64>
    transform.iree.match.dims_equal %dilations, [1, 1] : !transform.param<i64>


    %ins, %outs = transform.iree.match.cast_compatible_dag_from_root %root {
      ^bb0(%input: tensor<1x?x?x?xi8>, %weights: tensor<?x?x?xi8>,
           %acc_init: tensor<1x?x?x?xi32>, %bias: tensor<?xi32>,
           %channel_scale: tensor<?xf32>,
           %output_scale: f32, %output_zero_point: i32,
           %int8_min: f32, %int8_max: f32,
           %out_init: tensor<1x?x?x?xi8>):
        %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
          ^bb2(%i0: index, %i1: index, %i2: index, %i3: index):
            %fill = arith.constant -128 : i8
            tensor.yield %fill : i8
        } : tensor<1x?x?x?xi8> to tensor<1x?x?x?xi8>
        %accumulator = linalg.depthwise_conv_2d_nhwc_hwc
            {dilations = dense<1> : tensor<2xi64>, rocket.pad_left = 1 : i64, rocket.pad_top = 1 : i64, strides = dense<2> : tensor<2xi64>}
            ins(%padded, %weights : tensor<1x?x?x?xi8>, tensor<?x?x?xi8>)
            outs(%acc_init : tensor<1x?x?x?xi32>) -> tensor<1x?x?x?xi32>
        %quantized = linalg.generic {
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d3)>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> ()>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
            ins(%accumulator, %bias, %channel_scale, %output_scale, %output_zero_point,
                %int8_min, %int8_max
                : tensor<1x?x?x?xi32>, tensor<?xi32>, tensor<?xf32>, f32, i32, f32, f32)
            outs(%out_init : tensor<1x?x?x?xi8>) {
          ^bb1(%raw: i32, %channel_bias: i32, %channel_mul: f32, %scale: f32, %zero_point: i32,
               %low: f32, %high: f32, %unused: i8):
            %biased = arith.addi %raw, %channel_bias : i32
            %real = arith.sitofp %biased : i32 to f32
            %channel_scaled = arith.mulf %real, %channel_mul : f32
            %scaled = arith.mulf %channel_scaled, %scale : f32
            %rounded = math.roundeven %scaled : f32
            %zero_point_f32 = arith.sitofp %zero_point : i32 to f32
            %offset = arith.addf %rounded, %zero_point_f32 : f32
            %low_clamped = arith.maximumf %offset, %low : f32
            %clamped = arith.minimumf %low_clamped, %high : f32
            %narrowed = arith.fptosi %clamped : f32 to i8
            linalg.yield %narrowed : i8
        } -> tensor<1x?x?x?xi8>
    } : (!transform.any_op) -> (!transform.any_value, !transform.any_value)
    transform.yield %ins, %outs : !transform.any_value, !transform.any_value
  }

  // The depthwise rewriter. Same shape as the dense one, importing the
  // depthwise executable and shim instead.
  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_int8_requant(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_int8_requant_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_int8_requant into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_int8_requant_pad1(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_int8_requant_pad1_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad1 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }
  // The pad-3 action: `%ins` from the matcher reads the padded tensor first;
  // the call wants the pad's source there and its fill last.
  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_int8_requant_pad3(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %padded, %weights, %acc_init, %bias, %channel_scale, %output_scale, %output_zero_point,
        %int8_min, %int8_max, %init = transform.split_handle %ins
        : (!transform.any_value) -> (!transform.any_value, !transform.any_value, !transform.any_value,
            !transform.any_value, !transform.any_value, !transform.any_value, !transform.any_value,
            !transform.any_value, !transform.any_value, !transform.any_value)
    %pad = transform.get_defining_op %padded : (!transform.any_value) -> !transform.any_op
    %source = transform.get_operand %pad[0] : (!transform.any_op) -> !transform.any_value
    %yield = transform.structured.match ops{["tensor.yield"]} in %pad : (!transform.any_op) -> !transform.any_op
    %fill = transform.get_operand %yield[0] : (!transform.any_op) -> !transform.any_value
    %call_ins = transform.merge_handles %source, %weights, %acc_init, %bias, %channel_scale,
        %output_scale, %output_zero_point, %int8_min, %int8_max, %init, %fill : !transform.any_value
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_int8_requant_pad3_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad3 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%call_ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }


  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_int8_requant_pad1_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_int8_requant_pad1_s2_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_int8_requant_pad1_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  // Shared by both requantized matchers. Unlike the other rewriters here it
  // takes the matched DAG's inputs and output rather than the root op: the
  // call replaces a two-op subgraph, so the values are what identify it.
  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_f16 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_relu(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_relu_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_relu into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_relu_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_relu_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_relu_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_relu(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_relu_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_relu into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_relu_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_relu_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_relu_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_bias(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_bias into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_bias_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_bias_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_bias(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_bias into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_bias_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_bias_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_residual_relu(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_residual_relu_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_residual_relu into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_residual(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_residual_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_residual into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_residual_wide(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_residual_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_residual_wide into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_relu6(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_relu6_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_relu6 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_relu6(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_relu6_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_relu6 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_pad1_relu6_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_pad1_relu6_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_pad1_relu6_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_relu6(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_relu6_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_relu6 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_pad1_relu6(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_pad1_relu6_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_pad1_relu6 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_relu6_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_relu6_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_relu6_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_pad1_relu6_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8_requant(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_requant_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8_requant into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8_requant_gelu(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_requant_gelu_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8_requant_gelu into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8_requant_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_requant_s2_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8_requant_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8_requant_pad1(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_requant_pad1_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8_requant_pad1 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8_requant_pad1_s2(
      %ins: !transform.any_value {transform.readonly},
      %out: !transform.any_value {transform.readonly}) {
    %root = transform.get_defining_op %out : (!transform.any_value) -> !transform.any_op
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_requant_pad1_s2_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8_requant_pad1_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_i32 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_conv2d_int8_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_int8_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_conv2d_int8_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_i32 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_int8(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_int8_executable into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_int8 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_i32 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @cast_and_call_dynamic_depthwise_conv2d_int8_s2(%root: !transform.any_op {transform.readonly}) {
    %ins = transform.get_operand %root[all] : (!transform.any_op) -> !transform.any_value
    %out = transform.get_result %root[all] : (!transform.any_op) -> !transform.any_value
    %module = transform.util.get_nearest_symbol_table %root : (!transform.any_op) -> !transform.any_op
    %topology_attr = transform.param.constant #hal.device.topology<links = [
        (@rocket_device -> @cpu_device = {transparent_access = true, unified_memory = true}),
        (@cpu_device -> @rocket_device = {transparent_access = true, unified_memory = true})
      ]> -> !transform.any_param
    transform.annotate %module "stream.topology" = %topology_attr : !transform.any_op, !transform.any_param
    %executable = transform.util.import_symbol @rocket_dynamic_depthwise_int8_executable_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %func = transform.util.import_symbol @call_rocket_dynamic_depthwise_conv2d_int8_s2 into %module if undefined : (!transform.any_op) -> !transform.any_op
    %zero_bias_global = transform.rocket.import_global @rocket_zero_bias_i32 into %module : (!transform.any_op) -> !transform.any_op
    transform.util.cast_and_call %func(%ins) -> %out after %root {
          transform.type_conversion.tensor.cast_shape_dynamic_dims
      } : (!transform.any_op, !transform.any_value, !transform.any_value, !transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @__transform_main(%module: !transform.any_op) {
    %funcs = transform.structured.match ops{["util.func"]} in %module : (!transform.any_op) -> !transform.any_op
    // A fused `iree_linalg_ext.attention` (what torch-mlir makes of ONNX
    // GroupQueryAttention, e.g. Qwen3) is split into ordinary linalg ops
    // here, before dispatch formation: the QK^T contraction, the mask, the
    // row max and exp2, the PV contraction and one normalisation of the
    // output. llvm-cpu's fused attention kernel is ~100x slower than its
    // arithmetic on the A76s -- 92% of Qwen3's NPU-arm CPU time at seq 128,
    // ~375 ms per layer for ~0.14 GFLOP, and 2121 ms per BLIP-sized layer in
    // the agent-docs/blip-attention-cpu-ops.md kernel A/B. These are IREE's
    // own passes, the decomposition its codegen applies inside that kernel,
    // so the arithmetic is unchanged; the online form already divides on the
    // [.., M, D] output, so the softmax rewrite below has nothing to do.
    %online_funcs = transform.apply_registered_pass
        "iree-linalg-ext-convert-attention-to-online-attention" to %funcs
      : (!transform.any_op) -> !transform.any_op
    %decomposed_funcs = transform.apply_registered_pass
        "iree-linalg-ext-decompose-attention" to %online_funcs
      : (!transform.any_op) -> !transform.any_op
    // An attention softmax feeding its AV batch_matmul has its per-row
    // divide moved onto the matmul's [.., M, D] output, when there are more
    // keys than head channels: (E / l) . V == (E . V) / l. A CPU-side
    // rewrite, not an offload: IREE no longer raises a `linalg.softmax`, and
    // the dispatch that computed `exp` twice and divided every probability
    // goes away. BLIP's vision layer drops 26.3 -> 22.9 ms on four A76s
    // (agent-docs/blip-attention-cpu-ops.md D1).
    //
    // First, because it matches the chain as the importer writes it: plain
    // linalg.generic ops around the unit batch dimension. The
    // `linalg-specialize-generic-ops` and unit-extent folds below turn the
    // same chain into linalg.elementwise / linalg.reduce with the reshapes
    // moved, which the pass does not read. It runs in the `--no-offload`
    // arm too, and `rocket-unbatch-matmul` later splits the rewritten matmul
    // like any other.
    %deferred_funcs = transform.apply_registered_pass
        "rocket-defer-softmax-normalization" to %decomposed_funcs
      : (!transform.any_op) -> !transform.any_op
    // An ONNX int8 model (ORT quantize_dynamic -> onnx.ConvInteger, expanded
    // by RocketExpandOnnxConvIntegerPass) arrives as *quantized* linalg
    // convs -- linalg.conv_2d_nchw_fchw_q and
    // linalg.depthwise_conv_2d_nhwc_hwc_q -- carrying scalar i32 zero-point
    // operands. Those two passes turn them into the ordinary named convs
    // every matcher below already understands, and must run before the
    // channels-last pass: on a quantized conv that pass generalizes to
    // linalg.generic, which cannot hold a scalar operand, and the compile
    // dies on a verifier error rather than merely failing to offload. See
    // RocketTransposeQuantizedConvPass.cpp for the full account.
    //
    // What comes out is an i8 x i8 -> i32 convolution plus a separate
    // zero-point correction (conv_q(x, w, xz, 0) == conv(x, w) - xz*sum(w),
    // an exact i32 identity), which is the form the int8 matchers below
    // claim. A fp32 model is unaffected: neither pass matches anything.
    %nhwc_quantized_funcs = transform.apply_registered_pass
        "rocket-transpose-quantized-conv-to-nhwc" to %deferred_funcs
      : (!transform.any_op) -> !transform.any_op
    %dequantized_funcs = transform.apply_registered_pass
        "iree-global-opt-quantized-conv-to-conv" to %nhwc_quantized_funcs
      : (!transform.any_op) -> !transform.any_op

    // ONNX commonly imports Conv as NCHW/FCHW, while Rocket's logical
    // convolution ABI and the matchers above use NHWC/HWCF. Normalize
    // before attempting any Rocket specialization: the first pass does the
    // conversion but leaves the op generalized to linalg.generic, so the
    // second re-specializes it back to the named op the matchers look for.
    // A grouped convolution (ResNeXt) has no channels-last conversion and no
    // matcher; as the dense convolution with a block-diagonal filter it gets
    // both, at G x the multiply-adds. Before the channels-last conversion so
    // it is converted like any dense convolution. `offload` is flipped to
    // false in `rocket-compiler --no-offload`'s spec: a CPU baseline must keep
    // the true grouped convolution, not pay G x for it.
    %ungrouped_funcs = transform.apply_registered_pass
        "rocket-block-diagonal-grouped-conv" with options = {"offload" = true} to %dequantized_funcs
      : (!transform.any_op) -> !transform.any_op
    %channels_last_funcs = transform.apply_registered_pass
        "iree-preprocessing-convert-conv-to-channels-last" to %ungrouped_funcs
      : (!transform.any_op) -> !transform.any_op
    %specialized_funcs = transform.apply_registered_pass
        "linalg-specialize-generic-ops" to %channels_last_funcs
      : (!transform.any_op) -> !transform.any_op

    // A linear layer over an image-shaped activation -- ConvNeXt's MLP, an
    // ONNX `MatMul` of `[1,H,W,C]` by `[C,4C]` -- imports as a
    // `linalg.batch_matmul` over batch H whose right operand is the weight
    // broadcast H times. Every batch element multiplies by the same matrix,
    // so `rocket-fold-broadcast-batch-matmul` stacks the batches into the
    // rows of one `[H*W,C] x [C,4C]` `linalg.matmul` that
    // @match_rocket_matmul claims. A static export never shows the batched
    // form, because onnxruntime fuses MatMul+Add into Reshape/Gemm/Reshape
    // when every extent is known. A dynamic-H/W export keeps it, and
    // ConvNeXt-Tiny then left all 36 MLP matmuls on the CPU. Runs before the
    // unit-batch fold below, which would otherwise generalize these too.
    %folded_batch_funcs = transform.apply_registered_pass
        "rocket-fold-broadcast-batch-matmul" to %specialized_funcs
      : (!transform.any_op) -> !transform.any_op

    // A transformer's projections import as `linalg.batch_matmul` with a
    // unit batch -- ONNX MatMul over a `[1, tokens, features]` activation --
    // and @match_rocket_matmul only sees `linalg.matmul`. Nothing upstream
    // drops that batch on a *named* contraction (`linalg-fold-unit-extent-dims`
    // and IREE's dispatch-creation variant both leave it alone), so:
    // generalize just the batch matmuls, fold their unit dims through
    // reshapes, and re-specialize, which turns `1x197x768 x 1x768x768` into a
    // `197x768 x 768x768` `linalg.matmul` wrapped in collapse/expand shapes.
    // Convolutions are already named ops again by this point, so the fold
    // patterns do not touch their unit batch.
    //
    // The fold is scoped to functions that actually contain a batch matmul,
    // by walking out from the generalized contractions rather than over
    // every function. It is not a free rewrite for its neighbours: the
    // patterns also reach elementwise generics, and collapsing one of those
    // puts a `tensor.collapse_shape` between a convolution and its epilogue.
    // `@match_dynamic_conv2d_int8_requant` is a DAG match rooted at that
    // epilogue, so a reshape in between makes it decline -- measured, not
    // predicted: with the fold applied to every function the requantized
    // matcher claims nothing, and `rocket_int8_requant_match.mlir` fails.
    // Scoping it keeps ViT's collapse and leaves a quantized convolution
    // graph, which has no batch matmul at all, exactly as it was.
    transform.foreach %folded_batch_funcs : !transform.any_op {
      ^bb0(%func: !transform.any_op):
        %batch_matmuls = transform.structured.match ops{["linalg.batch_matmul"]}
            in %func : (!transform.any_op) -> !transform.any_op
        %generalized_batch_matmuls = transform.structured.generalize %batch_matmuls
          : (!transform.any_op) -> !transform.any_op
        // Empty when this function has no batch matmul, which is what scopes
        // the fold: `apply_patterns` over an empty handle rewrites nothing.
        // `deduplicate` keeps a function with several batch matmuls -- every
        // transformer block has one -- from being rewritten once per match.
        %owning_funcs = transform.get_parent_op %generalized_batch_matmuls
            <{deduplicate, op_name = "util.func"}>
          : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %owning_funcs {
          transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes
        } : !transform.any_op
    }
    %canonical_funcs = transform.apply_registered_pass
        "linalg-specialize-generic-ops" to %folded_batch_funcs
      : (!transform.any_op) -> !transform.any_op
    // A GEMV is a matmul with one extent pinned to 1, and everything below
    // this point already handles a matmul with a unit extent -- the demotion
    // right after, @match_rocket_matmul (whose admission envelope starts at 1),
    // @call_rocket_matmul and #rocket_matmul_target. So raise
    // linalg.matvec/vecmat into linalg.matmul rather than teaching each of
    // those about two more ops: the vector operand and the accumulator each
    // gain a unit dimension via tensor.expand_shape, and a collapse_shape
    // puts the result back to rank one. Both are pure metadata.
    //
    // This is the same move the batch-matmul fold above makes, run backwards:
    // there a degenerate dimension is removed so the matmul matcher can see
    // what is really there, here one is added for the same reason.
    //
    // linalg.dot is deliberately untouched -- see the pass -- because it
    // reduces to a scalar, and a dispatch plus a weight pack plus an output
    // compaction to produce one number is not a trade worth making.
    // Collapses an ONNX QLinearConv's five-op requantization epilogue into the
    // single generic @match_dynamic_conv2d_int8_requant is written against,
    // so the requantized path is reachable from a real model rather than only
    // from a hand-written canonical form. Has to run after
    // `iree-global-opt-quantized-conv-to-conv` (which is what produces the
    // chain) and after the channels-last conversion (it matches
    // `linalg.conv_2d_nhwc_hwcf`, and an NCHW convolution is not that op), and
    // before the match loops that claim convolutions.
    // An ONNX QDQ convolution -- Q(conv(DQ(x), DQ(w)) + DQ(b)), what ORT's
    // `quantize_static` writes by default -- straight into the same canonical
    // form, with per-tensor scales. Same position and the same constraints:
    // after the channels-last conversion, before the match loops. The two
    // passes never see the same convolution: this one matches an f32
    // convolution between affine quantization ops, the next an i32 one.
    %qdq_fused_funcs = transform.apply_registered_pass
        "rocket-fuse-qdq-conv" to %canonical_funcs
      : (!transform.any_op) -> !transform.any_op
    // What `rocket-fuse-qdq-conv` leaves of a QDQ model's weights -- a
    // Gemm/MatMul's `DQ(w)` and a per-channel convolution's -- folded into
    // the f32 constants they compute. IREE's const-expr hoisting refuses
    // them, since widening i8 grows them past its 1 MiB size-increase
    // threshold, so each would be dequantized on the CPU and re-packed by
    // the driver on every call. Only a dequantization whose every use is a
    // weight operand is folded. After the QDQ convolution rewrite, which
    // reads the weights it claims as codes. Offload-only, like the grouped
    // rewrite: in `--no-offload` every weight stays on the CPU, which reads
    // the i8 codes with the dequantization fused faster than it reads the
    // f32 constant (per-channel ResNet50: 1512 vs 2034 ms).
    %dequant_folded_funcs = transform.apply_registered_pass
        "rocket-fold-constant-dequant" with options = {"offload" = true} to %qdq_fused_funcs
      : (!transform.any_op) -> !transform.any_op
    %requant_fused_funcs = transform.apply_registered_pass
        "rocket-fuse-int8-requant-epilogue" to %dequant_folded_funcs
      : (!transform.any_op) -> !transform.any_op
    // A quantized residual tail, Q(relu(DQ(a) + DQ(b))), into the canonical
    // signed NHWC form @match_elementwise_add_int8_relu claims. After the
    // requant fusion, whose conv outputs are this pattern's operands. Also
    // ONNX Runtime's QDQ spelling: signed codes, and the ReLU folded into a
    // QuantizeLinear whose zero point is quant_min.
    %residual_funcs = transform.apply_registered_pass
        "rocket-fuse-int8-residual-add" to %requant_fused_funcs
      : (!transform.any_op) -> !transform.any_op
    // The max pool between a DequantizeLinear and a QuantizeLinear that share
    // their parameters (and signedness: `ui8` or ORT QDQ's signed codes),
    // into an int8 NHWC max pool on the codes, which
    // @match_pooling_nhwc_max_s2_i8 claims. Exact.
    %max_pool_funcs = transform.apply_registered_pass
        "rocket-fuse-int8-max-pool" to %residual_funcs
      : (!transform.any_op) -> !transform.any_op
    // A global average pool between a DequantizeLinear and a QuantizeLinear,
    // the step before a ResNet or MobileNet classifier, as an integer sum of
    // the codes and one requantization: left on the CPU, where it is a few
    // tens of microseconds, instead of an fp16 NPU pool between a CPU i8 ->
    // f16 conversion of the whole cube and a CPU quantization.
    %avg_pool_funcs = transform.apply_registered_pass
        "rocket-fuse-int8-global-avg-pool" to %max_pool_funcs
      : (!transform.any_op) -> !transform.any_op
    // A rank-3 convolution (`Conv1d`: Whisper's stem, wav2vec2's feature
    // extractor) as a 2-D one of unit height, so the planner and the
    // matchers see it at all (ISSUES.md P12). A K-wide kernel is squared --
    // zero rows above and below the taps, the input padded to K rows, which
    // is exact -- only when the planner and the admission envelope accept
    // the squared problem; otherwise it stays 1xK and is recorded with its
    // reason. A 1xK window at stride K comes out in the form the patchify
    // rewrite below takes. After the unit-extent fold above, which would
    // otherwise reach the new pads. Stands down under `rocket.no_npu`.
    %conv1d_funcs = transform.apply_registered_pass
        "rocket-expand-conv1d-to-conv2d" to %avg_pool_funcs
      : (!transform.any_op) -> !transform.any_op
    // A convolution whose stride equals its kernel -- a patch embedding
    // (ViT/BLIP 16x16 s16) or ConvNeXt's 4x4 s4 stem and 2x2 s2
    // downsamples -- is a space-to-depth transpose and a matmul, which the
    // matmul path below claims; the planner refuses every one of them as a
    // convolution (kernel above 11, or an even kernel at stride > 1). Before
    // the record/demote/plan trio, so the matmul is planned like any other.
    %patchified_funcs = transform.apply_registered_pass
        "rocket-patchify-conv-to-matmul" to %conv1d_funcs
      : (!transform.any_op) -> !transform.any_op
    // The fp16 7x7 stride-2 image stem at `Cin` <= 4 runs slowly on the
    // CNA's dense image path (~4 ms vs ~2 ms on the CPU); folded 2x2 into
    // channels it is a 4x4 stride-1 convolution over 4x the channels, which
    // @match_dynamic_conv2d_4x4(_relu) claims (1.5 ms). Float only -- the
    // int8 stem has its own requantized path -- and before record/demote/
    // plan, like the patchify rewrite above.
    %stem_funcs = transform.apply_registered_pass
        "rocket-space-to-depth-stem" to %patchified_funcs
      : (!transform.any_op) -> !transform.any_op
    %gemv_funcs = transform.apply_registered_pass
        "rocket-expand-gemv-to-matmul" to %stem_funcs
      : (!transform.any_op) -> !transform.any_op

    // Splits a static-batch `linalg.batch_matmul` into one `linalg.matmul`
    // per batch element, so the existing matmul path claims them -- ViT's
    // attention core, twenty-four dispatch sites on a twelve-layer model
    // that otherwise never reach the planner at all (ISSUES.md C15).
    //
    // **Off by default**, and enabled by `rocket-compiler --batch-matmul`,
    // which uncomments the three lines below *and* repoints
    // `rocket-record-conv-attrs` at the handle they produce. It multiplies
    // dispatch count by the batch -- twenty-four sites become two hundred
    // and eighty-eight on ViT-B/16 -- against a per-dispatch cost that
    // ISSUES.md P8 measured as flat and that the ViT profile puts at 1.6 ms
    // of `record` alone. Turn it on, measure against `--no-offload`, and let
    // the number decide; the same contract `--elementwise` has.
//@ROCKET_BATCH_MATMUL@    %unbatched_funcs = transform.apply_registered_pass
//@ROCKET_BATCH_MATMUL@        "rocket-unbatch-matmul" to %gemv_funcs
//@ROCKET_BATCH_MATMUL@      : (!transform.any_op) -> !transform.any_op

    // Rocket's ABI is f16-in/f32-accumulate (see call_rocket_dynamic_conv2d
    // above), but models commonly arrive as plain f32 (e.g. ONNX/torch
    // import, no fp16 casting anywhere). Demote the conv and matmul operands
    // to f16, leaving the accumulator at f32, so @match_dynamic_conv2d's
    // f16/f16/f32 typing requirement matches these too. An op already
    // authored in f16 is left alone: the pass only rewrites all-f32 operand
    // sets.
    //
    // This is the plugin's own pass, not upstream's
    // "iree-global-opt-demote-contraction-inputs" that it used to call:
    // that one rebuilds the named op through
    // linalg::getPrunedAttributeList, which erases `strides` and
    // `dilations`, silently turning every strided convolution into a
    // stride-1 one. See RocketDemoteConvInputsPass.cpp -- it handles exactly
    // the same convolution set, so that part is a behaviour-preserving swap
    // apart from keeping those two attributes. linalg.matmul was added to it
    // on 2026-09-04 and has no counterpart upstream.
    //
    // The record/verify pair around it is the tripwire for the above and
    // anything like it. Record stamps every named convolution and matmul
    // with its `strides`/`dilations`/`indexing_maps`/`cast` (as a
    // discardable attribute, which every getPrunedAttributeList rebuild
    // carries over); verify errors if any op's attributes no longer agree
    // with its record, or if an op has lost the record, and also -- where
    // the extents are static -- if a convolution's output extent disagrees
    // with its own input/filter/stride/dilation. The attribute check is
    // what keeps this live on a symbolic-shaped model (DYNAMIC_SHAPES.md
    // DS4); the arithmetic one is a second opinion. Runs while padding is
    // still explicit and nothing has been tiled, so the relation is exact
    // here. Never fires on a healthy compile. Verify also strips the record,
    // which must not reach the DAG matchers below (they compare whole
    // attribute dictionaries), so keep the pair adjacent to what it guards
    // rather than moving record earlier.
    %recorded_funcs = transform.apply_registered_pass
        "rocket-record-conv-attrs" to %gemv_funcs
      : (!transform.any_op) -> !transform.any_op
    %demoted_funcs = transform.apply_registered_pass
        "rocket-demote-conv-inputs-to-f16" to %recorded_funcs
      : (!transform.any_op) -> !transform.any_op
    %verified_funcs = transform.apply_registered_pass
        "rocket-verify-conv-shapes" to %demoted_funcs
      : (!transform.any_op) -> !transform.any_op

    // Asks the shared planner (rocket-core, through rocket-plan-ffi) what it
    // would do with every convolution and matmul, records the answers on
    // the function as `rocket.plan_decisions` with a remark per refusal,
    // and tags each *refused* op `rocket.plan_refused`. Every shape-admitting
    // matcher below carries `transform.rocket.match.admitted %root`, which
    // declines a tagged op; the DAG matchers decline it by attribute-
    // dictionary inequality, so they need no line. Admission is thus the
    // matcher's own bounds AND the planner's acceptance -- the planner can
    // only narrow (COMPILER_ROADMAP.md section 2). It has to run here,
    // before the first claiming loop, to see every candidate, and it leaves
    // nothing on an accepted or deferred op.
    %planned_funcs = transform.apply_registered_pass
        "rocket-plan-candidates" to %verified_funcs
      : (!transform.any_op) -> !transform.any_op

    // Puts an fp16 convolution and the ReLU6 after it into the two-op form
    // @match_dynamic_conv2d_relu6 claims: bias lifted out of the init and
    // into the epilogue generic (which is where the hardware computes it,
    // on the BS plane), bounds as scalar operands, and the channels-last
    // reshape moved out of the way. Like the requantized path below, this
    // has to run before `rocket-annotate-original-placement` -- the
    // `rocket.origin` tags that pass adds would make every convolution fail
    // the DAG match, which compares whole attribute dictionaries.
    %activated_funcs = transform.apply_registered_pass
        "rocket-fuse-conv-relu6" to %planned_funcs
      : (!transform.any_op) -> !transform.any_op

    // Tags every conv-family linalg op with rocket.origin/rocket.origin_kind
    // right before the match/rewrite loop below claims (and erases) some of
    // them -- see RocketAnnotateOriginalPlacementPass.cpp. A
    // --compile-to=preprocessing dump then shows exactly which conv-shaped
    // ops fell through to CPU: matched ops lose the tag along with the rest
    // of the op they were erased from.
    // Requantized int8 runs as its own pass over each function, ahead of
    // everything else, because it is the only matcher here that claims more
    // than the convolution op itself. Its root is the requantization generic,
    // which `foreach_match`'s walk reaches *after* the convolution -- so
    // sharing one loop with the int8_accumulator matchers would let those
    // claim the convolution first and leave the epilogue behind, whatever
    // order they are listed in. Rewriting the whole subgraph first leaves
    // nothing for them to match.
    //
    // It also has to run before `rocket-annotate-original-placement`, not
    // after like every other matcher: `transform.iree.match.cast_compatible_dag_from_root`
    // compares whole attribute dictionaries, so the `rocket.origin` tags that
    // pass adds would make every convolution fail to match the DAG template.
    // Nothing is lost by claiming these first -- an op the loop rewrites is
    // erased, which is exactly what that annotation's readers already expect
    // of a claimed convolution.
    // Records, on any convolution whose input is a symmetric, zero-filled,
    // spatial-only `tensor.pad`, what that pad was -- so the matchers below
    // can claim the pair and let the CNA do the padding.
    //
    // **This must be the last pass before the match loop.** It sinks the pad's
    // fill constant into the pad's region, because a region yielding a value
    // defined outside itself can never match a DAG template -- and *every*
    // greedy pattern driver hoists such a constant straight back out, since
    // `tensor.pad`'s region is not isolated-from-above. Running this before
    // `rocket-fuse-conv-relu6` undoes it: measured on ResNet50, 17 pads sunk
    // and 0 still sunk by the time the loop ran.
    //
    // Like the other subgraph-claiming matchers it also has to run before
    // `rocket-annotate-original-placement`, whose `rocket.origin` tags would
    // make every convolution fail the DAG match.
    %padded_funcs = transform.apply_registered_pass
        "rocket-fold-conv-pad" to %activated_funcs
      : (!transform.any_op) -> !transform.any_op

    %requantized_funcs = transform.foreach %padded_funcs : !transform.any_op -> !transform.any_op {
      ^bb0(%requant_func: !transform.any_op):
        %matched_func = transform.foreach_match in %requant_func
            // Fused epilogues first: they root at the epilogue generic, and a
            @match_dynamic_conv2d_residual_relu -> @cast_and_call_dynamic_conv2d_residual_relu,
            @match_dynamic_conv2d_residual_relu_demoted -> @cast_and_call_dynamic_conv2d_residual_relu,
            @match_dynamic_conv2d_residual -> @cast_and_call_dynamic_conv2d_residual,
            @match_dynamic_conv2d_residual_demoted -> @cast_and_call_dynamic_conv2d_residual,
            @match_dynamic_conv2d_residual_wide -> @cast_and_call_dynamic_conv2d_residual_wide,
            @match_dynamic_conv2d_residual_demoted_wide -> @cast_and_call_dynamic_conv2d_residual_wide,
            // conv-rooted matcher below would otherwise claim the convolution
            // and leave the generic on the CPU.
            @match_dynamic_conv2d_relu -> @cast_and_call_dynamic_conv2d_relu,
            @match_dynamic_conv2d_relu_demoted -> @cast_and_call_dynamic_conv2d_relu,
            @match_dynamic_conv2d_3x3_relu -> @cast_and_call_dynamic_conv2d_relu,
            @match_dynamic_conv2d_3x3_relu_demoted -> @cast_and_call_dynamic_conv2d_relu,
            @match_dynamic_conv2d_4x4_relu -> @cast_and_call_dynamic_conv2d_relu,
            @match_dynamic_conv2d_4x4_relu_demoted -> @cast_and_call_dynamic_conv2d_relu,
            @match_dynamic_conv2d_relu_s2 -> @cast_and_call_dynamic_conv2d_relu_s2,
            @match_dynamic_conv2d_relu_demoted_s2 -> @cast_and_call_dynamic_conv2d_relu_s2,
            @match_dynamic_conv2d_3x3_relu_s2 -> @cast_and_call_dynamic_conv2d_relu_s2,
            @match_dynamic_conv2d_3x3_relu_demoted_s2 -> @cast_and_call_dynamic_conv2d_relu_s2,
            @match_dynamic_conv2d_3x3_pad1_relu -> @cast_and_call_dynamic_conv2d_pad1_relu,
            @match_dynamic_conv2d_3x3_pad1_relu_demoted -> @cast_and_call_dynamic_conv2d_pad1_relu,
            @match_dynamic_conv2d_3x3_pad1_relu_s2 -> @cast_and_call_dynamic_conv2d_pad1_relu_s2,
            @match_dynamic_conv2d_3x3_pad1_relu_demoted_s2 -> @cast_and_call_dynamic_conv2d_pad1_relu_s2,
            @match_dynamic_conv2d_bias -> @cast_and_call_dynamic_conv2d_bias,
            @match_dynamic_conv2d_bias_demoted -> @cast_and_call_dynamic_conv2d_bias,
            @match_dynamic_conv2d_3x3_bias -> @cast_and_call_dynamic_conv2d_bias,
            @match_dynamic_conv2d_3x3_bias_demoted -> @cast_and_call_dynamic_conv2d_bias,
            @match_dynamic_conv2d_bias_s2 -> @cast_and_call_dynamic_conv2d_bias_s2,
            @match_dynamic_conv2d_bias_demoted_s2 -> @cast_and_call_dynamic_conv2d_bias_s2,
            @match_dynamic_conv2d_3x3_bias_s2 -> @cast_and_call_dynamic_conv2d_bias_s2,
            @match_dynamic_conv2d_3x3_bias_demoted_s2 -> @cast_and_call_dynamic_conv2d_bias_s2,
            @match_dynamic_conv2d_3x3_pad1_bias -> @cast_and_call_dynamic_conv2d_pad1_bias,
            @match_dynamic_conv2d_3x3_pad1_bias_demoted -> @cast_and_call_dynamic_conv2d_pad1_bias,
            @match_dynamic_conv2d_3x3_pad1_bias_s2 -> @cast_and_call_dynamic_conv2d_pad1_bias_s2,
            @match_dynamic_conv2d_3x3_pad1_bias_demoted_s2 -> @cast_and_call_dynamic_conv2d_pad1_bias_s2,
            @match_dynamic_conv2d_relu6 -> @cast_and_call_dynamic_conv2d_relu6,
            @match_dynamic_conv2d_relu6_undemoted -> @cast_and_call_dynamic_conv2d_relu6,
            @match_dynamic_conv2d_3x3_pad1_relu6 -> @cast_and_call_dynamic_conv2d_pad1_relu6,
            @match_dynamic_conv2d_3x3_pad1_relu6_undemoted -> @cast_and_call_dynamic_conv2d_pad1_relu6,
            @match_dynamic_conv2d_3x3_pad1_relu6_s2 -> @cast_and_call_dynamic_conv2d_pad1_relu6_s2,
            @match_dynamic_conv2d_3x3_pad1_relu6_s2_undemoted -> @cast_and_call_dynamic_conv2d_pad1_relu6_s2,
            @match_dynamic_conv2d_3x3_relu6 -> @cast_and_call_dynamic_conv2d_relu6,
            @match_dynamic_conv2d_3x3_relu6_undemoted -> @cast_and_call_dynamic_conv2d_relu6,
            // Pad-1 depthwise before the unpadded forms; a marked convolution
            // fails those anyway (attribute dictionary), so this is clarity.
            @match_dynamic_depthwise_conv2d_nchw_pad1_relu6 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_pad1_relu6,
            @match_dynamic_depthwise_conv2d_nchw_pad1_relu6_undemoted -> @cast_and_call_dynamic_depthwise_conv2d_nchw_pad1_relu6,
            @match_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2,
            @match_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2_undemoted -> @cast_and_call_dynamic_depthwise_conv2d_nchw_pad1_relu6_s2,
            @match_dynamic_depthwise_conv2d_nchw_relu6 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_relu6,
            @match_dynamic_depthwise_conv2d_nchw_relu6_undemoted -> @cast_and_call_dynamic_depthwise_conv2d_nchw_relu6,
            @match_dynamic_depthwise_conv2d_nchw_relu6_s2 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_relu6_s2,
            @match_dynamic_depthwise_conv2d_nchw_relu6_s2_undemoted -> @cast_and_call_dynamic_depthwise_conv2d_nchw_relu6_s2,
            @match_elementwise_add_int8_relu -> @cast_and_call_elementwise_add_int8_relu,
            @match_dynamic_conv2d_3x3_pad1_int8_requant -> @cast_and_call_dynamic_conv2d_int8_requant_pad1,
            @match_dynamic_conv2d_3x3_pad1_int8_requant_s2 -> @cast_and_call_dynamic_conv2d_int8_requant_pad1_s2,
            @match_dynamic_conv2d_int8_requant -> @cast_and_call_dynamic_conv2d_int8_requant,
            @match_dynamic_conv2d_int8_requant_gelu -> @cast_and_call_dynamic_conv2d_int8_requant_gelu,
            @match_dynamic_conv2d_3x3_int8_requant -> @cast_and_call_dynamic_conv2d_int8_requant,
            @match_dynamic_conv2d_int8_requant_s2 -> @cast_and_call_dynamic_conv2d_int8_requant_s2,
            @match_dynamic_conv2d_3x3_int8_requant_s2 -> @cast_and_call_dynamic_conv2d_int8_requant_s2,
            @match_dynamic_conv2d_7x7_int8_requant_s2 -> @cast_and_call_dynamic_conv2d_int8_requant_s2,
            @match_dynamic_depthwise_conv2d_3x3_pad1_int8_requant -> @cast_and_call_dynamic_depthwise_conv2d_int8_requant_pad1,
            @match_dynamic_depthwise_conv2d_3x3_pad1_int8_requant_s2 -> @cast_and_call_dynamic_depthwise_conv2d_int8_requant_pad1_s2,
            @match_dynamic_depthwise_conv2d_int8_requant -> @cast_and_call_dynamic_depthwise_conv2d_int8_requant,
            @match_dynamic_depthwise_conv2d_3x3_int8_requant -> @cast_and_call_dynamic_depthwise_conv2d_int8_requant,
            @match_dynamic_depthwise_conv2d_7x7_pad3_int8_requant -> @cast_and_call_dynamic_depthwise_conv2d_int8_requant_pad3,
            @match_dynamic_depthwise_conv2d_7x7_int8_requant -> @cast_and_call_dynamic_depthwise_conv2d_int8_requant
          : (!transform.any_op) -> (!transform.any_op)
        // `cast_and_call` rewires uses; it does not erase what it replaced.
        // Without this the convolution and its epilogue are still standing
        // when the main loop runs, and the int8_accumulator matcher claims
        // the dead convolution -- emitting a second, redundant NPU dispatch
        // whose result nothing reads.
        transform.apply_dce to %matched_func : !transform.any_op
        transform.yield %matched_func : !transform.any_op
    }

    %annotated_funcs = transform.apply_registered_pass
        "rocket-annotate-original-placement" to %requantized_funcs
      : (!transform.any_op) -> !transform.any_op

    transform.foreach %annotated_funcs : !transform.any_op {
      ^bb1(%func: !transform.any_op):

        // The stride-2 dense matchers below were disabled for a long time
        // because wiring them in broke the compile: they claim MobileNetV2's
        // stem conv (the only dense conv it runs at stride > 1), and
        // iree-compile then failed to serialize main_graph$async_dispatch_0,
        // the model's own input cast+transpose, because IREE's affinity
        // analysis pulled that CPU dispatch onto @rocket_device along with
        // its only consumer. That is fixed generally, not specially:
        // rocket-pin-unclaimed-dispatches pins every dispatch this spec did
        // not claim to the CPU (see RocketPinUnclaimedDispatchesPass.cpp).
        //
        // Turning them back on then exposed three real defects that the
        // disabling had been hiding, all since fixed and all now covered by
        // hardware regressions in conv2d_oracle_hw.rs:
        //
        //   * strides were being erased outright before matching, so a
        //     stride-2 conv was dispatched as stride 1 (see
        //     RocketDemoteConvInputsPass.cpp);
        //   * dense conv at stride > 1 was wrong whenever
        //     `(extent - kernel) % stride != 0` (ColumnTile::from_output_range);
        //   * the stem's Cin=3 feature buffer was never synced for device
        //     (rocket-hal-driver's command_buffer.rs).
        //
        // What is left is a genuine precision tradeoff, not a bug. Rocket's
        // ABI is f16-in/f32-accumulate, so a conv on the NPU runs its inputs
        // at half precision. For MobileNetV2's f32 stem that costs about
        // 0.35 max|err| on the final logits -- the stem feeds an int8
        // quantization step, and f16-level noise there crosses quantization
        // boundaries and propagates. Keeping the stem on the CPU instead
        // costs one offloaded dispatch out of 18 and buys back exact f32
        // (7.2e-07 against a plain f32 build). The isolated stem convolution
        // itself is correct on hardware to f16 epsilon, so this is the cost
        // of f16, not of the NPU being wrong.
        //
        // The three element-wise entries below are commented out on purpose,
        // and this marker is load-bearing: `rocket-compiler --elementwise`
        // uncomments exactly the lines carrying it, and nothing else does.
        // ROADMAP Phase 1 requires these matchers to land behind a flag
        // rather than in the default list, because ISSUES.md P8 measured that
        // at the current per-dispatch cost more offload sites make a model
        // slower -- an element-wise op does less arithmetic than its own
        // dispatch tax. Shipping them on by default would regress every
        // model P8 measured.
        //
        // They are written here, next to the entries they would join, rather
        // than injected from Rust, so that the enabled and disabled specs
        // differ by three characters per line and the list stays readable and
        // maintainable in one place.
        transform.foreach_match in %func
//@ROCKET_ELEMENTWISE@            @match_elementwise_add_f32 -> @cast_and_call_elementwise_add,
//@ROCKET_ELEMENTWISE@            @match_elementwise_sub_f32 -> @cast_and_call_elementwise_sub,
//@ROCKET_ELEMENTWISE@            @match_elementwise_mul_f32 -> @cast_and_call_elementwise_mul,
            // Pad-1 forms root at the convolution, like everything in this loop,
            // and must precede the plain 3x3 matchers that would otherwise claim
            // the convolution and leave its pad materialized. They used to sit in
            // the first loop, where a conv-rooted matcher pre-empts every
            // epilogue-rooted one: the walk reaches the convolution first.
            @match_dynamic_conv2d_3x3_pad1 -> @cast_and_call_dynamic_conv2d_pad1,
            @match_dynamic_conv2d_3x3_pad1_demoted -> @cast_and_call_dynamic_conv2d_pad1,
            @match_dynamic_conv2d_3x3_pad1_s2 -> @cast_and_call_dynamic_conv2d_pad1_s2,
            @match_dynamic_conv2d_3x3_pad1_demoted_s2 -> @cast_and_call_dynamic_conv2d_pad1_s2,
            @match_pooling_nchw_sum_avg -> @cast_and_call_pooling_avg_nchw,
            @match_pooling_nchw_sum_avg_f16 -> @cast_and_call_pooling_avg_nchw_f16,
            @match_pooling_nhwc_sum_avg -> @cast_and_call_pooling_avg_nhwc,
            @match_pooling_nhwc_max -> @cast_and_call_pooling_max_nhwc,
            @match_pooling_nhwc_max_s2_pad1_f16 -> @cast_and_call_pooling_max_nhwc_s2_pad1_f16,
            @match_pooling_nhwc_max_s2_pad1 -> @cast_and_call_pooling_max_nhwc_s2_pad1,
            @match_pooling_nhwc_max_s2 -> @cast_and_call_pooling_max_nhwc_s2,
            @match_pooling_nhwc_max_s2_i8_pad1 -> @cast_and_call_pooling_max_nhwc_s2_i8_pad1,
            @match_pooling_nhwc_max_s2_i8 -> @cast_and_call_pooling_max_nhwc_s2_i8,
            @match_pooling_nchw_max -> @cast_and_call_pooling_max_nchw,
            @match_pooling_nchw_max_s2 -> @cast_and_call_pooling_max_nchw_s2,
            @match_pooling_nhwc_min -> @cast_and_call_pooling_min_nhwc,
            @match_pooling_nhwc_min_s2 -> @cast_and_call_pooling_min_nhwc_s2,
            @match_rocket_matmul -> @cast_and_call_rocket_matmul,
            @match_dynamic_conv2d -> @cast_and_call_dynamic_conv2d,
            @match_dynamic_conv2d_3x3 -> @cast_and_call_dynamic_conv2d,
            @match_dynamic_conv2d_4x4 -> @cast_and_call_dynamic_conv2d,
            @match_dynamic_conv2d_s2 -> @cast_and_call_dynamic_conv2d_s2,
            @match_dynamic_conv2d_3x3_s2 -> @cast_and_call_dynamic_conv2d_s2,
            @match_dynamic_depthwise_conv2d -> @cast_and_call_dynamic_depthwise_conv2d,
            @match_dynamic_depthwise_conv2d_3x3 -> @cast_and_call_dynamic_depthwise_conv2d,
            @match_dynamic_depthwise_conv2d_nchw -> @cast_and_call_dynamic_depthwise_conv2d_nchw,
            @match_dynamic_depthwise_conv2d_nchw_3x3 -> @cast_and_call_dynamic_depthwise_conv2d_nchw,
            @match_dynamic_depthwise_conv2d_nchw_7x7 -> @cast_and_call_dynamic_depthwise_conv2d_nchw,
            @match_dynamic_depthwise_conv2d_nchw_s2 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_s2,
            @match_dynamic_depthwise_conv2d_nchw_3x3_s2 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_s2,
            @match_dynamic_depthwise_conv2d_nchw_s3 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_s3,
            @match_dynamic_depthwise_conv2d_nchw_3x3_s3 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_s3,
            @match_dynamic_depthwise_conv2d_nchw_s4 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_s4,
            @match_dynamic_depthwise_conv2d_nchw_3x3_s4 -> @cast_and_call_dynamic_depthwise_conv2d_nchw_s4,
            @match_dynamic_conv2d_int8 -> @cast_and_call_dynamic_conv2d_int8,
            @match_dynamic_conv2d_3x3_int8 -> @cast_and_call_dynamic_conv2d_int8,
            @match_dynamic_conv2d_7x7_int8_s2 -> @cast_and_call_dynamic_conv2d_int8_s2,
            @match_dynamic_depthwise_conv2d_int8 -> @cast_and_call_dynamic_depthwise_conv2d_int8,
            @match_dynamic_depthwise_conv2d_3x3_int8 -> @cast_and_call_dynamic_depthwise_conv2d_int8,
            @match_dynamic_depthwise_conv2d_int8_s2 -> @cast_and_call_dynamic_depthwise_conv2d_int8_s2,
            @match_dynamic_depthwise_conv2d_3x3_int8_s2 -> @cast_and_call_dynamic_depthwise_conv2d_int8_s2
          : (!transform.any_op) -> (!transform.any_op)
    }

    // Every convolution still standing here is one the loop above declined,
    // so the f16 demotion it was given for matching bought it nothing --
    // put its f32 inputs back rather than make the CPU run it in half
    // precision. Only this project's own demotion is reverted; see
    // RocketPromoteUnclaimedConvInputsPass.cpp. On MobileNetV2 this is the
    // stride-2 stem, worth 0.349 max|err| on the final logits.
    //
    // The dead truncf generics this leaves behind are what apply_dce below
    // is already there to remove.
    // Applied to the module, not to %annotated_funcs: the foreach above
    // consumes that handle, and re-matching just to hand the pass a
    // function-shaped handle would buy nothing -- the pass walks whatever it
    // is given.
    %promoted_module = transform.apply_registered_pass
        "rocket-promote-unclaimed-conv-inputs" to %module
      : (!transform.any_op) -> !transform.any_op

    // Inline the @call_rocket_* wrappers into their callers.
    //
    // `transform.util.cast_and_call` leaves a call, and IREE never inlines
    // these functions on its own -- ISSUES.md P6 item 2 found that the hard
    // way, when a `truncf` written inside @call_rocket_matmul ran as a
    // per-inference CPU dispatch instead of folding into an initializer.
    // Everything a wrapper does around its `flow.dispatch` has that problem:
    // the int8 epilogue add above, the HWC->CHW depthwise filter transpose
    // (13 dispatches per inference on MobileNetV2 int8, over constant
    // weights), and the zero-bias fills. Inlined, const-eval hoists the
    // constant ones into initializers and dispatch-region formation fuses
    // the rest into the neighbouring elementwise chain; the `flow.dispatch`
    // itself is unaffected, it keeps its @rocket_device affinity.
    %inlined_module = transform.apply_registered_pass
        "inline" to %promoted_module
      : (!transform.any_op) -> !transform.any_op

    // Every shim widens its f16 result with a generic that also folds in the
    // linalg accumulator init (`extf(raw) + init`, `max(extf(raw), init)`).
    // Now that the shims are inlined, that init is the caller's
    // `linalg.fill` and its constant is visible; when it is the neutral
    // element -- as under every imported convolution, matmul and max pool --
    // the term is dropped, leaving a bare extf, and the pass then cancels it
    // against the consumer's truncf (arith stopped folding that pair in IREE
    // 3.14), so two Rocket dispatches end up adjacent and the driver can
    // chain them. Before inlining the init is a
    // function argument and nothing can be proved about it; after IREE's
    // own fusion it is a scalar `+ 0.0` inside a generic, which arith never
    // folds (it would change -0.0). See RocketFoldNeutralInitPass.cpp.
    %folded_module = transform.apply_registered_pass
        "rocket-fold-neutral-init" to %inlined_module
      : (!transform.any_op) -> !transform.any_op

    // A requantized dispatch whose per-channel factors are all 1 -- every
    // per-tensor convolution -- goes back to the four-binding executable
    // without `per_channel_scale`. IREE would materialize that splat with a
    // fill on every call, between the Rocket dispatches it feeds (ResNet50
    // `ours_skip`: one more NPU submission and two more compactions per
    // call, 17.8 -> 18.6 ms). After the inline, where the factors are the
    // producer's constant.
    %unit_scale_module = transform.apply_registered_pass
        "rocket-drop-unit-channel-scales" to %folded_module
      : (!transform.any_op) -> !transform.any_op

    // An elementwise chain from one i8 tensor to an i8 result with a
    // transcendental in it -- a QDQ transformer's Q(gelu(DQ(x) + bias)) --
    // is a function of (channel, code) only, so it becomes one lookup into
    // a [channels x 256] table evaluated here from the chain's own scalar
    // code. QDQ BERT-base's GELU dispatch was 12.5 of its 90 ms
    // (agent-docs/qdq-bert-profile.md lever 2). Last, after every match:
    // an NPU dispatch's i8 result is just the chain's input, and no matcher
    // ever sees the table. A CPU rewrite, so `--no-offload` gets it too.
    // The same idea for a softmax over a dequantized int8 score -- a QDQ
    // transformer's attention probabilities, softmax(DQ(s) + mask): its
    // `exp` argument is g(code) - g(row's top code), so the row max is taken
    // on the codes and the `exp` becomes a gather from a [256 x 256] table of
    // the `exp` IREE's CPU backend computes for each pair. The sum, division
    // and quantization stay. QDQ BERT-base's softmax dispatch was 5.9 ms of
    // its CPU wall (agent-docs/qdq-bert-profile.md lever 4). A CPU rewrite,
    // so `--no-offload` gets it too.
    %softmax_module = transform.apply_registered_pass
        "rocket-tabulate-int8-softmax" to %unit_scale_module
      : (!transform.any_op) -> !transform.any_op
    %tabulated_module = transform.apply_registered_pass
        "rocket-tabulate-int8-elementwise" to %softmax_module
      : (!transform.any_op) -> !transform.any_op

    // A Rocket dispatch over constants alone (SigLIP's pooling probe through
    // its query projection, DETR's object queries) is const-expr now that the
    // shims are inlined, and const-eval would JIT it for the host, where
    // @rocket_device does not exist. A barrier on one operand leaves it to
    // run on the NPU; only those dispatches are touched. Last, so no rewrite
    // above sees the barrier. See RocketKeepConstDispatchesAtRuntimePass.cpp.
    %runtime_module = transform.apply_registered_pass
        "rocket-keep-const-dispatches-at-runtime" to %tabulated_module
      : (!transform.any_op) -> !transform.any_op

    transform.apply_dce to %runtime_module : !transform.any_op
    transform.yield
  }
}
