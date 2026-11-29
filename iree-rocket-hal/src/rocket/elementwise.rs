//! Element-wise (EW) tensor ops on the DPU's EW/ERDMA block.
//!
//! Two shapes: add/subtract of a conv's output with a second tensor
//! ([`EwAddShape`], [`build_add_regcmd`]/[`build_conv_then_add_regcmd`]),
//! and single-tensor EW-ALU ops ([`EwUnaryShape`]/[`build_unary_regcmd`]:
//! abs/negf/floor/ceil). The EW block is otherwise fully bypassed by every
//! other builder in this crate.
//!
//! Capture-derived, like [`crate::rocket::activation`]'s
//! `build_conv_then_lut_regcmd`. A dedicated 47-model `Conv2d(x) +/- w`
//! sweep (`iree-rocket-design-spike`'s `sweep_convadd_generate.py`/
//! `sweep_convadd_diff.py`, see `DESIGN_NOTES.md`'s "Conv+add fusion sweep"
//! section) found the vendor never fuses the add into the producing conv's
//! own task -- 0 of 257 recovered task pairs combine them -- always two
//! separate tasks, the same two-task shape [`build_conv_then_lut_regcmd`]
//! already uses for sigmoid/tanh. This module's builders implement that
//! confirmed shape; see [`build_add_regcmd`]'s own doc comment for exactly
//! which register values are capture-confirmed vs. inferred.
//!
//! A standalone element-wise op (EW without a producing conv) reuses
//! [`build_add_regcmd`] directly, the same way [`build_lut_regcmd`] serves
//! both the standalone and conv-then-LUT cases -- confirmed on real
//! hardware, bit-exact over non-uniform operands and four cube shapes, by
//! `tests/ew_binary_hw.rs`. Worth stating because the independent
//! reference emitter in `../rocket-userspace` reports the opposite for its
//! own flying-main EW builder (`gen_ew_mul_fp16`: the ERDMA operand "reads
//! as 0" without a conv/CACC main feed, so its runtime routes every
//! element-wise binary op through an identity matmul instead). That is not
//! true of this register program: `SURF_NOTCH`/`EW_SURF_NOTCH` stay zero
//! here and the operand is still fetched correctly for every position of
//! an 8-surface cube.
//!
//! [`build_lut_regcmd`]: crate::rocket::activation::build_lut_regcmd
//! [`build_conv_then_lut_regcmd`]: crate::rocket::activation::build_conv_then_lut_regcmd

use crate::rocket::{
    builders::{Bits, RegCmd, Register, dpu::*, dpu_rdma::*},
    conv::{self, ConvPlan, Kernels, Multiplier},
    regcmd::{KICK_DPU, KICK_DPU_RDMA, push_kick, zero},
};

/// The largest cube extent an element-wise task can program, per axis.
///
/// `DPU_DATA_CUBE_WIDTH`/`HEIGHT`/`CHANNEL`, their `WDMA` twins and the
/// `DPU_RDMA` cube fields are all 13-bit `extent - 1` fields, so 8192 is the
/// last value that encodes. The channel fields hold the count padded to the
/// 16-lane feature atom, and 8192 is already a multiple of 16, so the bound
/// is the same on the real channel count. The 28-bit surface strides
/// (`width * height` atoms) cannot overflow inside it.
pub const EW_MAX_EXTENT: u32 = 1 << 13;

/// Whether a `width x height x channels` cube fits every field the
/// element-wise builders ([`build_add_regcmd`], [`build_unary_regcmd`] and
/// [`crate::rocket::activation::build_lut_regcmd`]) write.
///
/// The builders assert this, because an in-process caller builds a shape it
/// controls. A shape whose extents came from a dispatch must be checked here
/// first, so an extent past the envelope is a refusal and not a panic.
pub fn validate_ew_geometry(width: u32, height: u32, channels: u32) -> Result<(), &'static str> {
    if width == 0 || height == 0 || channels == 0 {
        return Err("element-wise width, height, and channels must be nonzero");
    }
    if width > EW_MAX_EXTENT || height > EW_MAX_EXTENT || channels > EW_MAX_EXTENT {
        return Err("element-wise width, height, and channels must each be at most 8192");
    }
    Ok(())
}

/// Element precision for [`EwAddShape`]. A separate enum from
/// [`crate::rocket::conv::Precision`] -- this task carries no quantization
/// payload of its own (its int8 fields are plain ratios/zero-points, not a
/// [`conv::Quantization`]), so there is nothing for a shared type to add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EwPrecision {
    Fp16,
    Int8,
}

/// Which operation the EW core's operator stage applies to the two tensors
/// [`build_add_regcmd`] combines.
///
/// The EW operator stage is one of two sub-units, selected by `EW_CFG.
/// EW_OP_TYPE`: an ALU (`ew_op_type=0`, opcode in `ew_alu_algo`) and a
/// multiplier (`ew_op_type=1`, no opcode field of its own). Every variant
/// here is a real second-tensor op -- the operand always arrives from
/// outside via ERDMA (`ew_op_src=1`), never from `EW_OP_VALUE_0..7`; the
/// scalar-operand shape is [`EwUnaryShape`]'s job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EwBinaryOp {
    /// `ew_alu_algo=2`. Hardware-confirmed at both precisions by the
    /// 47-model conv+add sweep, and on real silicon by
    /// `tests/conv_with_add_hw.rs`.
    Add,
    /// `ew_alu_algo=4`, the TRM's real Minus opcode. fp16 only in
    /// practice: real `rknn-toolkit2` compiles route int8 subtraction
    /// through `Add` with a negated scale instead -- see
    /// [`EwAddShape::op`].
    Sub,
    /// `ew_alu_algo=0`. TRM-documented, and used by the reference
    /// `../rocket-userspace` emitter, but not measured here yet.
    Max,
    /// `ew_alu_algo=1`. Same status as [`EwBinaryOp::Max`].
    Min,
    /// The MUL sub-unit rather than the ALU: `ew_op_type=1`,
    /// `ew_alu_algo` cleared, and `ew_op_cvt_bypass=1` (the operand
    /// converter is an add-shaped scale/offset that the multiplier does
    /// not want). fp16 only here -- int8 MUL would need a scale recipe
    /// no capture in this repo shows.
    ///
    /// This is the op ROADMAP.md's `mulf` investigation is about: it
    /// unblocks `linalg.mul`, `powf`, `fma` and softmax scaling. The
    /// register word it produces (`EW_CFG=0x108003C4` at fp16) is the
    /// same one `../rocket-userspace`'s `gen_matmul_fp16(ew_mul=1)`
    /// emits and validates bit-exact.
    Mul,
}

impl EwBinaryOp {
    /// Raw `ew_alu_algo` opcode (bits 19:16 of `EW_CFG`). `Mul` does not
    /// use the ALU at all, so it clears the field.
    fn alu_algo(self) -> u32 {
        match self {
            EwBinaryOp::Max => 0,
            EwBinaryOp::Min => 1,
            EwBinaryOp::Add => 2,
            EwBinaryOp::Sub => 4,
            EwBinaryOp::Mul => 0,
        }
    }

    fn is_mul(self) -> bool {
        matches!(self, EwBinaryOp::Mul)
    }
}

/// Logical shape for the standalone EW-add/subtract task -- the second half
/// of the two-task `Conv2d(x) +/- w` pipeline
/// ([`build_conv_then_add_regcmd`]), or usable on its own
/// ([`build_add_regcmd`]) the same way [`crate::rocket::activation::LutShape`]
/// is. `width`/`height`/`channels` are the shape of BOTH tensors this task
/// combines (the producing conv's own output shape, when chained) -- this
/// op has no reduction, so input and output geometry are identical.
#[derive(Clone, Copy, Debug)]
pub struct EwAddShape {
    pub width: u32,
    pub height: u32,
    /// Real (unpadded) channel count.
    pub channels: u32,
    pub precision: EwPrecision,
    /// Which two-tensor operation to apply. Only [`EwBinaryOp::Add`] and
    /// [`EwBinaryOp::Sub`] are hardware-confirmed for this task shape at
    /// both precisions, by the conv+add sweep; see [`EwBinaryOp`] for the
    /// status of each of the others.
    ///
    /// The sweep also found the Add/Sub choice is NOT purely a caller
    /// preference: real `rknn-toolkit2` compiles route subtraction
    /// differently by precision -- fp16 always used the real `algo=4`
    /// (Minus) opcode directly (with an unnegated `EW_CVT_SCALE_VALUE`);
    /// every int8 subtraction instead reused `algo=2` (Add) with a negated
    /// scale. Pick `op` accordingly; this type does not choose for the
    /// caller.
    pub op: EwBinaryOp,
    /// int8's quantization, `None` at fp16. Required at int8: the builder
    /// panics without it, so a caller decoding untrusted input should check
    /// [`EwInt8Quant::encoding`] first.
    pub int8: Option<EwInt8Quant>,
}

/// The int8 two-tensor add, `out = clamp(round(relu?(sa*(a - za) +
/// sb*(b - zb)) / so) + zo)`: each operand's own scale and zero point and
/// the result's.
///
/// **Measured, not inferred** (`tests/ew_int8_add_hw.rs`, 2026-11-24). The
/// task computes, in integers:
///
/// * BS: `A = (a - za) * GA` -- `BS_ALU_CFG` re-centres by `-za`,
///   `BS_MUL_CFG.bs_mul_operand` is `GA` with shift 0;
/// * EW_CVT: `B = (b - zb) * GB` -- offset `-zb`, then the encoded
///   [`Multiplier`];
/// * EW: `A + B`, then ReLU if asked (`ew_relu_bypass = 0`);
/// * OUT_CVT: `* MO >> shift + zo`, clamped to int8.
///
/// So the sum is in a common unit with `2^14` of headroom: `GA` and `GB`
/// are each operand's scale relative to the *larger* of the two, times
/// 2^14, and `MO` divides the 2^14 back out. That is why the BS stage's
/// capture-constant `0x4000` was an "identity": it is `GA` when the primary
/// carries the larger scale. The inferred form (ratios relative to the
/// primary, no 2^14) saturated nearly every element, and fixing only the
/// 2^14 overflowed `GB` once `sb > 2 * sa`; the balanced form is exact,
/// apart from rounding ties, at scale ratios 0.08..12, distinct zero
/// points, with and without ReLU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EwInt8Quant {
    pub a_zero_point: i32,
    pub b_zero_point: i32,
    pub output_zero_point: i32,
    pub a_scale: f64,
    pub b_scale: f64,
    pub output_scale: f64,
}

/// [`EwInt8Quant`] in register form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EwInt8Encoding {
    /// `BS_MUL_CFG.bs_mul_operand` (shift 0): the primary's gain.
    pub a_gain: u32,
    /// `EW_CVT_SCALE_VALUE`/`_SHIFT`: the second operand's gain.
    pub b_gain: Multiplier,
    /// `OUT_CVT_SCALE`/`_SHIFT`.
    pub output: Multiplier,
}

/// The common unit's headroom: each operand's gain is at most this.
const EW_INT8_HEADROOM: f64 = 16384.0;

impl EwInt8Quant {
    pub fn encoding(&self) -> Result<EwInt8Encoding, &'static str> {
        for scale in [self.a_scale, self.b_scale, self.output_scale] {
            if !scale.is_finite() || scale <= 0.0 {
                return Err("int8 EW add scales must be finite and positive");
            }
        }
        for zero_point in [self.a_zero_point, self.b_zero_point, self.output_zero_point] {
            if !(-128..=127).contains(&zero_point) {
                return Err("int8 EW add zero points must be int8");
            }
        }
        let unit = self.a_scale.max(self.b_scale);
        let a_gain = (self.a_scale / unit * EW_INT8_HEADROOM).round() as u32;
        if a_gain == 0 {
            return Err("int8 EW add operand scales differ by more than 2^15");
        }
        let b_gain = Multiplier::try_from_ratio(self.b_scale / unit * EW_INT8_HEADROOM)?;
        let output = Multiplier::try_from_ratio(unit / self.output_scale / EW_INT8_HEADROOM)?;
        Ok(EwInt8Encoding {
            a_gain,
            b_gain,
            output,
        })
    }
}

pub struct EwAddBuffers {
    /// The primary operand -- when chained via
    /// [`build_conv_then_add_regcmd`], the producing conv's own real output
    /// buffer, fetched here via `DPU_RDMA`'s ordinary main-fetch path
    /// (confirmed: this task's `DPU_RDMA_RDMA_FEATURE_MODE_CFG.MRDMA_
    /// DISABLE` is `0`, i.e. active, in every real capture -- the same
    /// default [`build_lut_regcmd`] already uses).
    ///
    /// [`build_lut_regcmd`]: crate::rocket::activation::build_lut_regcmd
    pub intermediate_addr: u32,
    /// The second tensor's real address, fetched via `ERDMA`
    /// (`DPU_RDMA_RDMA_ERDMA_CFG.ERDMA_DISABLE=0`, `EW_BASE_ADDR`/
    /// `EW_SURF_STRIDE` real -- confirmed in every real capture, both
    /// precisions).
    pub w_addr: u32,
    pub output_addr: u32,
}

/// Builds the standalone EW-add/subtract task: DPU flying mode, `DPU_RDMA`
/// fetches the primary operand, `ERDMA` fetches the second tensor, `EW`
/// combines them, output written to real memory. Confirmed bit-exact
/// against the conv+add sweep's real captures for BOTH precisions (see the
/// module doc comment): task header (`DPU_FEATURE_MODE_CFG`: flying_mode=1,
/// output_mode=2, burst_len=15 -- byte-identical to
/// [`build_lut_regcmd`]'s own), kick (`KICK_DPU|KICK_DPU_RDMA` only),
/// `DST_SURF_STRIDE`/`EW_SURF_STRIDE`/`SURFACE_ADD` (`width*height`, no
/// channel factor -- these registers count 16-byte feature atoms;
/// `build_lut_regcmd` used to multiply by `task_channels` here and was
/// wrong for every cube past one surface, fixed 2026-09-06 against
/// `tests/lut_multi_surface_hw.rs`), channel padding (reuses
/// `build_lut_regcmd`'s exact
/// `channels.max(16).next_multiple_of(16)` formula), `EW_CFG`'s shared bits
/// and its precision-dependent `edata_size`/`ew_cvt_type`, `DPU_DATA_FORMAT`/
/// `DPU_RDMA_RDMA_FEATURE_MODE_CFG`'s fp16-only precision fields, and `BS`/
/// `BN` handling (`BN` always fully bypassed; `BS` fully bypassed for fp16,
/// or for int8 the primary operand's re-centring and gain -- see
/// [`EwInt8Quant`] for the measured int8 arithmetic).
///
/// Hardware-confirmed at fp16, both chained and standalone. Chained:
/// `tests/conv_with_add_hw.rs` (Add and Sub on `planck`, over uniform
/// operands). Standalone: `tests/ew_binary_hw.rs`, the stronger gate --
/// non-uniform operands, every element checked, all five [`EwBinaryOp`]
/// variants bit-exact, and `Mul` also across a four-shape geometry ladder
/// up to 14x14x64. int8 Add: `tests/ew_int8_add_hw.rs`, exact apart from
/// rounding ties over distinct random operands.
///
/// [`build_lut_regcmd`]: crate::rocket::activation::build_lut_regcmd
pub fn build_add_regcmd(shape: &EwAddShape, bufs: &EwAddBuffers) -> Vec<RegCmd> {
    build_add_regcmd_with_relu(shape, bufs, false)
}

/// [`build_add_regcmd`] with the EW core's own ReLU optionally left in
/// circuit after the ALU (`DPU_EW_CFG.ew_relu_bypass = 0`), so the task
/// computes `max(a op b, 0)`: a residual block's `relu(conv(x) + skip)` in
/// one task once the conv has written its cube. Hardware-validated by
/// `tests/conv_residual_add_hw.rs` on a multi-tile conv's output cube.
pub fn build_add_regcmd_with_relu(
    shape: &EwAddShape,
    bufs: &EwAddBuffers,
    relu: bool,
) -> Vec<RegCmd> {
    if let Err(refusal) = validate_ew_geometry(shape.width, shape.height, shape.channels) {
        panic!("build_add_regcmd: {refusal}");
    }
    assert!(
        !(shape.op.is_mul() && matches!(shape.precision, EwPrecision::Int8)),
        "build_add_regcmd: EwBinaryOp::Mul is fp16 only -- an int8 multiply needs an \
         EW_CVT/OUT_CVT scale recipe no capture in this repo shows"
    );

    const FEATURE_ATOMIC_SIZE: u32 = 16;
    let task_channels = shape
        .channels
        .max(FEATURE_ATOMIC_SIZE)
        .next_multiple_of(FEATURE_ATOMIC_SIZE);
    let output_area = shape.width * shape.height;
    let is_fp16 = matches!(shape.precision, EwPrecision::Fp16);
    // At fp16 neither is read; a placeholder keeps the int8 arms below
    // straight-line.
    let int8 = shape.int8.unwrap_or(EwInt8Quant {
        a_zero_point: 0,
        b_zero_point: 0,
        output_zero_point: 0,
        a_scale: 1.0,
        b_scale: 1.0,
        output_scale: 1.0,
    });
    assert!(
        is_fp16 || shape.int8.is_some(),
        "build_add_regcmd: an int8 add needs EwAddShape::int8"
    );
    let encoding = int8
        .encoding()
        .expect("build_add_regcmd: int8 EW add quantization does not encode");

    let mut cmds: Vec<RegCmd> = Vec::new();

    cmds.push(
        Register::<DpuSPointer>::new()
            .pointer_pp_mode(Bits::new(1))
            .executer_pp_en(Bits::new(1))
            .pointer_pp_en(Bits::new(1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaSPointer>::new()
            .pointer_pp_mode(Bits::new(1))
            .executer_pp_en(Bits::new(1))
            .pointer_pp_en(Bits::new(1))
            .build(),
    );

    cmds.push(
        Register::<DpuFeatureModeCfg>::new()
            .flying_mode(Bits::new(1))
            .output_mode(Bits::new(2))
            .burst_len(Bits::new(15))
            .build(),
    );

    let mut data_format_builder = Register::<DpuDataFormat>::new();
    if is_fp16 {
        data_format_builder
            .in_precision(Bits::new(2))
            .out_precision(Bits::new(2))
            .proc_precision(Bits::new(2));
    }
    cmds.push(data_format_builder.build());

    cmds.push(zero::<DpuOffsetPend>());
    cmds.push(
        Register::<DpuDstBaseAddr>::new()
            .dst_base_addr(Bits::new(bufs.output_addr))
            .build(),
    );
    cmds.push(
        Register::<DpuDstSurfStride>::new()
            .dst_surf_stride(Bits::new(output_area))
            .build(),
    );
    cmds.push(
        Register::<DpuDataCubeWidth>::new()
            .width(Bits::new(shape.width - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuDataCubeHeight>::new()
            .height(Bits::new(shape.height - 1))
            .build(),
    );
    cmds.push(zero::<DpuDataCubeNotchAddr>());
    cmds.push(
        Register::<DpuDataCubeChannel>::new()
            .orig_channel(Bits::new(shape.channels - 1))
            .channel(Bits::new(task_channels - 1))
            .build(),
    );

    if is_fp16 {
        cmds.push(
            Register::<DpuBsCfg>::new()
                .bs_bypass(Bits::new(1))
                .bs_alu_bypass(Bits::new(1))
                .bs_mul_bypass(Bits::new(1))
                .bs_relu_bypass(Bits::new(1))
                .build(),
        );
        cmds.push(zero::<DpuBsAluCfg>());
        cmds.push(zero::<DpuBsMulCfg>());
    } else {
        cmds.push(
            Register::<DpuBsCfg>::new()
                .bs_alu_algo(Bits::new(2))
                .bs_relu_bypass(Bits::new(1))
                .build(),
        );
        cmds.push(
            Register::<DpuBsAluCfg>::new()
                .bs_alu_operand(Bits::new(int8.a_zero_point.wrapping_neg() as u32))
                .build(),
        );
        // The primary's gain into the common unit (see EwInt8Quant). The
        // capture constant 0x4000 is this value when the primary carries
        // the larger scale.
        cmds.push(
            Register::<DpuBsMulCfg>::new()
                .bs_mul_operand(Bits::new(encoding.a_gain))
                .build(),
        );
    }
    cmds.push(zero::<DpuBsReluxCmpValue>());
    cmds.push(
        Register::<DpuBsOwCfg>::new()
            .od_bypass(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuBsOwOp>());
    cmds.push(
        Register::<DpuWdmaSize0>::new()
            .channel_wdma(Bits::new(task_channels - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuWdmaSize1>::new()
            .height_wdma(Bits::new(shape.height - 1))
            .width_wdma(Bits::new(shape.width - 1))
            .build(),
    );

    // BN always fully bypassed, both precisions -- confirmed identical
    // (BN_CFG=0x53) in every real capture. Unlike build_lut_regcmd, this op
    // has no need for BN's domain-shift trick: int8's zero-point
    // re-centering is BS's job here (above), and fp16 needs neither.
    cmds.push(
        Register::<DpuBnCfg>::new()
            .bn_bypass(Bits::new(1))
            .bn_alu_bypass(Bits::new(1))
            .bn_mul_bypass(Bits::new(1))
            .bn_relu_bypass(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuBnAluCfg>());
    cmds.push(zero::<DpuBnMulCfg>());
    cmds.push(zero::<DpuBnReluxCmpValue>());

    // ew_cvt_type/edata_size are the one EW_CFG-bit precision split: int8's
    // values are bit-identical to the retired fused-path constants; fp16's
    // are new (that path never emitted fp16).
    let (ew_cvt_type, edata_size) = if is_fp16 { (0, 2) } else { (1, 1) };
    let mut ew_cfg_builder = Register::<DpuEwCfg>::new();
    ew_cfg_builder
        .ew_cvt_type(Bits::new(ew_cvt_type))
        .ew_data_mode(Bits::new(1))
        .edata_size(Bits::new(edata_size))
        .ew_alu_algo(Bits::new(shape.op.alu_algo()))
        .ew_relu_bypass(Bits::new(if relu { 0 } else { 1 }))
        .ew_lut_bypass(Bits::new(1))
        .ew_op_src(Bits::new(1)); // operand from outside (the second tensor)
    if shape.op.is_mul() {
        // The MUL sub-unit instead of the ALU, with the operand converter
        // bypassed -- byte-for-byte the reference emitter's own fp16
        // multiply word (`../rocket-userspace`'s EW_CFG_MUL, 0x108003C4).
        ew_cfg_builder
            .ew_op_type(Bits::new(1))
            .ew_op_cvt_bypass(Bits::new(1));
    }
    cmds.push(ew_cfg_builder.build());

    if is_fp16 {
        cmds.push(zero::<DpuEwCvtOffsetValue>());
        cmds.push(
            Register::<DpuEwCvtScaleValue>::new()
                .ew_op_cvt_scale(Bits::new(1))
                .build(),
        );
    } else {
        cmds.push(
            Register::<DpuEwCvtOffsetValue>::new()
                .ew_op_cvt_offset(Bits::new(int8.b_zero_point.wrapping_neg() as u32))
                .build(),
        );
        cmds.push(
            Register::<DpuEwCvtScaleValue>::new()
                .ew_op_cvt_scale(Bits::new(encoding.b_gain.scale))
                .ew_op_cvt_shift(Bits::new(encoding.b_gain.shift))
                .build(),
        );
    }
    cmds.push(zero::<DpuEwReluxCmpValue>());

    if is_fp16 {
        // Ground truth (both fp16 branches in this crate agree, see
        // build_conv_regcmd's own Fp16 arm): offset and shift zeroed, scale
        // is the fp32->fp16 conversion enable bit plus an identity scale.
        cmds.push(zero::<DpuOutCvtOffset>());
        cmds.push(
            Register::<DpuOutCvtScale>::new()
                .fp32tofp16_en(Bits::new(1))
                .out_cvt_scale(Bits::new(1))
                .build(),
        );
        cmds.push(zero::<DpuOutCvtShift>());
    } else {
        cmds.push(
            Register::<DpuOutCvtOffset>::new()
                .out_cvt_offset(Bits::new(int8.output_zero_point as u32))
                .build(),
        );
        cmds.push(
            Register::<DpuOutCvtScale>::new()
                .out_cvt_scale(Bits::new(encoding.output.scale))
                .build(),
        );
        cmds.push(
            Register::<DpuOutCvtShift>::new()
                .out_cvt_shift(Bits::new(encoding.output.shift))
                .build(),
        );
    }

    cmds.push(zero::<DpuEwOpValue0>());
    cmds.push(zero::<DpuEwOpValue1>());
    cmds.push(zero::<DpuEwOpValue2>());
    cmds.push(zero::<DpuEwOpValue3>());
    cmds.push(zero::<DpuEwOpValue4>());
    cmds.push(zero::<DpuEwOpValue5>());
    cmds.push(zero::<DpuEwOpValue6>());
    cmds.push(zero::<DpuEwOpValue7>());
    cmds.push(
        Register::<DpuSurfaceAdd>::new()
            .surf_add(Bits::new(output_area))
            .build(),
    );
    cmds.push(zero::<DpuReserved40c4>());

    // LUT block unused by this op -- all zero, confirmed in every real
    // capture (this task's DPU_LUT_ACCESS_CFG etc. never carry a real
    // table).
    cmds.push(zero::<DpuLutAccessCfg>());
    cmds.push(zero::<DpuLutAccessData>());
    cmds.push(zero::<DpuLutCfg>());
    cmds.push(zero::<DpuLutInfo>());
    cmds.push(zero::<DpuLutLeStart>());
    cmds.push(zero::<DpuLutLeEnd>());
    cmds.push(zero::<DpuLutLoStart>());
    cmds.push(zero::<DpuLutLoEnd>());
    cmds.push(zero::<DpuLutLeSlopeScale>());
    cmds.push(zero::<DpuLutLeSlopeShift>());
    cmds.push(zero::<DpuLutLoSlopeScale>());
    cmds.push(zero::<DpuLutLoSlopeShift>());

    cmds.push(
        Register::<DpuRdmaDataCubeWidth>::new()
            .width(Bits::new(shape.width - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaDataCubeHeight>::new()
            .height(Bits::new(shape.height - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaDataCubeChannel>::new()
            .channel(Bits::new(task_channels - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaSrcBaseAddr>::new()
            .src_base_addr(Bits::new(bufs.intermediate_addr))
            .build(),
    );
    cmds.push(zero::<DpuRdmaBrdmaCfg>());
    cmds.push(zero::<DpuRdmaBsBaseAddr>());
    cmds.push(zero::<DpuRdmaNrdmaCfg>());
    cmds.push(zero::<DpuRdmaBnBaseAddr>());
    cmds.push(
        Register::<DpuRdmaErdmaCfg>::new()
            .erdma_data_mode(Bits::new(1))
            .erdma_data_size(Bits::new(edata_size))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaEwBaseAddr>::new()
            .ew_base_addr(Bits::new(bufs.w_addr))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaEwSurfStride>::new()
            .ew_surf_stride(Bits::new(output_area.max(12)))
            .build(),
    );

    let mut rdma_feat_mode_builder = Register::<DpuRdmaFeatureModeCfg>::new();
    rdma_feat_mode_builder
        .flying_mode(Bits::new(1))
        .burst_len(Bits::new(15));
    if is_fp16 {
        rdma_feat_mode_builder
            .in_precision(Bits::new(2))
            .proc_precision(Bits::new(2))
            .mrdma_fp16tofp32_en(Bits::new(1));
    }
    cmds.push(rdma_feat_mode_builder.build());
    cmds.push(zero::<DpuRdmaSrcDmaCfg>());
    cmds.push(zero::<DpuRdmaSurfNotch>());
    cmds.push(zero::<DpuRdmaPadCfg>());
    cmds.push(
        Register::<DpuRdmaWeight>::new()
            .e_weight(Bits::new(1))
            .n_weight(Bits::new(1))
            .b_weight(Bits::new(1))
            .m_weight(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuRdmaEwSurfNotch>());

    push_kick(&mut cmds, KICK_DPU | KICK_DPU_RDMA);
    cmds
}

/// DMA addresses for a conv-then-EW-add/subtract pipeline. `intermediate_addr`
/// is a real inter-task round-trip buffer, same convention as
/// `ConvThenLutBuffers::intermediate_addr` -- pure inter-task DMA memory the
/// CPU never touches.
pub struct ConvThenAddBuffers {
    pub input_addr: u32,
    pub weights_addr: u32,
    pub bias_addr: u32,
    pub intermediate_addr: u32,
    pub w_addr: u32,
    pub output_addr: u32,
}

/// Builds a real conv task chained into [`build_add_regcmd`], matching the
/// vendor's own real routing for `Conv2d(x) +/- w` -- confirmed by the
/// conv+add sweep to be the ONLY shape the vendor ever emits for this
/// pattern (see the module doc comment). Returns `(conv_cmds, add_cmds)`;
/// submit both as one multi-task job via `device::submit_tasks`, same
/// discipline `build_conv_then_lut_regcmd` documents.
///
/// `add.width`/`add.height`/`add.channels` must match `conv_shape`'s own
/// output geometry (`conv_shape.output_width(kernels)`/`output_height(
/// kernels)`/`out_channels`) -- this function does not derive them
/// automatically, matching `build_conv_then_lut_regcmd`'s own convention of
/// taking the downstream shape as an explicit, independently-constructed
/// argument.
pub fn build_conv_then_add_regcmd(
    conv_shape: &conv::Shape,
    kernels: Kernels,
    add: &EwAddShape,
    bufs: &ConvThenAddBuffers,
) -> (Vec<RegCmd>, Vec<RegCmd>) {
    let mut conv_tasks = ConvPlan::new(*conv_shape, kernels).programs_with_buffers(conv::Buffers {
        input: bufs.input_addr,
        weights: bufs.weights_addr,
        bias: bufs.bias_addr,
        output: bufs.intermediate_addr,
    });
    assert_eq!(
        conv_tasks.len(),
        1,
        "build_conv_then_add_regcmd: conv requires {} CBUF height splits; not supported by \
         this single-task EW-add pipeline",
        conv_tasks.len()
    );
    let conv_cmds = conv_tasks.remove(0);
    // NOT a push_kick() call here, deliberately: ConvPlan::programs_with_buffers
    // already ends this task with its own PC trailer
    // (PCTrailer::operation_enable(PCOperationMask::CONVOLUTION), exactly
    // CNA|CORE|DPU|DPU_RDMA -- see conv.rs's tile builder). PC_OPERATION_ENABLE
    // is edge-triggered, not passive state -- a real RK3588 run of an earlier
    // version of this function, which pushed a second kick here (copied from
    // an early multi-stage builder before its task boundaries were
    // corrected), showed the second write
    // re-kicks the same blocks immediately after the first: the job
    // completes, no hang, but the result comes back zeroed.

    let add_cmds = build_add_regcmd(
        add,
        &EwAddBuffers {
            intermediate_addr: bufs.intermediate_addr,
            w_addr: bufs.w_addr,
            output_addr: bufs.output_addr,
        },
    );
    (conv_cmds, add_cmds)
}

/// Raw `ew_alu_algo` opcode for a single-tensor EW-ALU task. Numeric values
/// match the TRM's `EW_ALU_ALGO` field (`RKNN_dpu_ew_cfg`, bits 19:16)
/// exactly -- `0=Max 1=Min 3=Div 4=Minus` are the remaining binary opcodes
/// [`EwAddShape::algo`] already covers (`2=Add` moved here, see below).
/// `Abs`/`Neg`/`Floor`/`Ceil` are the ones the TRM documents as genuinely
/// unary (no second operand needed to define the result); `Add` is
/// included too, but as a scalar-plus-constant op (`EwUnaryShape::
/// operand`), not the tensor-plus-tensor shape `EwAddShape`/
/// `build_add_regcmd` cover -- needed to build `round(x)` as `floor(x +
/// 0.5)`, two chained [`build_unary_regcmd`] tasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EwUnaryAlgo {
    Add = 2,
    Abs = 5,
    Neg = 6,
    Floor = 7,
    Ceil = 8,
}

/// Logical shape for the standalone unary EW-ALU task: one input tensor,
/// one output tensor of identical shape, fp16 only. int8 is deliberately
/// not supported yet -- unlike [`EwAddShape`], there is no existing capture
/// (vendor or otherwise) to confirm an int8 zero-point/scale recipe against
/// for this task shape, and this crate's convention is to not ship an
/// int8 branch with zero hardware evidence behind it (see
/// [`EwInt8Quant`] for what it took to confirm the binary add's int8
/// arithmetic -- the capture-inferred form saturated nearly every element).
#[derive(Clone, Copy, Debug)]
pub struct EwUnaryShape {
    pub width: u32,
    pub height: u32,
    /// Real (unpadded) channel count.
    pub channels: u32,
    pub algo: EwUnaryAlgo,
    /// Scalar operand for `EwUnaryAlgo::Add`, raw `f32::to_bits` -- the
    /// EW ALU's internal datapath processes fp16 input upconverted to
    /// fp32 (see `mrdma_fp16tofp32_en`/`fp32tofp16_en` elsewhere in this
    /// builder), so a plain IEEE754 fp32 encoding is this field's working
    /// hypothesis for `EW_OP_VALUE_0`'s "from configure register" operand
    /// -- UNCONFIRMED, there is no existing capture using this operand
    /// source at all (every other builder here only ever zeroes it or
    /// feeds it from a real second tensor via ERDMA). See this task's own
    /// HW test (`tests/ew_round_hw.rs`) for the actual correctness gate.
    /// Must be `0` for every other algo (asserted in
    /// [`build_unary_regcmd`]).
    pub operand: u32,
}

pub struct EwUnaryBuffers {
    pub input_addr: u32,
    pub output_addr: u32,
}

/// Builds the standalone unary EW-ALU task: DPU flying mode, `DPU_RDMA`
/// fetches the single input tensor via its ordinary main-fetch path (same
/// as [`EwAddBuffers::intermediate_addr`]'s), `EW` applies the ALU op with
/// its operand sourced from the configure-register slot (zero/unused for
/// `Abs`/`Neg`/`Floor`/`Ceil`, `shape.operand` for `Add`) rather than a
/// second tensor, output written to real memory.
///
/// Structurally mirrors [`build_add_regcmd`]'s fp16 branch exactly (same
/// task header, `BS`/`BN` fully bypassed, same `EW_CFG` precision bits),
/// with two differences specific to being genuinely unary rather than
/// reusing that function with a phantom second tensor:
/// - `ew_op_src=0` ("from configure register") instead of `1` ("from
///   outside"). Hardware-confirmed for `Abs`/`Neg`/`Floor`/`Ceil` (zeroed,
///   unused operand -- `tests/ew_unary_hw.rs`, all green on `planck`).
///   `Add`'s nonzero `shape.operand` case is NOT yet hardware-confirmed --
///   no existing capture uses this operand source at all, so both "the
///   operand register is read the way `Abs`/etc. show" and "a raw fp32
///   encoding is what it expects" are working hypotheses. See
///   `tests/ew_round_hw.rs` for that gate.
/// - `ERDMA` is explicitly disabled (`RDMA_ERDMA_CFG.ERDMA_DISABLE=1`)
///   rather than left at [`build_add_regcmd`]'s implicit
///   default-i.e.-enabled, since there is no second tensor for it to fetch
///   here.
// Straight-line hardware register program; hand-transcribing it into a
// `vec![]` literal risks a copy/reorder mistake silently miscoding a register.
#[allow(clippy::vec_init_then_push)]
pub fn build_unary_regcmd(shape: &EwUnaryShape, bufs: &EwUnaryBuffers) -> Vec<RegCmd> {
    if let Err(refusal) = validate_ew_geometry(shape.width, shape.height, shape.channels) {
        panic!("build_unary_regcmd: {refusal}");
    }
    assert!(
        shape.operand == 0 || matches!(shape.algo, EwUnaryAlgo::Add),
        "build_unary_regcmd: operand is only meaningful for EwUnaryAlgo::Add, got algo={:?} \
         operand={:#x}",
        shape.algo,
        shape.operand
    );

    const FEATURE_ATOMIC_SIZE: u32 = 16;
    let task_channels = shape
        .channels
        .max(FEATURE_ATOMIC_SIZE)
        .next_multiple_of(FEATURE_ATOMIC_SIZE);
    let output_area = shape.width * shape.height;

    let mut cmds: Vec<RegCmd> = Vec::new();

    cmds.push(
        Register::<DpuSPointer>::new()
            .pointer_pp_mode(Bits::new(1))
            .executer_pp_en(Bits::new(1))
            .pointer_pp_en(Bits::new(1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaSPointer>::new()
            .pointer_pp_mode(Bits::new(1))
            .executer_pp_en(Bits::new(1))
            .pointer_pp_en(Bits::new(1))
            .build(),
    );

    cmds.push(
        Register::<DpuFeatureModeCfg>::new()
            .flying_mode(Bits::new(1))
            .output_mode(Bits::new(2))
            .burst_len(Bits::new(15))
            .build(),
    );

    cmds.push(
        Register::<DpuDataFormat>::new()
            .in_precision(Bits::new(2))
            .out_precision(Bits::new(2))
            .proc_precision(Bits::new(2))
            .build(),
    );

    cmds.push(zero::<DpuOffsetPend>());
    cmds.push(
        Register::<DpuDstBaseAddr>::new()
            .dst_base_addr(Bits::new(bufs.output_addr))
            .build(),
    );
    cmds.push(
        Register::<DpuDstSurfStride>::new()
            .dst_surf_stride(Bits::new(output_area))
            .build(),
    );
    cmds.push(
        Register::<DpuDataCubeWidth>::new()
            .width(Bits::new(shape.width - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuDataCubeHeight>::new()
            .height(Bits::new(shape.height - 1))
            .build(),
    );
    cmds.push(zero::<DpuDataCubeNotchAddr>());
    cmds.push(
        Register::<DpuDataCubeChannel>::new()
            .orig_channel(Bits::new(shape.channels - 1))
            .channel(Bits::new(task_channels - 1))
            .build(),
    );

    cmds.push(
        Register::<DpuBsCfg>::new()
            .bs_bypass(Bits::new(1))
            .bs_alu_bypass(Bits::new(1))
            .bs_mul_bypass(Bits::new(1))
            .bs_relu_bypass(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuBsAluCfg>());
    cmds.push(zero::<DpuBsMulCfg>());
    cmds.push(zero::<DpuBsReluxCmpValue>());
    cmds.push(
        Register::<DpuBsOwCfg>::new()
            .od_bypass(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuBsOwOp>());
    cmds.push(
        Register::<DpuWdmaSize0>::new()
            .channel_wdma(Bits::new(task_channels - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuWdmaSize1>::new()
            .height_wdma(Bits::new(shape.height - 1))
            .width_wdma(Bits::new(shape.width - 1))
            .build(),
    );

    cmds.push(
        Register::<DpuBnCfg>::new()
            .bn_bypass(Bits::new(1))
            .bn_alu_bypass(Bits::new(1))
            .bn_mul_bypass(Bits::new(1))
            .bn_relu_bypass(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuBnAluCfg>());
    cmds.push(zero::<DpuBnMulCfg>());
    cmds.push(zero::<DpuBnReluxCmpValue>());

    cmds.push(
        Register::<DpuEwCfg>::new()
            .ew_cvt_type(Bits::new(0))
            .ew_data_mode(Bits::new(1))
            .edata_size(Bits::new(2))
            .ew_alu_algo(Bits::new(shape.algo as u32))
            .ew_relu_bypass(Bits::new(1))
            .ew_lut_bypass(Bits::new(1))
            .ew_op_src(Bits::new(0)) // operand from configure register (unused, zeroed below)
            .build(),
    );

    cmds.push(zero::<DpuEwCvtOffsetValue>());
    cmds.push(
        Register::<DpuEwCvtScaleValue>::new()
            .ew_op_cvt_scale(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuEwReluxCmpValue>());

    cmds.push(zero::<DpuOutCvtOffset>());
    cmds.push(
        Register::<DpuOutCvtScale>::new()
            .fp32tofp16_en(Bits::new(1))
            .out_cvt_scale(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuOutCvtShift>());

    // All 8 EW_OP_VALUE registers get the same operand, not just slot 0 --
    // hardware-confirmed necessary: an earlier version writing only
    // EW_OP_VALUE_0 (leaving 1-7 zeroed) produced a real, reproducible
    // split on real hardware, channels 0-7 of the 16-wide padded atom
    // (`FEATURE_ATOMIC_SIZE`) using the configured operand and channels
    // 8-15 silently reading zero instead -- consistent with each of the
    // 8 operand registers backing a fixed subset of the 16-channel atom's
    // lanes rather than all 8 being redundant copies of one logical
    // scalar. Exactly how the 8 registers map onto 16 channels isn't
    // characterized (not needed to be, for a real scalar constant: the
    // same value in every slot is correct under any such mapping).
    cmds.push(
        Register::<DpuEwOpValue0>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue1>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue2>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue3>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue4>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue5>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue6>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuEwOpValue7>::new()
            .ew_operand(Bits::new(shape.operand))
            .build(),
    );
    cmds.push(
        Register::<DpuSurfaceAdd>::new()
            .surf_add(Bits::new(output_area))
            .build(),
    );
    cmds.push(zero::<DpuReserved40c4>());

    // LUT block unused by this op.
    cmds.push(zero::<DpuLutAccessCfg>());
    cmds.push(zero::<DpuLutAccessData>());
    cmds.push(zero::<DpuLutCfg>());
    cmds.push(zero::<DpuLutInfo>());
    cmds.push(zero::<DpuLutLeStart>());
    cmds.push(zero::<DpuLutLeEnd>());
    cmds.push(zero::<DpuLutLoStart>());
    cmds.push(zero::<DpuLutLoEnd>());
    cmds.push(zero::<DpuLutLeSlopeScale>());
    cmds.push(zero::<DpuLutLeSlopeShift>());
    cmds.push(zero::<DpuLutLoSlopeScale>());
    cmds.push(zero::<DpuLutLoSlopeShift>());

    cmds.push(
        Register::<DpuRdmaDataCubeWidth>::new()
            .width(Bits::new(shape.width - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaDataCubeHeight>::new()
            .height(Bits::new(shape.height - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaDataCubeChannel>::new()
            .channel(Bits::new(task_channels - 1))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaSrcBaseAddr>::new()
            .src_base_addr(Bits::new(bufs.input_addr))
            .build(),
    );
    cmds.push(zero::<DpuRdmaBrdmaCfg>());
    cmds.push(zero::<DpuRdmaBsBaseAddr>());
    cmds.push(zero::<DpuRdmaNrdmaCfg>());
    cmds.push(zero::<DpuRdmaBnBaseAddr>());
    // No second tensor: ERDMA explicitly disabled rather than fed a
    // phantom source (see this fn's own doc comment).
    cmds.push(
        Register::<DpuRdmaErdmaCfg>::new()
            .erdma_disable(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuRdmaEwBaseAddr>());
    cmds.push(zero::<DpuRdmaEwSurfStride>());

    cmds.push(
        Register::<DpuRdmaFeatureModeCfg>::new()
            .flying_mode(Bits::new(1))
            .burst_len(Bits::new(15))
            .in_precision(Bits::new(2))
            .proc_precision(Bits::new(2))
            .mrdma_fp16tofp32_en(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuRdmaSrcDmaCfg>());
    cmds.push(zero::<DpuRdmaSurfNotch>());
    cmds.push(zero::<DpuRdmaPadCfg>());
    cmds.push(
        Register::<DpuRdmaWeight>::new()
            .e_weight(Bits::new(1))
            .n_weight(Bits::new(1))
            .b_weight(Bits::new(1))
            .m_weight(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuRdmaEwSurfNotch>());

    push_kick(&mut cmds, KICK_DPU | KICK_DPU_RDMA);
    cmds
}
