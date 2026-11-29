//! Activations: the fused [`Activation`] modes and the standalone DPU LUT.
//!
//! Two genuinely different mechanisms live here because they are two
//! answers to the same question -- "what post-processing runs on a
//! convolution's accumulator output":
//!
//! - [`Activation::Relu`]/[`Activation::Relux`] fuse into the producing
//!   op's own DPU pass. They are just a field on a conv/FC/pooling shape;
//!   no separate task, no extra memory round-trip.
//! - Sigmoid/tanh/exp go through a DPU LUT ([`LutTable`]), which live
//!   hardware tracing of the vendor runtime showed *never* fuses -- it
//!   always runs as its own task reading the producer's output back from
//!   memory. [`build_lut_regcmd`] is that standalone task (DPU/MRDMA
//!   "flying mode": DPU's main input comes from DPU_RDMA rather than the
//!   convolution pipeline), and [`build_conv_then_lut_regcmd`] chains a
//!   conv into it.
//!
//! The fused [`Activation`] enum is capture-derived, from
//! [`crate::rocket::conv`]. [`LutTable`]/[`build_lut_regcmd`] are
//! Mesa-independent (there is no Mesa/Teflon reference for sigmoid/tanh at
//! all); [`build_conv_then_lut_regcmd`] chains a [`crate::rocket::conv`]
//! task into the standalone LUT task.

use crate::rocket::{
    builders::{Bits, DOMAIN_DPU, RegCmd, Register, dpu::*, dpu_rdma::*},
    conv::{self, ConvPlan, Kernels},
    regcmd::{KICK_DPU, KICK_DPU_RDMA, push_kick, zero},
    registers::REG_DPU_LUT_ACCESS_DATA,
};

/// Fused post-processing applied to a conv/FC/pooling op's own accumulator
/// before write-back, mirroring how a real compiler would fuse a
/// `linalg.generic` elementwise op into its producer rather than emit a
/// standalone op -- this hardware has no dedicated activation unit, only a
/// bypassable post-processing stage on the op that already runs (DPU's BS
/// core, for conv/FC; only reachable on pooling paths that have a real DPU
/// stage ahead of PPU).
///
/// Hardware-validated on real RK3588 (via a since-retired mesa-lineage-only
/// test -- `conv.rs`'s own BN-stage fused activation is the production path
/// now, hardware-validated separately by `conv_phase1_validation_hw.rs`):
/// BS's ALU-then-RELU-then-MUL bit ordering means this applies as
/// `relu(bias_add(x))`, the standard fusion order -- confirmed by `Relu`
/// never decreasing output vs. `None` across a fill sweep, and `Relux`'s
/// independent upper clamp confirmed by `cmp: 0` forcing constant output
/// regardless of input (domain-independent, since 0 clamps in any scale).
/// Still open: what real-world numeric domain a non-zero `cmp` needs to be
/// in for a given quantization scale -- `cmp` values of 1000/3000 showed no
/// visible effect across accumulator magnitudes reached by uniform-fill
/// inputs 100..140 at this test's placeholder scale=1.0, so a useful `cmp`
/// for a real (calibrated) shape needs deriving from that shape's own
/// scale/shift math, not assumed to transfer from this test's constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    None,
    Relu,
    /// Clamps to `cmp` in addition to the zero floor (`DPU_BS_RELUX_CMP_VALUE`).
    Relux {
        cmp: u32,
    },
}

/// A DPU LUT (piecewise lookup table) configuration, as used by
/// `build_lut_regcmd`. Confirmed via `rknpu-spelunking/NOTES.md`'s
/// "Decoding the DPU LUT block: sigmoid/tanh regcmd capture" section --
/// exported standalone `nn.Sigmoid()`/`nn.Tanh()` ONNX models through
/// `rknn-convert` (real `rknn-toolkit2` under the hood) and decoded the
/// compiled `.rknn`'s regcmd blob directly, cross-validating the recipe
/// across two independent activation functions.
///
/// The domain/indexing recipe is compiler-generic, confirmed byte-
/// identical between the sigmoid and tanh captures, and is therefore
/// hardcoded inside the builder rather than exposed here (same
/// risk-avoidance choice as `FC_PHYSICAL_HEIGHT` in the FC section below --
/// narrow the API to only what's actually been observed): the LUT domain
/// is always split at `x=0` into `LE = [-16384, 0)` and `LO = [0, 16384]`,
/// each table addressed as `index = (x - region_start) >> 5`, giving
/// exactly 513 entries per table (both known-good captures agree). Only
/// the table contents, EW op bypass state, and the LE-side underflow
/// extrapolation slope vary
/// per function -- `lut_tables::SIGMOID_LE`/`SIGMOID_LO`/`TANH_LE`/
/// `TANH_LO` are the exact captured vendor data, not reimplemented math.
#[derive(Clone, Copy, Debug)]
pub struct LutTable {
    /// 513 raw 16-bit table entries for the `x < 0` half.
    pub le_entries: &'static [u16; 513],
    /// 513 raw 16-bit table entries for the `x >= 0` half.
    pub lo_entries: &'static [u16; 513],
    /// `DPU_EW_CFG.EW_OP_BYPASS` captured for this specific function.
    /// Sigmoid uses `EW_CFG=0x300`; tanh uses `EW_CFG=0x302`.
    pub ew_op_bypass: u8,
    /// Extrapolation slope for `x` below `-16384` (`LUT_LE_SLOPE_SCALE`/
    /// `_SHIFT`'s `UFLOW` sub-fields). Zero in the tanh capture (flat
    /// clamp); nonzero in sigmoid's (a small residual slope, consistent
    /// with sigmoid's tail not being fully flat even far from zero).
    pub le_slope_uflow_scale: u16,
    pub le_slope_uflow_shift: u8,
    /// `lut_bn_mul`'s `K` constant for this specific function -- the real
    /// input-scale-to-fixed-domain multiplier is NOT function-independent,
    /// despite the domain/indexing recipe above being compiler-generic.
    /// `sigmoid()`/`exp()` use the original `LUT_BN_SCALE_K` (fit from
    /// sigmoid captures only); `tanh()` uses its own independently-fit
    /// `TANH_LUT_BN_SCALE_K` -- reusing sigmoid's constant for tanh was an
    /// unverified assumption caught by a real oracle-based hardware test
    /// (`tests/lut_hw.rs::lut_standalone_tanh_matches_oracle`) that found
    /// tanh output tracking `tanh(real_input/2)`, i.e. the shared constant
    /// undershot tanh's real domain scale by roughly 2x. See
    /// `TANH_LUT_BN_SCALE_K`'s own doc comment for the derivation.
    pub bn_scale_k: f32,
}

impl LutTable {
    pub fn sigmoid() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::SIGMOID_LE,
            lo_entries: &crate::rocket::lut_tables::SIGMOID_LO,
            ew_op_bypass: 0,
            le_slope_uflow_scale: 23107,
            le_slope_uflow_shift: 22,
            bn_scale_k: LUT_BN_SCALE_K,
        }
    }

    pub fn tanh() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::TANH_LE,
            lo_entries: &crate::rocket::lut_tables::TANH_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: TANH_LUT_BN_SCALE_K,
        }
    }

    /// Softmax's exp(x) step (Phase 5 of the ukernel roadmap), routed
    /// through this exact same standalone DPU LUT path -- confirmed via
    /// live hardware trace of the vendor runtime, byte-identical recipe to
    /// `sigmoid()`/`tanh()` above (`rknpu-spelunking/NOTES.md`'s softmax
    /// Phase 5 "Follow-up 4" section): same domain split, same 513-entry
    /// indexing, same `EW_CFG` field layout. Two things are specific to
    /// exp and confirmed only from this one real capture (not fit across
    /// multiple scales/zero-points the way `sigmoid()`/`tanh()`'s tables
    /// were cross-validated against each other):
    /// - `le_slope_uflow_scale`/`_shift` = 0 (flat clamp below `x=-16384`,
    ///   same choice as `tanh()`, confirmed by direct register capture,
    ///   not inferred by analogy).
    /// - `EXP_LO` (the `x >= 0` half) is a placeholder, not real captured
    ///   data -- see its own doc comment in `lut_tables.rs`. Softmax's
    ///   max-subtraction guarantees this half is never legitimately read,
    ///   but a caller building a *different* op around this table (not
    ///   softmax's own max-subtract-then-exp pattern) would get an
    ///   unvalidated constant `1.0` for any `x >= 0` input. Also
    ///   fundamentally NOT FIXABLE with a real table the way `tanh()`'s
    ///   domain-scale bug was: `exp(x) > 1` for any `x > 0`, immediately
    ///   exceeding this Q15 encoding's representable range (`32767` =
    ///   `~1.0`) at the very first `x` past zero -- there is no `real_x in
    ///   [0, edge]` window where a plain `round(exp(x)*32768)` table stays
    ///   in-range the way `SQUARE_LO`/`ERF_LO` do. A real `x > 0` table
    ///   needs a genuinely different (scaled) encoding, not just the
    ///   correct-formula treatment `bn_scale_k` below got.
    ///
    /// `bn_scale_k` is `EXP_LUT_BN_SCALE_K` (`3276.7184`), NOT the shared
    /// `LUT_BN_SCALE_K` this used to (incorrectly) reuse from `sigmoid()`.
    /// Corrected the same way `tanh()`'s was, once that bug's existence
    /// made "borrowed sigmoid constant, never independently checked" a
    /// pattern to go looking for rather than assume away: `EXP_LUT_BN_SCALE_K`
    /// is `predict_exp_lut_table.py`'s `K_EXP`, fit directly against the
    /// real captured `EXP_LE` table content itself (max deviation 2/32768
    /// across all 513 entries -- see that script's own doc comment), not
    /// inferred from a single BN_MUL_CFG capture the way the old
    /// `LUT_BN_SCALE_K` guess was. This is the table's OWN generating
    /// constant, exactly the "these two numbers must be the same by
    /// construction" relationship `SQUARE_BN_SCALE_K`'s doc comment
    /// describes -- here recovered by fitting a real vendor table instead
    /// of chosen freely, but the role is identical.
    pub fn exp() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::EXP_LE,
            lo_entries: &crate::rocket::lut_tables::EXP_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: EXP_LUT_BN_SCALE_K,
        }
    }

    /// `exp(x)` with the underflow extrapolation tuned so the tail reaches
    /// exactly **zero** at the most negative input an int8 `input_scale`
    /// can express, instead of holding flat at `exp(-5)`.
    ///
    /// SOFTMAX.md §3.3. [`LutTable::exp`] ships
    /// `le_slope_uflow_scale = 0`, a flat clamp, so every input past the
    /// table's `-5` domain edge returns the edge entry -- measured at a
    /// constant `6.74e-3` (`lut_exp_envelope_hw.rs`). In a softmax that is
    /// fatal rather than merely inaccurate: `N` tail keys put
    /// `N * 6.74e-3` of spurious mass in the denominator, 2.6 at `N = 384`
    /// against a true denominator of order 1.
    ///
    /// The slope is a real register, though, and the extrapolation it
    /// drives is a straight line in the table's index space -- measured,
    /// and it runs *through* zero into negative output if the slope is too
    /// steep, which for a probability is worse than the flat clamp. The EW
    /// stage's ReLU does not stop it either: `ew_relu_bypass = 0` on a LUT
    /// task is inert (same file).
    ///
    /// So the slope is tuned to the input domain rather than clamped
    /// afterwards. At an int8 `input_scale` the most negative real input is
    /// `-128 * input_scale`, and a slope that takes the edge entry's 221
    /// counts to zero over exactly that distance leaves the tail
    /// monotonically decreasing, non-negative everywhere, and zero at the
    /// bottom -- for no extra task. Hardware-confirmed at
    /// `input_scale = 1/16`, where this returns `(368, 14)` and the output
    /// reaches 0 at exactly `x = -8.0`.
    ///
    /// Panics unless `128 * input_scale` is past the domain edge by enough
    /// to encode a slope: below that the table never clamps in the first
    /// place (so [`LutTable::exp`] is what you want), and far past it the
    /// ramp is so shallow that it is worse than useless -- a linear decay
    /// over a wide span overestimates `exp`'s own tail badly.
    pub fn exp_with_decaying_tail(input_scale: f32) -> Self {
        const EDGE_COUNTS: f32 = 221.0;
        const SHIFT: u8 = 14;
        let reach = 128.0 * input_scale;
        assert!(
            reach > DOMAIN_EDGE_MAGNITUDE,
            "an int8 input at scale {input_scale} reaches only {reach}, inside the table's              own {DOMAIN_EDGE_MAGNITUDE} domain, so nothing is ever extrapolated and              LutTable::exp is the one to use"
        );
        let distance = (reach - DOMAIN_EDGE_MAGNITUDE) * EXP_LUT_BN_SCALE_K;
        let scale = (EDGE_COUNTS / distance * f32::from(1u16 << SHIFT)).round();
        assert!(
            scale >= 1.0 && scale <= f32::from(u16::MAX),
            "the slope for input_scale {input_scale} encodes as {scale}, outside the              register's 16 bits"
        );
        LutTable {
            le_slope_uflow_scale: scale as u16,
            le_slope_uflow_shift: SHIFT,
            ..LutTable::exp()
        }
    }

    /// `square(x) = x*x`. The first table in this file with no vendor
    /// capture behind it at all -- see `lut_tables::SQUARE_LE`/`_LO`'s own
    /// doc comment for the generation formula and why `bn_scale_k` here
    /// MUST equal `SQUARE_BN_SCALE_K` (the same constant the table
    /// generator used, by construction -- not a coincidence to preserve).
    /// Domain restricted to real `x` in `[-1, 1]` (`SQUARE_BN_SCALE_K`'s
    /// doc comment): `x^2`'s output has no natural ceiling the way
    /// sigmoid/tanh/erf's saturating curves do, so unlike those, this
    /// table is only accurate inside that domain -- flat-clamped
    /// (`le_slope_uflow_scale/shift=0`) rather than tracking the true
    /// (quadratically growing) function beyond it. `ew_op_bypass=1`
    /// matches `tanh()`/`exp()` (2 of 3 real captures use this value) --
    /// hardware-confirmed correct for a self-derived table too
    /// (`tests/ew_square_hw.rs`, green on the first real hardware attempt,
    /// no tuning needed), so this is the default going forward for new
    /// self-derived tables, not just a guess anymore.
    pub fn square() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::SQUARE_LE,
            lo_entries: &crate::rocket::lut_tables::SQUARE_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: SQUARE_BN_SCALE_K,
        }
    }

    /// `erf(x)`. Same self-derived methodology as `square()` -- see
    /// `lut_tables::ERF_LE`/`_LO`'s own doc comment for the generation
    /// formula and why `bn_scale_k` here MUST equal `ERF_BN_SCALE_K`.
    /// Unlike `square()`, no domain-restriction caveat: `erf` saturates
    /// to `(-1, 1)` well within the table's `x` in `[-4, 4]` domain, so
    /// the flat clamp beyond the edge (`le_slope_uflow_scale/shift=0`) is
    /// accurate, not just bounded. `ew_op_bypass=1` per `square()`'s own
    /// hardware confirmation above.
    pub fn erf() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::ERF_LE,
            lo_entries: &crate::rocket::lut_tables::ERF_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: ERF_BN_SCALE_K,
        }
    }

    /// `sqrt(x)`, `x >= 0` only. Same self-derived methodology as
    /// `square()`/`erf()` -- see `lut_tables::SQRT_LE`/`_LO`'s own doc
    /// comment for the generation formula, the domain restriction
    /// (`SQRT_LE`, `x<0`, is placeholder-only: `sqrt` is undefined there,
    /// not just inaccurate the way `square`'s beyond-edge region is), and
    /// why `bn_scale_k` here MUST equal `SQRT_BN_SCALE_K`. Caller must
    /// guarantee non-negative input; this table cannot enforce that.
    pub fn sqrt() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::SQRT_LE,
            lo_entries: &crate::rocket::lut_tables::SQRT_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: SQRT_BN_SCALE_K,
        }
    }

    /// `rsqrt(x) = 1/sqrt(x)`. See `lut_tables::RSQRT_LE`/`_LO`'s own doc
    /// comment for the generation formula and the real, load-bearing
    /// domain restriction: only accurate for `x` in `[1, 16)` --
    /// `rsqrt(x) > 1.0` for `x < 1` exceeds this Q15 encoding's ceiling,
    /// so that region is clamped to `32767` rather than holding real
    /// values, unlike `square()`/`erf()`/`sqrt()` which are accurate
    /// across their entire declared domain. `bn_scale_k` here MUST equal
    /// `RSQRT_BN_SCALE_K`.
    pub fn rsqrt() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::RSQRT_LE,
            lo_entries: &crate::rocket::lut_tables::RSQRT_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: RSQRT_BN_SCALE_K,
        }
    }

    /// `log(x)` (natural log). See `lut_tables::LOG_LE`/`_LO`'s own doc
    /// comment for the generation formula and the real, load-bearing
    /// domain restriction: only accurate for `x` in `[1/e, e)`
    /// (`~[0.368, 2.718)`) -- unlike `rsqrt()` (clamped on one side
    /// only), `log` clamps on BOTH sides (`32767` at and above `e`,
    /// `-32768` at and below `1/e`) since it is unbounded in both
    /// directions and `|log(x)| <= 1.0` is all this Q15 encoding holds.
    /// Both clamps are at least sign-correct. A caller feeding `x` below
    /// `1/e` gets a silent flat `-1.0`, not a large negative number.
    /// `bn_scale_k` here MUST equal `LOG_BN_SCALE_K`.
    pub fn log() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::LOG_LE,
            lo_entries: &crate::rocket::lut_tables::LOG_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: LOG_BN_SCALE_K,
        }
    }

    /// `reciprocal(x) = 1/x`. See `lut_tables::RECIPROCAL_LE`/`_LO`'s own
    /// doc comment for the generation formula and the real, load-bearing
    /// domain restriction: only accurate for `|x|` in `[1, 16)` -- unlike
    /// `log()`/`rsqrt()`, `reciprocal` is odd, so both `LE` and `LO` hold
    /// real (mirror-antisymmetric) data, not a placeholder half; both
    /// clamp near their own zero-crossing where `|reciprocal(x)| > 1.0`
    /// would otherwise overflow this Q15 encoding. `bn_scale_k` here MUST
    /// equal `RECIPROCAL_BN_SCALE_K`.
    pub fn reciprocal() -> Self {
        LutTable {
            le_entries: &crate::rocket::lut_tables::RECIPROCAL_LE,
            lo_entries: &crate::rocket::lut_tables::RECIPROCAL_LO,
            ew_op_bypass: 1,
            le_slope_uflow_scale: 0,
            le_slope_uflow_shift: 0,
            bn_scale_k: RECIPROCAL_BN_SCALE_K,
        }
    }
}

/// Writes one LUT table bank via the auto-incrementing `LUT_ACCESS_DATA`
/// address port: write `LUT_ACCESS_CFG` exactly once (write mode,
/// `table_id`, addr 0), then one `LUT_ACCESS_DATA` write per entry -- no
/// separate address register write between entries, confirmed by the
/// vendor capture never interleaving one (see `LutTable`'s doc comment).
fn push_lut_table(cmds: &mut Vec<RegCmd>, table_id: u32, entries: &[u16; 513]) {
    cmds.push(
        Register::<DpuLutAccessCfg>::new()
            .lut_access_type(Bits::new(1))
            .lut_table_id(Bits::new(table_id))
            .lut_addr(Bits::new(0))
            .build(),
    );
    for &entry in entries.iter() {
        let data = entry as i16 as i32 as u32;
        cmds.push(RegCmd::new(DOMAIN_DPU, REG_DPU_LUT_ACCESS_DATA, data));
    }
}

fn push_lut_tables_and_config(cmds: &mut Vec<RegCmd>, table: LutTable) {
    push_lut_table(cmds, 0, table.le_entries);
    push_lut_table(cmds, 1, table.lo_entries);
    cmds.push(
        Register::<DpuLutCfg>::new()
            .lut_hybrid_priority(Bits::new(1))
            .lut_oflow_priority(Bits::new(1))
            .lut_lo_le_mux(Bits::new(2))
            .build(),
    );
    cmds.push(
        Register::<DpuLutInfo>::new()
            .lut_le_index_select(Bits::new(5))
            .lut_lo_index_select(Bits::new(5))
            .build(),
    );
    cmds.push(
        Register::<DpuLutLeStart>::new()
            .lut_le_start(Bits::new((-16384i32) as u32))
            .build(),
    );
    cmds.push(
        Register::<DpuLutLeEnd>::new()
            .lut_le_end(Bits::new(0))
            .build(),
    );
    cmds.push(
        Register::<DpuLutLoStart>::new()
            .lut_lo_start(Bits::new(0))
            .build(),
    );
    cmds.push(
        Register::<DpuLutLoEnd>::new()
            .lut_lo_end(Bits::new(16384))
            .build(),
    );
    cmds.push(
        Register::<DpuLutLeSlopeScale>::new()
            .lut_le_slope_uflow_scale(Bits::new(table.le_slope_uflow_scale as u32))
            .build(),
    );
    cmds.push(
        Register::<DpuLutLeSlopeShift>::new()
            .lut_le_slope_uflow_shift(Bits::new(table.le_slope_uflow_shift as u32))
            .build(),
    );
    cmds.push(zero::<DpuLutLoSlopeScale>());
    cmds.push(zero::<DpuLutLoSlopeShift>());
}

/// Empirically-fit constant relating a shape's `input_scale` to DPU BN's
/// multiply stage in `build_lut_regcmd`, for `sigmoid()` only now --
/// reverse-engineered from 5 independent int8-quantized `rknn-toolkit2`
/// SIGMOID captures at different calibration scales (see `lut_bn_mul`'s
/// doc comment and `rknpu-spelunking/NOTES.md`). Not a documented hardware
/// constant. Both `tanh()` and `exp()` used to reuse this on unconfirmed
/// cross-fingers evidence, until a real oracle-based hardware test showed
/// that was wrong for `tanh()`; see `TANH_LUT_BN_SCALE_K`/
/// `EXP_LUT_BN_SCALE_K` for their own independently-fit replacements.
const LUT_BN_SCALE_K: f32 = 2596.513;

/// `exp()`'s own `bn_scale_k`, replacing the borrowed `LUT_BN_SCALE_K`
/// above. Unlike `TANH_LUT_BN_SCALE_K`/`SQUARE_BN_SCALE_K` (fit via a
/// fresh hardware sweep / chosen freely for a self-derived table), this
/// is `predict_exp_lut_table.py`'s `K_EXP` -- reverse-engineered by
/// fitting the formula `table[i] = round(exp(x_fixed(i)/K)*32768)`
/// directly against `EXP_LE`'s own real captured 513-entry content (max
/// deviation 2/32768 across every entry, see that script's own doc
/// comment), not against a BN_MUL_CFG register value. Since `EXP_LE`'s
/// content and the real hardware's BN_MUL stage must agree on the same
/// domain mapping to compose correctly (`SQUARE_BN_SCALE_K`'s doc comment
/// explains why `bn_scale_k` and a table's generating `K` are one number,
/// not two), this is the correct value to feed `lut_bn_mul`, not the
/// borrowed sigmoid constant that happened to look "close enough" from a
/// single ambiguous data point.
const EXP_LUT_BN_SCALE_K: f32 = 3276.7184;

/// `tanh()`'s own independently-fit counterpart to `LUT_BN_SCALE_K`.
/// Derivation, mirroring the original sigmoid sweep exactly (same 5
/// calibration arrays -- `rknpu-spelunking/build/calib{0,1,2,3,4}.npy`,
/// reused verbatim since they're just generic `(1,3,32,32)` float32
/// arrays, model-independent -- new `config.tanh.w8a8.v{1,2,3,4}.toml` +
/// the pre-existing `config.tanh.w8a8.toml`, built via `rknn-convert`,
/// decoded with `scripts/decode_regcmd.py`, real `input_scale`/
/// `zero_point` per point recovered via `RKNN.hybrid_quantization_step1`
/// on the same 5 datasets):
///
/// | scale        | zero_point | BN_MUL_CFG   | operand | shift |
/// |--------------|------------|--------------|---------|-------|
/// | 0.0246581620 | -2         | 0x42e30700   | 17123   | 7     |
/// | 0.0058786308 | 42         | 0x7f920a00   | 32658   | 10    |
/// | 0.0011761119 | 42         | 0x66170c00   | 26135   | 12    |
/// | 0.0125490196 | -128       | 0x44150800   | 17429   | 8     |
/// | 0.0125490196 | 127        | 0x44150800   | 17429   | 8     |
///
/// Every `K` in `[5425.132, 5425.254]` bit-exact-reconstructs all 5
/// `(operand, shift)` pairs through the same normalization `lut_bn_mul`
/// already uses (`shift = 14 - floor(log2(scale*K))`,
/// `operand = round(scale*K*2^shift)`) -- as tight and "not approximate
/// agreement" as `LUT_BN_SCALE_K`'s own sigmoid fit. `5425.193` (the
/// midpoint) is used here. Notably NOT simply `2 * LUT_BN_SCALE_K`
/// (`5193.026`) -- close, but tanh really does need its own constant, not
/// a derived multiple of sigmoid's.
///
/// Side finding from the same sweep: unlike sigmoid's documented ~1/16
/// discrepancy at `zero_point=42` (see `lut_bn_alu`'s doc comment), both
/// of tanh's `zero_point=42` points above match `lut_bn_alu`'s plain
/// formula exactly -- that discrepancy looks sigmoid-capture-specific,
/// not a general gap in the ALU formula.
const TANH_LUT_BN_SCALE_K: f32 = 5425.193;

/// `square()`'s `bn_scale_k`. Unlike `LUT_BN_SCALE_K`/`TANH_LUT_BN_SCALE_K`
/// (both reverse-engineered from real captures via a calibration sweep,
/// fit to match hardware that already existed), this constant and
/// `lut_tables::SQUARE_LE`/`_LO`'s own generation formula were chosen
/// together, by this crate, with no capture to fit against: `real_x =
/// x_fixed / SQUARE_BN_SCALE_K` is the domain mapping the table generator
/// used to compute `x^2`, and `bn_scale_k=SQUARE_BN_SCALE_K` here tells
/// `lut_bn_mul` to convert a real tensor value into the fixed domain
/// using that exact same mapping -- so the composition (BN_MUL's
/// quantization-scale-to-fixed-domain conversion, then the table lookup)
/// reproduces `x^2` by construction, not by a fitted coincidence. Keep
/// this equal to whatever `K` the table itself was generated with if
/// either ever changes -- they are one number, not two that happen to
/// agree. `16384` puts the real domain edge at `x=+-1.0` (`16384/K`).
const SQUARE_BN_SCALE_K: f32 = 16384.0;

/// `erf()`'s `bn_scale_k`, same "chosen together with the table generator,
/// not fit against a capture" status as `SQUARE_BN_SCALE_K` (see that
/// constant's own doc comment -- the reasoning is identical here). `4096`
/// puts the real domain edge at `x=+-4.0`.
const ERF_BN_SCALE_K: f32 = 4096.0;

/// `sqrt()`'s `bn_scale_k`, same "chosen together with the table
/// generator" status as `SQUARE_BN_SCALE_K`/`ERF_BN_SCALE_K`. `16384`
/// puts the real domain edge at `x=1.0`, matching `SQUARE_BN_SCALE_K`
/// exactly (`sqrt`'s domain choice mirrors `square`'s, inverted).
const SQRT_BN_SCALE_K: f32 = 16384.0;

/// `rsqrt()`'s `bn_scale_k`, same "chosen together with the table
/// generator" status as the constants above. `1024` puts the real domain
/// edge at `x=16.0` (`RSQRT_LE`/`_LO`'s doc comment covers why the domain
/// choice itself, not just this constant, is the interesting part here).
const RSQRT_BN_SCALE_K: f32 = 1024.0;

/// `log()`'s `bn_scale_k`, same "chosen together with the table
/// generator" status as the constants above. `4096` puts the real domain
/// edge at `x=4.0`, matching `ERF_BN_SCALE_K` (`LOG_LE`/`_LO`'s doc
/// comment covers why only part of that domain holds real values).
const LOG_BN_SCALE_K: f32 = 4096.0;

/// Magnitude of the LE table's real domain edge, `16384 / EXP_LUT_BN_SCALE_K`.
///
/// Measured exactly: at `input_scale = 1` the output tracks `exp` down to
/// `-5.00` and is constant below it (`lut_exp_envelope_hw.rs`).
const DOMAIN_EDGE_MAGNITUDE: f32 = 5.0;

/// `reciprocal()`'s `bn_scale_k`, same "chosen together with the table
/// generator" status as the constants above. `1024` puts the real domain
/// edge at `x=+-16.0`, matching `RSQRT_BN_SCALE_K` (`RECIPROCAL_LE`/`_LO`'s
/// doc comment covers why only `|x|` in `[1, 16)` holds real values).
const RECIPROCAL_BN_SCALE_K: f32 = 1024.0;

/// `BN_MUL_OPERAND`/`BN_MUL_SHIFT` for `build_lut_regcmd`:
/// `multiplier = input_scale * k`, normalized (standard mantissa/exponent
/// split) so `operand = round(multiplier * 2^shift)` lands in
/// `[16384, 32768)`. `k` is `LutTable::bn_scale_k` -- NOT a single
/// function-independent constant, see that field's doc comment --
/// reconstructs the captured register values exactly across all known
/// data points for a given `k` (see the call site's doc comment for which
/// zero points were used and the caveat on `lut_bn_alu`).
fn lut_bn_mul(input_scale: f32, k: f32) -> (u32, u32) {
    let multiplier = input_scale * k;
    let e = multiplier.log2().floor() as i32;
    let shift = 14 - e;
    let operand = (multiplier * 2f32.powi(shift)).round() as u32;
    (operand, shift as u32)
}

/// `BN_ALU_OPERAND` for `build_lut_regcmd`: `-real_zero_point *
/// bn_mul_operand`. Exact for 3 of 5 known sigmoid data points; an
/// unresolved ~1/16 discrepancy showed up for the other 2 (both
/// `real_zero_point == 42`) -- see the call site's doc comment. Always
/// exactly right when `real_zero_point == 0`. NOT reproduced by tanh's
/// own independent 5-point sweep (`TANH_LUT_BN_SCALE_K`'s doc comment) --
/// both of tanh's `zero_point=42` points matched this plain formula
/// exactly, so the discrepancy looks specific to the original sigmoid
/// captures, not a general property of this formula.
fn lut_bn_alu(real_zero_point: i32, bn_mul_operand: u32) -> u32 {
    let alu = -(real_zero_point as i64) * (bn_mul_operand as i64);
    alu as i32 as u32
}

fn lut_bn_alu_supports_zero_point(real_zero_point: i32) -> bool {
    // Exact against the current captured data set for -128, -2, and 127.
    // Zero is exact by construction because the ALU operand is 0 regardless
    // of the multiply operand. Known bad captures exist for 42.
    matches!(real_zero_point, -128 | -2 | 0 | 127)
}

/// `OUT_CVT_SCALE`/`OUT_CVT_SHIFT` for `build_lut_regcmd`.
/// `build_conv_cna_core_dpu_dpu_rdma`'s normal `out_scale`/`out_shift`
/// computation targets a raw conv accumulator's magnitude (via
/// `conv_scale = input_scale*weights_scale/output_scale`) -- the wrong
/// domain entirely for a LUT table's own already-normalized output
/// (`lut_tables.rs`'s entries represent `real_value * 32768`, a fixed
/// Q15-like encoding independent of this op's quantization params).
/// Reverse-engineered from the same 4 int8-quantized captures used for
/// `lut_bn_mul`: `multiplier = 1.0 / (32768.0 * output_scale)`, normalized
/// the same way (`shift = 14 - floor(log2(multiplier))`, `operand =
/// round(multiplier * 2^shift)`) -- reconstructs all 4 captured
/// `OUT_CVT_SCALE` values closely (all `OUT_CVT_SHIFT=21` in this
/// output_scale range, itself a consequence of the shared normalization
/// formula rather than a separately-confirmed constant).
fn lut_out_cvt(output_scale: f32) -> (u32, u32) {
    let multiplier = 1.0 / (32768.0 * output_scale);
    let e = multiplier.log2().floor() as i32;
    let shift = 14 - e;
    let operand = (multiplier * 2f32.powi(shift)).round() as u32;
    (operand, shift as u32)
}

/// The `BN_MUL` operand a LUT task programs for `input_scale`, which a
/// caller needs to build a **per-channel** ALU operand plane.
///
/// `lut_bn_alu`'s own formula for the register-sourced case is
/// `-zero_point * bn_mul_operand`: the operand is pre-scaled by the
/// multiplier, because the add lands after the multiply (measured, S1).
/// A per-channel version is the same arithmetic with the row's own
/// subtrahend in place of the scalar zero point, so the caller needs this
/// number.
///
/// SOFTMAX.md §7's `exp` pass uses it that way: the plane carries
/// `-m_code * bn_mul_operand` per row, which is how the per-row maximum is
/// subtracted inside the `exp` task rather than in a stage of its own.
pub fn lut_bn_mul_operand(input_scale: f32, table: LutTable) -> u32 {
    lut_bn_mul(input_scale, table.bn_scale_k).0
}

/// Logical shape for a standalone DPU LUT pass -- the only LUT-activation
/// path this crate builds, matching the vendor compiler's decoded
/// sigmoid/tanh routing (confirmed via live hardware trace of the vendor
/// runtime itself, see `rknpu-spelunking/NOTES.md`): DPU runs in flying
/// mode, DPU_RDMA/MRDMA supplies the input tensor directly from memory,
/// and CNA/CORE are not kicked. Chain a real conv task (with
/// `Activation::None`) into this via `build_conv_then_lut_regcmd` for a
/// conv-then-sigmoid/tanh pipeline -- LUT activations are never fused
/// into the conv's own DPU pass, unlike `Relu`/`Relux`.
#[derive(Clone, Copy)]
pub struct LutShape {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub input_zero_point: u32,
    pub output_zero_point: u32,
    /// Quantization scale for the bytes read by DPU_RDMA/MRDMA.
    pub input_scale: f32,
    /// Quantization scale for the bytes written by DPU.
    pub output_scale: f32,
}

pub struct LutBuffers {
    pub input_addr: u32,
    pub output_addr: u32,
}

// This builds a fixed, straight-line hardware register program; converting
// it to a `vec![]` literal would mean hand-transcribing every push argument,
// which is exactly the kind of copy/reorder mistake that produces a silently
// wrong register value.
#[allow(clippy::vec_init_then_push)]
pub fn build_lut_regcmd(shape: &LutShape, bufs: &LutBuffers, table: LutTable) -> Vec<RegCmd> {
    if let Err(refusal) =
        crate::rocket::elementwise::validate_ew_geometry(shape.width, shape.height, shape.channels)
    {
        panic!("build_lut_regcmd: {refusal}");
    }

    const FEATURE_ATOMIC_SIZE: u32 = 16;

    let task_channels = shape
        .channels
        .max(FEATURE_ATOMIC_SIZE)
        .next_multiple_of(FEATURE_ATOMIC_SIZE);
    // `DPU_DST_SURF_STRIDE` and `DPU_SURFACE_ADD` count 16-byte feature
    // atoms, not bytes, so a surface is `width * height` atoms and the
    // channel count does not enter. This used to multiply by
    // `task_channels`, which is a no-op for a single-surface cube and 16x
    // too large for every other one: at `channels = 32` the second surface
    // was addressed 8 KiB out and never written at all. Every LUT test in
    // this crate used `channels <= 16` (`conv_then_lut_hw.rs` uses 1), so
    // nothing exercised it until ROADMAP Phase 1 needed a real tensor's
    // channel count. `tests/lut_multi_surface_hw.rs` is the gate.
    //
    // `elementwise.rs` (`output_area`, gated across 2 and 8 surfaces by
    // `ew_binary_hw.rs`) and `pooling.rs` (`(width * ATOMIC_K_SIZE *
    // height) / FEATURE_ATOMIC_SIZE`, both constants 16, capture-derived)
    // are the two independent statements of the same rule, and a full
    // register diff of this builder against `build_unary_regcmd` at
    // `channels = 32` showed identical register *sets* with this the only
    // unexplained value difference.
    let surface_stride = shape.width * shape.height;
    let out_offset = shape.output_zero_point.wrapping_sub(0x80);
    let (bn_mul_operand, bn_mul_shift) = lut_bn_mul(shape.input_scale, table.bn_scale_k);
    let real_zero_point = shape.input_zero_point.wrapping_sub(0x80) as i8 as i32;
    assert!(
        lut_bn_alu_supports_zero_point(real_zero_point),
        "build_lut_regcmd: only input_zero_point values whose decoded signed zero point is one of \
         -128, -2, 0, or 127 are supported for now; got raw input_zero_point={} (decoded {})",
        shape.input_zero_point,
        real_zero_point
    );
    let bn_alu_operand = lut_bn_alu(real_zero_point, bn_mul_operand);
    let (out_cvt_scale, out_cvt_shift) = lut_out_cvt(shape.output_scale);

    let mut cmds = Vec::new();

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
            .bn_mul_shift_value_neg(Bits::new(bn_mul_shift))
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
            .dst_surf_stride(Bits::new(surface_stride))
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
            .bn_alu_algo(Bits::new(2))
            .bn_alu_src(Bits::new(0))
            .bn_relu_bypass(Bits::new(1))
            .bn_mul_bypass(Bits::new(0))
            .bn_alu_bypass(Bits::new(0))
            .bn_bypass(Bits::new(0))
            .build(),
    );
    cmds.push(
        Register::<DpuBnAluCfg>::new()
            .bn_alu_operand(Bits::new(bn_alu_operand))
            .build(),
    );
    cmds.push(
        Register::<DpuBnMulCfg>::new()
            .bn_mul_operand(Bits::new(bn_mul_operand))
            .bn_mul_shift_value(Bits::new(bn_mul_shift))
            .bn_mul_src(Bits::new(0))
            .bn_truncate_src(Bits::new(0))
            .build(),
    );
    cmds.push(zero::<DpuBnReluxCmpValue>());

    cmds.push(
        Register::<DpuEwCfg>::new()
            .ew_relu_bypass(Bits::new(1))
            .ew_op_cvt_bypass(Bits::new(1))
            .ew_lut_bypass(Bits::new(0))
            .ew_op_bypass(Bits::new(table.ew_op_bypass as u32))
            .ew_bypass(Bits::new(0))
            .build(),
    );
    cmds.push(zero::<DpuEwCvtOffsetValue>());
    cmds.push(
        Register::<DpuEwCvtScaleValue>::new()
            .ew_op_cvt_scale(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuEwReluxCmpValue>());

    cmds.push(
        Register::<DpuOutCvtOffset>::new()
            .out_cvt_offset(Bits::new(out_offset))
            .build(),
    );
    cmds.push(
        Register::<DpuOutCvtScale>::new()
            .out_cvt_scale(Bits::new(out_cvt_scale))
            .build(),
    );
    cmds.push(
        Register::<DpuOutCvtShift>::new()
            .out_cvt_shift(Bits::new(out_cvt_shift))
            .build(),
    );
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
            .surf_add(Bits::new(surface_stride))
            .build(),
    );
    cmds.push(zero::<DpuReserved40c4>());

    push_lut_tables_and_config(&mut cmds, table);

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

/// A standalone LUT pass whose output is the table's own **Q15 integer**,
/// written as `int16` with the output converter at identity.
///
/// SOFTMAX.md §9's remaining question, made concrete. Probe S3 measured
/// that `OUT_CVT` is an integer multiply-shift, so a Q15 entry cannot
/// become a fraction inside the task: at `(1, 15)` the entry for `exp(0)`
/// survives as 1.0 and every smaller one underflows to 0. An int8 output
/// is worse still -- 128 levels for a probability in `[0, 1]`, which is
/// coarser than the tail this design has to resolve.
///
/// Carrying the Q15 integer instead costs nothing arithmetically, because
/// softmax is a ratio: a constant 32768 in both the numerator and the
/// denominator cancels. §2.2's sum reduction is a convolution, and the
/// DPU's int32 accumulator has room for `N` fifteen-bit addends.
///
/// Differences from [`build_lut_regcmd`], which are the whole content:
/// `out_precision` is 1 ("Integer 16bit"), `BS_OW_CFG.size_e` is 1 (the
/// value `conv.rs`'s `bs_ow_size_e` gives every non-accumulator two-byte
/// rung), and `OUT_CVT` is `(offset 0, scale 1, shift 0)`. The input side
/// is untouched -- still int8 at `shape.input_scale`, still the same table
/// and the same `lut_bn_mul`. `shape.output_scale` and
/// `shape.output_zero_point` are **ignored**.
///
pub fn build_lut_q15_regcmd(shape: &LutShape, bufs: &LutBuffers, table: LutTable) -> Vec<RegCmd> {
    build_lut_q15_regcmd_with_plane(shape, bufs, table, 0)
}

/// [`build_lut_q15_regcmd`] with its BN **ALU** operand taken per channel
/// from NRDMA at `plane_addr` rather than from the config register.
///
/// This is SOFTMAX.md §7's `exp` pass as that section always wrote it: the
/// plane carries `-m_code * lut_bn_mul_operand(..)` for each row, so the
/// per-row maximum is subtracted *inside* the `exp` task. S5's first
/// attempt gave the subtraction a stage of its own, with the fp16 scores
/// quantized to int8 on the way, and that stage hung at the watchdog -- a
/// DPU task reading fp16 and writing int8 is a mixed-precision shape
/// nothing in this crate drives. This instead applies the plane S1
/// measured to the datapath the LUT already runs on, and removes a stage
/// rather than adding one.
///
/// A `plane_addr` of zero keeps the config-register operand, and the int8
/// zero-point formula with it.
// Straight-line hardware register program; hand-transcribing it into a
// `vec![]` literal risks a copy/reorder mistake silently miscoding a register.
#[allow(clippy::vec_init_then_push)]
pub fn build_lut_q15_regcmd_with_plane(
    shape: &LutShape,
    bufs: &LutBuffers,
    table: LutTable,
    plane_addr: u32,
) -> Vec<RegCmd> {
    let per_channel = plane_addr != 0;
    assert!(
        shape.width > 0 && shape.height > 0 && shape.channels > 0,
        "build_lut_q15_regcmd: width, height, and channels must be nonzero"
    );

    const FEATURE_ATOMIC_SIZE: u32 = 16;

    let task_channels = shape
        .channels
        .max(FEATURE_ATOMIC_SIZE)
        .next_multiple_of(FEATURE_ATOMIC_SIZE);
    // `DPU_DST_SURF_STRIDE` and `DPU_SURFACE_ADD` count 16-byte feature
    // atoms, not bytes, so a surface is `width * height` atoms and the
    // channel count does not enter. This used to multiply by
    // `task_channels`, which is a no-op for a single-surface cube and 16x
    // too large for every other one: at `channels = 32` the second surface
    // was addressed 8 KiB out and never written at all. Every LUT test in
    // this crate used `channels <= 16` (`conv_then_lut_hw.rs` uses 1), so
    // nothing exercised it until ROADMAP Phase 1 needed a real tensor's
    // channel count. `tests/lut_multi_surface_hw.rs` is the gate.
    //
    // `elementwise.rs` (`output_area`, gated across 2 and 8 surfaces by
    // `ew_binary_hw.rs`) and `pooling.rs` (`(width * ATOMIC_K_SIZE *
    // height) / FEATURE_ATOMIC_SIZE`, both constants 16, capture-derived)
    // are the two independent statements of the same rule, and a full
    // register diff of this builder against `build_unary_regcmd` at
    // `channels = 32` showed identical register *sets* with this the only
    // unexplained value difference.
    let surface_stride = shape.width * shape.height;
    // No output zero point and no output scale: the point of this
    // variant is that the table's own Q15 integer reaches memory
    // untouched, so the converter sits at identity.
    let out_offset = 0;
    let (bn_mul_operand, bn_mul_shift) = lut_bn_mul(shape.input_scale, table.bn_scale_k);
    let real_zero_point = shape.input_zero_point.wrapping_sub(0x80) as i8 as i32;
    assert!(
        lut_bn_alu_supports_zero_point(real_zero_point),
        "build_lut_q15_regcmd: only input_zero_point values whose decoded signed zero point is one of \
         -128, -2, 0, or 127 are supported for now; got raw input_zero_point={} (decoded {})",
        shape.input_zero_point,
        real_zero_point
    );
    let bn_alu_operand = lut_bn_alu(real_zero_point, bn_mul_operand);
    let (out_cvt_scale, out_cvt_shift) = (1, 0);
    // **The two-byte writer's surface multiplier.** Measured: at 64
    // channels -- eight int16 surfaces -- `surf_add = surface_stride`
    // writes only 40 of them, while `surface_stride * 2` writes all 64
    // (`the_q15_writer_channel_map`). The fp32 plane gather needed the same
    // 2 (`bn_plane::PlaneElement::Fp32`), and every builder in this crate
    // that uses a bare `surface_stride` has `fp32tofp16_en` *set*, so the
    // rule that fits all of them is: the multiplier is 2 when the
    // narrowing bit is clear and the writer emits the wider datapath
    // element, and 1 when it is set. `conv.rs`'s int4 note predicted the
    // pair -- "the float path's natural 1 and 2x".
    let surf_add_multiplier = 2;

    let mut cmds = Vec::new();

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
            .out_precision(Bits::new(1))
            .bn_mul_shift_value_neg(Bits::new(bn_mul_shift))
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
            .dst_surf_stride(Bits::new(surface_stride))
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
            // `conv.rs`'s `bs_ow_size_e` else-branch, the value every
            // non-accumulator two-byte rung uses.
            .size_e_0(Bits::new(1))
            .size_e_1(Bits::new(1))
            .size_e_2(Bits::new(1))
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
            .bn_alu_algo(Bits::new(2))
            .bn_alu_src(Bits::new(u32::from(per_channel)))
            .bn_relu_bypass(Bits::new(1))
            .bn_mul_bypass(Bits::new(0))
            .bn_alu_bypass(Bits::new(0))
            .bn_bypass(Bits::new(0))
            .build(),
    );
    cmds.push(
        Register::<DpuBnAluCfg>::new()
            // Ignored when the source is NRDMA, so a per-channel plane
            // leaves it zero rather than leaving a stale scalar that would
            // make a passing result ambiguous (S1's rule).
            .bn_alu_operand(Bits::new(if per_channel { 0 } else { bn_alu_operand }))
            .build(),
    );
    cmds.push(
        Register::<DpuBnMulCfg>::new()
            .bn_mul_operand(Bits::new(bn_mul_operand))
            .bn_mul_shift_value(Bits::new(bn_mul_shift))
            .bn_mul_src(Bits::new(0))
            .bn_truncate_src(Bits::new(0))
            .build(),
    );
    cmds.push(zero::<DpuBnReluxCmpValue>());

    cmds.push(
        Register::<DpuEwCfg>::new()
            .ew_relu_bypass(Bits::new(1))
            .ew_op_cvt_bypass(Bits::new(1))
            .ew_lut_bypass(Bits::new(0))
            .ew_op_bypass(Bits::new(table.ew_op_bypass as u32))
            .ew_bypass(Bits::new(0))
            .build(),
    );
    cmds.push(zero::<DpuEwCvtOffsetValue>());
    cmds.push(
        Register::<DpuEwCvtScaleValue>::new()
            .ew_op_cvt_scale(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuEwReluxCmpValue>());

    cmds.push(
        Register::<DpuOutCvtOffset>::new()
            .out_cvt_offset(Bits::new(out_offset))
            .build(),
    );
    cmds.push(
        Register::<DpuOutCvtScale>::new()
            .out_cvt_scale(Bits::new(out_cvt_scale))
            .build(),
    );
    cmds.push(
        Register::<DpuOutCvtShift>::new()
            .out_cvt_shift(Bits::new(out_cvt_shift))
            .build(),
    );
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
            .surf_add(Bits::new(surface_stride * surf_add_multiplier))
            .build(),
    );
    cmds.push(zero::<DpuReserved40c4>());

    push_lut_tables_and_config(&mut cmds, table);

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
    cmds.push(
        Register::<DpuRdmaNrdmaCfg>::new()
            // Bit 0 is the ALU operand. Derived from the same flag that
            // engages the stage, so a fetch cannot be left on without a
            // consumer (ISSUES.md C8).
            .nrdma_data_use(Bits::new(u32::from(per_channel)))
            .build(),
    );
    cmds.push(
        Register::<DpuRdmaBnBaseAddr>::new()
            .bn_base_addr(Bits::new(plane_addr))
            .build(),
    );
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

/// Logical shape for an **fp16** standalone DPU LUT pass.
///
/// [`LutShape`] and [`build_lut_regcmd`] are int8 throughout: neither
/// programs `in_precision`, `out_precision`, `proc_precision` or
/// `mrdma_fp16tofp32_en` anywhere, so all four sit at 0 -- "Integer 8bit"
/// -- and the shape carries int8 zero points and quantization scales to
/// match. Every LUT table in this module has only ever run that way.
///
/// SOFTMAX.md needs the other one. Its `exp` step consumes a matmul's fp16
/// score cube, so this is that variant: the same table, the same domain
/// recipe, the same `lut_bn_mul`, with the four precision fields set the
/// way [`crate::rocket::elementwise::build_unary_regcmd`] sets them for its
/// own fp16 datapath.
///
/// Two int8 concepts drop out rather than carrying over. There is no input
/// zero point to subtract, so the BN ALU operand is 0 -- which also steps
/// around `lut_bn_alu`'s unresolved 1/16 discrepancy at
/// `real_zero_point == 42`, since zero is the one value that formula is
/// exact for by construction. And there is no output quantization to undo,
/// so the output converter's only remaining job is the table's own Q15
/// encoding, `lut_out_cvt(1.0)`.
///
/// `input_scale` therefore stops being a quantization parameter and becomes
/// what SOFTMAX.md section 3 wants it for: a free multiplier on the real
/// input, `exp(x * input_scale)`, which trades the table's resolution for
/// its domain.
///
/// **Status: unmeasured before probe S3.** Whether the LUT block reads an
/// fp32 datapath value as an index the way it reads a scaled int8 is the
/// question `lut_exp_fp16_hw.rs` exists to answer.
#[derive(Clone, Copy)]
pub struct LutFp16Shape {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// Multiplier applied to the real input before the table is indexed,
    /// so the task computes `exp(x * input_scale)` over a real domain of
    /// `[-16384 / (input_scale * bn_scale_k), 0)` on the LE side.
    pub input_scale: f32,
}

// Straight-line hardware register program; hand-transcribing it into a
// `vec![]` literal risks a copy/reorder mistake silently miscoding a register.
#[allow(clippy::vec_init_then_push)]
pub fn build_lut_fp16_regcmd(
    shape: &LutFp16Shape,
    bufs: &LutBuffers,
    table: LutTable,
) -> Vec<RegCmd> {
    assert!(
        shape.width > 0 && shape.height > 0 && shape.channels > 0,
        "build_lut_fp16_regcmd: width, height, and channels must be nonzero"
    );

    const FEATURE_ATOMIC_SIZE: u32 = 16;

    let task_channels = shape
        .channels
        .max(FEATURE_ATOMIC_SIZE)
        .next_multiple_of(FEATURE_ATOMIC_SIZE);
    // `DPU_DST_SURF_STRIDE` and `DPU_SURFACE_ADD` count 16-byte feature
    // atoms, not bytes, so a surface is `width * height` atoms and the
    // channel count does not enter. This used to multiply by
    // `task_channels`, which is a no-op for a single-surface cube and 16x
    // too large for every other one: at `channels = 32` the second surface
    // was addressed 8 KiB out and never written at all. Every LUT test in
    // this crate used `channels <= 16` (`conv_then_lut_hw.rs` uses 1), so
    // nothing exercised it until ROADMAP Phase 1 needed a real tensor's
    // channel count. `tests/lut_multi_surface_hw.rs` is the gate.
    //
    // `elementwise.rs` (`output_area`, gated across 2 and 8 surfaces by
    // `ew_binary_hw.rs`) and `pooling.rs` (`(width * ATOMIC_K_SIZE *
    // height) / FEATURE_ATOMIC_SIZE`, both constants 16, capture-derived)
    // are the two independent statements of the same rule, and a full
    // register diff of this builder against `build_unary_regcmd` at
    // `channels = 32` showed identical register *sets* with this the only
    // unexplained value difference.
    let surface_stride = shape.width * shape.height;
    // fp16 has no zero point to subtract and no output quantization to
    // undo, so both of the int8 path's offsets are zero and the output
    // converter's only job is to undo the table's own Q15 encoding -- hence
    // `lut_out_cvt(1.0)`, which is where its `real_value * 32768` entries
    // become real values again.
    let (bn_mul_operand, bn_mul_shift) = lut_bn_mul(shape.input_scale, table.bn_scale_k);
    let out_offset = 0;
    let bn_alu_operand = 0;
    let (out_cvt_scale, out_cvt_shift) = lut_out_cvt(1.0);

    let mut cmds = Vec::new();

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
            .bn_mul_shift_value_neg(Bits::new(bn_mul_shift))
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
            .dst_surf_stride(Bits::new(surface_stride))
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
            .bn_alu_algo(Bits::new(2))
            .bn_alu_src(Bits::new(0))
            .bn_relu_bypass(Bits::new(1))
            .bn_mul_bypass(Bits::new(0))
            .bn_alu_bypass(Bits::new(0))
            .bn_bypass(Bits::new(0))
            .build(),
    );
    cmds.push(
        Register::<DpuBnAluCfg>::new()
            .bn_alu_operand(Bits::new(bn_alu_operand))
            .build(),
    );
    cmds.push(
        Register::<DpuBnMulCfg>::new()
            .bn_mul_operand(Bits::new(bn_mul_operand))
            .bn_mul_shift_value(Bits::new(bn_mul_shift))
            .bn_mul_src(Bits::new(0))
            .bn_truncate_src(Bits::new(0))
            .build(),
    );
    cmds.push(zero::<DpuBnReluxCmpValue>());

    cmds.push(
        Register::<DpuEwCfg>::new()
            .ew_relu_bypass(Bits::new(1))
            .ew_op_cvt_bypass(Bits::new(1))
            .ew_lut_bypass(Bits::new(0))
            .ew_op_bypass(Bits::new(table.ew_op_bypass as u32))
            .ew_bypass(Bits::new(0))
            .build(),
    );
    cmds.push(zero::<DpuEwCvtOffsetValue>());
    cmds.push(
        Register::<DpuEwCvtScaleValue>::new()
            .ew_op_cvt_scale(Bits::new(1))
            .build(),
    );
    cmds.push(zero::<DpuEwReluxCmpValue>());

    cmds.push(
        Register::<DpuOutCvtOffset>::new()
            .out_cvt_offset(Bits::new(out_offset))
            .build(),
    );
    cmds.push(
        Register::<DpuOutCvtScale>::new()
            .fp32tofp16_en(Bits::new(1))
            .out_cvt_scale(Bits::new(out_cvt_scale))
            .build(),
    );
    cmds.push(
        Register::<DpuOutCvtShift>::new()
            .out_cvt_shift(Bits::new(out_cvt_shift))
            .build(),
    );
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
            .surf_add(Bits::new(surface_stride))
            .build(),
    );
    cmds.push(zero::<DpuReserved40c4>());

    push_lut_tables_and_config(&mut cmds, table);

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

/// DMA addresses for a conv-then-LUT-activation pipeline. `Relu`/`Relux`
/// fuse into the conv's own DPU pass but sigmoid/tanh never do -- confirmed
/// by live hardware tracing of the vendor runtime itself
/// (`rknpu-spelunking/NOTES.md`), which showed a real separate task
/// reading the conv's output back from memory, not on-chip pipelining, and
/// reproduced across a real 47-point geometry/precision sweep of static
/// compiles (`iree-rocket-design-spike/DESIGN_NOTES.md`'s "Conv+LUT fusion
/// sweep" section) -- every capture split into two tasks, none fused.
/// `intermediate_addr` is that real round-trip buffer: pure inter-task DMA
/// memory the CPU never touches, so it doesn't need `prep_bo()`/`fini_bo()`
/// the way a job-boundary buffer would.
pub struct ConvThenLutBuffers {
    pub input_addr: u32,
    pub weights_addr: u32,
    pub bias_addr: u32,
    pub intermediate_addr: u32,
    pub output_addr: u32,
}

/// Builds a conv task (forced `Activation::None` -- LUT activations are
/// never fused into the conv's own DPU pass, see `ConvThenLutBuffers`'s
/// doc comment) chained into a standalone LUT task, matching the vendor
/// runtime's own real routing for conv->sigmoid/tanh. Returns
/// `(conv_cmds, lut_cmds)` -- submit both as one multi-task job via
/// `device::submit_tasks(fd, &[(conv_cmd_addr, conv_cmds.len() as u32), \
/// (lut_cmd_addr, lut_cmds.len() as u32)], ...)`, not as two separate
/// jobs (the kernel dispatches task 2 only after task 1's own hardware
/// completion IRQ fires, so no CPU-side wait on `intermediate_addr` is
/// needed in between -- see `submit_tasks`'s doc comment).
pub fn build_conv_then_lut_regcmd(
    conv_shape: &conv::Shape,
    kernels: Kernels,
    lut_shape: &LutShape,
    table: LutTable,
    bufs: &ConvThenLutBuffers,
) -> (Vec<RegCmd>, Vec<RegCmd>) {
    assert!(
        matches!(conv_shape.activation, conv::Activation::None),
        "build_conv_then_lut_regcmd: conv_shape.activation must be Activation::None -- \
         LUT activations always run as a separate task, never fused into the conv's own DPU pass"
    );
    let mut conv_tasks = ConvPlan::new(*conv_shape, kernels).programs_with_buffers(conv::Buffers {
        input: bufs.input_addr,
        weights: bufs.weights_addr,
        bias: bufs.bias_addr,
        output: bufs.intermediate_addr,
    });
    assert_eq!(
        conv_tasks.len(),
        1,
        "build_conv_then_lut_regcmd: conv requires {} CBUF height splits; not supported by \
         this single-task LUT pipeline",
        conv_tasks.len()
    );
    let conv_cmds = conv_tasks.remove(0);
    // NOT a push_kick() call here, deliberately: ConvPlan::programs_with_buffers
    // already ends this task with its own PC trailer
    // (PCTrailer::operation_enable(PCOperationMask::CONVOLUTION), exactly
    // CNA|CORE|DPU|DPU_RDMA -- see conv.rs's tile builder). An earlier
    // version of this function pushed a second, redundant kick here, carried
    // over from an early multi-stage builder whose first stage did not
    // self-kick. There the caller-supplied kick was the only kick, not a
    // second one.
    // PC_OPERATION_ENABLE is edge-triggered, not passive state: writing it
    // twice re-kicks the same blocks immediately after the first, which is
    // what a real RK3588 run of this exact double-kick shape showed --
    // job completes, no hang, but the result comes back zeroed.
    let lut_cmds = build_lut_regcmd(
        lut_shape,
        &LutBuffers {
            input_addr: bufs.intermediate_addr,
            output_addr: bufs.output_addr,
        },
        table,
    );
    (conv_cmds, lut_cmds)
}
