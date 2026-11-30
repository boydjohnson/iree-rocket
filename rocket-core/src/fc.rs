//! Capture-derived fully-connected lowering: the shape mapping only.
//!
//! RKNN Toolkit 2.3.2 was swept over 160 ONNX `Linear` models spanning
//! `[M,K] x [K,N]`, both fp16 and int8, with M from 1 through 32 and K/N
//! reaching 4096. Every one lowers FC as an ordinary 1x1 convolution:
//!
//! - M is the convolution width and the physical height is exactly one;
//! - K and N are the input and output channel counts;
//! - all three `CNA_FC_CON0/1/2` words are zero in all 666 programs;
//! - odd int8 N is rounded to an even programmed kernel count, exactly as
//!   [`crate::conv::Shape::programmed_kernels`] already does.
//!
//! Consequently FC needs no planner of its own. [`Shape::as_conv_shape`]
//! fixes the captured mapping and [`Plan`] delegates to [`ConvPlan`]. The
//! register program is the HAL's (`iree_rocket_hal::rocket::fc`), which
//! also carries the hardware-validation record and the corpus's register
//! tests.
//!
//! The sweep's widest M is 32, and past it the geometry has a hardware
//! bound the corpus could not show: an input row is held in the CBUF in
//! 32-channel slabs whose base offset is 11 bits, so `(K/32 - 1) * M` must
//! stay at or below 2047 or the last slab is read from the front of the
//! line. [`ConvPlan`] enforces that through `Shape::max_tile_input_width`
//! and splits a wider M into column tiles; measured exact at M 90, 128, 197
//! and 296 on `planck` 2026-09-05 (ISSUES.md C10).

use crate::{
    conv::{self, Activation, ConvPlan, Precision},
    error::{PlanError, PlanErrorCode},
};

/// The 1x1 spatial kernel used by every captured FC program.
pub const KERNELS: [usize; 2] = [1, 1];

/// The largest `DPU_DATA_CUBE_NOTCH_ADDR` field: 13 bits.
const MAX_NOTCH: u32 = 8191;

/// Bytes in one DPU output atom.
const ATOM_BYTES: u32 = 16;

/// Logical `[M,K] x [K,N] -> [M,N]` fully-connected shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub precision: Precision,
    pub activation: Activation,
}

impl Shape {
    /// Constructs an FC shape and validates it against the convolution
    /// planner's capture-backed channel limits, panicking on a refusal.
    pub fn new(m: u32, k: u32, n: u32, precision: Precision) -> Shape {
        Shape::try_new(m, k, n, precision).unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Shape::new`], returning the planner's refusal instead of panicking.
    pub fn try_new(m: u32, k: u32, n: u32, precision: Precision) -> Result<Shape, PlanError> {
        let shape = Shape {
            m,
            k,
            n,
            precision,
            activation: Activation::None,
        };
        shape.try_as_conv_shape()?;
        Ok(shape)
    }

    /// Fuses an activation through the convolution builder's captured BN
    /// path.
    pub fn with_activation(mut self, activation: Activation) -> Shape {
        self.activation = activation;
        self
    }

    /// Whether the DPU can write this matmul's result straight into a
    /// row-major `[M, N]` buffer ([`Shape::try_as_row_major_output_conv_shape`]).
    ///
    /// The precision must be one whose writer was measured at a one-atom
    /// surface stride ([`row_major_writer_measured`]), `K` at least 32 (the
    /// narrowest measured), `N` already a whole number of the planner's
    /// output-channel granule (no padded channels), and `N` a whole number
    /// of 16-byte atoms, so a row's last atom does not spill into the next
    /// row. The row pitch rides in the 13-bit notch field.
    pub fn supports_row_major_output(self) -> bool {
        let row_bytes = self.n * self.precision.element_bytes();
        // The DPU writes every *programmed* channel, padding included, so the
        // padding has to be empty: at N 8 (padded to 16) the last row's pad
        // atom lands past `[M, N]`, and at N 24 (padded to 32) each row's pad
        // atom overwrites the next row's first -- both measured
        // (`row_major_matmul_output_matches_cube`).
        let unpadded = self
            .try_as_row_major_output_conv_shape()
            .is_ok_and(|conv| conv.padded_out_channels() == self.n);
        row_major_writer_measured(self.precision)
            // Measured from K 32 up; a narrower input switches the CNA to its
            // dense image-input regime, which this lowering never ran.
            && self.k >= 32
            && unpadded
            && row_bytes.is_multiple_of(ATOM_BYTES)
            && row_bytes / ATOM_BYTES - 1 <= MAX_NOTCH
    }

    /// Whether a [`Plan::try_new_row_major_output`] plan may also *read* a
    /// row-major `[M, K]` input in place (the HAL's `place_row_major_input`)
    /// instead of an NC1HWC2 cube.
    ///
    /// The CNA reads `CNA_DATA_SIZE1.datain_channel` channels per pixel --
    /// `K` rounded up to a whole atom -- so `K` must already be whole atoms
    /// or a row's read would run into the next row. Measured exact at K 32
    /// through 3072 (`matmul_dense_input_timing_probe`).
    pub fn supports_row_major_input(self) -> bool {
        self.supports_row_major_output()
            && self
                .try_as_row_major_output_conv_shape()
                .is_ok_and(|conv| conv.padded_channels() == self.k)
    }

    /// The transposed lowering the row-major output needs: width 1, height
    /// `M`, so every output line is one pixel and the DPU's line pitch
    /// (`width + notch` atoms) can be set to one output row.
    ///
    /// Same 1x1 convolution, same input bytes: an NC1HWC2 cube of `M` pixels
    /// is laid out identically whether those pixels form one row or one
    /// column, so packing and chaining are unchanged. Measured bit-identical
    /// to the width-`M` lowering on BLIP's seven matmul shapes, and no slower
    /// on any of them (`matmul_dense_output_timing_probe`).
    pub fn try_as_row_major_output_conv_shape(self) -> Result<conv::Shape, PlanError> {
        conv::Shape::try_with_precision(1, self.m, 1, self.k, self.n, self.precision)?
            .try_with_padding([0, 0])?
            .try_with_activation(self.activation)
    }

    /// The matmul a pointwise convolution is: a 1x1, stride-1, unpadded,
    /// dense (not depthwise) convolution reading NC1HWC2 surfaces is an
    /// `[H*W, Cin] x [Cin, Cout]` matmul whose `[M, K]` and `[M, N]` are the
    /// NHWC tensors themselves, pixel `(y, x)` being row `y * W + x`. `None`
    /// for anything else.
    ///
    /// Every field the convolution's own DPU pass reads -- precision with its
    /// quantization, activation -- carries over unchanged, so
    /// [`Shape::try_as_row_major_output_conv_shape`] of the result is the
    /// same convolution at width 1 and height `H*W`.
    pub fn from_pointwise_conv(conv: conv::Shape, kernels: [usize; 2]) -> Option<Shape> {
        let unpadded = conv.padding.is_none_or(|padding| padding == [0, 0]);
        (kernels == KERNELS
            && conv.stride == 1
            && unpadded
            && !conv.depthwise
            && conv.layout() == conv::FeatureLayout::Surfaces)
            .then_some(())?;
        Some(Shape {
            m: conv.width.checked_mul(conv.height)?,
            k: conv.in_channels,
            n: conv.out_channels,
            precision: conv.precision,
            activation: conv.activation,
        })
    }

    /// Returns the physical convolution shape observed in the vendor sweep.
    pub fn as_conv_shape(self) -> conv::Shape {
        self.try_as_conv_shape()
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Shape::as_conv_shape`], returning the planner's refusal instead of
    /// panicking. Every field is validated here, including an activation
    /// set after construction.
    pub fn try_as_conv_shape(self) -> Result<conv::Shape, PlanError> {
        conv::Shape::try_with_precision(self.m, 1, 1, self.k, self.n, self.precision)?
            .try_with_padding([0, 0])?
            .try_with_activation(self.activation)
    }
}

/// Whether the DPU's output writer at a one-atom surface stride, and the
/// CNA's feature read at a one-row line stride, were measured for this
/// precision -- the two row-major lowerings' common precondition.
///
/// - **fp16**: 2026-11-24, `matmul_dense_output_probe_hw.rs`, BLIP's seven
///   matmul shapes; `DPU_SURFACE_ADD` 2.
/// - **requantized int8** ([`Precision::Int8`]): the same writer rule --
///   `DPU_SURFACE_ADD` is byte-identical across every fp16/int8 capture
///   pair -- measured bit-identical to the NC1HWC2 lowering on QDQ BERT's
///   projections, per-tensor and per-channel
///   (`int8_row_major_matmul_hw.rs`).
///
/// Not the int8 accumulator ([`Precision::Int8Accumulator`]), whose
/// 128-byte native blocks are a different writer, nor any other rung.
pub fn row_major_writer_measured(precision: Precision) -> bool {
    matches!(precision, Precision::Fp16 | Precision::Int8(_))
}

/// Fewest coefficient bytes a matmul carries before
/// [`output_channel_fanout_jobs`] splits it across cores.
///
/// Measured on orangepi 2026-11-30 at three contexts (ISSUES.md P11): a
/// 256 KiB floor and this one split the same matmuls on Qwen3 and BLIP, and
/// a 4 MiB floor, which leaves BLIP's 1.2 MB 768x768 projections whole, was
/// 5 ms slower on BLIP. Below a megabyte a job is a few tens of
/// microseconds of NPU time on one core, which the split's extra
/// submissions and copies would eat.
pub const FANOUT_MIN_WEIGHT_BYTES: u64 = 1 << 20;

/// How many output-channel jobs to plan `shape` as when `contexts` NPU
/// cores can run them at once: `contexts` (fewer when `N` has fewer
/// [`conv::OUTPUT_CHANNEL_SLICE_ALIGN`]-channel slices), or 1 to leave the
/// plan as it is.
///
/// Splitting by output channel divides a job's coefficient traffic and its
/// MACs alike, so each of three cores streams and computes a third. An LLM
/// decode step's GEMVs (`M` 1, Qwen3-0.6B's 196 of them 2-6 MB each) spend
/// their NPU time reading weights one core at a time, and are the case this
/// was written for. Each sibling holds its slices' coefficients resident
/// (the driver's weight cache) and copies only the input and its BS window
/// per dispatch, then its output is copied home. Those copies grow with
/// `M`, but so does the work they split, and there is no row cap: at
/// `M` 128 (Qwen3 prefill) and 577 (BLIP's vision tower) a cap of 16 left
/// both flat while no cap took 10% off each. Only the precisions that split
/// output channels at all ([`Precision::splits_output_channels`]).
pub fn output_channel_fanout_jobs(shape: Shape, contexts: u32, min_weight_bytes: u64) -> u32 {
    let weight_bytes =
        u64::from(shape.k) * u64::from(shape.n) * u64::from(shape.precision.element_bytes());
    if contexts < 2 || !shape.precision.splits_output_channels() || weight_bytes < min_weight_bytes
    {
        return 1;
    }
    contexts
        .min(shape.n / conv::OUTPUT_CHANNEL_SLICE_ALIGN)
        .max(1)
}

/// Standalone-job plan for a fully-connected operation: the FC shape and
/// the convolution plan its height-one lowering resolves to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    shape: Shape,
    conv: ConvPlan,
    row_major_output: bool,
    transposed: bool,
}

impl Plan {
    /// Plans the captured height-1, 1x1-convolution lowering, panicking on
    /// a refusal.
    pub fn new(shape: Shape) -> Plan {
        Plan::try_new(shape).unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Plan::new`], returning the planner's refusal instead of panicking.
    ///
    /// The width-`M` lowering first, as captured. Where its register program
    /// cannot hold the row -- a column-tiled output line whose notch is past
    /// `DPU_DATA_CUBE_NOTCH_ADDR`, which is where a matmul `M` near 10238
    /// stops ([`conv::MAX_OUTPUT_NOTCH`]) -- the same convolution is planned
    /// at width 1 and height `M` instead
    /// ([`Shape::try_as_row_major_output_conv_shape`]), still writing the
    /// NC1HWC2 cube. An NC1HWC2 cube of `M` pixels is the same bytes as a
    /// row or as a column, so the input it packs, the output it writes and
    /// everything that chains from it are unchanged; only the tiles become
    /// bands of rows. Every shape the width-`M` lowering plans keeps its
    /// plan, byte for byte. ISSUES.md P11.
    pub fn try_new(shape: Shape) -> Result<Plan, PlanError> {
        let transposed = |shape: Shape| {
            shape
                .try_as_row_major_output_conv_shape()
                .and_then(|conv| ConvPlan::try_new(conv, KERNELS))
                .map(|conv| Plan {
                    shape,
                    conv,
                    row_major_output: false,
                    transposed: true,
                })
        };
        // Past this no column partition can program the row -- every tile
        // is at most `MAX_DATAIN_WIDTH` wide, so the notch is at least
        // `M - MAX_DATAIN_WIDTH` -- and the width-M search would only spend
        // its time refusing (a tenth of a millisecond at K 256, per record).
        if shape.m > conv::MAX_OUTPUT_NOTCH + conv::MAX_DATAIN_WIDTH
            && let Ok(plan) = transposed(shape)
        {
            return Ok(plan);
        }
        match ConvPlan::try_new(shape.try_as_conv_shape()?, KERNELS) {
            Ok(conv) => Ok(Plan {
                shape,
                conv,
                row_major_output: false,
                transposed: false,
            }),
            // The width-M refusal is the one that explains the shape.
            Err(error) if error.code() == PlanErrorCode::HardwareLimit => {
                transposed(shape).map_err(|_| error)
            }
            Err(error) => Err(error),
        }
    }

    /// Plans the width-1 lowering whose tiles the HAL points straight at a
    /// row-major `[M, N]` output, or `None` where the shape does not support
    /// it ([`Shape::supports_row_major_output`]) or the planner refuses it.
    /// The caller falls back to [`Plan::try_new`] and its NC1HWC2 output.
    pub fn try_new_row_major_output(shape: Shape) -> Option<Plan> {
        if !shape.supports_row_major_output() {
            return None;
        }
        let conv =
            ConvPlan::try_new(shape.try_as_row_major_output_conv_shape().ok()?, KERNELS).ok()?;
        // Width 1 never splits into columns; every tile is a band of rows.
        debug_assert!(conv.tiles().iter().all(|tile| tile.columns.out_cols == 1));
        Some(Plan {
            shape,
            conv,
            row_major_output: true,
            transposed: true,
        })
    }

    /// This plan with its output channels split into at least `jobs`
    /// slices ([`ConvPlan::try_split_output_channels`]), same lowering;
    /// `self` where the shape cannot split further. For the driver's
    /// fan-out policy ([`output_channel_fanout_jobs`]).
    pub fn try_split_output_channels(&self, jobs: u32) -> Result<Plan, PlanError> {
        Ok(Plan {
            conv: self.conv.try_split_output_channels(jobs)?,
            ..self.clone()
        })
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Whether this plan writes a row-major `[M, N]` output
    /// ([`Plan::try_new_row_major_output`]) rather than an NC1HWC2 cube.
    pub fn row_major_output(&self) -> bool {
        self.row_major_output
    }

    /// Whether the plan is the width-1, height-`M` lowering: true for every
    /// [`Plan::row_major_output`] plan, and for a cube-output plan whose
    /// `M` the width-`M` lowering could not program ([`Plan::try_new`]).
    /// Its tiles are bands of rows, and a tile's rows are the matmul's rows.
    pub fn transposed(&self) -> bool {
        self.transposed
    }

    /// Exposes the underlying convolution plan for storage and scheduling
    /// queries.
    pub fn conv_plan(&self) -> &ConvPlan {
        &self.conv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::PlanErrorCode;

    #[test]
    fn maps_m_k_n_to_the_captured_height_one_convolution() {
        let conv = Shape::try_new(7, 16, 32, Precision::Fp16)
            .unwrap()
            .try_as_conv_shape()
            .unwrap();
        assert_eq!(
            (conv.width, conv.height, conv.in_channels, conv.out_channels),
            (7, 1, 16, 32)
        );
        assert_eq!(conv.padding, Some([0, 0]));
        assert_eq!(conv.output_width(KERNELS), 7);
        assert_eq!(conv.output_height(KERNELS), 1);
    }

    #[test]
    fn refuses_through_the_convolution_planner() {
        let error = Shape::try_new(4, conv::MAX_INPUT_CHANNELS + 1, 32, Precision::Fp16)
            .expect_err("K past the ceiling");
        assert_eq!(error.code(), PlanErrorCode::UnvalidatedConfiguration);
        assert_eq!(
            code(Shape::try_new(0, 16, 32, Precision::Fp16)),
            PlanErrorCode::InvalidShape
        );
    }

    #[test]
    fn a_wide_m_splits_into_column_tiles() {
        // (K/32 - 1) * M must stay at or below 2047 per tile (ISSUES.md C10).
        let plan = Plan::try_new(Shape::try_new(296, 3584, 64, Precision::Fp16).unwrap()).unwrap();
        assert!(plan.conv_plan().tiles().len() > 1);
        assert_eq!(
            plan.conv_plan()
                .tiles()
                .iter()
                .map(|t| t.columns.out_cols)
                .sum::<u32>(),
            296
        );
        assert_eq!(plan, Plan::new(plan.shape()));
    }

    /// The tiles of `plan` in matmul rows: `(first, count)` per tile.
    fn matmul_rows(plan: &Plan) -> Vec<(u32, u32)> {
        plan.conv_plan()
            .tiles()
            .iter()
            .map(|tile| {
                if plan.transposed() {
                    (tile.rows.out_first, tile.rows.out_rows)
                } else {
                    (tile.columns.out_first, tile.columns.out_cols)
                }
            })
            .collect()
    }

    /// Every matmul row covered exactly once, in order.
    fn assert_covers(plan: &Plan, m: u32) {
        let mut next = 0;
        for (first, count) in matmul_rows(plan) {
            assert_eq!(first, next, "tiles must cover the rows in order");
            next += count;
        }
        assert_eq!(next, m);
    }

    #[test]
    fn one_slab_rows_column_tile_at_the_datain_width_field() {
        // ISSUES.md P11: at K <= 32 there is one slab, so the slab-base rule
        // never bound the tile width, and 4096 x 32 planned as one
        // 4096-wide tile that the 11-bit `CNA_DATA_SIZE0.datain_width`
        // cannot hold.
        for k in [16, 32] {
            let plan =
                Plan::try_new(Shape::try_new(4096, k, 32, Precision::Fp16).unwrap()).unwrap();
            assert!(!plan.transposed());
            assert!(
                plan.conv_plan()
                    .tiles()
                    .iter()
                    .all(|tile| tile.columns.in_cols <= conv::MAX_DATAIN_WIDTH)
            );
            assert_eq!(plan.conv_plan().output_column_widths().len(), 3);
            assert_covers(&plan, 4096);
        }
        // Inside one tile nothing moves.
        let plan = Plan::try_new(Shape::try_new(2047, 32, 32, Precision::Fp16).unwrap()).unwrap();
        assert_eq!(plan.conv_plan().tiles().len(), 1);
    }

    #[test]
    fn m_past_the_notch_ceiling_plans_transposed() {
        // SegFormer-b0's stage-1 and decode-head matmuls, M = 128 x 128.
        for (k, n) in [
            (32, 32),
            (32, 128),
            (128, 32),
            (32, 256),
            (1024, 256),
            (256, 150),
        ] {
            let shape = Shape::try_new(16384, k, n, Precision::Fp16).unwrap();
            // The width-M lowering is refused as a register field, not a
            // measurement: the shared-image notch is past 13 bits.
            let wide = ConvPlan::try_new(shape.try_as_conv_shape().unwrap(), KERNELS)
                .expect_err("width 16384 cannot be column-tiled");
            assert_eq!(wide.code(), PlanErrorCode::HardwareLimit, "{wide}");
            let plan = Plan::try_new(shape).unwrap();
            assert!(plan.transposed() && !plan.row_major_output());
            let conv = plan.conv_plan().shape();
            assert_eq!((conv.width, conv.height), (1, 16384));
            assert!(
                plan.conv_plan()
                    .tiles()
                    .iter()
                    .all(|tile| tile.columns.out_cols == 1)
            );
            assert_covers(&plan, 16384);
            // The same cube: identical scratch, so packing, compaction and
            // chaining see no difference.
            assert_eq!(
                conv.output_scratch_bytes(KERNELS),
                shape
                    .try_as_conv_shape()
                    .unwrap()
                    .output_scratch_bytes(KERNELS)
            );
        }
    }

    #[test]
    fn shapes_the_width_m_lowering_plans_keep_their_plan() {
        // The fallback only engages on a refusal, so every shape that
        // planned before keeps its plan byte for byte.
        for (m, k, n) in [
            (197, 768, 768),
            (4096, 64, 64),
            (8192, 64, 64),
            (577, 3072, 768),
        ] {
            let shape = Shape::try_new(m, k, n, Precision::Fp16).unwrap();
            let plan = Plan::try_new(shape).unwrap();
            assert!(!plan.transposed());
            assert_eq!(
                plan.conv_plan(),
                &ConvPlan::try_new(shape.try_as_conv_shape().unwrap(), KERNELS).unwrap()
            );
        }
    }

    #[test]
    fn the_notch_ceiling_sits_where_the_fields_say() {
        // Column tiles are at most 2047 wide, so a width-M output row stops
        // being programmable once `M - narrowest tile` passes 8191.
        let plans = |m| Plan::try_new(Shape::try_new(m, 32, 32, Precision::Fp16).unwrap()).unwrap();
        assert!(!plans(10000).transposed());
        assert!(plans(12000).transposed());
        assert!(plans(65536).transposed());
        assert_covers(&plans(65536), 65536);
    }

    #[test]
    fn row_major_output_is_fp16_whole_atom_rows_only() {
        let fp16 = |m, n| Shape::try_new(m, 768, n, Precision::Fp16).unwrap();
        assert!(fp16(577, 768).supports_row_major_output());
        assert!(fp16(1, 16).supports_row_major_output());
        // 12 fp16 channels is a row and a half of atoms.
        assert!(!fp16(16, 12).supports_row_major_output());
        // Whole atoms but padded channels: the pad atoms would be written.
        assert!(!fp16(7, 8).supports_row_major_output());
        assert!(!fp16(16, 24).supports_row_major_output());
        let plan = Plan::try_new_row_major_output(fp16(577, 3072)).unwrap();
        assert!(plan.row_major_output());
        let conv = plan.conv_plan().shape();
        assert_eq!((conv.width, conv.height), (1, 577));
        assert_eq!(
            plan.conv_plan()
                .tiles()
                .iter()
                .map(|tile| tile.rows.out_rows)
                .sum::<u32>(),
            577
        );
        assert!(Plan::try_new_row_major_output(fp16(16, 12)).is_none());
        // K 768 is whole atoms; K 36 is not.
        assert!(fp16(577, 768).supports_row_major_input());
        assert!(
            !Shape::try_new(16, 36, 64, Precision::Fp16)
                .unwrap()
                .supports_row_major_input()
        );
        assert!(!Plan::try_new(fp16(577, 768)).unwrap().row_major_output());
    }

    fn requant(per_channel_shift: bool) -> Precision {
        Precision::Int8(conv::Quantization {
            input_zero_point: 0,
            output_zero_point: 3,
            weight_zero_point: 0,
            input_scale: 1.0,
            weights_scale: 1.0,
            multiplier: conv::Multiplier::from_ratio(1.0 / 4096.0),
            per_channel_shift,
        })
    }

    #[test]
    fn row_major_output_takes_requantized_int8_but_not_the_accumulator() {
        for per_channel in [false, true] {
            let int8 = |m, k, n| Shape::try_new(m, k, n, requant(per_channel)).unwrap();
            // QDQ BERT's three projection shapes, and a partial M.
            for (m, k, n) in [
                (128, 768, 768),
                (128, 768, 3072),
                (128, 3072, 768),
                (77, 768, 768),
            ] {
                let shape = int8(m, k, n);
                assert!(shape.supports_row_major_output(), "{shape:?}");
                assert!(shape.supports_row_major_input(), "{shape:?}");
                let plan = Plan::try_new_row_major_output(shape).unwrap();
                let conv = plan.conv_plan().shape();
                assert_eq!((conv.width, conv.height), (1, m));
                assert_eq!(conv.precision, shape.precision);
            }
            // An int8 atom is 16 channels: N 8 is a padded half atom, N 24
            // a row and a half.
            assert!(!int8(16, 768, 8).supports_row_major_output());
            assert!(!int8(16, 768, 24).supports_row_major_output());
            // K 40 is not whole int8 atoms (fp16's 40 is five).
            assert!(int8(16, 40, 64).supports_row_major_output());
            assert!(!int8(16, 40, 64).supports_row_major_input());
        }
        let accumulator = Precision::Int8Accumulator(match requant(false) {
            Precision::Int8(q) => conv::Quantization {
                output_zero_point: 0,
                ..q
            },
            _ => unreachable!(),
        });
        assert!(
            !Shape::try_new(128, 768, 768, accumulator)
                .unwrap()
                .supports_row_major_output()
        );
    }

    #[test]
    fn a_pointwise_convolution_is_its_nhwc_matmul() {
        let conv = conv::Shape::try_with_precision(1, 128, 1, 768, 3072, requant(true))
            .unwrap()
            .try_with_activation(Activation::Relu)
            .unwrap();
        // BERT's `1 x 128` line, and the same pixels as an 8 x 16 image.
        for (width, height) in [(128, 1), (16, 8)] {
            let conv = conv::Shape {
                width,
                height,
                ..conv
            };
            let fc = Shape::from_pointwise_conv(conv, KERNELS).unwrap();
            assert_eq!((fc.m, fc.k, fc.n), (128, 768, 3072));
            assert_eq!(fc.precision, conv.precision);
            assert_eq!(fc.activation, Activation::Relu);
            let tall = fc.try_as_row_major_output_conv_shape().unwrap();
            assert_eq!(
                tall,
                conv::Shape {
                    width: 1,
                    height: 128,
                    padding: Some([0, 0]),
                    ..conv
                }
            );
        }
        let refuse = |conv: conv::Shape, kernels| Shape::from_pointwise_conv(conv, kernels);
        assert!(refuse(conv, [3, 3]).is_none());
        assert!(refuse(conv::Shape { stride: 2, ..conv }, KERNELS).is_none());
        assert!(
            refuse(
                conv::Shape {
                    padding: Some([1, 0]),
                    ..conv
                },
                KERNELS
            )
            .is_none()
        );
        // Cin 4 reads the dense ARGB layout, not surfaces.
        assert!(
            refuse(
                conv::Shape {
                    in_channels: 4,
                    ..conv
                },
                KERNELS
            )
            .is_none()
        );
        let depthwise = conv::Shape::try_with_precision(16, 8, 1, 64, 64, requant(false))
            .unwrap()
            .with_depthwise();
        assert!(refuse(depthwise, KERNELS).is_none());
    }

    #[test]
    fn fanout_policy_splits_weight_streaming_gemvs() {
        let jobs = |m, k, n, precision, contexts| {
            output_channel_fanout_jobs(
                Shape::try_new(m, k, n, precision).unwrap(),
                contexts,
                FANOUT_MIN_WEIGHT_BYTES,
            )
        };
        // Qwen3-0.6B decode: k/v 1024x1024, q 1024x2048, o 2048x1024,
        // gate/up 1024x3072, down 3072x1024 -- all 2 MB or more.
        for (k, n) in [
            (1024, 1024),
            (1024, 2048),
            (2048, 1024),
            (1024, 3072),
            (3072, 1024),
        ] {
            assert_eq!(jobs(1, k, n, Precision::Fp16, 3), 3, "{k}x{n}");
            // One context: never split, so N = 1 programs are unchanged.
            assert_eq!(jobs(1, k, n, Precision::Fp16, 1), 1, "{k}x{n}");
            // Prefill's rows split too: there is no row cap.
            assert_eq!(jobs(128, k, n, Precision::Fp16, 3), 3);
        }
        // Too few coefficient bytes to repay a fan-out.
        assert_eq!(jobs(1, 256, 256, Precision::Fp16, 3), 1);
        // Never more jobs than aligned slices.
        assert_eq!(
            output_channel_fanout_jobs(
                Shape::try_new(1, 4096, 64, Precision::Fp16).unwrap(),
                3,
                1 << 19,
            ),
            2
        );
        // An accumulator rung never splits output channels.
        assert_eq!(jobs(1, 1024, 1024, Precision::Fp16Accumulator, 3), 1);
    }

    #[test]
    fn a_fanout_split_keeps_the_row_major_lowering() {
        let shape = Shape::try_new(1, 1024, 3072, Precision::Fp16).unwrap();
        let plan = Plan::try_new_row_major_output(shape).unwrap();
        let split = plan.try_split_output_channels(3).unwrap();
        assert!(split.row_major_output() && split.transposed());
        assert_eq!(split.conv_plan().channel_slices().len(), 3);
        assert_eq!(plan.try_split_output_channels(1).unwrap(), plan);
    }

    fn code<T: std::fmt::Debug>(result: Result<T, PlanError>) -> PlanErrorCode {
        result.expect_err("expected a refusal").code()
    }
}
