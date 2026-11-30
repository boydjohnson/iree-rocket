//! Cartesian Conv2D correctness sweep against an independent logical oracle.
//!
//! Every supported case executes through `Shape::parity_padded_shape`,
//! `ConvPlan::new`, production HWCF weight packing, and the RK3588 device.
//! The case and oracle remain logical while planning, coefficients, and
//! scratch output use the HAL's physical programmed shape. Failures are
//! accumulated: one bad case
//! never prevents later cases from running, and the test asserts only after
//! printing the complete summary. The one exception is a *sick device* --
//! see `run_hardware_case_matrix`, which halts there because past that point
//! a sweep measures the NPU's health rather than the shapes.
//!
//! Cross-compile and run on the board:
//!
//! ```text
//! CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
//!   cargo test --target aarch64-unknown-linux-gnu --release \
//!     --test conv2d_oracle_hw --no-run
//!
//! ./conv2d_oracle_hw-<hash> --ignored --nocapture
//! ```

#[path = "support/conv2d_oracle.rs"]
mod conv2d_oracle;
#[path = "support/dispatch.rs"]
mod dispatch;

use std::{
    any::Any,
    collections::BTreeMap,
    fs::OpenOptions,
    mem,
    os::unix::io::AsRawFd,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::Mutex,
    time::{Duration, Instant},
};

use conv2d_oracle::{
    Conv2dCase, Conv2dFixture, OraclePattern, OraclePrecision, bf16_to_f32, bf16_ulp,
    build_fixture, expected_output, f16_to_f32, is_exact_in_bf16, is_exact_in_fp16, output_offset,
    output_storage_bytes,
};
#[cfg(feature = "hardware-characterization")]
use conv2d_oracle::{build_raw_fixture, feature_offset};
// The dispatch clock lives in `support/dispatch.rs`, shared with every other
// hardware test that submits its own job, so the floor is one number rather
// than one per file.
use dispatch::DISPATCH_TIMEOUT_FLOOR;
use iree_rocket_hal::rocket::{
    conv::{AccumulatorOutputTile, Buffers, ConvPlan, Precision, Shape},
    device::{Buffer, JobDesc, close_bo, fini_bo, prep_bo, submit_jobs, unmap_bo},
    fc,
};

const DEVICE_PATH: &str = "/dev/accel/accel0";
const PAGE_BYTES: usize = 4096;
const PER_CASE_TIMEOUT_NS: u64 = 5_000_000_000;

const OUTPUT_SENTINEL: u8 = 0xa5;
// `nextest -j1` serializes test *processes*, but Rust's harness still runs
// ignored tests in this binary concurrently. The RK3588 NPU is a single
// shared device, so concurrent jobs turn independent oracle failures into
// cross-test contamination.
static NPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn page_aligned_size(size: usize) -> usize {
    size.max(1).div_ceil(PAGE_BYTES) * PAGE_BYTES
}

struct OwnedBuffer {
    fd: i32,
    buffer: Buffer,
}

impl OwnedBuffer {
    unsafe fn new(fd: i32, size: usize, file: &std::fs::File) -> Self {
        Self {
            fd,
            buffer: unsafe { Buffer::new(fd, page_aligned_size(size), file) },
        }
    }

    /// Extra mapped bytes to append to a named input buffer.
    ///
    /// The accumulator failure raises a DMA **read** error, so the question is
    /// which buffer the NPU reads past. Padding one at a time separates them:
    /// if a shape becomes exact only when a particular buffer is grown, that
    /// buffer is the one being over-read. The padding is zero-filled, so it is
    /// inert as data -- it only makes the pages mapped.
    fn pad_bytes(which: &str) -> usize {
        std::env::var(format!("ROCKET_PAD_{which}"))
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    }

    /// Byte the padding region is filled with (`ROCKET_POISON_<WHICH>`).
    ///
    /// Zero padding proves *that* the NPU reads outside the buffer but says
    /// nothing about *which* buffer, because a zero contributes nothing to the
    /// sum. A nonzero fill does: under the `Counting` pattern every real input
    /// and coefficient is 1, so the accumulator is a plain count, and any
    /// over-read of a region filled with `p` shifts the result by a multiple
    /// of `p`. Poisoning one buffer at a time therefore names the source.
    fn poison_byte(which: &str) -> u8 {
        std::env::var(format!("ROCKET_POISON_{which}"))
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    }

    unsafe fn from_bytes_padded(fd: i32, bytes: &[u8], which: &str, file: &std::fs::File) -> Self {
        let buffer = unsafe { Self::new(fd, bytes.len() + Self::pad_bytes(which), file) };
        unsafe {
            ptr::write_bytes(buffer.buffer.host_ptr, 0, buffer.buffer.size);
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.buffer.host_ptr, bytes.len());
            // Everything past the logical data is padding; poison it so an
            // over-read shows up in the arithmetic.
            let poison = Self::poison_byte(which);
            if poison != 0 && buffer.buffer.size > bytes.len() {
                ptr::write_bytes(
                    buffer.buffer.host_ptr.add(bytes.len()),
                    poison,
                    buffer.buffer.size - bytes.len(),
                );
            }
        }
        buffer
    }

    #[allow(dead_code)]
    unsafe fn from_bytes(fd: i32, bytes: &[u8], file: &std::fs::File) -> Self {
        let buffer = unsafe { Self::new(fd, bytes.len(), file) };
        unsafe {
            ptr::write_bytes(buffer.buffer.host_ptr, 0, buffer.buffer.size);
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.buffer.host_ptr, bytes.len());
        }
        buffer
    }
}

impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = unmap_bo(&self.buffer);
            let _ = close_bo(self.fd, self.buffer.handle);
        }
    }
}

struct MismatchReport {
    mismatches: usize,
    max_abs_difference: f32,
    samples: Vec<String>,
    tile_mismatches: Vec<usize>,
}

struct CaseSuccess {
    data_banks: u32,
    weight_banks: u32,
    tiles: usize,
    /// Largest difference that still passed. Zero is bit-exact; int8 passes
    /// at one (a rounding tie), so the `ok` line names any nonzero value
    /// rather than letting "within tolerance" read as "exact".
    max_abs_difference: f32,
}

impl CaseSuccess {
    fn tolerance_note(&self) -> String {
        if self.max_abs_difference == 0.0 {
            String::new()
        } else {
            format!(" max|diff|={}", self.max_abs_difference)
        }
    }
}

struct CaseExecution {
    plan: ConvPlan,
    output: Vec<u8>,
    /// Wall time from `SUBMIT` to `PREP_BO` returning.
    ///
    /// The only thing that separates a shape result from a job the kernel's
    /// watchdog killed. `PREP_BO` waits on the output BO's `dma_resv`
    /// fence, and a fence signalled *with an error* is still signalled, so
    /// the ioctl returns success either way and the buffer looks plausible
    /// while being half -- or entirely -- unwritten. The two regimes are
    /// two orders of magnitude apart, so this is a discriminator rather
    /// than a heuristic; see [`DISPATCH_TIMEOUT_FLOOR`].
    dispatch: Duration,
    /// The staging buffer exactly as the DPU left it, before
    /// `assemble_staged_accumulator_output` reinterprets it. The layout
    /// probes read this: the assembled `output` already assumes the answer
    /// they are trying to measure.
    #[cfg(feature = "hardware-characterization")]
    raw: Vec<u8>,
    /// Bytes the DPU wrote *past* the declared staging length, into the
    /// `ROCKET_PAD_OUTPUT` slack. Zero when no pad was requested.
    ///
    /// A geometry override that widens the output stride can push the write
    /// past the allocation, which faults and wedges the rk_iommu. Padding
    /// turns that into a mapped write this can count, which is both the safe
    /// way to sweep `size_e` and the measurement that says whether a wider
    /// stride is being honoured at all.
    #[cfg(feature = "hardware-characterization")]
    pad_written: usize,
}

fn assemble_staged_accumulator_output(
    shape: Shape,
    kernels: [usize; 2],
    scratch: &[u8],
    tiles: &[AccumulatorOutputTile],
) -> Result<Vec<u8>, String> {
    let output_width = shape.output_width(kernels) as usize;
    let output_height = shape.output_height(kernels) as usize;
    let output_pixels = output_width * output_height;
    let block_bytes = shape.output_atom_bytes() as usize;
    let bytes_per_pixel =
        shape.padded_out_channels() as usize * shape.precision.output_element_bytes() as usize;
    let blocks_per_pixel = bytes_per_pixel.div_ceil(block_bytes);
    let mut output = vec![OUTPUT_SENTINEL; output_storage_bytes(shape, kernels)];

    for (index, tile) in tiles.iter().enumerate() {
        let tile_pixels = tile.output_rows * tile.output_columns;
        let expected_tile_bytes = tile_pixels * blocks_per_pixel * block_bytes;
        if tile.scratch_bytes != expected_tile_bytes {
            return Err(format!(
                "tile {index} declares {} scratch bytes, expected {expected_tile_bytes}",
                tile.scratch_bytes
            ));
        }
        let tile_end = tile
            .scratch_offset
            .checked_add(tile.scratch_bytes)
            .ok_or_else(|| format!("tile {index} scratch range overflow"))?;
        if tile_end > scratch.len() {
            return Err(format!(
                "tile {index} scratch range {}..{tile_end} exceeds {} bytes",
                tile.scratch_offset,
                scratch.len()
            ));
        }

        for surface in 0..blocks_per_pixel {
            for row in 0..tile.output_rows {
                for column in 0..tile.output_columns {
                    let local_pixel = row * tile.output_columns + column;
                    let output_row = tile.output_row + row;
                    let output_column = tile.output_column + column;
                    if output_row >= output_height || output_column >= output_width {
                        return Err(format!(
                            "tile {index} output ({output_row}, {output_column}) exceeds \
                             {output_height}x{output_width}"
                        ));
                    }
                    let source = tile.scratch_offset
                        + surface * tile_pixels * block_bytes
                        + local_pixel * block_bytes;
                    let destination = surface * output_pixels * block_bytes
                        + (output_row * output_width + output_column) * block_bytes;
                    output[destination..destination + block_bytes]
                        .copy_from_slice(&scratch[source..source + block_bytes]);
                }
            }
        }
    }

    Ok(output)
}

fn tile_for_output(plan: &ConvPlan, y: usize, x: usize) -> Option<usize> {
    plan.tiles().iter().position(|tile| {
        (tile.rows.out_first as usize..(tile.rows.out_first + tile.rows.out_rows) as usize)
            .contains(&y)
            && (tile.columns.out_first as usize
                ..(tile.columns.out_first + tile.columns.out_cols) as usize)
                .contains(&x)
    })
}

fn compare_output(fixture: &Conv2dFixture, plan: &ConvPlan, output: &[u8]) -> MismatchReport {
    let case = fixture.case;
    let shape = fixture.shape;
    let out_height = shape.output_height(case.kernel) as usize;
    let out_width = shape.output_width(case.kernel) as usize;
    let tolerance = if case.precision == OraclePrecision::Int8 {
        1.0
    } else {
        0.0
    };
    // bf16 carries nine significant bits, so an exact integer accumulator
    // wider than that cannot be compared at tolerance 0.0 no matter how the
    // hardware converts. `bf16_tolerance` is 0.0 for every value bf16 holds
    // exactly and one ulp otherwise; see `bf16_ulp`.
    let bf16_tolerance = |want: f32| {
        if case.precision == OraclePrecision::Bf16 && !is_exact_in_bf16(want as i32) {
            bf16_ulp(want)
        } else {
            tolerance
        }
    };
    let mut report = MismatchReport {
        mismatches: 0,
        max_abs_difference: 0.0,
        samples: Vec::new(),
        tile_mismatches: vec![0; plan.tiles().len()],
    };

    for y in 0..out_height {
        for x in 0..out_width {
            for channel in 0..case.cout as usize {
                let offset = output_offset(shape, case.kernel, channel, y, x);
                let got = match case.precision {
                    OraclePrecision::Fp16 => {
                        f16_to_f32(u16::from_le_bytes([output[offset], output[offset + 1]]))
                    }
                    OraclePrecision::Bf16 => {
                        bf16_to_f32(u16::from_le_bytes([output[offset], output[offset + 1]]))
                    }
                    // int4 accumulates into int16 and is read back as one.
                    OraclePrecision::Int16 | OraclePrecision::Int4 => {
                        f32::from(i16::from_le_bytes([output[offset], output[offset + 1]]))
                    }
                    OraclePrecision::Int8 => f32::from(output[offset] as i8),
                    OraclePrecision::Tf32 | OraclePrecision::Fp16Accumulator => {
                        f32::from_le_bytes(output[offset..offset + 4].try_into().unwrap())
                    }
                    OraclePrecision::Int8Accumulator => {
                        i32::from_le_bytes(output[offset..offset + 4].try_into().unwrap()) as f32
                    }
                };
                let want = expected_output(case, channel, y, x) as f32;
                let difference = (got - want).abs();
                report.max_abs_difference = report.max_abs_difference.max(difference);
                if !got.is_finite() || difference > bf16_tolerance(want) {
                    report.mismatches += 1;
                    if let Some(tile) = tile_for_output(plan, y, x) {
                        report.tile_mismatches[tile] += 1;
                    }
                    if report.samples.len() < mismatch_sample_limit() {
                        report
                            .samples
                            .push(format!("[y={y}, x={x}, c={channel}] want {want} got {got}"));
                    }
                }
            }
        }
    }
    report
}

fn execute_case_output(
    file: &std::fs::File,
    fixture: &Conv2dFixture,
) -> Result<CaseExecution, String> {
    let plan = match explicit_cbuf_split() {
        Some((data_banks, weight_banks)) => {
            ConvPlan::with_cbuf_banks(fixture.shape, fixture.case.kernel, data_banks, weight_banks)
        }
        None => ConvPlan::new(fixture.shape, fixture.case.kernel),
    };
    let plan = match forced_channel_split() {
        Some(jobs) => {
            let split = plan
                .try_split_output_channels(jobs)
                .expect("ROCKET_CHANNEL_SPLIT_JOBS: the plan refuses the split");
            println!("  channel slices: {:?}", split.channel_slices());
            ConvPlan::from(split)
        }
        None => plan,
    };
    execute_case_output_with_plan(file, fixture, plan)
}

/// `ROCKET_CHANNEL_SPLIT_JOBS=<n>` re-plans every case as at least `n`
/// output-channel slices (`ConvPlan::try_split_output_channels`), the split
/// the driver's fan-out policy makes of a GEMV inside one job's channels
/// (ISSUES.md P11). Every job still runs on this one file, so it checks the
/// slice programs' addressing, not the fan-out.
fn forced_channel_split() -> Option<u32> {
    let jobs = std::env::var("ROCKET_CHANNEL_SPLIT_JOBS").ok()?;
    Some(jobs.parse().expect("ROCKET_CHANNEL_SPLIT_JOBS=<jobs>"))
}

/// `ROCKET_CBUF_SPLIT=<data>/<weight>` forces every case's CBUF partition,
/// for asking whether a failing shape is short of feature banks or wrong for
/// some other reason. The two must sum to twelve.
fn explicit_cbuf_split() -> Option<(u32, u32)> {
    let spec = std::env::var("ROCKET_CBUF_SPLIT").ok()?;
    let (data, weight) = spec
        .split_once('/')
        .expect("ROCKET_CBUF_SPLIT=<data_banks>/<weight_banks>");
    Some((
        data.parse().expect("ROCKET_CBUF_SPLIT data banks"),
        weight.parse().expect("ROCKET_CBUF_SPLIT weight banks"),
    ))
}

/// How a case's tile programs reach the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmitShape {
    /// One single-task `drm_rocket_job` per program, all in one SUBMIT --
    /// the shape every matrix in this file has always used, and close to
    /// what `rocket-hal-driver`'s `queue_execute` does (it also gives each
    /// tile its own job, though in separate SUBMITs).
    JobPerTile,
    /// Every program as a task of one `drm_rocket_job`. ISSUES C4: the
    /// driver wrote this off ("task 0 completes correctly, but every later
    /// split leaves its output rows untouched"), and the notes read the
    /// mainline source as handling it correctly.
    OneJob,
}

thread_local! {
    /// Set by a test that is *about* the submit shape, so it does not depend
    /// on the environment. `run_hardware_case_matrix` runs every case on the
    /// calling thread, so a thread-local reaches all of them.
    static SUBMIT_SHAPE_OVERRIDE: std::cell::Cell<Option<SubmitShape>> =
        const { std::cell::Cell::new(None) };
    /// ISSUES P4: set `CNA_CBUF_CON0.weight_reuse` on every task after the
    /// first of a `OneJob` submit. Only meaningful there -- the bit says the
    /// previous task on this core left the weights in CBUF, which only one
    /// uninterrupted job guarantees.
    static WEIGHT_REUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Points every task after the first at a zero-filled copy of the weight
    /// buffer. With `weight_reuse` off this must break the output (the
    /// control); with it on, a correct output means the hardware really did
    /// not fetch the weights again.
    static WEIGHT_DECOY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Submits the case's whole program list this many times back to back
    /// in one job. With `WEIGHT_REUSE`, each repeat's first task carries no
    /// reuse bit and reloads the weights, so N repeats of a `Cout` = G case
    /// time the bus traffic of a `Cout` = N*G convolution split into N
    /// resident output-channel groups (ISSUES P4).
    static PROGRAM_REPEATS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    /// Relocates the input to a buffer allocated after every other one -- the
    /// top of this file's IOVA space, nothing mapped past it -- with exactly
    /// this many mapped bytes after the input's last byte. Measures how far
    /// the feature DMA reads past a buffer's end (the int8 stem hang).
    static INPUT_TAIL: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// ORs `CNA_CBUF_CON0.weight_reuse` into every CBUF_CON0 write of `program`,
/// returning how many it patched.
fn set_weight_reuse(program: &mut [iree_rocket_hal::rocket::builders::RegCmd]) -> usize {
    use iree_rocket_hal::rocket::builders::{Bits, Register, RegisterMeta, cna::CnaCbufCon0};
    let bit = {
        let mut register = Register::<CnaCbufCon0>::new();
        register.weight_reuse(Bits::new(1));
        (register.build().0 >> 16) as u32
    };
    let mut patched = 0;
    for command in program.iter_mut() {
        let domain = (command.0 >> 48) as u32;
        let offset = command.0 as u32 & 0xffff;
        if domain == CnaCbufCon0::DOMAIN && offset == CnaCbufCon0::OFFSET {
            command.0 |= u64::from(bit) << 16;
            patched += 1;
        }
    }
    patched
}

/// The test's override, else `ROCKET_SUBMIT=one-job|job-per-tile` (default
/// `job-per-tile`), so any existing matrix can be re-run as multi-task jobs.
fn submit_shape() -> SubmitShape {
    if let Some(shape) = SUBMIT_SHAPE_OVERRIDE.with(std::cell::Cell::get) {
        return shape;
    }
    match std::env::var("ROCKET_SUBMIT").as_deref() {
        Err(_) | Ok("job-per-tile") => SubmitShape::JobPerTile,
        Ok("one-job") => SubmitShape::OneJob,
        Ok(other) => panic!("ROCKET_SUBMIT={other}: expected one-job or job-per-tile"),
    }
}

/// One job's `(regcmd_dma_address, regcmd_count)` tasks.
type JobTasks = Vec<(u32, u32)>;

fn execute_case_output_with_plan(
    file: &std::fs::File,
    fixture: &Conv2dFixture,
    plan: ConvPlan,
) -> Result<CaseExecution, String> {
    let fd = file.as_raw_fd();
    let shape = fixture.shape;
    let kernels = fixture.case.kernel;
    let output_len = output_storage_bytes(shape, kernels);

    unsafe {
        let input = OwnedBuffer::from_bytes_padded(fd, &fixture.input, "INPUT", file);
        let weights = OwnedBuffer::from_bytes_padded(fd, &fixture.weights, "WEIGHTS", file);
        let bias = OwnedBuffer::from_bytes_padded(fd, &fixture.bias, "BIAS", file);
        let output = OwnedBuffer::new(fd, output_len + OwnedBuffer::pad_bytes("OUTPUT"), file);
        // A zero fill can turn an unwritten output lane into a plausible
        // convolution result. Poison the whole allocation so missing tail
        // pixels/blocks fail loudly and remain distinguishable from a real
        // all-zero accumulator. The poison also covers the `ROCKET_PAD_OUTPUT`
        // slack, so a write past the declared length is countable rather than
        // a fault.
        ptr::write_bytes(output.buffer.host_ptr, OUTPUT_SENTINEL, output.buffer.size);

        let buffers = Buffers {
            input: input.buffer.dma_address,
            weights: weights.buffer.dma_address,
            bias: bias.buffer.dma_address,
            output: output.buffer.dma_address,
        };
        let (programs, accumulator_tiles) = if shape.precision.writes_accumulators() {
            let staged = plan.programs_with_staged_accumulator_output(buffers);
            (staged.programs, Some(staged.tiles))
        } else {
            (plan.programs_with_buffers(buffers), None)
        };
        let mut programs = programs;
        let decoy = WEIGHT_DECOY.with(std::cell::Cell::get).then(|| {
            let decoy = OwnedBuffer::new(fd, weights.buffer.size, file);
            ptr::write_bytes(decoy.buffer.host_ptr, 0, decoy.buffer.size);
            decoy
        });
        if let Some(decoy) = &decoy {
            use iree_rocket_hal::rocket::builders::{RegisterMeta, cna::CnaDcompAddr0};
            for program in programs.iter_mut().skip(1) {
                let mut redirected = 0;
                for command in program.iter_mut() {
                    let domain = (command.0 >> 48) as u32;
                    let offset = command.0 as u32 & 0xffff;
                    if domain == CnaDcompAddr0::DOMAIN && offset == CnaDcompAddr0::OFFSET {
                        let address = (command.0 >> 16) as u32;
                        let moved = address - weights.buffer.dma_address + decoy.buffer.dma_address;
                        command.0 =
                            (command.0 & !(0xffff_ffffu64 << 16)) | (u64::from(moved) << 16);
                        redirected += 1;
                    }
                }
                assert_eq!(redirected, 1, "expected one weight address per task");
            }
        }
        if WEIGHT_REUSE.with(std::cell::Cell::get) {
            assert_eq!(
                submit_shape(),
                SubmitShape::OneJob,
                "weight_reuse is only sound inside one job"
            );
            for program in programs.iter_mut().skip(1) {
                // The programs write CBUF_CON0 twice, as the vendor's do,
                // always with the same value; both carry the bit.
                assert!(set_weight_reuse(program) >= 1, "no CBUF_CON0 in a task");
            }
        }
        let repeats = PROGRAM_REPEATS.with(std::cell::Cell::get).max(1);
        if repeats > 1 {
            assert_eq!(submit_shape(), SubmitShape::OneJob, "repeats are one job");
            let base: Vec<Vec<u64>> = programs
                .iter()
                .map(|program| program.iter().map(|command| command.0).collect())
                .collect();
            for _ in 1..repeats {
                programs.extend(base.iter().map(|program| {
                    program
                        .iter()
                        .map(|&word| iree_rocket_hal::rocket::builders::RegCmd(word))
                        .collect::<Vec<_>>()
                }));
            }
        }
        let mut command_buffers = Vec::with_capacity(programs.len());
        for program in &programs {
            let command_bytes = program.len() * mem::size_of::<u64>();
            let buffer = OwnedBuffer::new(fd, command_bytes, file);
            ptr::write_bytes(buffer.buffer.host_ptr, 0, buffer.buffer.size);
            let words =
                std::slice::from_raw_parts_mut(buffer.buffer.host_ptr as *mut u64, program.len());
            for (destination, command) in words.iter_mut().zip(program) {
                *destination = command.0;
            }
            command_buffers.push((buffer, program.len() as u32));
        }

        // `INPUT_TAIL`: move the input to the top of the IOVA space and patch
        // every feature address in the already-written programs to match.
        let relocated = INPUT_TAIL.with(std::cell::Cell::get).map(|tail| {
            use iree_rocket_hal::rocket::builders::{RegisterMeta, cna::CnaFeatureDataAddr};
            let bytes = &fixture.input;
            let top = OwnedBuffer::new(fd, bytes.len() + tail, file);
            // Highest 64-byte-aligned offset that still leaves `tail` bytes.
            let offset = (top.buffer.size - bytes.len() - tail) & !63;
            ptr::write_bytes(top.buffer.host_ptr, 0, top.buffer.size);
            ptr::copy_nonoverlapping(bytes.as_ptr(), top.buffer.host_ptr.add(offset), bytes.len());
            let base = top.buffer.dma_address + offset as u32;
            for (buffer, count) in &command_buffers {
                let words = std::slice::from_raw_parts_mut(
                    buffer.buffer.host_ptr as *mut u64,
                    *count as usize,
                );
                for word in words.iter_mut() {
                    let domain = (*word >> 48) as u32;
                    let register = *word as u32 & 0xffff;
                    if domain == CnaFeatureDataAddr::DOMAIN
                        && register == CnaFeatureDataAddr::OFFSET
                    {
                        let address = (*word >> 16) as u32;
                        let moved = address - input.buffer.dma_address + base;
                        *word = (*word & !(0xffff_ffffu64 << 16)) | (u64::from(moved) << 16);
                    }
                }
            }
            let mapped_after = top.buffer.size - offset - bytes.len();
            (top, mapped_after)
        });
        #[cfg(feature = "hardware-characterization")]
        if let Some((top, mapped_after)) = &relocated {
            println!(
                "  input relocated to {:#x}..{:#x}, {mapped_after} mapped bytes after it",
                top.buffer.dma_address,
                top.buffer.dma_address as usize + top.buffer.size,
            );
        }
        let input_handle = relocated
            .as_ref()
            .map_or(input.buffer.handle, |(top, _)| top.buffer.handle);
        for handle in [
            input_handle,
            weights.buffer.handle,
            bias.buffer.handle,
            output.buffer.handle,
        ] {
            fini_bo(fd, handle).map_err(|error| format!("sync data BO: {error}"))?;
        }
        for (buffer, _) in &command_buffers {
            fini_bo(fd, buffer.buffer.handle)
                .map_err(|error| format!("sync regcmd BO: {error}"))?;
        }

        let mut data_handles = vec![input_handle, weights.buffer.handle, bias.buffer.handle];
        if let Some(decoy) = &decoy {
            fini_bo(fd, decoy.buffer.handle).map_err(|error| format!("sync decoy BO: {error}"))?;
            data_handles.push(decoy.buffer.handle);
        }
        let output_handles = [output.buffer.handle];
        // `JobPerTile`: one single-task job per program, all in one SUBMIT.
        // `OneJob`: every program as a task of a single job, which the
        // kernel runs in order on one core, kicking each next task from the
        // previous one's completion interrupt (ISSUES C4).
        let (tasks, input_handles): (Vec<JobTasks>, Vec<Vec<u32>>) = match submit_shape() {
            SubmitShape::JobPerTile => command_buffers
                .iter()
                .map(|(buffer, count)| {
                    let mut handles = vec![buffer.buffer.handle];
                    handles.extend(&data_handles);
                    (vec![(buffer.buffer.dma_address, *count)], handles)
                })
                .unzip(),
            SubmitShape::OneJob => {
                let mut handles: Vec<u32> = command_buffers
                    .iter()
                    .map(|(buffer, _)| buffer.buffer.handle)
                    .collect();
                handles.extend(&data_handles);
                let tasks = command_buffers
                    .iter()
                    .map(|(buffer, count)| (buffer.buffer.dma_address, *count))
                    .collect();
                (vec![tasks], vec![handles])
            }
        };
        let jobs = tasks
            .iter()
            .zip(&input_handles)
            .map(|(tasks, input_handles)| JobDesc {
                tasks,
                in_handles: input_handles,
                out_handles: &output_handles,
            })
            .collect::<Vec<_>>();

        let started = Instant::now();
        submit_jobs(fd, &jobs).map_err(|error| format!("submit: {error}"))?;
        prep_bo(fd, output.buffer.handle, PER_CASE_TIMEOUT_NS)
            .map_err(|error| format!("completion wait: {error}"))?;
        let dispatch = started.elapsed();

        let raw_output = std::slice::from_raw_parts(output.buffer.host_ptr, output_len).to_vec();
        #[cfg(feature = "hardware-characterization")]
        let pad_written = std::slice::from_raw_parts(
            output.buffer.host_ptr.add(output_len),
            output.buffer.size - output_len,
        )
        .iter()
        .filter(|byte| **byte != OUTPUT_SENTINEL)
        .count();
        let output = match &accumulator_tiles {
            Some(tiles) => assemble_staged_accumulator_output(shape, kernels, &raw_output, tiles)?,
            None => raw_output.clone(),
        };
        Ok(CaseExecution {
            plan,
            output,
            dispatch,
            #[cfg(feature = "hardware-characterization")]
            raw: raw_output,
            #[cfg(feature = "hardware-characterization")]
            pad_written,
        })
    }
}

/// One case's verdict, with the dispatch time that says whether the verdict
/// is about the shape at all.
struct CaseReport {
    dispatch: Duration,
    verdict: Result<CaseSuccess, String>,
}

impl CaseReport {
    /// Whether this case's dispatch ran long enough to be a killed job
    /// rather than a result.
    fn timed_out(&self) -> bool {
        self.verdict.is_err() && self.dispatch >= DISPATCH_TIMEOUT_FLOOR
    }
}

fn execute_case(file: &std::fs::File, fixture: &Conv2dFixture) -> Result<CaseReport, String> {
    let execution = execute_case_output(file, fixture)?;
    let dispatch = execution.dispatch;
    let report = compare_output(fixture, &execution.plan, &execution.output);
    if report.mismatches != 0 {
        return Ok(CaseReport {
            dispatch,
            verdict: Err(format!(
                "{} mismatches, max|diff|={}, tile_mismatches={:?}\n      {}",
                report.mismatches,
                report.max_abs_difference,
                report.tile_mismatches,
                report.samples.join("\n      "),
            )),
        });
    }
    Ok(CaseReport {
        dispatch,
        verdict: Ok(CaseSuccess {
            data_banks: execution.plan.data_banks(),
            weight_banks: execution.plan.weight_banks(),
            tiles: execution.plan.tiles().len(),
            max_abs_difference: report.max_abs_difference,
        }),
    })
}

fn cartesian_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    let input_channels = [3u32, 4, 5, 64, 128, 192, 256, 320, 384, 448, 512];
    let output_channels = [64u32, 128, 256, 512];

    // The broad Cartesian core: exactly the extent used by the expanded
    // vendor corpus, with both kernel sizes and both precisions.
    for precision in [OraclePrecision::Fp16, OraclePrecision::Int8] {
        for cin in input_channels {
            for cout in output_channels {
                for kernel in [1usize, 3] {
                    cases.push(Conv2dCase {
                        width: 28,
                        height: 28,
                        cin,
                        cout,
                        kernel: [kernel, kernel],
                        stride: 1,
                        padding: [kernel / 2, kernel / 2],
                        precision,
                        pattern: OraclePattern::Counting,
                    });
                }
            }
        }
    }

    // A smaller Cartesian selector grid catches indexing/permutation bugs
    // without doubling every expensive high-channel case.
    for precision in [OraclePrecision::Fp16, OraclePrecision::Int8] {
        for cin in [3u32, 5, 128, 256, 512] {
            for cout in [64u32, 256, 512] {
                cases.push(Conv2dCase {
                    width: 28,
                    height: 28,
                    cin,
                    cout,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision,
                    pattern: if precision == OraclePrecision::Int8 {
                        OraclePattern::SelectorsAffine { phase: 0 }
                    } else {
                        OraclePattern::Selectors { phase: 0 }
                    },
                });
            }
        }
    }

    // IREE materializes VGG's padding as real zero-border pixels. These are
    // the nine unique physical shapes behind all sixteen convolutions.
    let vgg = [
        (226, 3, 64),
        (226, 64, 64),
        (114, 64, 128),
        (114, 128, 128),
        (58, 128, 256),
        (58, 256, 256),
        (30, 256, 512),
        (30, 512, 512),
        (16, 512, 512),
    ];
    for precision in [OraclePrecision::Fp16, OraclePrecision::Int8] {
        for (extent, cin, cout) in vgg {
            for selector_case in [false, true] {
                let pattern = if selector_case {
                    if precision == OraclePrecision::Int8 {
                        OraclePattern::SelectorsAffine { phase: 1 }
                    } else {
                        OraclePattern::Selectors { phase: 1 }
                    }
                } else {
                    OraclePattern::Counting
                };
                cases.push(Conv2dCase {
                    width: extent,
                    height: extent,
                    cin,
                    cout,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [0, 0],
                    precision,
                    pattern,
                });
            }
        }
    }
    cases
}

/// Confirms the mechanism behind an apparent output-channel-group cutoff
/// observed during the original Cartesian investigation.
///
/// Focused measurements found every one of 224/225/32/33 exact -- the cutoff
/// is not a fixed per-task channel count, and 256/512 failing is not evidence
/// of missing output-channel-group task splitting after all. Host-side
/// `ConvPlan::data_banks`/`weight_banks` explains it instead:
/// `demand_based_cbuf_partition`'s starved-to-`streamed_preference` branch
/// (`conv.rs` around line 1183) returns as soon as coefficient demand
/// exceeds one bank, without ever comparing against the independently
/// hardware-validated `weight_banks_floor` minimum a few lines below it --
/// that comparison is unreachable once the earlier branch has already
/// returned. For Cin 3/4/5 K3 fp16, weight_channels is 8: `floor(8) = 3`
/// banks, but `streamed_preference` is only 1, so the plan starves itself to
/// 1 weight bank the moment coefficient demand needs more than one. Walking
/// `ConvPlan::data_banks`/`weight_banks` across Cout by hand finds the exact
/// bank-count flip (1/11 -> 11/1, etc.) at:
///
/// - fp16 K3, Cin 3/4/5: Cout 227 (still 1/11) -> 228 (11/1)
/// - int8 K3, Cin 3/4/5: Cout 226 (still 1/11) -> 227 (11/1)
/// - fp16 K1, Cin 384: Cout 426 (still 2/10) -> 427 (11/1)
/// - fp16 K1, Cin 448: Cout 365 (still 2/10) -> 366 (11/1)
///
/// If this is the real mechanism, each pair here should flip from correct to
/// all-zero-past-some-channel at exactly its listed boundary, with no gap
/// like the 225-vs-256 one that motivated this probe.
fn bank_partition_flip_boundary_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (precision, boundary) in [
        (OraclePrecision::Fp16, 227u32),
        (OraclePrecision::Int8, 226),
    ] {
        for cin in [3u32, 4, 5] {
            for cout in [boundary, boundary + 1] {
                cases.push(Conv2dCase {
                    width: 28,
                    height: 28,
                    cin,
                    cout,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision,
                    pattern: OraclePattern::Counting,
                });
            }
        }
    }
    for (cin, boundary) in [(384u32, 426u32), (448, 365)] {
        for cout in [boundary, boundary + 1] {
            cases.push(Conv2dCase {
                width: 28,
                height: 28,
                cin,
                cout,
                kernel: [1, 1],
                stride: 1,
                padding: [0, 0],
                precision: OraclePrecision::Fp16,
                pattern: OraclePattern::Counting,
            });
        }
    }
    cases
}

/// A real fp16 VGG-19 run through blocks 4-5 (all four Cin/Cout-512
/// convolutions) previously showed severe end-to-end disagreement against
/// CPU -- MAE roughly 30x worse than the same run capped at Cin/Cout <= 256,
/// with only 20.70% of logits within the 0.05 tolerance that the <= 256 run hit
/// 100% on. None of these shapes are affected by the CBUF bank-partition
/// bug fixed above (VGG never asks for small Cin with large Cout, or the
/// specific high-Cin K1 combinations that bug needed), and the Cartesian
/// oracle's `Counting`/`Selectors` patterns already pass at exactly these
/// shapes. The leading hypothesis is that something specific to *dense,
/// fully-diverse* coefficient data -- every tap and channel nonzero and
/// distinct, as real trained weights are -- breaks in a way neither of
/// those patterns exercises (`Counting` is uniform 1s; `Selectors` is
/// three nonzero taps per output with everything else zero).
///
/// This runs `Dense` at the two suspect Cin/Cout-512 shapes (VGG blocks 4
/// and 5) alongside the same pattern at a known-safe Cin/Cout-256 shape
/// (VGG block 3) as a control: if block 3 passes and blocks 4/5 fail, that
/// isolates the effect to Cin/Cout 512 specifically rather than to
/// something wrong with the `Dense` pattern or harness itself.
///
/// Status (2026-08-30, `f6843e4`): all five cases pass on RK3588 hardware
/// after the CBUF partition fixes. Keep this as a regression gate because
/// the earlier Counting/Selectors coverage passed while a real trained-weight
/// model did not. `tools/e2e_conv_regression.py` cross-builds and runs this exact
/// test before checking the compiler -> VMFB -> public-driver path too.
fn dense_coefficient_vgg_block_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (extent, cin, cout) in [
        // VGG block 3 control -- known-safe, Counting/Selectors already
        // pass here, and it is well outside the CBUF bank-partition bug's
        // range.
        (58u32, 128u32, 256u32),
        (58, 256, 256),
        // VGG block 4 -- the two suspect shapes.
        (30, 256, 512),
        (30, 512, 512),
        // VGG block 5 -- the other suspect shape.
        (16, 512, 512),
    ] {
        cases.push(Conv2dCase {
            width: extent,
            height: extent,
            cin,
            cout,
            kernel: [3, 3],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Fp16,
            pattern: OraclePattern::Dense { phase: 0 },
        });
    }
    cases
}

/// Hardware-confirmed exact i32-accumulator regression cases through the
/// shared production oracle. Together these cover a partial second output
/// block, a partial third block at stride 2, the K3 Cin=32 ceiling, the K1
/// transition from one tile at Cin=352 to two at Cin=353, the tile-local
/// contract's current Cin=384 ceiling, a large three-tile image, and Cout=512
/// ceilings with dense signed data.
fn int8_accumulator_regression_cases() -> Vec<Conv2dCase> {
    vec![
        Conv2dCase {
            width: 9,
            height: 7,
            cin: 5,
            cout: 63,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 0 },
        },
        Conv2dCase {
            width: 34,
            height: 34,
            cin: 32,
            cout: 64,
            kernel: [3, 3],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 2 },
        },
        Conv2dCase {
            width: 32,
            height: 32,
            cin: 352,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        },
        Conv2dCase {
            width: 32,
            height: 32,
            cin: 353,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        },
        Conv2dCase {
            width: 32,
            height: 32,
            cin: 384,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        },
        Conv2dCase {
            width: 32,
            height: 32,
            cin: 16,
            cout: 512,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 3 },
        },
        Conv2dCase {
            width: 34,
            height: 34,
            cin: 16,
            cout: 512,
            kernel: [3, 3],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 4 },
        },
        Conv2dCase {
            width: 33,
            height: 33,
            cin: 16,
            cout: 65,
            kernel: [3, 3],
            stride: 2,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 5 },
        },
        Conv2dCase {
            width: 226,
            height: 226,
            cin: 3,
            cout: 64,
            kernel: [3, 3],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Selectors { phase: 6 },
        },
    ]
}

/// Sweeps every supported native 16-channel input atom through the measured
/// dense K1 accumulator ceiling. Cin 16..=384 passes exactly, including the
/// transition to two tiles above Cin=352. Cin 385+ is rejected by
/// `Shape::parity_padded_shape` rather than submitted to hardware.
fn int8_accumulator_k1_supported_cin_atom_cases() -> Vec<Conv2dCase> {
    (16..=384)
        .step_by(16)
        .map(|cin| Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        })
        .collect()
}

/// Guards the exact logical-Cin planning transition: Cin 351 and 352 use one
/// tile, while 353, 354, and 367 use two. All five pass on RK3588 when each
/// accumulator tile owns its destination geometry (2026-08-31).
fn int8_accumulator_k1_cin_boundary_cases() -> Vec<Conv2dCase> {
    [351u32, 352, 353, 354, 367]
        .into_iter()
        .map(|cin| Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        })
        .collect()
}

/// Shapes the first expanded oracle run (RK3588, 2026-08-31) proved require
/// programmed-Cout parity padding. They are now a compact HAL regression
/// matrix: the logical cases below are translated by `build_fixture` through
/// `Shape::parity_padded_shape`, packed with zero surplus coefficients, and
/// compared only across their logical output channels.
///
/// * odd 9x7 output extents leave the final logical accumulator(s) unwritten;
/// * several small-Cin shapes corrupt most values at exact 32-lane block
///   boundaries.
///
/// Re-measured on `planck` 2026-08-31, each case alone in a fresh process
/// via `ROCKET_PROBE_ONLY` -- the only way to get an uncontaminated verdict,
/// since a case's result shifts with what ran before it. Counts below are
/// isolated runs on a healthy device; two entries turned out not to be
/// limitations at all:
///
///   * `Cin=3  Cout=1  1x1` -- fails 12/12. Real.
///   * `Cin=3  Cout=31 3x3` -- fails 12/12. Real.
///   * `Cin=3  Cout=32 3x3` -- fails 12/12. Real.
///   * `Cin=3  Cout=33 3x3` -- **passes 48/54**. Every one of the six
///     failures landed in a window right after a heavy failing sweep, so
///     this is device contamination, not a shape limit.
///   * `Cin=5  Cout=64 1x1` -- **passes 37/37**. Not a limitation; it only
///     ever failed as the fifth case of a sweep.
///   * `Cin=5  Cout=65 1x1` -- fails 12/12. Real.
///
/// All six points are explained by the parity rule in
/// `int8_accumulator_output_parity_cases`: a dense accumulator conv is
/// correct exactly when `tile_pixels * blocks_per_pixel` is even. Every case
/// here is 9x7, which is 63 pixels -- odd -- so parity falls to the block
/// count. Cout 33 and 64 give two blocks and pass; Cout 1, 31, 32 give one
/// and Cout 65 gives three, and those fail. Nothing here is specific to Cin
/// or the kernel, and none of it is specific to Cout either: the same Cout
/// values all pass at an even pixel count.
/// Dense fp16 geometries that the existing stride coverage misses.
///
/// Before this list, dense convolution above stride 1 was checked in exactly
/// two places, and neither could see the two defects below:
///
///   * `conv_wide_shape_hw.rs` runs Cin=3, Cout=8, 1x1 and 3x3 at strides 1
///     to 4 -- but with uniform 1.0 inputs *and* weights, so every output is
///     just a count of valid taps. That is blind to which input pixels were
///     read, as long as the right number of them were.
///   * `cartesian_cases` covers Cin 3/4/5 densely, but only at stride 1.
///
/// The one stride-2 dense case anywhere (33x33, Cin=16, Cout=65, in
/// `int8_accumulator_phase_cases`) happens to use an extent where
/// `(width - kernel)` divides by the stride exactly, which is precisely the
/// case that works.
///
/// # What these cover
///
/// *Window parity.* At stride > 1 an input extent where
/// `(extent - kernel) % stride != 0` leaves a partial trailing window that no
/// output tap consumes. `ColumnTile::from_output_range` then derives an
/// `in_cols` *smaller* than the row it sits in, and that value is programmed
/// as `CNA_DATA_SIZE0.datain_width` while `line_stride` keeps the full row
/// pitch. The pairs below straddle that boundary at three sizes: 33/35/65
/// divide exactly, 34/36/66 do not.
///
/// *Sub-atom input channels.* One 16-byte feature atom holds 8 fp16
/// channels. Cin 1/2/4 do not fill one; 8/16 do. Run at stride 1 so the
/// window-parity axis above is held fixed.
///
/// # A known flake in this list
///
/// `34x34 Cin=8` intermittently fails when the matrix runs in order, and
/// passes every time under `ROCKET_PROBE_ONLY`. That is the per-process
/// contamination `run_hardware_case_matrix` documents, not a verdict on the
/// shape: it flakes identically with the CBUF residency fix reverted, and its
/// plan (one tile, 34 rows) is unaffected by anything here. Isolate before
/// believing a failure on this row.
///
/// `OraclePattern::Dense` is the point of all of these: every tap and channel
/// carries a distinct nonzero weight, so a wrong-pixel or wrong-channel read
/// changes the result instead of cancelling out. Inputs are in [-3, 3] and
/// weights in {-2, -1, 1, 2}, so the largest accumulator any of these can
/// produce is `6 * 16 * 9 = 864`, well inside the 2048 where fp16 still
/// represents every integer exactly and the oracle's zero tolerance holds.
/// Geometries either side of the CBUF residency boundary.
///
/// The surface feature charge is counted in whole `data_entries` entries of
/// four atoms and rounds *up*, so a row whose atom count is not a multiple of
/// four still occupies its whole final entry.
/// `Shape::max_tile_input_rows_for_width_and_data_banks` used to charge bare
/// atoms instead, letting a tile claim rows that do not fit. The overflow
/// lands on the tail of the tile's last input row, which surfaces as the last
/// output row of that tile being wrong from some column onwards while every
/// earlier row is exact -- a single wrong row in an otherwise perfect result,
/// which is exactly the shape of failure a coarse tolerance check misses.
///
/// At Cin=16 fp16 a row is two atoms per pixel, so odd widths are the ones
/// that round up. The pairs below sit either side of the bound at three
/// widths, and the height sweep walks one width across it a row at a time:
/// 113x113 wanted 5643 entries against the 5632 available, while 115x113
/// fits at 5626 and has to keep working.
fn cbuf_residency_boundary_cases() -> Vec<Conv2dCase> {
    let dense = |width: u32, height: u32| Conv2dCase {
        width,
        height,
        cin: 16,
        cout: 16,
        kernel: [3, 3],
        stride: 2,
        padding: [0, 0],
        precision: OraclePrecision::Fp16,
        pattern: OraclePattern::Dense { phase: 0 },
    };

    let mut cases = Vec::new();
    // Widths that round up (odd) against their even neighbours, at a height
    // that forces a multi-tile split.
    for width in [109u32, 111, 112, 113, 114, 115, 117, 119] {
        cases.push(dense(width, 113));
    }
    // One width walked across the bound by height alone. Every one of these
    // is a single tile, which is what rules out tile *splitting* as the
    // cause: 113x99 is one tile that does not fit.
    for height in [91u32, 93, 95, 97, 99] {
        cases.push(dense(113, height));
    }
    cases
}

/// The first dense MobileNetV2 shape excluded only by the fp16 `Cout <= 512`
/// matcher bound: four 14x14 1x1 convolutions expand 88 channels to 528.
///
/// `MAX_OUTPUT_CHANNELS` now admits 768, but the fp16 matcher deliberately
/// remains narrower because large-footprint 3x3 shapes can produce all-zero
/// output with the same family of CBUF partitions. This exact 1x1 shape has
/// a far smaller coefficient footprint, so measure it independently before
/// widening the matcher. `Counting` verifies complete accumulation, while
/// `Selectors` and `Dense` catch coefficient-layout and ordinary-value errors.
#[cfg(feature = "hardware-characterization")]
fn fp16_mobilenetv2_cout_528_candidate_cases() -> Vec<Conv2dCase> {
    [
        OraclePattern::Counting,
        OraclePattern::Selectors { phase: 0 },
        OraclePattern::Dense { phase: 1 },
    ]
    .into_iter()
    .map(|pattern| Conv2dCase {
        width: 14,
        height: 14,
        cin: 88,
        cout: 528,
        kernel: [1, 1],
        stride: 1,
        padding: [0, 0],
        precision: OraclePrecision::Fp16,
        pattern,
    })
    .collect()
}

fn dense_geometry_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    let dense = |width: u32, height: u32, cin: u32, kernel: usize, stride: u32| Conv2dCase {
        width,
        height,
        cin,
        cout: 16,
        kernel: [kernel, kernel],
        stride,
        padding: [0, 0],
        precision: OraclePrecision::Fp16,
        pattern: OraclePattern::Dense { phase: 0 },
    };

    // Window parity at stride 2: exact / leftover / exact / leftover / ...
    for extent in [33u32, 34, 35, 36, 65, 66] {
        cases.push(dense(extent, extent, 16, 3, 2));
    }
    // The same boundary at stride 3 and 4. `(extent - 3) % stride`: 33 and 36
    // divide at stride 3, 35 divides at stride 4, the others do not.
    for extent in [33u32, 34, 35, 36] {
        cases.push(dense(extent, extent, 16, 3, 3));
        cases.push(dense(extent, extent, 16, 3, 4));
    }
    // A 1x1 control: at kernel 1 the derived `in_cols` always reaches the end
    // of the row, so these should pass at every extent and pin that down.
    for extent in [32u32, 33] {
        cases.push(dense(extent, extent, 16, 1, 2));
    }
    // Sub-atom input-channel counts, stride 1 so only Cin varies. 8 fp16
    // channels fill one 16-byte feature atom; 1/2/4 do not.
    for cin in [1u32, 2, 4, 8, 16, 32] {
        cases.push(dense(34, 34, cin, 3, 1));
    }
    // A *column-partitioned* stride. `ConvPlan` refused this combination
    // outright until 2026-09-06 -- horizontal tiling was capture-backed at
    // stride 1 only -- and the 3584 channel ceilings are what made it
    // reachable: `Shape::max_tile_input_width` falls as `Cin` rises, to 18
    // pixels at fp16 `Cin` 3584, so a 32-wide strided convolution now needs
    // a partition where at `Cin` 1792 it did not.
    //
    // `Dense` cannot carry the wide case (its accumulator leaves fp16's
    // exact range long before `Cin` 3584), so the first is `Selectors`,
    // which moves if a column, tap or channel is permuted. The second is
    // the read map, on the geometry that actually exercises a halo: k=3 at
    // stride 2 with padding, where each column tile overlaps its neighbour
    // and `Cout == Cin` makes every output channel name the input channel
    // it came from.
    cases.push(Conv2dCase {
        width: 32,
        height: 32,
        cin: 3584,
        cout: 64,
        kernel: [1, 1],
        stride: 2,
        padding: [0, 0],
        precision: OraclePrecision::Fp16,
        pattern: OraclePattern::Selectors { phase: 7 },
    });
    cases.push(Conv2dCase {
        width: 160,
        height: 8,
        cin: 512,
        cout: 512,
        kernel: [3, 3],
        stride: 2,
        padding: [1, 1],
        precision: OraclePrecision::Fp16,
        pattern: OraclePattern::OneHotNeutral80 {
            phase: 0,
            signed_input: false,
        },
    });
    cases
}

fn int8_accumulator_parity_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (cin, cout, kernel) in [
        (3u32, 1u32, 1usize),
        (3, 31, 3),
        (3, 32, 3),
        (3, 33, 3),
        (5, 64, 1),
        (5, 65, 1),
    ] {
        cases.push(Conv2dCase {
            width: 9,
            height: 7,
            cin,
            cout,
            kernel: [kernel, kernel],
            stride: 1,
            padding: [kernel / 2, kernel / 2],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 0 },
        });
    }
    cases
}

/// Cout swept across the accumulator's 128-byte output-surface boundaries.
///
/// `Shape::output_atom_bytes` is 128 for a dense int8 accumulator -- 32 i32
/// channels per surface -- so this walks Cout over every multiple of 32 and
/// the values either side of it.
///
/// Measured on `planck` 2026-08-31, isolated via `ROCKET_PROBE_ONLY`. At
/// 9x7 the result is exact at all 21 points in both families: every odd
/// block count fails and every even one passes.
///
/// **That reading was too narrow.** Both families here are 9x7, which is 63
/// pixels -- odd -- so the block count alone decided the parity of
/// `pixels * blocks`. At 4x4, 16 pixels, *every* Cout passes including the
/// odd block counts. The rule this sweep was really measuring is the one in
/// `int8_accumulator_output_parity_cases`: `tile_pixels * blocks_per_pixel`
/// must be even. Read the table below as "at 63 pixels", not as a law about
/// Cout.
///
/// | blocks/pixel | Cout range   | result |
/// |--------------|--------------|--------|
/// | 1            | 1..=32       | fails  |
/// | 2            | 33..=64      | passes |
/// | 3            | 65..=96      | fails  |
/// | 4            | 97..=128     | passes |
/// | 5            | 129..=160    | fails  |
/// | 6, 8         | 161..=192,256| passes |
///
/// This subsumes every entry of `int8_accumulator_parity_regression_cases`,
/// all of which are 9x7.
///
/// Raising the accumulator output granule to 64, so the padded count always
/// lands on an even block boundary, changes nothing on hardware -- so the
/// rounding in `Shape::padded_out_channels` is not the mechanism. The
/// mechanism is in `int8_accumulator_output_layout_probe`: the DPU commits
/// accumulator output in 256-byte units, and the 128-byte block model only
/// coincides with that when the total block count is even.
///
/// Measure with `ROCKET_PROBE_ONLY`, one case per process: a plain sweep
/// contaminates its own later rows, and even isolated runs are skewed by a
/// recent history of failures -- Cout 33/40/48 at K1x1 read as failures in a
/// first pass and pass 12/12 once measured on a rested device.
fn int8_accumulator_cout_sweep_cases() -> Vec<Conv2dCase> {
    const COUT: [u32; 21] = [
        1, 2, 8, 16, 31, 32, 33, 40, 48, 63, 64, 65, 80, 96, 127, 128, 129, 160, 192, 255, 256,
    ];
    let mut cases = Vec::new();
    for (cin, kernel) in [(5u32, 1usize), (3, 3)] {
        for cout in COUT {
            cases.push(Conv2dCase {
                width: 9,
                height: 7,
                cin,
                cout,
                kernel: [kernel, kernel],
                stride: 1,
                padding: [kernel / 2, kernel / 2],
                precision: OraclePrecision::Int8Accumulator,
                pattern: OraclePattern::Dense { phase: 0 },
            });
        }
    }
    cases
}

/// Does the even-blocks Cout rule actually depend only on Cout?
///
/// `int8_accumulator_cout_sweep_cases` established the rule at 9x7 with
/// Cin=5 and Cin=3, and it held at all 21 Cout values in both. But the
/// layout probe's own control shape, 4x4 with Cin=8, *passes* at Cout 32 and
/// 96 -- both odd block counts the rule says must fail. So the rule is not a
/// property of Cout alone, and this matrix is what separates the spatial
/// size from Cin.
///
/// Ordered Cin-major within each spatial size so a sweep walks one variable
/// at a time. Measure with `ROCKET_PROBE_ONLY`.
fn int8_accumulator_cout_shape_interaction_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (width, height) in [(4u32, 4u32), (9, 7)] {
        for cin in [3u32, 5, 8, 16] {
            for cout in [32u32, 64, 96] {
                cases.push(Conv2dCase {
                    width,
                    height,
                    cin,
                    cout,
                    kernel: [1, 1],
                    stride: 1,
                    padding: [0, 0],
                    precision: OraclePrecision::Int8Accumulator,
                    pattern: OraclePattern::Dense { phase: 0 },
                });
            }
        }
    }
    cases
}

/// Tests the unified parity rule the Cout and shape sweeps converge on.
///
/// The Cout rule was never about Cout. 4x4 passes at every Cout, including
/// the odd block counts that fail at 9x7 -- and 4x4 has 16 pixels while 9x7
/// has 63. What both sweeps were really measuring is
///
/// > `tile_pixels * blocks_per_pixel` must be **even**,
///
/// i.e. a tile's output must be a whole number of 256-byte units, as if the
/// DPU commits output two 128-byte blocks at a time. An even pixel count
/// satisfies it for any Cout, which is why 4x4 never fails; an odd one
/// leaves the parity to the block count, which is why 9x7 tracks Cout.
///
/// These twelve cases are chosen so pixel parity and block parity disagree,
/// which the earlier sweeps never did -- both held one fixed while moving
/// the other. Predictions, all at Cin=8 and 1x1:
///
/// | shape | pixels | Cout | blocks | product | predicted |
/// |-------|--------|------|--------|---------|-----------|
/// | 3x3   | 9 odd  |  32  | 1      |  9 odd  | fails     |
/// | 3x3   | 9 odd  |  64  | 2      | 18 even | passes    |
/// | 3x3   | 9 odd  |  96  | 3      | 27 odd  | fails     |
/// | 4x4   | 16 even|  32  | 1      | 16 even | passes    |
/// | 4x4   | 16 even|  96  | 3      | 48 even | passes    |
/// | 5x5   | 25 odd |  64  | 2      | 50 even | passes    |
/// | 5x5   | 25 odd |  96  | 3      | 75 odd  | fails     |
/// | 6x6   | 36 even|  32  | 1      | 36 even | passes    |
/// | 9x7   | 63 odd | 128  | 4      | 252 even| passes    |
/// | 9x7   | 63 odd | 160  | 5      | 315 odd | fails     |
/// | 8x8   | 64 even| 160  | 5      | 320 even| passes    |
/// | 8x8   | 64 even|  32  | 1      | 64 even | passes    |
/// | 3x4   | 12 even|  32  | 1      | 12 even | passes    |
/// | 4x3   | 12 even|  32  | 1      | 12 even | passes    |
/// | 9x8   | 72 even|  32  | 1      | 72 even | passes    |
/// | 5x5   | 25 odd |  32  | 1      | 25 odd  | fails     |
///
/// The last four are the padding question, and they **pass on hardware**:
/// 3x3 and 9x7 fail at Cout=32, while 3x4, 4x3 and 9x8 -- the same shapes
/// one output row or column larger -- are all correct, with 5x5 staying odd
/// as the control. Computing one extra output row or column and discarding
/// it is therefore a real fix lever, not just an arithmetic one.
///
/// **Pad the width, not the height.** `tile_pixels` is per *tile*:
/// `tile.rows.out_rows * tile.columns.out_cols`, a 2D subsection of the
/// output that `plan_grid` produces by splitting columns and then greedily
/// splitting rows to CBUF capacity. Every tile has to satisfy the parity
/// independently. An even `out_cols` makes `rows * out_cols` even for *any*
/// row split, so padding the width to even is robust against however the
/// planner tiles. An even output *height* only helps while the shape stays
/// one tile -- greedy row splitting readily produces odd per-tile row counts
/// (8 rows becoming 5+3), and each of those tiles would then violate the
/// parity on its own. The shapes here are all single-tile, so they cannot
/// distinguish the two; that distinction is untested.
/// | 8x8   | 64 even|  32  | 1      | 64 even | passes    |
fn int8_accumulator_output_parity_cases() -> Vec<Conv2dCase> {
    [
        (3u32, 3u32, 32u32),
        (3, 3, 64),
        (3, 3, 96),
        (4, 4, 32),
        (4, 4, 96),
        (5, 5, 64),
        (5, 5, 96),
        (6, 6, 32),
        (9, 7, 128),
        (9, 7, 160),
        (8, 8, 160),
        (8, 8, 32),
        // Does *one extra output row or column* rescue a failing shape?
        // 3x3 Cout=32 fails at 9 pixels; 3x4 and 4x3 are the same shape one
        // row or one column larger, 12 pixels, even. 9x7 Cout=32 fails at 63;
        // 9x8 is one row more, 72, even. 5x5 stays odd at 25 as the control
        // that the extra row is what matters, not the size change.
        (3, 4, 32),
        (4, 3, 32),
        (9, 8, 32),
        (5, 5, 32),
    ]
    .into_iter()
    .map(|(width, height, cout)| Conv2dCase {
        width,
        height,
        cin: 8,
        cout,
        kernel: [1, 1],
        stride: 1,
        padding: [0, 0],
        precision: OraclePrecision::Int8Accumulator,
        pattern: OraclePattern::Dense { phase: 0 },
    })
    .collect()
}

#[cfg(feature = "hardware-characterization")]
fn int8_neutral80_one_hot_four_way_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::with_capacity(4);
    for signed_input in [false, true] {
        for kernel in [1usize, 3] {
            cases.push(Conv2dCase {
                width: 9,
                height: 7,
                cin: 3,
                cout: 32,
                kernel: [kernel, kernel],
                stride: 1,
                // No padding keeps every selected K3 tap in-bounds, making
                // a tap-order failure distinct from padding semantics.
                padding: [0, 0],
                precision: OraclePrecision::Int8,
                pattern: OraclePattern::OneHotNeutral80 {
                    phase: 2,
                    signed_input,
                },
            });
        }
    }
    cases
}

#[cfg(feature = "hardware-characterization")]
fn int8_raw_coefficient_byte_sweep_case(unit_gain: bool) -> Conv2dCase {
    Conv2dCase {
        width: 1,
        height: 1,
        cin: 1,
        cout: 256,
        kernel: [1, 1],
        stride: 1,
        padding: [0, 0],
        precision: OraclePrecision::Int8,
        pattern: if unit_gain {
            OraclePattern::RawByteSweepUnit
        } else {
            OraclePattern::RawByteSweep
        },
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else {
        "non-string panic payload".to_string()
    }
}

fn assert_planable_and_gap_free(cases: Vec<Conv2dCase>) {
    for case in cases {
        let shape = case
            .shape()
            .parity_padded_shape(case.kernel)
            .expect("supported oracle case should have a programmed HAL shape");
        let plan = ConvPlan::new(shape, case.kernel);
        let out_width = shape.output_width(case.kernel) as usize;
        let out_height = shape.output_height(case.kernel) as usize;
        let mut coverage = vec![0u8; out_width * out_height];
        for tile in plan.tiles() {
            let tile_row_capacity = shape.max_tile_input_rows_for_width_and_data_banks(
                tile.columns.in_cols,
                plan.data_banks(),
            );
            assert!(
                tile.rows.in_rows <= tile_row_capacity,
                "{}: tile reads {} rows beyond capacity {}",
                case.label(),
                tile.rows.in_rows,
                tile_row_capacity,
            );
            assert!(
                shape.dense_feature_offset_safe(tile.rows.in_first),
                "{}: tile at in_first={} has input byte offset {} mod 16",
                case.label(),
                tile.rows.in_first,
                tile.rows.in_first * shape.input_row_stride() % 16,
            );
            for y in
                tile.rows.out_first as usize..(tile.rows.out_first + tile.rows.out_rows) as usize
            {
                for x in tile.columns.out_first as usize
                    ..(tile.columns.out_first + tile.columns.out_cols) as usize
                {
                    coverage[y * out_width + x] += 1;
                }
            }
        }
        assert!(
            coverage.iter().all(|count| *count == 1),
            "{}: output coverage has gaps or overlaps",
            case.label(),
        );
    }
}

#[test]
fn cartesian_matrix_is_planable_and_gap_free() {
    let cases = cartesian_cases();
    assert_eq!(cases.len(), 242);
    assert_planable_and_gap_free(cases);
}

#[test]
fn bank_partition_flip_boundary_matrix_is_planable_and_gap_free() {
    let cases = bank_partition_flip_boundary_cases();
    assert_eq!(cases.len(), 16);
    assert_planable_and_gap_free(cases);
}

#[test]
fn dense_coefficient_vgg_block_matrix_is_planable_and_gap_free() {
    let cases = dense_coefficient_vgg_block_cases();
    assert_eq!(cases.len(), 5);
    assert_planable_and_gap_free(cases);
}

#[test]
fn int8_accumulator_matrices_are_planable_and_gap_free() {
    let regression = int8_accumulator_regression_cases();
    assert_eq!(regression.len(), 9);
    assert_eq!(
        ConvPlan::new(regression[3].shape(), regression[3].kernel)
            .tiles()
            .len(),
        2
    );
    assert_eq!(
        ConvPlan::new(regression[8].shape(), regression[8].kernel)
            .tiles()
            .len(),
        3
    );
    assert_planable_and_gap_free(regression);

    let parity_regression = int8_accumulator_parity_regression_cases();
    assert_eq!(parity_regression.len(), 6);
    assert_planable_and_gap_free(parity_regression);
}

#[test]
fn int8_accumulator_k1_supported_cin_atoms_are_planable_and_gap_free() {
    let cases = int8_accumulator_k1_supported_cin_atom_cases();
    assert_eq!(cases.len(), 24);
    assert_eq!(cases.first().unwrap().cin, 16);
    assert_eq!(cases.last().unwrap().cin, 384);
    assert!(cases.windows(2).all(|pair| pair[1].cin - pair[0].cin == 16));
    assert_planable_and_gap_free(cases);
}

#[test]
fn int8_accumulator_k1_cin_boundary_is_planable_and_gap_free() {
    let cases = int8_accumulator_k1_cin_boundary_cases();
    assert_eq!(
        cases.iter().map(|case| case.cin).collect::<Vec<_>>(),
        [351, 352, 353, 354, 367]
    );
    assert_eq!(
        ConvPlan::new(cases[1].shape(), cases[1].kernel)
            .tiles()
            .len(),
        1
    );
    assert_eq!(
        ConvPlan::new(cases[2].shape(), cases[2].kernel)
            .tiles()
            .len(),
        2
    );
    assert_planable_and_gap_free(cases);
}

#[cfg(feature = "hardware-characterization")]
#[test]
fn int8_accumulator_cbuf_split_characterization_matrix_is_planable() {
    for cin in [384u32, 385, 400, 512] {
        let case = Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        };
        for weight_banks in 1..=5 {
            let data_banks = 12 - weight_banks;
            let plan =
                ConvPlan::with_cbuf_banks(case.shape(), case.kernel, data_banks, weight_banks);
            assert_eq!(plan.data_banks(), data_banks, "Cin={cin}");
            assert_eq!(plan.weight_banks(), weight_banks, "Cin={cin}");
            assert!(
                !plan.tiles().is_empty(),
                "Cin={cin}, {data_banks}/{weight_banks}"
            );
        }
    }
}

/// Index to resume a hardware sweep at, for picking one back up after a
/// reboot has cleared a sick device. Zero, the default, starts at the top.
fn probe_resume_index() -> usize {
    std::env::var("ROCKET_PROBE_RESUME_AT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

/// Case index to run entirely on its own, for an uncontaminated verdict on a
/// single shape.
///
/// Results in these sweeps are order dependent -- a case can pass when it
/// runs first and fail from the same sweep a few cases later -- so the only
/// trustworthy measurement of one shape is that shape running first in a
/// fresh process. Loop this over the indices, several passes each, rather
/// than reading one row out of one sweep. Takes precedence over
/// `ROCKET_PROBE_RESUME_AT`.
fn probe_only_index() -> Option<usize> {
    std::env::var("ROCKET_PROBE_ONLY")
        .ok()
        .and_then(|value| value.parse().ok())
}

/// A shape well inside the known-good region, used to prove the device is
/// still healthy. Dense signed K1 accumulator at Cin=64 passes on any
/// healthy RK3588, so a failure here is a statement about the *device*
/// rather than about whatever shape is under test.
fn accumulator_canary_passes(file: &std::fs::File) -> bool {
    let case = Conv2dCase {
        width: 32,
        height: 32,
        cin: 64,
        cout: 64,
        kernel: [1, 1],
        stride: 1,
        padding: [0, 0],
        precision: OraclePrecision::Int8Accumulator,
        pattern: OraclePattern::Dense { phase: 1 },
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let fixture = build_fixture(case)?;
        execute_case(file, &fixture)
    }));
    matches!(result, Ok(Ok(_)))
}

/// Runs a case matrix, accumulating shape failures but halting on a sick
/// device.
///
/// Shape failures accumulate exactly as they always did: one bad case never
/// prevents later cases from running. The one exception is the RK3588's sick
/// state. After roughly fifteen to twenty failing jobs the NPU starts
/// returning wrong results for *every* shape, including ones that passed
/// seconds earlier, and nothing reports it -- `prep_bo` still succeeds well
/// inside its timeout. Past that point a sweep measures the device rather
/// than the shapes, so every failure re-checks a known-good canary and the
/// run stops the moment the canary goes.
///
/// The canary is the only reliable discriminator, so do not try to read the
/// device's health off the values. A `got -1515870800` means the DPU never
/// wrote those bytes, which is how the dense Cin>384 failures present, but
/// fully written *wrong* values occur both for genuine shape failures (the
/// Cout=31/33 partial-block cases in the known-limitations probe report
/// `max|diff|` of 45 on a perfectly healthy device) and for a sick one.
///
/// Only a reboot clears the sick state -- not idle, not a fresh process, not
/// a reopened fd. Reboot the board, then resume with
/// `ROCKET_PROBE_RESUME_AT`, which this prints for you.
///
/// **The canary is necessary but not sufficient.** Results here are also
/// order dependent, and at small shapes outright flaky, in ways a Cin=64
/// canary does not detect. In the original raw parity probe,
/// Cin=3 Cout=33 and Cin=5 Cout=64 both *pass* when they run first and fail
/// mid-sweep, and even in isolation Cin=3 Cout=33 failed once in six
/// otherwise identical runs. Contamination is per-process: a fresh process
/// clears it, intervening successful jobs do not, which points at buffer or
/// DMA-address reuse rather than NPU state. So a verdict on one shape needs
/// `ROCKET_PROBE_RESUME_AT` to run it *first*, repeated a few times -- never
/// one row from one sweep.
/// How many mismatches a failure report quotes. Twelve is enough to read a
/// signature; `ROCKET_MISMATCH_SAMPLES` raises it when the whole map is the
/// measurement.
fn mismatch_sample_limit() -> usize {
    std::env::var("ROCKET_MISMATCH_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(12)
}

fn run_hardware_case_matrix(title: &str, cases: Vec<Conv2dCase>) {
    let _device_guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let total_cases = cases.len();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let resume = probe_resume_index();
    let only = probe_only_index();
    let mut failures = Vec::new();
    let mut device_timeouts: Vec<String> = Vec::new();
    let mut sick_after = None;
    let mut attempted = 0usize;
    let mut skipped = 0usize;

    println!("\n=== {title} ===");
    if submit_shape() == SubmitShape::OneJob {
        println!("  every case's tiles submitted as the tasks of ONE job");
    }
    match only {
        Some(index) => println!("  running index {index} of {total_cases} on its own"),
        None if resume != 0 => println!("  resuming at index {resume} of {total_cases}"),
        None => {}
    }

    if !accumulator_canary_passes(&file) {
        println!(
            "  CANARY FAILED before any measurement (dense K1 Cin=64, which passes on any\n  \
             healthy device). The NPU is sick -- reboot the board and re-run. Nothing this\n  \
             sweep could print below would be trustworthy."
        );
        panic!("{title} did not run: the NPU is sick, reboot the board");
    }

    for (index, case) in cases.into_iter().enumerate() {
        let wanted = match only {
            Some(only) => index == only,
            None => index >= resume,
        };
        if !wanted {
            skipped += 1;
            continue;
        }
        attempted += 1;
        let label = case.label();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let fixture = build_fixture(case)?;
            execute_case(&file, &fixture)
        }));
        let failure = match result {
            Ok(Ok(report)) => {
                let dispatch = report.dispatch;
                let timed_out = report.timed_out();
                match report.verdict {
                    Ok(success) => {
                        println!(
                            "[{}/{}] ok   {label} banks={}/{} tiles={}{}{}",
                            index + 1,
                            total_cases,
                            success.data_banks,
                            success.weight_banks,
                            success.tiles,
                            success.tolerance_note(),
                            dispatch::note(dispatch),
                        );
                        continue;
                    }
                    // A dispatch this long did not produce a result to
                    // disagree with: the watchdog killed the job and
                    // `PREP_BO` returned success over an error-signalled
                    // fence. Recording it as a shape failure is how a device
                    // event gets written down as a hardware limit, which has
                    // happened here before.
                    Err(error) if timed_out => {
                        println!(
                            "[{}/{}] DEVICE TIMEOUT, not a shape result: {label}\n      \
                             dispatch took {:.0} ms (healthy is milliseconds); the job was \
                             killed by the watchdog and the output is partly unwritten\n      \
                             {error}",
                            index + 1,
                            total_cases,
                            dispatch.as_secs_f64() * 1e3,
                        );
                        device_timeouts.push(label.clone());
                        continue;
                    }
                    Err(error) => {
                        println!(
                            "[{}/{}] FAIL {label}{}\n      {error}",
                            index + 1,
                            total_cases,
                            dispatch::note(dispatch),
                        );
                        format!("{label}: {error}")
                    }
                }
            }
            Ok(Err(error)) => {
                println!(
                    "[{}/{}] FAIL {label}\n      {error}",
                    index + 1,
                    total_cases
                );
                format!("{label}: {error}")
            }
            Err(payload) => {
                let error = panic_message(payload);
                println!(
                    "[{}/{}] PANIC {label}\n      {error}",
                    index + 1,
                    total_cases
                );
                format!("{label}: panic: {error}")
            }
        };
        failures.push(failure);

        if !accumulator_canary_passes(&file) {
            sick_after = Some(index);
            break;
        }
    }

    let not_run = total_cases - attempted - skipped;

    println!("\n=== {title} summary ===");
    println!(
        "  passed: {} of {attempted} attempted",
        attempted - failures.len()
    );
    println!("  failed: {}", failures.len());
    if !device_timeouts.is_empty() {
        println!(
            "  device timeouts (not measured): {}",
            device_timeouts.len()
        );
    }
    if skipped != 0 {
        println!("  skipped: {skipped}");
    }
    if sick_after.is_some() {
        println!("  not run (device went sick): {not_run}");
    }
    for (index, failure) in failures.iter().enumerate() {
        println!("    {}. {failure}", index + 1);
    }

    if let Some(index) = sick_after {
        println!(
            "\n  CANARY FAILED after case {} of {total_cases}. The device is sick from here on,\n  \
             so that case is the last trustworthy row and the remaining {not_run} were not run.\n  \
             Reboot the board, then continue with:\n    \
             ROCKET_PROBE_RESUME_AT={} <this binary> <test name> --ignored --nocapture",
            index + 1,
            index + 1,
        );
        panic!(
            "{title} stopped after case {} of {total_cases}: the NPU went sick. Reboot the \
             board and resume with ROCKET_PROBE_RESUME_AT={}",
            index + 1,
            index + 1,
        );
    }

    if !device_timeouts.is_empty() {
        println!(
            "\n  {} case(s) were NOT MEASURED because the NPU job was killed mid-dispatch:",
            device_timeouts.len()
        );
        for (index, label) in device_timeouts.iter().enumerate() {
            println!("    {}. {label}", index + 1);
        }
        println!(
            "  These are device events, not shape results, and are excluded from the verdict\n               above. Confirm with `sudo dmesg | grep -i npu` -- a killed job logs `NPU job timed\n               out` with a `CNA_S_STATUS 0x10008` signature. They cluster when the machine was\n               busy in the preceding second, which is why `cargo nextest` provokes them (it runs\n               cargo immediately before the test) and a one-second idle gap almost never does.\n               To measure one properly: ROCKET_PROBE_ONLY=<index>, after a short idle.\n               Set ROCKET_STRICT_DISPATCH=1 to make these fail the run instead."
        );
    }

    assert!(
        failures.is_empty(),
        "{} of {attempted} cases failed in {title}; complete diagnostics are above",
        failures.len(),
    );
    assert!(
        device_timeouts.is_empty() || !dispatch::strict(),
        "{} of {attempted} cases in {title} were killed mid-dispatch and \
         ROCKET_STRICT_DISPATCH is set",
        device_timeouts.len(),
    );
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- confirms failure starts exactly at ConvPlan's bank-partition flip"]
fn bank_partition_flip_boundary_probe_runs_every_case_before_failing() {
    let cases = bank_partition_flip_boundary_cases();
    assert_eq!(cases.len(), 16);
    run_hardware_case_matrix("bank-partition flip boundary probe", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- guards dense diverse coefficients at VGG's Cin/Cout-512 blocks"]
fn dense_coefficient_vgg_blocks_match_oracle() {
    let cases = dense_coefficient_vgg_block_cases();
    assert_eq!(cases.len(), 5);
    run_hardware_case_matrix("dense-coefficient VGG block regression", cases);
}

/// An env-driven single-datatype sweep, for bisecting a boundary a ladder
/// has found.
///
/// The dtype ladders answer "does this shape work"; when one of them turns
/// up a shape that does *not*, the next question is always the same -- where
/// exactly does it start, and is the neighbouring rung affected too. Doing
/// that by editing a ladder and re-cross-compiling costs a round trip per
/// question, and the answers are not worth committing as tests. This runs
/// the sweep from the command line instead, through the same
/// `run_hardware_case_matrix` the ladders use, so a watchdog kill is
/// labelled `DEVICE TIMEOUT` rather than being read as a shape result.
///
///     ROCKET_DTYPE_SWEEP=tf32/cout/16/3/64/12,16,20,24 \
///       ./conv2d_oracle_hw dtype_boundary_probe --ignored --nocapture
///
/// The spec is `precision/axis/extent/kernel/fixed/values[/stride]`: `axis`
/// is `cin` or `cout`, `fixed` is whichever of the two the axis does not
/// sweep, `values` is the sweep, and the optional seventh field is the
/// stride (1 when absent). `extent` is `N` for an `N x N` image or `WxH` for
/// a rectangular one -- the fully-connected lowering makes a matmul a
/// convolution of height *one*, so `1x1` and `7x1` are shapes worth
/// sweeping and a square extent cannot express them. Every case runs
/// `Selectors` (`SelectorsAffine` at int8), which varies with y, x and
/// channel; `ROCKET_DTYPE_SWEEP_PATTERN=counting|dense|onehot` picks another.
///
/// **On a height-one image `Selectors` and `Dense` cannot see a pixel
/// shift.** Their input is `((y*13 + x*7 + c*3 + (y*x)%5 + phase) % 7) - 3`,
/// and at y = 0 the `x*7` term vanishes modulo 7, so every pixel of a
/// channel carries the same value. That is how C10's wide-row fault first
/// read as "some channels wrong" rather than "the last slab read from the
/// wrong pixel". `onehot` is the instrument for that question: with
/// `Cout == Cin` every output channel copies one input channel, the input
/// value encodes its own NHWC linear index modulo 61, and a wrong value
/// says where the read came from. `ROCKET_MISMATCH_SAMPLES=<n>` raises the
/// twelve-sample cap on the failure report so the whole map is printed.
///
/// **The pattern is part of the measurement, and picking the wrong one has
/// already cost this repo a false hardware finding.** int8 routes to
/// `SelectorsAffine` above because raw `Selectors` is a signed coefficient
/// form that is not the int8 ABI: it fails at *every* kernel size, 1x1
/// included. Until 2026-09-07 this probe had no such branch, int8 fell
/// through to `Selectors`, and the resulting failures at 5x5 and 7x7 were
/// written up as an int8 coefficient fault above 3x3 (ISSUES.md C9) and
/// guarded against for three days. `Dense` is signed too and still fails int8
/// at every kernel size -- it is not an int8 pattern. Before reading any
/// sweep result as a shape result, **run the same pattern at a shape already
/// known good**; at int8 that is 1x1 or 3x3, which the ladders gate.
///
/// `ROCKET_CHANNEL_SPLIT_JOBS=<n>` re-plans each case as at least `n`
/// output-channel slices, the split the driver's fan-out policy makes of a
/// GEMV at `n` contexts (ISSUES.md P11); the slices still run on one file.
///
/// `ROCKET_CBUF_SPLIT=<data>/<weight>` forces the CBUF partition, which is
/// how to tell a shape short of feature banks from one wrong for another
/// reason: C10's rows failed at 9/3 exactly as at 5/7.
///
/// Channel ceilings are lifted for the duration, so a sweep can walk past a
/// precision's constant to find out whether the constant is where the
/// hardware stops. `ROCKET_DTYPE_SWEEP_BACKED=1` keeps them: a `Cout` past
/// one job then plans as the shipped split does, in channel slices of at
/// most the precision's measured 4096 (ISSUES.md P11), where the lifted
/// ceiling slices at the 8192 register field.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- env-driven, see the doc comment"]
fn dtype_boundary_probe() {
    if std::env::var_os("ROCKET_DTYPE_SWEEP_BACKED").is_none() {
        unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    }
    // Nothing to sweep unless the caller says what to sweep. Returning
    // rather than failing keeps a whole-binary `--include-ignored` run
    // green: this is an instrument, not a regression.
    let Ok(spec) = std::env::var("ROCKET_DTYPE_SWEEP") else {
        println!("\n  dtype_boundary_probe: set ROCKET_DTYPE_SWEEP to run it, e.g.");
        println!("    ROCKET_DTYPE_SWEEP=tf32/cout/16/3/64/12,16,20,24");
        return;
    };
    let fields: Vec<&str> = spec.split('/').collect();
    assert!(
        matches!(fields.len(), 6 | 7),
        "ROCKET_DTYPE_SWEEP=precision/axis/extent/kernel/fixed/values[/stride]"
    );
    // Stride is programmed by the CNA ahead of the precision and channel
    // stages, so it is a seventh field rather than another axis: it varies
    // independently of everything else a sweep is asking about, and the
    // channel ladders needed it to ask whether a raised ceiling still holds
    // when the window walks.
    let stride: u32 = fields
        .get(6)
        .map_or(1, |value| value.parse().expect("stride"));
    let precision = match fields[0] {
        "fp16" => OraclePrecision::Fp16,
        "fp16acc" => OraclePrecision::Fp16Accumulator,
        "bf16" => OraclePrecision::Bf16,
        "int16" => OraclePrecision::Int16,
        "int4" => OraclePrecision::Int4,
        "tf32" => OraclePrecision::Tf32,
        "int8" => OraclePrecision::Int8,
        "int8acc" => OraclePrecision::Int8Accumulator,
        other => panic!("unknown precision {other}"),
    };
    let (width, height) = match fields[2].split_once('x') {
        Some((width, height)) => (
            width.parse().expect("extent width"),
            height.parse().expect("extent height"),
        ),
        None => {
            let extent: u32 = fields[2].parse().expect("extent");
            (extent, extent)
        }
    };
    let kernel: usize = fields[3].parse().expect("kernel");
    // `ROCKET_DTYPE_SWEEP_PAD=<n>` overrides the `kernel / 2` CNA padding --
    // a compiled model often materializes its pad, so the convolution it
    // dispatches is the padded extent at padding 0 (ResNet50's 7x7 stem is
    // 230x230 at 0, not 224x224 at 3).
    let pad: usize = std::env::var("ROCKET_DTYPE_SWEEP_PAD")
        .ok()
        .map_or(kernel / 2, |value| {
            value.parse().expect("ROCKET_DTYPE_SWEEP_PAD")
        });
    let fixed: u32 = fields[4].parse().expect("fixed channel count");
    let pattern = match std::env::var("ROCKET_DTYPE_SWEEP_PATTERN").as_deref() {
        Ok("counting") => OraclePattern::Counting,
        Ok("dense") => OraclePattern::Dense { phase: 1 },
        // `magnitude:<input>`: every input at `<input>`, every weight one, so
        // the accumulator is `taps * Cin * input` and a sweep over `Cin`
        // walks its magnitude past a datapath width. See
        // `OraclePattern::Magnitude`.
        Ok(spec) if spec.starts_with("magnitude:") => {
            let mut fields = spec["magnitude:".len()..].split(':');
            let mut field = || {
                fields
                    .next()
                    .map(|value| value.parse::<i32>().expect("integer"))
            };
            OraclePattern::Magnitude {
                input: field().expect("ROCKET_DTYPE_SWEEP_PATTERN=magnitude:<input>[:<bias>]"),
                bias: field().unwrap_or(0),
            }
        }
        // A read map: with `Cout == Cin` every output channel copies one
        // input channel, and the input encodes its own NHWC linear index,
        // so a wrong value says *where* the CNA read from. The only pattern
        // here whose input varies with x on a height-one image: the others'
        // `x * 7` term vanishes modulo 7 at y = 0.
        Ok("onehot") => OraclePattern::OneHotNeutral80 {
            phase: 0,
            signed_input: false,
        },
        // The requantized int8 path cannot carry `Selectors`' signed
        // coefficients; the ladders give it the affine encoding, and so does
        // this, or every int8 case fails before the hardware is asked.
        _ if precision == OraclePrecision::Int8 => OraclePattern::SelectorsAffine { phase: 0 },
        _ => OraclePattern::Selectors { phase: 0 },
    };
    let cases: Vec<Conv2dCase> = fields[5]
        .split(',')
        .map(|value| {
            let value: u32 = value.parse().expect("sweep value");
            let (cin, cout) = match fields[1] {
                "cin" => (value, fixed),
                "cout" => (fixed, value),
                other => panic!("axis must be cin or cout, not {other}"),
            };
            Conv2dCase {
                width,
                height,
                cin,
                cout,
                kernel: [kernel, kernel],
                stride,
                padding: [pad, pad],
                precision,
                pattern,
            }
        })
        .collect();
    run_hardware_case_matrix(&format!("dtype boundary probe {spec}"), cases);
}

/// The coverage every datatype ladder needs once its basic layout holds.
///
/// The first ladder for a new rung answers "is this datatype wired up at
/// all", and the shapes that answer it are small: one or two channel
/// counts, one extent, one tile. What that leaves untested is everything
/// the *geometry* does -- channel padding at the ceiling, row tiling across
/// several tiles, a partial feature atom, a kernel past 3x3, a stride --
/// and none of that is inherited from fp16, because each rung reaches it
/// through its own element width.
///
/// So this is the same battery at every rung, parameterised only by the
/// numbers that genuinely differ (a feature atom holds 4 tf32 channels and
/// 32 int4 ones, and the ceilings differ by a factor of five). Sharing it
/// is the point: a shape that catches a bug at one width should be run at
/// all of them, rather than each rung getting a bespoke set nobody can
/// compare.
///
/// Two patterns carry the channel ladder, because they fail differently.
/// `Counting` makes every input lane contribute, so a channel-padding error
/// changes the count and shows up -- but its output is spatially constant,
/// so it cannot see an addressing bug at all.
/// `Selectors` picks three live taps per output channel out of the whole
/// `kh * kw * Cin` space, so a permuted channel, tap or row moves the
/// answer. Neither alone is enough.
struct ScaleLadder {
    /// `Cin` values at k=1, where the coefficient working set is smallest
    /// and the channel rules are what bind.
    ///
    /// `scale_cases` runs each of these under `Counting`, whose expected
    /// output *is* the channel count, so an entry past the rung's
    /// exact-integer range would fail on the output container rather than
    /// on the hardware -- fp16 spaces integers by two above 2048, bf16 by
    /// its ninth significant bit. Every value here is representable at
    /// every rung that lists it; keep new ones round for the same reason.
    cin_k1: &'static [u32],
    /// `Cin` at k=3. `ConvPlan` refuses a coefficient working set past
    /// eleven banks, which at k=3 arrives well below every rung's channel
    /// ceiling, so this list stops earlier than `cin_k1` on purpose.
    cin_k3: &'static [u32],
    /// `Cout` values, at k=1 with `Selectors` so each output channel
    /// carries a different result and a write-out that skipped or doubled a
    /// channel block cannot come back looking right.
    cout: &'static [u32],
    /// Channel counts that are not a whole feature atom (`cin`) or a whole
    /// output granule (`cout`), so the padding path runs rather than the
    /// aligned fast case. Empty where the rung refuses them -- int4 takes
    /// whole 32-channel atoms only.
    unaligned_cin: &'static [u32],
    unaligned_cout: &'static [u32],
    /// `(extent, channels)` pairs big enough that `ConvPlan` splits the
    /// image into several row tiles. Channels come down as the extent goes
    /// up to keep the host oracle's work bounded.
    extents: &'static [(u32, u32)],
    /// `(kernel, Cin)` past 3x3, run at 32x32. `Counting`'s tap count varies
    /// over the border here, which is what makes a wrong window visible.
    /// `Cin` is per rung because `large_kernel_max_in_channels` is: 7x7 is
    /// measured correct to 64 channels at fp16 and its layout family, 128 at
    /// int4 and 32 at tf32, and above that the NPU hangs.
    wide_kernels: &'static [(usize, u32)],
    /// `Cin`/`Cout` for the stride cases, kept modest: stride is programmed
    /// by the CNA ahead of the precision stage, so this is a regression
    /// guard rather than a search.
    stride_channels: (u32, u32),
}

fn scale_cases(precision: OraclePrecision, ladder: ScaleLadder) -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    let mut push = |width, height, cin, cout, kernel: usize, stride, pattern| {
        cases.push(Conv2dCase {
            width,
            height,
            cin,
            cout,
            kernel: [kernel, kernel],
            stride,
            padding: [kernel / 2, kernel / 2],
            precision,
            pattern,
        });
    };

    for (kernel, cins) in [(1usize, ladder.cin_k1), (3, ladder.cin_k3)] {
        for &cin in cins {
            push(8, 8, cin, 64, kernel, 1, OraclePattern::Counting);
            push(
                8,
                8,
                cin,
                64,
                kernel,
                1,
                OraclePattern::Selectors { phase: 0 },
            );
        }
    }
    for &cout in ladder.cout {
        push(8, 8, 64, cout, 1, 1, OraclePattern::Selectors { phase: 1 });
    }
    for &cin in ladder.unaligned_cin {
        push(16, 16, cin, 64, 3, 1, OraclePattern::Selectors { phase: 2 });
    }
    for &cout in ladder.unaligned_cout {
        push(
            16,
            16,
            64,
            cout,
            3,
            1,
            OraclePattern::Selectors { phase: 3 },
        );
    }
    for &(extent, channels) in ladder.extents {
        push(
            extent,
            extent,
            channels,
            channels,
            3,
            1,
            OraclePattern::Selectors { phase: 4 },
        );
    }
    for &(kernel, cin) in ladder.wide_kernels {
        push(32, 32, cin, 64, kernel, 1, OraclePattern::Counting);
        push(
            32,
            32,
            cin,
            64,
            kernel,
            1,
            OraclePattern::Selectors { phase: 5 },
        );
    }
    let (cin, cout) = ladder.stride_channels;
    push(32, 32, cin, cout, 1, 2, OraclePattern::Dense { phase: 1 });
    push(
        32,
        32,
        cin,
        cout,
        3,
        2,
        OraclePattern::Selectors { phase: 6 },
    );
    cases
}

/// The bf16 ladder.
///
/// This was the first hardware ladder for a datatype beyond fp16/int8, and
/// its original half (below) is a first-light test: does the datatype work
/// at all, at a handful of shapes. `scale_cases` at the end is what makes it
/// a regression ladder -- the channel ceilings, multi-tile extents, ragged
/// channel counts, 5x5/7x7 and stride that the geometry actually turns on.
/// 58/58 on `planck` 2026-09-04.
///
/// bf16 is the cheapest rung to add -- a 2-byte element on the fp16 layout,
/// so the only thing that moves in the register program is the precision
/// field (asserted in `conv.rs`'s
/// `two_byte_precisions_differ_from_fp16_only_in_the_precision_registers`).
/// That makes this ladder a test of one claim: that field value 3 really is
/// bf16 for the *convolution* datapath, not only for the matmul one the
/// notes established it on.
///
/// The patterns are chosen for what each can prove. `Counting` covers every
/// Cin lane but produces a spatially constant output, so it cannot catch an
/// addressing bug at all; `Selectors` and `Dense` are what test layout. All
/// three run at both kernel sizes and across the dense/surface feature
/// layout boundary (Cin 3 is ARGB-dense, Cin >= 8 is surfaces).
fn bf16_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [3u32, 64, 256] {
        for cout in [64u32, 256] {
            for kernel in [1usize, 3] {
                cases.push(Conv2dCase {
                    width: 28,
                    height: 28,
                    cin,
                    cout,
                    kernel: [kernel, kernel],
                    stride: 1,
                    padding: [kernel / 2, kernel / 2],
                    precision: OraclePrecision::Bf16,
                    pattern: OraclePattern::Counting,
                });
            }
        }
    }
    for cin in [3u32, 64, 256] {
        for cout in [64u32, 256] {
            cases.push(Conv2dCase {
                width: 28,
                height: 28,
                cin,
                cout,
                kernel: [3, 3],
                stride: 1,
                padding: [1, 1],
                precision: OraclePrecision::Bf16,
                pattern: OraclePattern::Selectors { phase: 0 },
            });
        }
    }
    // Small extents keep the dense accumulator inside bf16's nine
    // significant bits, so these compare at tolerance 0.0 rather than at an
    // ulp.
    for cin in [8u32, 64] {
        for cout in [16u32, 64] {
            for kernel in [1usize, 3] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [kernel, kernel],
                    stride: 1,
                    padding: [kernel / 2, kernel / 2],
                    precision: OraclePrecision::Bf16,
                    pattern: OraclePattern::Dense { phase: 0 },
                });
            }
        }
    }
    // Stride is programmed by the CNA, ahead of the precision stage, but a
    // datatype that changed the feature pitch would show up here first.
    cases.push(Conv2dCase {
        width: 28,
        height: 28,
        cin: 64,
        cout: 64,
        kernel: [3, 3],
        stride: 2,
        padding: [1, 1],
        precision: OraclePrecision::Bf16,
        pattern: OraclePattern::Selectors { phase: 1 },
    });
    // The rest of this ladder keeps every value inside fp16's range, so it
    // would pass just as well on hardware that had ignored the precision
    // field and read fp16. These do not: each product is past fp16's 65504
    // ceiling, which only bf16's fp32 exponent range can carry.
    for wide_input in [true, false] {
        for cin in [8u32, 64] {
            cases.push(Conv2dCase {
                width: 8,
                height: 8,
                cin,
                cout: 64,
                kernel: [3, 3],
                stride: 1,
                padding: [1, 1],
                precision: OraclePrecision::Bf16,
                pattern: OraclePattern::WideOperands {
                    phase: 0,
                    wide_input,
                },
            });
        }
    }
    cases.extend(scale_cases(
        OraclePrecision::Bf16,
        ScaleLadder {
            cin_k1: &[512, 1024, 1344, 1792, 3584],
            cin_k3: &[512, 1024],
            cout: &[512, 1024, 1792, 3584],
            unaligned_cin: &[33, 65, 129],
            unaligned_cout: &[40, 72, 129],
            extents: &[(56, 64), (112, 32)],
            wide_kernels: &[(5, 64), (7, 64)],
            stride_channels: (64, 64),
        },
    ));

    cases
}

/// The int16 counterpart.
///
/// int16 is the rung the notes flag as doubtful: the compute side is sound
/// (precision field 1, established by hardware sweep) but their matmul work
/// found no output writer that iterates a full result --
/// `encodings/output-transpose-int16.md`. If that is a property of the DPU
/// rather than of their matmul geometry, this ladder fails with a partially
/// written output, which is a result worth having recorded.
///
/// It began as a deliberately small probe of that one question. It is a
/// regression ladder now: the answer was "the conv writer does iterate the
/// whole result", so the shapes that matter are the same geometry battery
/// every other rung runs -- and the shared one is what makes an int16
/// result comparable to its bf16 twin, since the two differ only in how the
/// same 16 bits are read.
fn int16_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [3u32, 64] {
        for kernel in [1usize, 3] {
            cases.push(Conv2dCase {
                width: 8,
                height: 8,
                cin,
                cout: 64,
                kernel: [kernel, kernel],
                stride: 1,
                padding: [kernel / 2, kernel / 2],
                precision: OraclePrecision::Int16,
                pattern: OraclePattern::Counting,
            });
        }
    }
    for cin in [3u32, 64] {
        cases.push(Conv2dCase {
            width: 8,
            height: 8,
            cin,
            cout: 64,
            kernel: [3, 3],
            stride: 1,
            padding: [1, 1],
            precision: OraclePrecision::Int16,
            pattern: OraclePattern::Selectors { phase: 0 },
        });
    }
    // The cases above stay inside int8 on both operands, so they cannot tell
    // a 16-bit element apart from a byte one. These put a value past int8 on
    // one side of the product at a time.
    for wide_input in [true, false] {
        for cin in [8u32, 64] {
            cases.push(Conv2dCase {
                width: 8,
                height: 8,
                cin,
                cout: 64,
                kernel: [3, 3],
                stride: 1,
                padding: [1, 1],
                precision: OraclePrecision::Int16,
                pattern: OraclePattern::WideOperands {
                    phase: 0,
                    wide_input,
                },
            });
        }
    }
    // The same battery as bf16, and deliberately the same numbers: the two
    // rungs differ only in how the 16 bits are read, so a divergence
    // between their results is the whole signal. int16's accumulator is the
    // one extra constraint -- `Counting` at Cin 1344 and nine taps is
    // 12096, inside int16's 32767, which
    // `int16_cases_stay_inside_the_int16_result` checks rather than assumes.
    cases.extend(scale_cases(
        OraclePrecision::Int16,
        ScaleLadder {
            cin_k1: &[512, 1024, 1344, 1792, 3584],
            cin_k3: &[512, 1024],
            cout: &[512, 1024, 1792, 3584],
            unaligned_cin: &[33, 65, 129],
            unaligned_cout: &[40, 72, 129],
            extents: &[(56, 64), (112, 32)],
            wide_kernels: &[(5, 64), (7, 64)],
            stride_channels: (64, 64),
        },
    ));

    cases
}

/// The wide-operand cases must actually be wide, or the ladders they anchor
/// prove nothing about the element width.
///
/// A datatype ladder built out of small values passes on hardware that
/// ignored the precision field entirely, so this checks the premise on the
/// host: every wide bf16 case carries a value past fp16's 65504 ceiling, and
/// every wide int16 case one past int8's 127. It also builds each fixture,
/// which is where `encode_element`'s per-datatype range checks run.
/// The int4 ladder.
///
/// The trap the notes name for int4 is the coefficient N-group: at half a
/// byte the 32-byte coefficient atom holds **64** kernels, and a filter
/// packed with int8's 32 coincides with the correct order only inside a
/// single input group. So `Cin` above 32 is not optional here -- 32 alone
/// would pass under the wrong packing. Every case runs at `Cin` 64 or more,
/// and the `Cout` ladder crosses the 64-kernel block boundary.
///
/// Patterns are the layout-sensitive ones. `Counting` is included for
/// coverage of every lane but proves nothing about addressing; `Selectors`
/// and `Dense` are what would catch a wrong nibble order or a wrong group.
///
/// The shared `scale_cases` battery and the nibble-endpoint cases follow.
/// 51/51 on `planck` 2026-09-04, including `Cin` 1344, `Cout` 1792 and 7x7
/// at `Cin` 128 -- int4 reaches further at 7x7 than any other rung.
fn int4_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [32u32, 64, 128] {
        for cout in [64u32, 128] {
            for kernel in [1usize, 3] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [kernel, kernel],
                    stride: 1,
                    padding: [kernel / 2, kernel / 2],
                    precision: OraclePrecision::Int4,
                    pattern: OraclePattern::Counting,
                });
            }
        }
    }
    for cin in [64u32, 128] {
        for cout in [64u32, 128] {
            for pattern in [
                OraclePattern::Selectors { phase: 0 },
                OraclePattern::Dense { phase: 0 },
            ] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision: OraclePrecision::Int4,
                    pattern,
                });
            }
        }
    }
    // Wider extents, a stride, and a Cout past the 64-kernel coefficient
    // block, which is where the write-out geometry stopped before `size_e`
    // and the surface multiplier were corrected.
    for (width, height, cin, cout, kernel, stride) in [
        (16u32, 16u32, 64u32, 256u32, 3usize, 1u32),
        (28, 28, 128, 128, 3, 1),
        (28, 28, 64, 64, 3, 2),
        (28, 28, 256, 64, 1, 1),
    ] {
        cases.push(Conv2dCase {
            width,
            height,
            cin,
            cout,
            kernel: [kernel, kernel],
            stride,
            padding: [kernel / 2, kernel / 2],
            precision: OraclePrecision::Int4,
            pattern: OraclePattern::Dense { phase: 1 },
        });
    }
    // int4's own numbers. `unaligned_cin` is empty because `Shape` refuses
    // a partial int4 feature atom outright (32 channels at half a byte), so
    // there is no ragged input-channel case to run; `Cout` 96 and 160 are
    // the ragged ones it does admit, against a 64-channel output granule.
    cases.extend(scale_cases(
        OraclePrecision::Int4,
        ScaleLadder {
            cin_k1: &[512, 1024, 1344, 3584],
            cin_k3: &[512, 1024],
            cout: &[512, 1024, 1792, 3584],
            unaligned_cin: &[],
            unaligned_cout: &[96, 160],
            extents: &[(56, 64), (112, 32)],
            wide_kernels: &[(5, 64), (7, 128)],
            stride_channels: (64, 64),
        },
    ));
    // The nibble endpoints. Every case above stays inside [-3, 3], so the
    // top bit of a nibble and its asymmetric minimum are untested until
    // here; `WideOperands` at this rung puts +7 and -8 on one side of the
    // product at a time (see `wide_magnitude`).
    for wide_input in [true, false] {
        for cin in [64u32, 512] {
            cases.push(Conv2dCase {
                width: 8,
                height: 8,
                cin,
                cout: 64,
                kernel: [3, 3],
                stride: 1,
                padding: [1, 1],
                precision: OraclePrecision::Int4,
                pattern: OraclePattern::WideOperands {
                    phase: 0,
                    wide_input,
                },
            });
        }
    }

    cases
}

/// The tf32 ladder.
///
/// tf32 is the only 4-byte input rung and the only one whose precision
/// field is not uniform across stages, so two things are on trial: that
/// field 7 at the CNA/CORE with fp32 (5) at the DPU really is tf32 for a
/// convolution, and that the coefficient input group halves to 16 channels
/// at four bytes.
///
/// The second is why `Cin` starts at 32. The notes make this rule twice,
/// for int4 and again for tf32: at a shape with a single coefficient input
/// group, the 16- and 32-channel groupings produce byte-identical buffers,
/// so a `Cin` at or below the candidate group cannot tell them apart.
///
/// **This ladder is the one that paid.** Extending it past first light found
/// two tf32-only hardware faults, both hangs rather than wrong values:
/// `Precision::out_channel_granule` and the streamed coefficient model's
/// width scaling. Both are fixed and the ladder is 50/50 on `planck`
/// 2026-09-04; the constants' doc comments carry the measurements.
fn tf32_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [32u32, 64, 128] {
        for cout in [32u32, 64] {
            for kernel in [1usize, 3] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [kernel, kernel],
                    stride: 1,
                    padding: [kernel / 2, kernel / 2],
                    precision: OraclePrecision::Tf32,
                    pattern: OraclePattern::Counting,
                });
            }
        }
    }
    for cin in [32u32, 64] {
        for cout in [32u32, 64] {
            for pattern in [
                OraclePattern::Selectors { phase: 0 },
                OraclePattern::Dense { phase: 0 },
            ] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision: OraclePrecision::Tf32,
                    pattern,
                });
            }
        }
    }
    cases.push(Conv2dCase {
        width: 16,
        height: 16,
        cin: 64,
        cout: 128,
        kernel: [3, 3],
        stride: 2,
        padding: [1, 1],
        precision: OraclePrecision::Tf32,
        pattern: OraclePattern::Dense { phase: 1 },
    });
    // fp32 range is half of what tf32 buys over fp16 (the other half is the
    // ten-bit mantissa, which the small-value cases above already exercise
    // at tolerance 0.0). These products sit an order of magnitude past
    // fp16's 65504.
    for wide_input in [true, false] {
        cases.push(Conv2dCase {
            width: 8,
            height: 8,
            cin: 64,
            cout: 64,
            kernel: [3, 3],
            stride: 1,
            padding: [1, 1],
            precision: OraclePrecision::Tf32,
            pattern: OraclePattern::WideOperands {
                phase: 0,
                wide_input,
            },
        });
    }
    // tf32's battery stops lower than the 2-byte rungs' because a 4-byte
    // element charges four times their CBUF residency per channel: at k=3
    // `ConvPlan` refuses past 576 once the streamed coefficient model is
    // told about the width, and the extents carry fewer channels to keep
    // the input buffers comparable in bytes rather than in channels. The
    // k=3 list straddles the split change at 544, where the plan goes from
    // 3/9 with two tiles to 1/11 with fourteen -- the shapes that hung
    // before the model was width-scaled.
    cases.extend(scale_cases(
        OraclePrecision::Tf32,
        ScaleLadder {
            cin_k1: &[512, 1024, 3584],
            cin_k3: &[384, 512, 576],
            cout: &[512, 1024, 1792, 3584],
            unaligned_cin: &[34, 66, 130],
            unaligned_cout: &[12, 20, 68],
            extents: &[(56, 32), (112, 16)],
            wide_kernels: &[(5, 64), (7, 32)],
            stride_channels: (64, 64),
        },
    ));

    cases
}

/// The fp16-with-fp32-result ladder.
///
/// An fp16 convolution already accumulates in fp32; the ordinary path
/// narrows on the way out, and this one does not. So the claim under test
/// is not about arithmetic but about the writer, and the cases that carry
/// it are the ones whose accumulator fp16 *cannot* hold: `Counting` at an
/// odd `Cin`, where the result is `Cin` times the tap count and lands past
/// 2048 with more than eleven significant bits. Those cases fail on the
/// ordinary fp16 path by construction.
///
/// The rest of the ladder is the ordinary layout coverage, since a changed
/// output cube (4 lanes rather than 8) is exactly the kind of thing that
/// reads correct at one channel and wrong at the next. 52/52 on `planck`
/// 2026-09-04.
fn fp16_accumulator_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [3u32, 64, 256] {
        for cout in [64u32, 256] {
            for kernel in [1usize, 3] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [kernel, kernel],
                    stride: 1,
                    padding: [kernel / 2, kernel / 2],
                    precision: OraclePrecision::Fp16Accumulator,
                    pattern: OraclePattern::Counting,
                });
            }
        }
    }
    for cin in [64u32, 256] {
        for cout in [64u32, 256] {
            for pattern in [
                OraclePattern::Selectors { phase: 0 },
                OraclePattern::Dense { phase: 0 },
            ] {
                cases.push(Conv2dCase {
                    width: 8,
                    height: 8,
                    cin,
                    cout,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision: OraclePrecision::Fp16Accumulator,
                    pattern,
                });
            }
        }
    }
    // The discriminating cases. 515 * 9 = 4635 and 1027 * 9 = 9243, both
    // past 2048 and both needing more than eleven significant bits, as do
    // the reduced tap counts at the image edges.
    for cin in [515u32, 1027] {
        cases.push(Conv2dCase {
            width: 8,
            height: 8,
            cin,
            cout: 64,
            kernel: [3, 3],
            stride: 1,
            padding: [1, 1],
            precision: OraclePrecision::Fp16Accumulator,
            pattern: OraclePattern::Counting,
        });
    }
    cases.push(Conv2dCase {
        width: 16,
        height: 16,
        cin: 256,
        cout: 128,
        kernel: [3, 3],
        stride: 2,
        padding: [1, 1],
        precision: OraclePrecision::Fp16Accumulator,
        pattern: OraclePattern::Dense { phase: 1 },
    });
    cases.extend(scale_cases(
        OraclePrecision::Fp16Accumulator,
        ScaleLadder {
            cin_k1: &[512, 1024, 1344, 1792, 3584],
            cin_k3: &[512, 1024],
            cout: &[512, 1024, 1792, 3584],
            unaligned_cin: &[33, 65, 129],
            unaligned_cout: &[40, 72, 129],
            extents: &[(56, 64), (112, 32)],
            wide_kernels: &[(5, 64), (7, 64)],
            stride_channels: (64, 64),
        },
    ));
    // `Counting` at an odd Cin is the rung's discriminator, so the channel
    // ladder above carries one at each of the tile counts it reaches:
    // 1023 * 9 = 9207 and 1151 * 9 = 10359 are both past 2048 with more
    // than eleven significant bits, which the ordinary fp16 output could
    // not return. 1151 rather than 1343 because at k=3 the coefficient
    // working set binds first -- `ConvPlan` refuses 1344 outright.
    for cin in [1023u32, 1151] {
        cases.push(Conv2dCase {
            width: 8,
            height: 8,
            cin,
            cout: 64,
            kernel: [3, 3],
            stride: 1,
            padding: [1, 1],
            precision: OraclePrecision::Fp16Accumulator,
            pattern: OraclePattern::Counting,
        });
    }

    cases
}

#[test]
fn fp16_accumulator_matrix_is_planable_and_gap_free() {
    let cases = fp16_accumulator_regression_cases();
    assert_eq!(cases.len(), 57);
    assert_planable_and_gap_free(cases);
}

/// The ladder has to contain results the ordinary fp16 output could not
/// return, or keeping the accumulator proves nothing.
#[test]
fn fp16_accumulator_ladder_leaves_the_fp16_grid() {
    let mut beyond = 0;
    for case in fp16_accumulator_regression_cases() {
        let fixture = build_fixture(case).expect("fp16-f32out fixture must build");
        let out_height = fixture.shape.output_height(case.kernel) as usize;
        let out_width = fixture.shape.output_width(case.kernel) as usize;
        for y in 0..out_height {
            for x in 0..out_width {
                for channel in 0..case.cout as usize {
                    if !is_exact_in_fp16(expected_output(case, channel, y, x)) {
                        beyond += 1;
                    }
                }
            }
        }
    }
    assert!(
        beyond > 0,
        "no case in the ladder produces a result fp16 cannot hold"
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- establishes the fp32 result writer on the fp16 datapath"]
fn fp16_accumulator_matrix_matches_oracle() {
    let cases = fp16_accumulator_regression_cases();
    assert_eq!(cases.len(), 57);
    run_hardware_case_matrix("fp16 fp32-result matrix", cases);
}

#[test]
fn tf32_regression_matrix_is_planable_and_gap_free() {
    let cases = tf32_regression_cases();
    assert_eq!(cases.len(), 53);
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- establishes tf32 (CNA/CORE field 7, DPU fp32) on the convolution datapath"]
fn tf32_regression_matrix_matches_oracle() {
    let cases = tf32_regression_cases();
    assert_eq!(cases.len(), 53);
    run_hardware_case_matrix("tf32 regression matrix", cases);
}

/// int8 above 3x3, at and just below the `Cin` ceiling.
///
/// This exists because the old coverage stopped exactly where the hardware
/// does. `conv_kernel_size_hw.rs` sweeps `Cin` 16, 24, 32, 48 and 64, which
/// is the last value that works, so the 7x7 cliff at 72 was invisible; int8
/// above 3x3 was meanwhile refused outright on a measurement that turned out
/// to be an instrument fault (see `large_kernel_max_in_channels`). The
/// ceiling is what this ladder brackets: at 7x7 `Cin` 208 is the last exact
/// width and 224 hangs the NPU, so 208 is the top rung here and nothing above
/// it can be a test -- a watchdog kill is not a comparison. `Cin` 72 is kept
/// as the cliff regression: it hung under the old hardcoded `(8, 4)` grant and
/// is exact under `unstarved_large_kernel_partition`.
///
/// `SelectorsAffine` is the load-bearing choice. Raw `Selectors` is a signed
/// coefficient form that is not the int8 ABI; it fails at *every* kernel size
/// including 1x1, and reading that as a shape result is precisely the error
/// this ladder was written to close. `Counting` is uniform 1s and is kept as
/// the short-read control it always was.
///
/// 9x9 and 11x11 are **not** here. int8 was measured exact at `Cin` 32 and 64
/// at both, and hanging at 96 like fp16, but those two kernels take a CBUF
/// split hardcoded from the fp16 capture sweep rather than a rule stated in
/// bytes -- `assert_large_kernel_plan_case`'s `precision_neutral` is false for
/// them. Two exact widths are not capture backing, so the refusal stands and
/// the measurement lives in `large_kernel_max_in_channels`'s table instead.
fn int8_large_kernel_regression_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for precision in [OraclePrecision::Int8, OraclePrecision::Int8Accumulator] {
        // 5x5 has no measured ceiling -- int8 is exact there to Cin 320, like
        // fp16 -- so it carries the wide rung. 7x7 and above stop at 64.
        for (kernel, cin) in [
            (5usize, 32u32),
            (5, 64),
            (5, 128),
            (5, 320),
            (7, 32),
            (7, 64),
            // Past the old starvation cliff at 64, up to the real ceiling.
            (7, 72),
            (7, 128),
            (7, 208),
        ] {
            for pattern in [
                OraclePattern::Counting,
                OraclePattern::SelectorsAffine { phase: 0 },
            ] {
                cases.push(Conv2dCase {
                    width: 16,
                    height: 16,
                    cin,
                    cout: 64,
                    kernel: [kernel, kernel],
                    stride: 1,
                    padding: [kernel / 2, kernel / 2],
                    precision,
                    pattern,
                });
            }
        }
    }
    cases
}

/// Every precision at 7x7, walked to its ceiling.
///
/// The gap this closes is the one that hid the `Cin` cliff for three days:
/// `conv_kernel_size_hw.rs` sweeps `Cin` 16..64 and stopped exactly at the
/// last value that worked, so nothing ever ran the shape one step past it.
/// Each rung here is the **last width measured exact** on `planck`, so the
/// ladder fails if a policy change starves a stream that used to be fed --
/// which is precisely what `unstarved_large_kernel_partition` fixed.
///
/// The ceilings are real hardware boundaries, not planner artifacts: at 7x7
/// `Cin` 224 no CBUF partition works (1/11 computes wrong values and the other
/// ten hang), unlike the old cliff at 72, which was exact at seven of eleven.
fn large_kernel_ceiling_cases() -> Vec<Conv2dCase> {
    // (precision, first width the old grant hung on, ceiling). The cliff
    // width is one step past the ceiling this table carried before
    // `unstarved_large_kernel_partition`, and is a whole feature atom for its
    // precision -- int4 needs a multiple of 32 and cannot use 72.
    let rungs: [(OraclePrecision, u32, u32); 8] = [
        (OraclePrecision::Fp16, 72, 208),
        (OraclePrecision::Fp16Accumulator, 72, 208),
        (OraclePrecision::Bf16, 72, 208),
        (OraclePrecision::Int16, 72, 208),
        (OraclePrecision::Int8, 72, 208),
        (OraclePrecision::Int8Accumulator, 72, 208),
        (OraclePrecision::Int4, 160, 224),
        (OraclePrecision::Tf32, 48, 96),
    ];
    let mut cases = Vec::new();
    for (precision, cliff, ceiling) in rungs {
        for cin in [cliff, ceiling] {
            cases.push(Conv2dCase {
                width: 16,
                height: 16,
                cin,
                cout: 64,
                kernel: [7, 7],
                stride: 1,
                padding: [3, 3],
                precision,
                pattern: if precision == OraclePrecision::Int8 {
                    OraclePattern::SelectorsAffine { phase: 0 }
                } else {
                    OraclePattern::Selectors { phase: 0 }
                },
            });
        }
    }
    // 9x9 and 11x11 admit fp16 only; both hung above `Cin` 64 before the fix
    // and 9x9 now reaches 128.
    for (kernel, cin) in [(9usize, 96u32), (9, 128), (11, 64)] {
        cases.push(Conv2dCase {
            width: 16,
            height: 16,
            cin,
            cout: 64,
            kernel: [kernel, kernel],
            stride: 1,
            padding: [kernel / 2, kernel / 2],
            precision: OraclePrecision::Fp16,
            pattern: OraclePattern::Selectors { phase: 0 },
        });
    }
    cases
}

#[test]
fn large_kernel_ceiling_matrix_is_planable_and_gap_free() {
    let cases = large_kernel_ceiling_cases();
    assert_eq!(cases.len(), 19);
    assert_planable_and_gap_free(cases);
}

/// Every rung must be reachable through `ConvPlan::new` without the probing
/// escape hatch, or the ladder is testing a shape the planner refuses.
#[test]
fn large_kernel_ceiling_rungs_are_at_the_planner_ceiling() {
    assert!(
        std::env::var_os("ROCKET_ALLOW_LARGE_KERNEL_PROBING").is_none(),
        "this test asserts the shipped ceilings; unset ROCKET_ALLOW_LARGE_KERNEL_PROBING",
    );
    for case in large_kernel_ceiling_cases() {
        // `ConvPlan::new` is where `assert_large_kernel_plan_case` lives, so
        // building the plan is the assertion.
        let plan = ConvPlan::new(case.shape(), case.kernel);
        assert_eq!(
            plan.data_banks() + plan.weight_banks(),
            12,
            "{} planned a partition that does not fill the CBUF",
            case.label(),
        );
    }
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- every precision walked to its 7x7 ceiling"]
fn large_kernel_ceiling_matrix_matches_oracle() {
    let cases = large_kernel_ceiling_cases();
    assert_eq!(cases.len(), 19);
    run_hardware_case_matrix("large-kernel ceiling matrix", cases);
}

#[test]
fn int8_large_kernel_matrix_is_planable_and_gap_free() {
    let cases = int8_large_kernel_regression_cases();
    assert_eq!(cases.len(), 36);
    assert_planable_and_gap_free(cases);
}

/// Every rung must sit at or under the ceiling the planner enforces, or the
/// ladder is asking the watchdog rather than the hardware.
#[test]
fn int8_large_kernel_ladder_stays_under_the_measured_ceiling() {
    for case in int8_large_kernel_regression_cases() {
        let kernel = case.kernel[0];
        let ceiling = if kernel <= 5 { u32::MAX } else { 208 };
        assert!(
            case.cin <= ceiling,
            "{} is above the {kernel}x{kernel} int8 ceiling {ceiling}; above it \
             the NPU hangs and there is no result to compare",
            case.label(),
        );
    }
}

/// Requantized int8 at stride 2, at ResNet50's own stride-2 shapes.
///
/// Every dense stride-2 int8 convolution in ResNet50-224 int8 ran on the CPU
/// -- ~91% of that model's CPU dispatch time -- because no int8 matcher
/// claims stride 2. This gates the stride-2 requantized matchers before they
/// exist: the five shapes inside the requantized admission envelope (1x1 up
/// to `Cin` 1344 / `Cout` 1792, 3x3 up to 768), at the padded input extents
/// the model reaches them with, under `Counting` (lane coverage) and
/// `SelectorsAffine` (addressing). The 14x14 `Cin` 1024 -> 2048 1x1 is past
/// the requantized `Cout` ceiling and stays on the CPU.
fn int8_requant_stride2_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (width, cin, cout, kernel) in [
        (56u32, 256u32, 512u32, 1usize),
        (28, 512, 1024, 1),
        (58, 128, 128, 3),
        (30, 256, 256, 3),
        (16, 512, 512, 3),
    ] {
        for pattern in [
            OraclePattern::Counting,
            OraclePattern::SelectorsAffine { phase: 3 },
        ] {
            cases.push(Conv2dCase {
                width,
                height: width,
                cin,
                cout,
                kernel: [kernel, kernel],
                stride: 2,
                padding: [0, 0],
                precision: OraclePrecision::Int8,
                pattern,
            });
        }
    }
    cases
}

/// Requantized int8 at `Cout` 2048, the two shapes ResNet50-224 int8 needs
/// past the old 1792 admission ceiling: layer4's 14x14 `Cin` 1024 -> 2048
/// stride-2 downsample (which ran on the CPU and was ~46% of that model's CPU
/// cycles) and its three 7x7 `Cin` 512 -> 2048 expansions (which fell back to
/// the int8-accumulator path and a CPU requantization).
fn int8_requant_cout2048_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (width, cin, stride) in [(14u32, 1024u32, 2u32), (7, 512, 1)] {
        for pattern in [
            OraclePattern::Counting,
            OraclePattern::SelectorsAffine { phase: 4 },
        ] {
            cases.push(Conv2dCase {
                width,
                height: width,
                cin,
                cout: 2048,
                kernel: [1, 1],
                stride,
                padding: [0, 0],
                precision: OraclePrecision::Int8,
                pattern,
            });
        }
    }
    cases
}

/// Requantized int8 1x1 above the `Cin` 1344 ceiling, at ResNet50-224
/// int8's layer4 bottleneck input: 7x7 `Cin` 2048 -> `Cout` 512, stride 1.
/// Those three convolutions are the last ResNet50 int8 convolutions on the
/// int8-accumulator path (a CPU requantization each) and the only conv->conv
/// edges in the model that cannot chain. 1792 brackets the step from 1344.
fn int8_requant_cin2048_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [1792u32, 2048] {
        for pattern in [
            OraclePattern::Counting,
            OraclePattern::SelectorsAffine { phase: 5 },
        ] {
            cases.push(Conv2dCase {
                width: 7,
                height: 7,
                cin,
                cout: 512,
                kernel: [1, 1],
                stride: 1,
                padding: [0, 0],
                precision: OraclePrecision::Int8,
                pattern,
            });
        }
    }
    cases
}

/// One requantized int8 1x1 case per `(width, height, cin, cout, stride)`
/// and pattern, in that order.
fn int8_requant_1x1_cases(
    shapes: &[(u32, u32, u32, u32, u32)],
    patterns: &[OraclePattern],
) -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for &(width, height, cin, cout, stride) in shapes {
        for &pattern in patterns {
            cases.push(Conv2dCase {
                width,
                height,
                cin,
                cout,
                kernel: [1, 1],
                stride,
                padding: [0, 0],
                precision: OraclePrecision::Int8,
                pattern,
            });
        }
    }
    cases
}

/// Requantized int8 1x1 above the `Cin` 2048 ceiling, at the square extents
/// the 2048 gate used: 7x7 `Cin` 2560 (bracketing the step) and 3072 ->
/// `Cout` 512, and 14x14 `Cin` 3072 at stride 2, because the admission
/// entry covers both strides.
fn int8_requant_cin3072_cases() -> Vec<Conv2dCase> {
    int8_requant_1x1_cases(
        &[
            (7, 7, 2560, 512, 1),
            (7, 7, 3072, 512, 1),
            (14, 14, 3072, 512, 2),
        ],
        &[
            OraclePattern::Counting,
            OraclePattern::SelectorsAffine { phase: 5 },
        ],
    )
}

/// Requantized int8 1x1 above the `Cout` 2048 ceiling, square extents:
/// 7x7 `Cin` 512 -> 2560 and 3072, and 14x14 `Cin` 1024 -> 3072 at stride 2
/// (ResNet50's downsample shape, one rung wider).
fn int8_requant_cout3072_cases() -> Vec<Conv2dCase> {
    int8_requant_1x1_cases(
        &[
            (7, 7, 512, 2560, 1),
            (7, 7, 512, 3072, 1),
            (14, 14, 1024, 3072, 2),
        ],
        &[
            OraclePattern::Counting,
            OraclePattern::SelectorsAffine { phase: 4 },
        ],
    )
}

/// QDQ BERT-base's FFN projections exactly as `FuseQdqMatmul` hands them
/// over: an `[1, 1, M, K]` image, so a height-one line `M` pixels wide, and
/// a 1x1 filter, `768 -> 3072` and `3072 -> 768`, at `M` 128 (the measured
/// sequence) and 384 (a wide line: three times the CBUF slab pitch).
///
/// Three patterns, because on a height-one image they prove different
/// things. `Counting` covers every input lane; `SelectorsAffine` moves the
/// answer on a permuted channel; but its input is `x*7 + ...` modulo 7, so
/// at `y = 0` every pixel of a channel carries the same value and a pixel
/// shift is invisible to it. `OneHotNeutral80` is the read map: each output
/// channel copies one input channel and the input encodes its own NHWC
/// linear index, so a wrong value says where the read came from. The first
/// case is that read map at `768 -> 768`, the shape BERT's other 48
/// projections already run, as the control for the pattern itself.
fn int8_requant_bert_ffn_cases() -> Vec<Conv2dCase> {
    let one_hot = OraclePattern::OneHotNeutral80 {
        phase: 0,
        signed_input: false,
    };
    let mut cases = int8_requant_1x1_cases(&[(128, 1, 768, 768, 1)], &[one_hot]);
    cases.extend(int8_requant_1x1_cases(
        &[
            (128, 1, 768, 3072, 1),
            (128, 1, 3072, 768, 1),
            (384, 1, 768, 3072, 1),
            (384, 1, 3072, 768, 1),
        ],
        &[
            OraclePattern::Counting,
            OraclePattern::SelectorsAffine { phase: 3 },
            one_hot,
        ],
    ));
    cases
}

/// MobileNetV2's 3x3 stride-2 image stem with the CNA doing its pad 1:
/// 224x224 `Cin` 3 -> 32 at padding 1, the dense (ARGB) feature path, which
/// is the one C17's over-fetch lives on. Every padded case measured before
/// on this path was a single 28x28 tile at stride 1; this is the multi-tile
/// image a compiled model would hand it once `rocket-fold-conv-pad` folds
/// the stem's pad. Stride 1 at the same extent, `Cin` 1 and 4, and a
/// half-size image ride along. `Dense` for addressing (`Selectors` is
/// x-invariant at y=0), `Counting` for coverage.
fn stem_3x3_pad1_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (side, cin, cout, stride, pattern) in [
        (224u32, 3u32, 32u32, 2u32, OraclePattern::Dense { phase: 0 }),
        (224, 3, 32, 2, OraclePattern::Dense { phase: 3 }),
        (224, 3, 32, 2, OraclePattern::Counting),
        (224, 3, 32, 1, OraclePattern::Dense { phase: 0 }),
        (224, 1, 32, 2, OraclePattern::Dense { phase: 0 }),
        (224, 4, 32, 2, OraclePattern::Dense { phase: 0 }),
        (112, 3, 32, 2, OraclePattern::Dense { phase: 0 }),
    ] {
        cases.push(Conv2dCase {
            width: side,
            height: side,
            cin,
            cout,
            kernel: [3, 3],
            stride,
            padding: [1, 1],
            precision: OraclePrecision::Fp16,
            pattern,
        });
    }
    cases
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- the 3x3 image stem with CNA padding"]
fn stem_3x3_pad1_matches_oracle() {
    let cases = stem_3x3_pad1_cases();
    assert_eq!(cases.len(), 7);
    run_hardware_case_matrix("3x3 dense stem, pad 1 on the CNA", cases);
}

/// The 7x7 stride-2 image stem on the dense feature path, over the grid
/// `conv::stride_two_dense_stem` admits: ResNet's 230x230 `Cin` 3 -> 64 at
/// padding 0 (the compiled stem arrives padded), `Cin` 1..=4 and `Cout` 32
/// and 128, at every rung -- fp16 is planned and exact even though the
/// compiler leaves it on the CPU at 200 MHz.
fn stem_7x7_stride2_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for precision in [
        OraclePrecision::Fp16,
        OraclePrecision::Int8,
        OraclePrecision::Int8Accumulator,
    ] {
        let addressing = if precision == OraclePrecision::Int8 {
            OraclePattern::SelectorsAffine { phase: 5 }
        } else {
            OraclePattern::Selectors { phase: 5 }
        };
        for (cin, cout, pattern) in [
            (3, 64, addressing),
            (3, 64, OraclePattern::Counting),
            (1, 64, addressing),
            (4, 64, OraclePattern::Counting),
            (3, 32, addressing),
            (3, 128, addressing),
        ] {
            cases.push(Conv2dCase {
                width: 230,
                height: 230,
                cin,
                cout,
                kernel: [7, 7],
                stride: 2,
                padding: [0, 0],
                precision,
                pattern,
            });
        }
    }
    cases
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- the 7x7 stride-2 image stem"]
fn stem_7x7_stride2_matches_oracle() {
    let cases = stem_7x7_stride2_cases();
    assert_eq!(cases.len(), 18);
    run_hardware_case_matrix("7x7 stride-2 dense stem", cases);
}

/// The 7x7 stride-2 stem rewritten by space-to-depth: the 230x230x3 padded
/// image folded 2x2 into 115x115x12, and the 7x7 kernel zero-padded to 8x8
/// and regrouped into a 4x4 stride-1 kernel over those 12 channels -- the
/// same 112x112 output. At `Cin` 12 the CNA reads feature surfaces instead
/// of its dense image path, which is the point (the direct 7x7 stem at `Cin`
/// 3 leaves the array idle). fp16, `Cout` 32/64/128, every pattern.
fn stem_space_to_depth_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for (cout, pattern) in [
        (64, OraclePattern::Selectors { phase: 5 }),
        (64, OraclePattern::Counting),
        (64, OraclePattern::Dense { phase: 3 }),
        (32, OraclePattern::Selectors { phase: 5 }),
        (128, OraclePattern::Selectors { phase: 5 }),
    ] {
        cases.push(Conv2dCase {
            width: 115,
            height: 115,
            cin: 12,
            cout,
            kernel: [4, 4],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Fp16,
            pattern,
        });
    }
    cases
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- the space-to-depth 7x7 stride-2 stem"]
fn stem_space_to_depth_4x4_matches_oracle() {
    run_hardware_case_matrix(
        "space-to-depth stem 4x4 s1 Cin 12",
        stem_space_to_depth_cases(),
    );
}

/// The dense (ARGB) feature DMA's over-fetch stays inside the bound the
/// planner reports. Each case's input is moved to the top of the IOVA space
/// -- nothing mapped past it -- with exactly
/// `ConvPlan::dense_input_read_bytes` mapped from its base, which is all the
/// driver guarantees (`stage_direct`). Too small a bound faults the DMA and
/// the job hangs until the watchdog kills it: ResNet50's int8 stem did
/// exactly that whenever its input binding happened to end a mapping.
///
/// Covers the precisions and channel counts the bound was not bisected at
/// (`stem_int8_loop_probe`, `ROCKET_STEM_TAIL`): fp16, Cin 1 and Cin 4.
#[test]
#[ignore = "needs /dev/accel/accel0 -- the dense feature over-fetch stays mapped"]
fn dense_input_overfetch_stays_inside_the_planned_bound() {
    let _device_guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let mut failures = Vec::new();
    for (precision, pattern) in [
        (
            OraclePrecision::Int8Accumulator,
            OraclePattern::Selectors { phase: 5 },
        ),
        (OraclePrecision::Fp16, OraclePattern::Selectors { phase: 5 }),
    ] {
        for (width, height, cin, kernel) in [
            (230, 230, 3, 7),
            (230, 226, 3, 7),
            (200, 230, 3, 7),
            (226, 226, 3, 3),
            (230, 230, 1, 7),
            (230, 230, 4, 7),
        ] {
            let case = Conv2dCase {
                width,
                height,
                cin,
                cout: 64,
                kernel: [kernel, kernel],
                stride: 2,
                padding: [0, 0],
                precision,
                pattern,
            };
            let label = case.label();
            let fixture = build_fixture(case).expect("dense fixture must build");
            let read = ConvPlan::new(fixture.shape, case.kernel)
                .dense_input_read_bytes()
                .expect("Cin <= 4 is dense");
            INPUT_TAIL.with(|cell| cell.set(Some(read - fixture.input.len())));
            let report = execute_case(&file, &fixture);
            INPUT_TAIL.with(|cell| cell.set(None));
            match report {
                Ok(report) if report.timed_out() => failures.push(format!(
                    "{label}: DMA fault -- hung {:.0} ms with {read} bytes mapped",
                    report.dispatch.as_secs_f64() * 1e3
                )),
                Ok(CaseReport {
                    verdict: Err(error),
                    ..
                }) => failures.push(format!("{label}: {error}")),
                Ok(_) => println!(
                    "ok   {label}: {read} bytes read, {} in the tensor",
                    fixture.input.len()
                ),
                Err(error) => failures.push(format!("{label}: {error}")),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Probe: the int8 accumulator stem run back to back in one process, the
/// way a benchmark loop runs it -- where ResNet50's stem intermittently hit
/// the watchdog while every single-shot run passed. `ROCKET_STEM_LOOPS`
/// (default 200) sets the iteration count; `ROCKET_STEM_CIN`, `_W`, `_H`,
/// `_K`, `_S` and `_PREC=fp16` the shape. `ROCKET_STEM_TAIL=<bytes>` moves
/// the input to the top of the IOVA space with that many mapped bytes after
/// it -- how the over-fetch was bisected
/// (`ConvPlan::dense_input_read_bytes`).
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- probe, the int8 stem back to back"]
fn stem_int8_loop_probe() {
    let _device_guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let loops: usize = std::env::var("ROCKET_STEM_LOOPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let cin: u32 = std::env::var("ROCKET_STEM_CIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let env = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let kernel = env("ROCKET_STEM_K", 7);
    let precision = match std::env::var("ROCKET_STEM_PREC").as_deref() {
        Ok("fp16") => OraclePrecision::Fp16,
        _ => OraclePrecision::Int8Accumulator,
    };
    let case = Conv2dCase {
        width: env("ROCKET_STEM_W", 230) as u32,
        height: env("ROCKET_STEM_H", 230) as u32,
        cin,
        cout: 64,
        kernel: [kernel, kernel],
        stride: env("ROCKET_STEM_S", 2) as u32,
        padding: [0, 0],
        precision,
        pattern: OraclePattern::Selectors { phase: 5 },
    };
    let fixture = build_fixture(case).expect("stem fixture must build");
    let tail: Option<usize> = std::env::var("ROCKET_STEM_TAIL")
        .ok()
        .and_then(|v| v.parse().ok());
    INPUT_TAIL.with(|cell| cell.set(tail));
    println!("stem input {} bytes, tail {tail:?}", fixture.input.len());
    for tile in ConvPlan::new(fixture.shape, fixture.case.kernel).tiles() {
        println!("  tile {tile:?}");
    }
    let (mut timeouts, mut wrong, mut first_timeout) = (0usize, 0usize, None);
    let mut slowest = std::time::Duration::ZERO;
    for i in 0..loops {
        let report = execute_case(&file, &fixture).expect("stem must execute");
        slowest = slowest.max(report.dispatch);
        if report.timed_out() {
            timeouts += 1;
            first_timeout.get_or_insert(i);
            println!(
                "  iter {i}: TIMEOUT {:.0} ms",
                report.dispatch.as_secs_f64() * 1e3
            );
        } else if let Err(error) = &report.verdict {
            wrong += 1;
            println!("  iter {i}: WRONG {error}");
        }
    }
    INPUT_TAIL.with(|cell| cell.set(None));
    println!(
        "stem int8 loop: {loops} iterations, {timeouts} timeouts (first at {first_timeout:?}), \
         {wrong} wrong, slowest {:.2} ms",
        slowest.as_secs_f64() * 1e3
    );
    assert_eq!(
        (timeouts, wrong),
        (0, 0),
        "the stem must survive a back-to-back loop"
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- requantized int8 at Cout 2048, ResNet50's shapes"]
fn int8_requant_cout2048_matches_oracle() {
    let cases = int8_requant_cout2048_cases();
    assert_eq!(cases.len(), 4);
    run_hardware_case_matrix("requantized int8 Cout 2048 (ResNet50 shapes)", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- requantized int8 1x1 at Cin 2048, ResNet50's layer4"]
fn int8_requant_cin2048_matches_oracle() {
    let cases = int8_requant_cin2048_cases();
    assert_eq!(cases.len(), 4);
    run_hardware_case_matrix("requantized int8 Cin 2048 (ResNet50 layer4)", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- requantized int8 1x1 at Cin 2560/3072, square extents"]
fn int8_requant_cin3072_matches_oracle() {
    let cases = int8_requant_cin3072_cases();
    assert_eq!(cases.len(), 6);
    run_hardware_case_matrix("requantized int8 Cin 3072", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- requantized int8 1x1 at Cout 2560/3072, square extents"]
fn int8_requant_cout3072_matches_oracle() {
    let cases = int8_requant_cout3072_cases();
    assert_eq!(cases.len(), 6);
    run_hardware_case_matrix("requantized int8 Cout 3072", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- requantized int8 1x1, QDQ BERT's FFN projections"]
fn int8_requant_bert_ffn_matches_oracle() {
    let cases = int8_requant_bert_ffn_cases();
    assert_eq!(cases.len(), 13);
    run_hardware_case_matrix("requantized int8 BERT FFN (M x 1, 768 <-> 3072)", cases);
}

#[test]
fn int8_requant_3072_cases_are_planable_and_gap_free() {
    let mut cases = int8_requant_cin3072_cases();
    cases.extend(int8_requant_cout3072_cases());
    cases.extend(int8_requant_bert_ffn_cases());
    for case in &cases {
        let plan = ConvPlan::new(
            case.shape().parity_padded_shape(case.kernel).unwrap(),
            case.kernel,
        );
        println!("{}: {} tile(s)", case.label(), plan.tiles().len());
    }
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- requantized int8 at stride 2, ResNet50's shapes"]
fn int8_requant_stride2_matches_oracle() {
    let cases = int8_requant_stride2_cases();
    assert_eq!(cases.len(), 10);
    run_hardware_case_matrix("requantized int8 stride 2 (ResNet50 shapes)", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- int8 above 3x3, bracketing the Cin ceiling"]
fn int8_large_kernel_matrix_matches_oracle() {
    let cases = int8_large_kernel_regression_cases();
    assert_eq!(cases.len(), 36);
    run_hardware_case_matrix("int8 large-kernel regression matrix", cases);
}

#[test]
fn int4_regression_matrix_is_planable_and_gap_free() {
    let cases = int4_regression_cases();
    assert_eq!(cases.len(), 54);
    assert_planable_and_gap_free(cases);
}

/// The int4 accumulator has to stay inside the int16 it is written to, and
/// the operands inside a nibble -- both premises the ladder rests on.
#[test]
fn int4_cases_stay_inside_the_nibble_and_the_int16_result() {
    for case in int4_regression_cases() {
        let fixture = build_fixture(case).expect("int4 fixture must build");
        let out_height = fixture.shape.output_height(case.kernel) as usize;
        let out_width = fixture.shape.output_width(case.kernel) as usize;
        for y in 0..out_height {
            for x in 0..out_width {
                for channel in 0..case.cout as usize {
                    let want = expected_output(case, channel, y, x);
                    assert!(
                        i16::try_from(want).is_ok(),
                        "{} accumulator {want} leaves int16",
                        case.label(),
                    );
                }
            }
        }
    }
}

/// The int4 wide cases have to reach the nibble's endpoints, or they are
/// just another small-value pattern under a different name.
///
/// The narrow side of a `WideOperands` product is +-1, so each live output
/// is the wide operand itself. Seeing both 7 and 8 in the magnitudes is
/// therefore the proof that +7 and -8 -- the largest positive nibble and
/// the asymmetric minimum, the two values a sign-extension bug would get
/// wrong -- both reached the hardware.
#[test]
fn int4_wide_cases_reach_both_nibble_extremes() {
    let mut checked = 0;
    for case in int4_regression_cases() {
        if !matches!(case.pattern, OraclePattern::WideOperands { .. }) {
            continue;
        }
        checked += 1;
        let fixture = build_fixture(case).expect("int4 wide fixture must build");
        let out_height = fixture.shape.output_height(case.kernel) as usize;
        let out_width = fixture.shape.output_width(case.kernel) as usize;
        let mut magnitudes = std::collections::BTreeSet::new();
        for y in 0..out_height {
            for x in 0..out_width {
                for channel in 0..case.cout as usize {
                    magnitudes.insert(expected_output(case, channel, y, x).abs());
                }
            }
        }
        assert!(
            magnitudes.contains(&7) && magnitudes.contains(&8),
            "{} produces magnitudes {magnitudes:?}, missing a nibble endpoint",
            case.label(),
        );
    }
    assert_eq!(checked, 4, "the int4 ladder must carry wide-operand cases");
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- establishes int4 (precision field 6) with its int16 result"]
fn int4_regression_matrix_matches_oracle() {
    let cases = int4_regression_cases();
    assert_eq!(cases.len(), 54);
    run_hardware_case_matrix("int4 regression matrix", cases);
}

#[test]
fn wide_operand_cases_exceed_the_narrower_datatype() {
    let mut checked = 0;
    for case in bf16_regression_cases()
        .into_iter()
        .chain(int16_regression_cases())
        .chain(tf32_regression_cases())
    {
        let fixture = build_fixture(case).expect("wide-operand fixture must build");
        if !matches!(case.pattern, OraclePattern::WideOperands { .. }) {
            continue;
        }
        checked += 1;
        let shape = fixture.shape;
        let out_height = shape.output_height(case.kernel) as usize;
        let out_width = shape.output_width(case.kernel) as usize;
        let mut peak = 0i32;
        for y in 0..out_height {
            for x in 0..out_width {
                for channel in 0..case.cout as usize {
                    peak = peak.max(expected_output(case, channel, y, x).abs());
                }
            }
        }
        let floor = match case.precision {
            OraclePrecision::Bf16 | OraclePrecision::Tf32 => 65504,
            OraclePrecision::Int16 => 127,
            other => panic!("{other:?} has no wide-operand ladder"),
        };
        assert!(
            peak > floor,
            "{} peaks at {peak}, inside the narrower datatype's {floor}",
            case.label(),
        );
    }
    assert_eq!(
        checked, 10,
        "every wide-capable ladder must contribute cases"
    );
}

/// The geometry a matmul reaches this hardware through.
///
/// There is no matmul engine and no fully-connected engine: `fc::Shape`
/// lowers `[M,K] x [K,N]` to a **1x1 convolution of height one**, with `M`
/// the convolution width, `K` the input channels and `N` the output
/// channels. That mapping is not a guess -- 160 ONNX `Linear` models were
/// swept to establish that it is what the vendor toolchain itself emits --
/// but every conv ladder in this file runs a square image at least 7 on a
/// side, so the *degenerate* shape a matmul makes had never been run at all.
/// MobileNetV2's classifier is `[1,1792] x [1792,1001]`: a one-pixel image
/// with 1792 input channels.
///
/// Three axes, because they fail differently. `K` is the channel-padding and
/// CBUF-residency axis and is what `MAX_INPUT_CHANNELS` bounds; `N` is the
/// output writer's; `M` is the one that moves the CBUF split (7/5 at widths
/// 1-7, 2/10 at 16, 4/8 at 32) while nothing else about the shape changes,
/// which is exactly the kind of thing that reads correct at one width and
/// wrong at the next.
///
/// `Counting` and `Selectors` both run on the `K` axis for the usual reason:
/// `Counting` makes every one of the 1792 input lanes contribute, so a
/// channel-padding error changes the count, while `Selectors` is what sees
/// an addressing error. At a one-pixel image `Counting` cannot see anything
/// spatial -- there is nothing spatial to see -- so here the two are closer
/// in power than usual, and the `M` axis is what carries spatial coverage.
fn fc_matmul_geometry_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    let mut push = |m: u32, k: u32, n: u32, precision, pattern| {
        cases.push(Conv2dCase {
            width: m,
            height: 1,
            cin: k,
            cout: n,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision,
            pattern,
        });
    };

    // K, to the ceiling this ladder raised.
    for k in [512u32, 1024, 1344, 1792] {
        push(1, k, 64, OraclePrecision::Fp16, OraclePattern::Counting);
        push(
            1,
            k,
            64,
            OraclePrecision::Fp16,
            OraclePattern::Selectors { phase: 0 },
        );
    }
    // N at MobileNetV2's K, including its own 1001 -- which is neither a
    // whole output granule nor a power of two.
    for n in [64u32, 512, 1001, 1792] {
        push(
            1,
            1792,
            n,
            OraclePrecision::Fp16,
            OraclePattern::Selectors { phase: 1 },
        );
    }
    // M, the width axis, across the two CBUF-split changes it causes.
    for m in [1u32, 2, 7, 16, 32] {
        push(
            m,
            1792,
            64,
            OraclePrecision::Fp16,
            OraclePattern::Selectors { phase: 2 },
        );
    }
    // The classifier itself, under both patterns, and once more with the
    // fp32 accumulator kept -- a 1001-way logit vector is exactly where
    // narrowing to fp16 on the way out is worth being able to skip.
    push(
        1,
        1792,
        1001,
        OraclePrecision::Fp16,
        OraclePattern::Counting,
    );
    push(
        1,
        1792,
        1001,
        OraclePrecision::Fp16,
        OraclePattern::Selectors { phase: 3 },
    );
    push(
        1,
        1792,
        1001,
        OraclePrecision::Fp16Accumulator,
        OraclePattern::Selectors { phase: 3 },
    );
    cases
}

#[test]
fn fc_matmul_geometry_is_planable_and_gap_free() {
    let cases = fc_matmul_geometry_cases();
    assert_eq!(cases.len(), 20);
    assert_planable_and_gap_free(cases);
}

/// The ladder has to be running the *production* lowering, not a shape that
/// merely looks like it.
///
/// `fc::Shape::as_conv_shape` is what a dispatch actually builds. If this
/// ladder's cases drifted from it -- a padding mode, a stride, a height --
/// every row above would still pass and would be measuring the wrong
/// geometry. So each case is checked field-for-field against the shape
/// `fc::Shape::new(M, K, N)` produces.
#[test]
fn fc_matmul_ladder_matches_the_fc_lowering() {
    for case in fc_matmul_geometry_cases() {
        // The accumulator rung has no fc::Shape counterpart yet (fc::Shape
        // takes a conv::Precision, and the runtime refuses accumulator
        // output on the FC path), so it is checked for geometry alone.
        let precision = match case.precision {
            OraclePrecision::Fp16 | OraclePrecision::Fp16Accumulator => Precision::Fp16,
            other => panic!("{other:?} has no fc::Shape mapping in this ladder"),
        };
        let lowered = fc::Shape::new(case.width, case.cin, case.cout, precision).as_conv_shape();
        let ladder = Conv2dCase {
            precision: OraclePrecision::Fp16,
            ..case
        }
        .shape();
        assert_eq!(
            (ladder.width, ladder.height, ladder.stride),
            (lowered.width, lowered.height, lowered.stride),
            "{} does not match the fc lowering's extents",
            case.label(),
        );
        assert_eq!(
            (ladder.in_channels, ladder.out_channels),
            (lowered.in_channels, lowered.out_channels),
            "{} does not match the fc lowering's channels",
            case.label(),
        );
        assert_eq!(case.kernel, fc::KERNELS, "{} is not a 1x1", case.label());
        assert_eq!(case.padding, [0, 0], "{} is padded", case.label());
    }
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- the height-one geometry a matmul lowers to"]
fn fc_matmul_geometry_matches_oracle() {
    let cases = fc_matmul_geometry_cases();
    assert_eq!(cases.len(), 20);
    run_hardware_case_matrix("fc/matmul geometry ladder", cases);
}

#[test]
fn bf16_regression_matrix_is_planable_and_gap_free() {
    let cases = bf16_regression_cases();
    assert_eq!(cases.len(), 63);
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- establishes bf16 (precision field 3) on the convolution datapath"]
fn bf16_regression_matrix_matches_oracle() {
    let cases = bf16_regression_cases();
    assert_eq!(cases.len(), 63);
    run_hardware_case_matrix("bf16 regression matrix", cases);
}

#[test]
fn int16_regression_matrix_is_planable_and_gap_free() {
    let cases = int16_regression_cases();
    assert_eq!(cases.len(), 42);
    assert_planable_and_gap_free(cases);
}

/// int16's result container is the same width as its operands, so unlike
/// every float rung the ladder can overflow what the DPU writes back. The
/// widest `Counting` case is `Cin` 1344 with nine taps -- 12096, inside
/// 32767 -- and this is what says so rather than the comment claiming it.
#[test]
fn int16_cases_stay_inside_the_int16_result() {
    for case in int16_regression_cases() {
        let fixture = build_fixture(case).expect("int16 fixture must build");
        let out_height = fixture.shape.output_height(case.kernel) as usize;
        let out_width = fixture.shape.output_width(case.kernel) as usize;
        for y in 0..out_height {
            for x in 0..out_width {
                for channel in 0..case.cout as usize {
                    let want = expected_output(case, channel, y, x);
                    assert!(
                        i16::try_from(want).is_ok(),
                        "{} result {want} leaves int16",
                        case.label(),
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- establishes int16 (precision field 1) convolution output"]
fn int16_regression_matrix_matches_oracle() {
    let cases = int16_regression_cases();
    assert_eq!(cases.len(), 42);
    run_hardware_case_matrix("int16 regression matrix", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- validates exact i32 accumulator values, partial blocks, channel ceilings, and stride"]
fn int8_accumulator_regression_matrix_matches_oracle() {
    let cases = int8_accumulator_regression_cases();
    assert_eq!(cases.len(), 9);
    run_hardware_case_matrix("int8 accumulator regression matrix", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- validates every supported dense K1 accumulator Cin atom"]
fn int8_accumulator_k1_supported_cin_atom_sweep() {
    let cases = int8_accumulator_k1_supported_cin_atom_cases();
    assert_eq!(cases.len(), 24);
    run_hardware_case_matrix("int8 accumulator K1 supported Cin atom sweep", cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- resolves the exact dense signed K1 Int8Accumulator Cin transition"]
fn int8_accumulator_k1_cin_boundary_matches_oracle() {
    let cases = int8_accumulator_k1_cin_boundary_cases();
    assert_eq!(cases.len(), 5);
    run_hardware_case_matrix("int8 accumulator K1 Cin boundary regression", cases);
}

/// Resolves the Cin/CBUF split matrix, guarding every row with a canary.
///
/// The RK3588 NPU can drop into a state where *every* job returns wrong
/// results, including shapes that passed seconds earlier. Observed on
/// `planck` 2026-08-31 during a wide accumulator sweep: from one case
/// onwards nothing was correct again, `int8_accumulator_k1_cin_boundary_matches_oracle`
/// went 5/5 pass to 5/5 fail, and only rebooting the board restored it.
/// Nothing reports an error when this happens -- `prep_bo` still succeeds
/// well inside its timeout -- so a long sweep silently stops measuring
/// shapes and starts measuring the sick device.
///
/// The canary is the only reliable discriminator; the values themselves are
/// not. Every failure in this matrix presents as `got -1515870800`, the
/// sentinel the DPU never overwrote, but elsewhere a healthy device produces
/// fully written wrong values for genuine shape failures too, so that alone
/// proves nothing about the device.
///
/// A single bad shape does not cause it: 15 consecutive Cin=385 failures each
/// left the canary clean, and the whole Cin=384 block still passes 5/5
/// immediately after a Cin=385 failure. It takes roughly fifteen to twenty
/// failing jobs in one process -- one full pass over this matrix is enough,
/// and did it twice. So passes chain freely and failures are worth
/// continuing past, but every failure re-checks the canary and the probe
/// stops the moment the device itself is implicated.
/// `ROCKET_PROBE_RESUME_AT` then picks the matrix back up, by index, once
/// the board has been rebooted.
///
/// The canary between cases also makes the rows *deterministic*: without it
/// the failing rows had ragged mismatch counts and a first-bad channel of
/// 32; with it every failing row is a clean 65536/65536 from c=0.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- isolates the accumulator Cin>384 CBUF split boundary"]
fn int8_accumulator_k1_cin_cbuf_split_probe() {
    const CIN: [u32; 4] = [384, 385, 400, 512];
    const SPLITS: u32 = 5;

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");

    let resume = probe_resume_index();

    println!("\n=== int8 accumulator K1 Cin/CBUF split probe ===");
    println!("  matrix: Cin 384/385/400/512 x weight banks 1..=5, ascending");
    println!(
        "  every failure re-checks a Cin=64 canary; the probe stops only if the device is sick"
    );
    if resume != 0 {
        println!("  resuming at index {resume}");
    }

    if !accumulator_canary_passes(&file) {
        println!(
            "\n  CANARY FAILED before any measurement (dense K1 Cin=64, which passes on any\n  \
             healthy device). The NPU is sick -- reboot the board and re-run. Nothing this\n  \
             probe could print below would be trustworthy."
        );
        return;
    }
    println!("  canary ok (dense K1 Cin=64): the device is healthy");

    let mut failures = 0usize;
    for (cin_index, cin) in CIN.into_iter().enumerate() {
        let base = cin_index * SPLITS as usize;
        if base + SPLITS as usize <= resume {
            continue;
        }

        let case = Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 1 },
        };
        let fixture = build_raw_fixture(case).expect("build focused accumulator fixture");
        println!("\n  Cin={cin}, coefficient_bytes={}", fixture.weights.len());

        for (split_index, weight_banks) in (1..=SPLITS).enumerate() {
            let index = base + split_index;
            let data_banks = 12 - weight_banks;
            if index < resume {
                println!("    [{index:2}] skip banks={data_banks}/{weight_banks} (before resume)");
                continue;
            }

            let result = catch_unwind(AssertUnwindSafe(|| {
                let plan = ConvPlan::with_cbuf_banks(
                    fixture.shape,
                    fixture.case.kernel,
                    data_banks,
                    weight_banks,
                );
                let execution = execute_case_output_with_plan(&file, &fixture, plan)?;
                let report = compare_output(&fixture, &execution.plan, &execution.output);
                Ok::<_, String>((execution.plan.tiles().len(), report))
            }));

            let failure = match result {
                Ok(Ok((tiles, report))) if report.mismatches == 0 => {
                    println!(
                        "    [{index:2}] PASS banks={data_banks}/{weight_banks} tiles={tiles}"
                    );
                    continue;
                }
                Ok(Ok((tiles, report))) => format!(
                    "FAIL banks={data_banks}/{weight_banks} tiles={tiles} mismatches={} \
                     tile_mismatches={:?} first={}",
                    report.mismatches,
                    report.tile_mismatches,
                    report.samples.first().map(String::as_str).unwrap_or("none"),
                ),
                Ok(Err(error)) => format!("ERROR banks={data_banks}/{weight_banks}: {error}"),
                Err(payload) => format!(
                    "PANIC banks={data_banks}/{weight_banks}: {}",
                    panic_message(payload)
                ),
            };

            failures += 1;
            println!("    [{index:2}] {failure}");

            if accumulator_canary_passes(&file) {
                println!("         canary still ok: the device is healthy, this row is real");
                continue;
            }

            println!(
                "\n  CANARY FAILED after index {index} (Cin={cin}, banks={data_banks}/{weight_banks}).\n  \
                 The device is now sick, so this row is the last trustworthy one and every\n  \
                 later point would measure the device rather than its own shape.\n  \
                 Reboot the board, then continue with:\n    \
                 ROCKET_PROBE_RESUME_AT={} <this binary> int8_accumulator_k1_cin_cbuf_split_probe \
                 --ignored --nocapture",
                index + 1,
            );
            return;
        }
    }

    println!("\n=== int8 accumulator K1 Cin/CBUF split probe summary ===");
    println!(
        "  covered the whole matrix: {} of {} points failed, device healthy throughout",
        failures,
        CIN.len() * SPLITS as usize,
    );
}

#[test]
fn int8_accumulator_cout_sweep_is_planable_and_gap_free() {
    let cases = int8_accumulator_cout_sweep_cases();
    assert_eq!(cases.len(), 42);
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- validates HAL Cout padding across every output block boundary"]
fn int8_accumulator_cout_padding_sweep_matches_oracle() {
    run_hardware_case_matrix(
        "int8 accumulator HAL Cout-padding sweep",
        int8_accumulator_cout_sweep_cases(),
    );
}

#[test]
fn int8_accumulator_cout_shape_interaction_is_planable_and_gap_free() {
    let cases = int8_accumulator_cout_shape_interaction_cases();
    assert_eq!(cases.len(), 24);
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- validates HAL Cout padding across even and odd shapes"]
fn int8_accumulator_cout_shape_interaction_matches_oracle() {
    run_hardware_case_matrix(
        "int8 accumulator HAL Cout/shape interaction",
        int8_accumulator_cout_shape_interaction_cases(),
    );
}

#[test]
fn int8_accumulator_output_parity_is_planable_and_gap_free() {
    let cases = int8_accumulator_output_parity_cases();
    assert_eq!(cases.len(), 16);
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- validates HAL padding on every measured parity combination"]
fn int8_accumulator_output_parity_padding_matches_oracle() {
    run_hardware_case_matrix(
        "int8 accumulator HAL output-parity padding",
        int8_accumulator_output_parity_cases(),
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- guards the HAL Cout-parity workaround at former failure points"]
fn int8_accumulator_parity_regression_matrix_matches_oracle() {
    let cases = int8_accumulator_parity_regression_cases();
    assert_eq!(cases.len(), 6);
    run_hardware_case_matrix("int8 accumulator parity regression matrix", cases);
}

#[test]
fn dense_geometry_regression_is_planable_and_gap_free() {
    let cases = dense_geometry_regression_cases();
    assert_eq!(cases.len(), 24);
    assert_planable_and_gap_free(cases);
}

#[test]
fn cbuf_residency_boundary_is_planable_and_gap_free() {
    let cases = cbuf_residency_boundary_cases();
    assert_eq!(cases.len(), 13);
    assert_planable_and_gap_free(cases);
}

#[cfg(feature = "hardware-characterization")]
#[test]
fn fp16_mobilenetv2_cout_528_candidate_is_planable_and_gap_free() {
    let cases = fp16_mobilenetv2_cout_528_candidate_cases();
    assert_eq!(cases.len(), 3);
    assert_planable_and_gap_free(cases);
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- CBUF entry-rounding residency boundary"]
fn cbuf_residency_boundary_matches_oracle() {
    run_hardware_case_matrix(
        "CBUF entry-rounding residency boundary",
        cbuf_residency_boundary_cases(),
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- dense stride/window-parity and sub-atom Cin geometries"]
fn dense_geometry_regression_matches_oracle() {
    run_hardware_case_matrix(
        "dense fp16 stride/window-parity and sub-atom Cin geometries",
        dense_geometry_regression_cases(),
    );
}

/// How many register programs -- tasks, if submitted as one job -- a case's
/// default plan emits.
fn program_count(case: Conv2dCase) -> usize {
    let shape = case.shape();
    let plan = ConvPlan::new(shape, case.kernel);
    let buffers = Buffers {
        input: 0,
        weights: 0,
        bias: 0,
        output: 0,
    };
    if shape.precision.writes_accumulators() {
        plan.programs_with_staged_accumulator_output(buffers)
            .programs
            .len()
    } else {
        plan.programs_with_buffers(buffers).len()
    }
}

/// Every case from the gated regression matrices whose plan needs more than
/// one program, across every precision those matrices cover. These are the
/// shapes ISSUES C4's claim is about: "task 0 completes correctly, but every
/// later split leaves its output rows untouched" is only observable with a
/// second task.
fn multi_task_job_cases() -> Vec<Conv2dCase> {
    dense_geometry_regression_cases()
        .into_iter()
        .chain(cbuf_residency_boundary_cases())
        .chain(fc_matmul_geometry_cases())
        .chain(int8_large_kernel_regression_cases())
        .chain(int8_accumulator_regression_cases())
        .chain(fp16_accumulator_regression_cases())
        .chain(bf16_regression_cases())
        .chain(int16_regression_cases())
        .chain(int4_regression_cases())
        .chain(tf32_regression_cases())
        .filter(|case| program_count(*case) >= 2)
        .collect()
}

#[test]
fn multi_task_job_cases_cover_every_precision() {
    let cases = multi_task_job_cases();
    let mut by_precision: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for case in &cases {
        let entry = by_precision.entry(case.precision.name()).or_default();
        entry.0 += 1;
        entry.1 = entry.1.max(program_count(*case));
    }
    println!(
        "{} multi-task cases: {by_precision:?} (count, most tasks)",
        cases.len()
    );
    // No int4: even its 112x112 ladder rung fits one program, so the gated
    // int4 matrix has no multi-tile case to borrow.
    for precision in [
        "fp16",
        "fp16-f32out",
        "int8",
        "int8-accumulator",
        "bf16",
        "int16",
        "tf32",
    ] {
        assert!(
            by_precision.contains_key(precision),
            "no multi-task case at {precision}: {by_precision:?}"
        );
    }
}

/// ISSUES C4: does the mainline IRQ-mediated transition between the tasks of
/// one `drm_rocket_job` work on RK3588? Each case runs as one job whose
/// tasks are the plan's tile programs, against the same exact oracle the
/// per-tile matrices use. `ROCKET_SUBMIT=one-job` re-runs any other matrix
/// in this file the same way.
#[test]
#[ignore = "needs /dev/accel/accel0 -- multi-tile convolutions as ONE multi-task job (ISSUES C4)"]
fn multi_task_job_matches_oracle() {
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(Some(SubmitShape::OneJob)));
    run_hardware_case_matrix(
        "multi-tile convolutions as the tasks of one job",
        multi_task_job_cases(),
    );
}

/// ISSUES P4: is `CNA_CBUF_CON0.weight_reuse` honoured and exact on RK3588
/// under mainline `rocket`, and what does it buy?
///
/// Every tile of a `ConvPlan` carries the full weight set, so when the
/// weights are resident (they fit the granted weight banks) tiles 2..N reload
/// bytes the previous tile already left in CBUF. The shapes are Wide
/// ResNet50's multi-tile convolutions with resident weights. Each round runs
/// every shape with reuse off and on, in ABBA order across rounds, with the
/// pattern phase changing every round so a stale operand from an earlier job
/// cannot match by coincidence. `ROCKET_REUSE_ROUNDS` (default 12).
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- characterizes CBUF weight reuse (ISSUES P4)"]
fn weight_reuse_probe() {
    let _guard = NPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(Some(SubmitShape::OneJob)));
    let rounds: usize = std::env::var("ROCKET_REUSE_ROUNDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(12);
    // (width, height, cin, cout, kernel, stride)
    let shapes = [
        (58, 58, 128, 128, 3, 1),
        (56, 56, 256, 512, 1, 2),
        (56, 56, 256, 256, 1, 1),
        (56, 56, 256, 128, 1, 1),
    ];
    let mut failures = 0usize;
    for &(width, height, cin, cout, k, stride) in &shapes {
        for dense in [false, true] {
            let mut times: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            let mut wrong = [0usize; 2];
            let mut tiles = 0;
            for round in 0..rounds {
                let phase = round % 5;
                let case = Conv2dCase {
                    width,
                    height,
                    cin,
                    cout,
                    kernel: [k, k],
                    stride,
                    padding: [0, 0],
                    precision: OraclePrecision::Fp16,
                    pattern: if dense {
                        OraclePattern::Dense { phase }
                    } else {
                        OraclePattern::Selectors { phase }
                    },
                };
                let fixture = build_fixture(case).expect("fixture");
                // ABBA: even rounds off-then-on, odd rounds on-then-off.
                let order = if round % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                for reuse in order {
                    WEIGHT_REUSE.with(|flag| flag.set(reuse));
                    let execution = execute_case_output(&file, &fixture).expect("dispatch");
                    WEIGHT_REUSE.with(|flag| flag.set(false));
                    tiles = execution.plan.tiles().len();
                    let report = compare_output(&fixture, &execution.plan, &execution.output);
                    times[usize::from(reuse)].push(execution.dispatch.as_secs_f64() * 1e3);
                    if report.mismatches != 0 {
                        wrong[usize::from(reuse)] += 1;
                        println!(
                            "  WRONG reuse={reuse} round {round} {}: {} mismatches, tiles {:?}, {:.1} ms",
                            case.label(),
                            report.mismatches,
                            report.tile_mismatches,
                            execution.dispatch.as_secs_f64() * 1e3,
                        );
                    }
                }
            }
            let median = |values: &mut Vec<f64>| {
                values.sort_by(f64::total_cmp);
                values[values.len() / 2]
            };
            let (off, on) = (median(&mut times[0]), median(&mut times[1]));
            println!(
                "{width}x{height} Cin {cin} Cout {cout} k{k} s{stride} {:>9} tiles={tiles:>2}: \
                 wrong off {}/{rounds} on {}/{rounds}; median dispatch off {off:.3} ms on {on:.3} ms ({:+.1}%)",
                if dense { "dense" } else { "selectors" },
                wrong[0],
                wrong[1],
                (on - off) / off * 100.0,
            );
            failures += wrong[0] + wrong[1];
        }
    }
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(None));
    assert_eq!(
        failures, 0,
        "a reuse arm produced a wrong output; see above"
    );
}

/// ISSUES P4: is `weight_reuse` *honoured*, or merely harmless?
/// `weight_reuse_probe` finds it exact and no faster, which fits both. Here
/// tasks 2..N are pointed at a zero-filled copy of the weights. With reuse
/// off they must come back wrong -- the control, proving the redirect takes
/// effect. With reuse on, a correct output means the CNA computed from the
/// weights task 1 left in CBUF and never fetched the decoy.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- does the CNA honour weight_reuse (ISSUES P4)"]
fn weight_reuse_honoured_probe() {
    let _guard = NPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(Some(SubmitShape::OneJob)));
    WEIGHT_DECOY.with(|flag| flag.set(true));
    for &(width, height, cin, cout, k, stride) in &[
        (58u32, 58u32, 128u32, 128u32, 3usize, 1u32),
        (56, 56, 256, 512, 1, 2),
        (56, 56, 256, 128, 1, 1),
    ] {
        let case = Conv2dCase {
            width,
            height,
            cin,
            cout,
            kernel: [k, k],
            stride,
            padding: [0, 0],
            precision: OraclePrecision::Fp16,
            pattern: OraclePattern::Dense { phase: 1 },
        };
        let fixture = build_fixture(case).expect("fixture");
        for reuse in [false, true, false, true] {
            WEIGHT_REUSE.with(|flag| flag.set(reuse));
            let execution = execute_case_output(&file, &fixture).expect("dispatch");
            let report = compare_output(&fixture, &execution.plan, &execution.output);
            println!(
                "{} tiles={} decoy weights, reuse={reuse}: {} mismatches, per tile {:?}",
                case.label(),
                execution.plan.tiles().len(),
                report.mismatches,
                report.tile_mismatches,
            );
        }
    }
    WEIGHT_REUSE.with(|flag| flag.set(false));
    WEIGHT_DECOY.with(|flag| flag.set(false));
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(None));
}

/// ISSUES P4's proposed fix, measured before planning it: split a
/// streamed-weight convolution into output-channel groups small enough to
/// keep their weights resident, run every row tile of a group with
/// `WEIGHT_REUSE`, and compare with the convolution as `ConvPlan` tiles it
/// today.
///
/// A group is planned as its own convolution with `Cout` = G, and the
/// `C/G` groups are timed as `C/G` repeats of its programs in one job (each
/// repeat's first task reloads the weights). That is the grouped scheme's
/// bus traffic -- weights once, input once per group -- except that a real
/// split writes one output cube at a channel offset; the output bytes are
/// the same either way. The shapes are Wide ResNet50's four streamed 3x3
/// layer kinds.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- times resident Cout groups against streamed weights (ISSUES P4)"]
fn cout_group_probe() {
    let _guard = NPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(Some(SubmitShape::OneJob)));
    let case = |width, cin, cout, stride| Conv2dCase {
        width,
        height: width,
        cin,
        cout,
        kernel: [3, 3],
        stride,
        padding: [0, 0],
        precision: OraclePrecision::Fp16,
        pattern: OraclePattern::Selectors { phase: 2 },
    };
    // Median of five, each checked exact.
    let time = |case: Conv2dCase, reuse: bool, repeats: usize| {
        let fixture = build_fixture(case).expect("fixture");
        let mut times = Vec::new();
        let mut tiles = 0;
        for _ in 0..5 {
            WEIGHT_REUSE.with(|flag| flag.set(reuse));
            PROGRAM_REPEATS.with(|flag| flag.set(repeats));
            let execution = execute_case_output(&file, &fixture).expect("dispatch");
            WEIGHT_REUSE.with(|flag| flag.set(false));
            PROGRAM_REPEATS.with(|flag| flag.set(1));
            let report = compare_output(&fixture, &execution.plan, &execution.output);
            assert_eq!(
                report.mismatches,
                0,
                "{} reuse={reuse} x{repeats} is wrong: {:?}",
                case.label(),
                report.tile_mismatches
            );
            tiles = execution.plan.tiles().len();
            times.push(execution.dispatch.as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        (times[2], tiles, execution_banks(case))
    };
    for &(width, cin, stride) in &[
        (30u32, 512u32, 2u32),
        (16, 512, 1),
        (16, 1024, 2),
        (9, 1024, 1),
    ] {
        let full = case(width, cin, cin, stride);
        let (full_ms, full_tiles, full_banks) = time(full, false, 1);
        println!(
            "{width}x{width} Cin {cin} Cout {cin} k3 s{stride}: today {full_tiles} tiles at {}/{} banks, {full_ms:.3} ms",
            full_banks.0, full_banks.1
        );
        for group in [16u32, 32, 64] {
            let grouped = case(width, cin, group, stride);
            let weights = cin * group * 9 * 2;
            let (data_banks, weight_banks) = execution_banks(grouped);
            if weights > weight_banks * 32 * 1024 {
                println!(
                    "  G={group}: weights {weights} B do not fit {weight_banks} banks, skipped"
                );
                continue;
            }
            let groups = (cin / group) as usize;
            let (off_ms, tiles, _) = time(grouped, false, groups);
            let (on_ms, _, _) = time(grouped, true, groups);
            println!(
                "  G={group}: {groups} groups x {tiles} tiles at {data_banks}/{weight_banks} banks; \
                 reuse off {off_ms:.3} ms, on {on_ms:.3} ms -> {:.2}x vs today",
                full_ms / on_ms
            );
        }
    }
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(None));
}

/// `ConvPlan`'s automatic `(data, weight)` bank split for a case.
#[cfg(feature = "hardware-characterization")]
fn execution_banks(case: Conv2dCase) -> (u32, u32) {
    let plan = ConvPlan::new(case.shape(), case.kernel);
    (plan.data_banks(), plan.weight_banks())
}

/// ISSUES P4, the other half: is re-streaming weights per tile on the
/// critical path? A convolution whose weights do not fit CBUF streams the
/// whole weight set in every spatial tile. Holding the convolution fixed and
/// growing only its height adds tiles and rows together; fitting
/// `dispatch = a * rows + b * tiles` separates the per-row compute from the
/// per-tile cost, which for these shapes is dominated by re-streaming the
/// weights. One multi-task job per case, `Selectors`, checked exact.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- measures the per-tile cost of streamed weights (ISSUES P4)"]
fn streamed_weight_dma_probe() {
    let _guard = NPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(Some(SubmitShape::OneJob)));
    for &(width, cin, cout, k) in &[(30u32, 512u32, 512u32, 3usize), (16, 1024, 1024, 3)] {
        println!("width {width} Cin {cin} Cout {cout} k{k}: height tiles rows median_ms");
        let mut points = Vec::new();
        for height in [4u32, 8, 12, 16, 24, 32, 48, 64] {
            let case = Conv2dCase {
                width,
                height,
                cin,
                cout,
                kernel: [k, k],
                stride: 1,
                padding: [0, 0],
                precision: OraclePrecision::Fp16,
                pattern: OraclePattern::Selectors { phase: 0 },
            };
            let fixture = build_fixture(case).expect("fixture");
            let mut times = Vec::new();
            let mut tiles = 0;
            for _ in 0..5 {
                let execution = execute_case_output(&file, &fixture).expect("dispatch");
                let report = compare_output(&fixture, &execution.plan, &execution.output);
                assert_eq!(report.mismatches, 0, "{} is wrong", case.label());
                tiles = execution.plan.tiles().len();
                times.push(execution.dispatch.as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            let rows = height - k as u32 + 1;
            println!("  {height:>3} {tiles:>3} {rows:>3} {:.3}", times[2]);
            points.push((f64::from(rows), tiles as f64, times[2]));
        }
        // For these shapes the planner makes every tile one output row, so
        // rows and tiles move together and only the per-tile slope is
        // identifiable. Compute per tile is what one output row costs.
        let n = points.len() as f64;
        let mean_t = points.iter().map(|p| p.1).sum::<f64>() / n;
        let mean_y = points.iter().map(|p| p.2).sum::<f64>() / n;
        let (mut stt, mut sty) = (0.0, 0.0);
        for &(_, t, y) in &points {
            stt += (t - mean_t) * (t - mean_t);
            sty += (t - mean_t) * (y - mean_y);
        }
        let per_tile = sty / stt;
        let weight_mb = f64::from(cin * cout) * (k * k) as f64 * 2.0 / 1e6;
        let out_cols = width - k as u32 + 1;
        let row_gmacs = f64::from(out_cols * cin * cout) * (k * k) as f64 / 1e9;
        println!(
            "  slope {per_tile:.3} ms per tile; each tile re-streams {weight_mb:.2} MB of \
             weights ({:.2} GB/s if that is the whole cost) and computes {row_gmacs:.3} GMAC \
             per output row",
            weight_mb / per_tile
        );
    }
    SUBMIT_SHAPE_OVERRIDE.with(|shape| shape.set(None));
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- characterizes MobileNetV2's 14x14 fp16 88-to-528 1x1 candidate"]
fn fp16_mobilenetv2_cout_528_candidate_matches_oracle() {
    run_hardware_case_matrix(
        "MobileNetV2 fp16 14x14 88-to-528 1x1 matcher candidate",
        fp16_mobilenetv2_cout_528_candidate_cases(),
    );
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- characterizes 0x80 neutral int8 coefficient bytes"]
fn int8_neutral80_one_hot_four_way_confirmation_matches_oracle() {
    println!("  packed background/padding byte: 0x80");
    println!("  packed live logical +1 byte:    0x00");
    run_hardware_case_matrix(
        "int8 neutral80 one-hot four-way confirmation",
        int8_neutral80_one_hot_four_way_cases(),
    );
}

#[cfg(feature = "hardware-characterization")]
fn run_raw_coefficient_byte_sweep(unit_gain: bool, title: &str, conversion: &str) -> Vec<i8> {
    let _device_guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let case = int8_raw_coefficient_byte_sweep_case(unit_gain);
    let fixture = build_fixture(case).expect("build 256-byte coefficient sweep");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let execution = execute_case_output(&file, &fixture).expect("execute coefficient-byte sweep");
    let observed = (0usize..256)
        .map(|channel| {
            let offset = output_offset(fixture.shape, case.kernel, channel, 0, 0);
            execution.output[offset] as i8
        })
        .collect::<Vec<_>>();

    println!("\n=== {title} ===");
    println!("  input: 1, K1/Cin1, output channel c gets raw coefficient byte c");
    println!("  padding: 0x80, output conversion: {conversion}");
    println!(
        "  banks={}/{} tiles={}",
        execution.plan.data_banks(),
        execution.plan.weight_banks(),
        execution.plan.tiles().len(),
    );
    for base in (0usize..256).step_by(16) {
        let values = observed[base..base + 16]
            .iter()
            .map(|value| format!("{value:>4}"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("  raw 0x{base:02x}..0x{:02x}: {values}", base + 15);
    }
    observed
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- maps every dense int8 coefficient byte"]
fn int8_dense_coefficient_raw_byte_sweep() {
    let observed = run_raw_coefficient_byte_sweep(
        false,
        "dense int8 coefficient raw-byte sweep",
        "gain 128, zero point -128",
    );
    println!("  hypothesis: output(raw) = raw interpreted as signed i8");

    let differences = observed
        .iter()
        .enumerate()
        .map(|(raw, &got)| i32::from(got) - i32::from(raw as u8 as i8))
        .collect::<Vec<_>>();
    let exact = differences
        .iter()
        .filter(|&&difference| difference == 0)
        .count();
    let within_one = differences
        .iter()
        .filter(|&&difference| difference.abs() <= 1)
        .count();
    let max_difference = differences
        .iter()
        .map(|difference| difference.abs())
        .max()
        .unwrap_or(0);
    println!("  exact: {exact}/256");
    println!("  within one LSB: {within_one}/256");
    println!("  max |difference|: {max_difference}");
    for (raw, (&got, &difference)) in observed.iter().zip(&differences).enumerate() {
        if difference.abs() > 1 {
            println!(
                "    raw=0x{raw:02x} signed={} expected={} got={got} difference={difference}",
                raw as u8 as i8, raw as u8 as i8,
            );
        }
    }

    assert_eq!(
        within_one, 256,
        "coefficient-byte mapping differed from signed-byte hypothesis by more than one LSB; \
         complete map is printed above",
    );
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- maps dense int8 coefficient bytes at unit gain"]
fn int8_dense_coefficient_raw_byte_unit_gain_sweep() {
    let observed = run_raw_coefficient_byte_sweep(
        true,
        "dense int8 coefficient raw-byte unit-gain sweep",
        "ordinary unit gain, zero point 0",
    );
    let distinct = observed
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    println!("  distinct outputs ({}): {distinct:?}", distinct.len());
    for raw in [0x00usize, 0x01, 0x7f, 0x80, 0x81, 0xff] {
        println!(
            "  landmark raw=0x{raw:02x} signed={:>4} -> output={:>4}",
            raw as u8 as i8, observed[raw],
        );
    }
    assert_eq!(
        observed[0x80], 0,
        "raw 0x80 stopped being neutral at ordinary unit gain; complete map is above",
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn cartesian_conv2d_oracle_sweep_matches_oracle() {
    let _device_guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let cases = cartesian_cases();
    let total_cases = cases.len();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let mut failures = Vec::new();
    let mut device_timeouts: Vec<String> = Vec::new();
    let mut passed_by_kind = BTreeMap::<(&str, &str), usize>::new();

    println!(
        "\n=== Conv2D oracle Cartesian sweep: {} cases ===",
        cases.len()
    );
    for (index, case) in cases.into_iter().enumerate() {
        let label = case.label();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let fixture = build_fixture(case)?;
            execute_case(&file, &fixture)
        }));
        match result {
            Ok(Ok(report)) => {
                let timed_out = report.timed_out();
                let dispatch = report.dispatch;
                match report.verdict {
                    Ok(success) => {
                        println!(
                            "[{}/{}] ok   {label} banks={}/{} tiles={}{}{}",
                            index + 1,
                            total_cases,
                            success.data_banks,
                            success.weight_banks,
                            success.tiles,
                            success.tolerance_note(),
                            dispatch::note(dispatch),
                        );
                        *passed_by_kind
                            .entry((case.precision.name(), case.pattern.name()))
                            .or_default() += 1;
                    }
                    Err(error) if timed_out => {
                        println!(
                            "[{}/{}] DEVICE TIMEOUT, not a shape result: {label}\n      \
                             dispatch took {:.0} ms; the job was killed by the watchdog\n      \
                             {error}",
                            index + 1,
                            total_cases,
                            dispatch.as_secs_f64() * 1e3,
                        );
                        device_timeouts.push(label.clone());
                    }
                    Err(error) => {
                        println!(
                            "[{}/{}] FAIL {label}{}\n      {error}",
                            index + 1,
                            total_cases,
                            dispatch::note(dispatch),
                        );
                        failures.push(format!("{label}: {error}"));
                    }
                }
            }
            Ok(Err(error)) => {
                println!(
                    "[{}/{}] FAIL {label}\n      {error}",
                    index + 1,
                    total_cases,
                );
                failures.push(format!("{label}: {error}"));
            }
            Err(payload) => {
                let error = panic_message(payload);
                println!(
                    "[{}/{}] PANIC {label}\n      {error}",
                    index + 1,
                    total_cases,
                );
                failures.push(format!("{label}: panic: {error}"));
            }
        }
    }

    println!("\n=== Conv2D oracle summary ===");
    for ((precision, pattern), passed) in passed_by_kind {
        println!("  {precision:>4} {pattern:<9}: {passed} passed");
    }
    println!("  failures: {}", failures.len());
    for (index, failure) in failures.iter().enumerate() {
        println!("    {}. {failure}", index + 1);
    }

    assert!(
        failures.is_empty(),
        "{} of {} Conv2D oracle cases failed; complete diagnostics are printed above",
        failures.len(),
        total_cases,
    );
}

/// Where the DPU physically writes accumulator output, measured rather than
/// assumed.
///
/// `Shape::output_atom_bytes` keeps the 128-byte block for the dense
/// accumulator path on the strength of one measurement at Cin=Cout=64. That
/// shape is two blocks per pixel -- an even count -- which is exactly the
/// case a 128-byte-block model and a 256-byte-atom model cannot be told
/// apart by, since both put channel `c` at the same address. Every shape
/// that fails the even-blocks rule has an *odd* count, where the two models
/// diverge, and none of them had ever been measured.
///
/// Method: drive one input element to a nonzero value and zero the rest.
/// With a 1x1 kernel and the `Dense` pattern -- whose every coefficient is
/// nonzero -- exactly one output pixel is nonzero, and its whole channel
/// vector is. The offsets of the nonzero i32 lanes in the untouched staging
/// buffer are then the layout, with nothing inferred.
///
/// **Result, measured 2026-08-31.** Where the parity rule holds the
/// 128-byte block model matches every lane at every hot pixel, and exactly
/// `Cout` lanes come back. Where it is violated, two things change at once:
///
///   * exactly one extra 128-byte block's worth of lanes (32) comes back
///     non-zero -- 64 for Cout=32, 128 for Cout=96 -- and those are the
///     `OUTPUT_SENTINEL` still sitting in the **trailing block the DPU never
///     wrote**. The excess is one block in every odd case and zero in every
///     even one, so the DPU commits whole 256-byte units and drops the odd
///     trailing 128-byte block;
///   * the pixel stride becomes 256 bytes rather than 128. At 3x3 Cout=32
///     with the hot pixel at (0,1), the 128-byte model matches 0/32 lanes
///     while the 256-byte model matches 32/32.
///
/// So the DPU commits accumulator output in **256-byte units**, and the
/// 128-byte block model is not wrong so much as *coincidental*: it agrees
/// exactly when the total block count is even, which is the parity rule.
/// `int8_accumulator_output_address_map_probe` sweeps the hot pixel over
/// every position and settles what the addressing does. The **passing**
/// shapes come back as exact bijections onto the shipped model -- 4x4
/// Cout=32 maps pixel `p` to block `p` for all sixteen, and 3x3 Cout=64 maps
/// `p` to blocks `p` and `p + 9`, surface-major, for all nine -- which is
/// what validates the method. The **failing** shape does not:
///
/// ```text
/// 3x3 Cout=32, pixel -> block written (correct would be p -> p)
///   0 -> 0     1 -> 0 and 2   2 -> 3    3 -> 3
///   4 -> 4     5 -> 6         6 -> 7    7 -> 7    8 -> nothing
/// ```
///
/// Blocks 0, 2, 3, 4, 6, 7 receive data; 1 and 5 receive only zeros; block
/// 8, the odd trailing one, is never written at all. The map is
/// *non-injective*: pixels 2 and 3 alias onto one block, so do 6 and 7,
/// pixel 1 lands twice and pixel 8 vanishes. That is a corrupted address
/// computation, not a different stride constant.
///
/// Note the counting caveat that produced an earlier misreading here: the
/// staging buffer is poisoned with `OUTPUT_SENTINEL`, which is non-zero, so
/// "non-zero lane" means *written data or untouched sentinel*. Separate the
/// two before drawing conclusions from lane counts.
///
/// **Why the granule change did not help, settled by diffing the programs**
/// (`--example dump_conv_plan_regcmd`, `ROCKET_DUMP_PRECISION=int8acc`).
/// `DPU 0x403c` packs two channel fields -- low is the true `out_channels`
/// minus one, high is the padded count minus one:
///
/// ```text
/// 3x3 Cout=32 stock            0x001f001f   fails
/// 3x3 Cout=32 + granule 64     0x001f003f   still fails
/// 3x3 Cout=64 real             0x003f003f   passes
/// ```
///
/// The granule moved only the *padded* half. The DPU still writes
/// `true_out_channels` worth of data -- one block per pixel for Cout=32 --
/// so the block count it actually commits never changed and the parity never
/// changed with it. Padding the allocation was never going to help.
///
/// **And there is no misprogrammed register.** The minimal pair, 3x3 Cout=32
/// against 3x3 Cout=64 -- same spatial shape, parity differing only through
/// Cout -- differs in exactly six registers, and every one of them is a
/// channel count or a weight size. Not one addressing, stride or geometry
/// register differs between a shape that works and a shape that does not.
/// `DPU_SURFACE_ADD` is the constant 256 in both, while the measured surface
/// stride at the passing shape is `tile_pixels * 128` = 1152, so it is not
/// the stride either.
///
/// So this is a **hardware constraint, not a driver bug**: the DPU requires
/// the tile's committed block count to be even, and nothing in the program
/// tells it otherwise. The lever a fix has is the parity itself -- the
/// number of blocks actually written (true `Cout`) or `tile_pixels` -- not
/// any padding or register correction.
#[cfg(feature = "hardware-characterization")]
fn accumulator_layout_probe(
    file: &std::fs::File,
    extent: (u32, u32),
    cout: u32,
    hot: (usize, usize, usize),
) -> Result<Vec<u8>, String> {
    let (hot_y, hot_x, hot_c) = hot;
    let case = Conv2dCase {
        width: extent.0,
        height: extent.1,
        cin: 8,
        cout,
        kernel: [1, 1],
        stride: 1,
        padding: [0, 0],
        precision: OraclePrecision::Int8Accumulator,
        pattern: OraclePattern::Dense { phase: 0 },
    };
    let mut fixture = build_raw_fixture(case)?;

    // One-hot the *input*, keeping the fixture's own coefficients: output
    // then vanishes everywhere except the single pixel (hot_y, hot_x).
    fixture.input.iter_mut().for_each(|byte| *byte = 0);
    fixture.input[feature_offset(fixture.shape, hot_c, hot_y, hot_x)] = 1;

    Ok(execute_case_output(file, &fixture)?.raw)
}

/// One i32 lane of the staging buffer, classified.
///
/// The buffer is pre-poisoned with `OUTPUT_SENTINEL`, which is *non-zero*,
/// so "non-zero" alone cannot separate written data from bytes the DPU never
/// touched. Conflating the two is what made an earlier reading of this probe
/// report values written twice, when the excess was an untouched trailing
/// block.
#[cfg(feature = "hardware-characterization")]
#[derive(PartialEq)]
enum Lane {
    Sentinel,
    Zero,
    Data,
}

#[cfg(feature = "hardware-characterization")]
fn classify_lanes(raw: &[u8]) -> Vec<Lane> {
    let sentinel = i32::from_le_bytes([OUTPUT_SENTINEL; 4]);
    raw.chunks_exact(4)
        .map(
            |chunk| match i32::from_le_bytes(chunk.try_into().unwrap()) {
                value if value == sentinel => Lane::Sentinel,
                0 => Lane::Zero,
                _ => Lane::Data,
            },
        )
        .collect()
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- maps where the DPU physically addresses accumulator output"]
fn int8_accumulator_output_address_map_probe() {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");

    println!("\n=== accumulator output address map ===");

    // Passing shapes first, deliberately: only failures walk the device
    // toward the sick state, so the clean control maps are collected while
    // the device is certainly healthy.
    for (extent, cout) in [
        ((4u32, 4u32), 32u32),
        ((3, 3), 64),
        ((3, 3), 32),
        ((3, 3), 96),
    ] {
        if !accumulator_canary_passes(&file) {
            println!("\n  CANARY FAILED -- the NPU is sick, reboot the board");
            return;
        }

        let control = Conv2dCase {
            width: extent.0,
            height: extent.1,
            cin: 8,
            cout,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Dense { phase: 0 },
        };
        let shape = control.shape();
        let width = shape.output_width([1, 1]) as usize;
        let height = shape.output_height([1, 1]) as usize;
        let blocks = (shape.padded_out_channels() as usize * 4) / 128;
        let verdict = match build_raw_fixture(control).and_then(|fixture| {
            let execution = execute_case_output(&file, &fixture)?;
            Ok(compare_output(&fixture, &execution.plan, &execution.output).mismatches)
        }) {
            Ok(0) => "PASSES".to_string(),
            Ok(mismatches) => format!("FAILS ({mismatches} mismatches)"),
            Err(error) => format!("ERROR {error}"),
        };
        println!(
            "\n  {width}x{height} Cout={cout}: pixels={} blocks/pixel={blocks} product={} -> control {verdict}",
            width * height,
            width * height * blocks,
        );
        // Surface-major: a pixel's block advances by 128 within a surface,
        // and each surface is tile_pixels blocks further on. So a
        // multi-block shape's lanes are legitimately split across surfaces,
        // and "SPLIT" there is correct rather than a symptom.
        println!(
            "    shipped model predicts block index {} for pixel p, surface stride {}",
            "p",
            width * height * 128,
        );

        let mut sentinel_blocks = Vec::new();
        let mut total_blocks = 0;
        for y in 0..height {
            for x in 0..width {
                let raw = match accumulator_layout_probe(&file, extent, cout, (y, x, 0)) {
                    Ok(raw) => raw,
                    Err(error) => {
                        println!("    hot=({y},{x}): ERROR {error}");
                        continue;
                    }
                };
                let lanes = classify_lanes(&raw);
                let data: Vec<usize> = lanes
                    .iter()
                    .enumerate()
                    .filter(|(_, lane)| **lane == Lane::Data)
                    .map(|(index, _)| index * 4)
                    .collect();

                if total_blocks == 0 {
                    total_blocks = raw.len() / 128;
                    sentinel_blocks = (0..total_blocks)
                        .filter(|block| {
                            (0..32).all(|lane| lanes[block * 32 + lane] == Lane::Sentinel)
                        })
                        .collect();
                }

                match (data.first(), data.last()) {
                    (Some(first), Some(last)) => println!(
                        "    hot=({y},{x}): {:3} data lanes {first:5}..={last:5}  block {:<3} {}",
                        data.len(),
                        first / 128,
                        if data.len() == (last - first) / 4 + 1 {
                            "contiguous"
                        } else {
                            "SPLIT"
                        },
                    ),
                    _ => println!("    hot=({y},{x}): no data written anywhere"),
                }
            }
        }
        println!(
            "    blocks the DPU never wrote: {sentinel_blocks:?} of {total_blocks} \
             ({} bytes allocated)",
            total_blocks * 128,
        );
    }
}

/// Is the parity rule per *tile* or per dispatch?
///
/// Every case here has an **even** total output pixel count, so a
/// whole-dispatch reading of the rule predicts all of them pass. They differ
/// only in the CBUF bank split, which changes nothing about the convolution
/// -- same extent, same Cin, same Cout, same coefficients -- and only moves
/// where `plan_grid` puts its row boundaries. If the rule is per tile, the
/// splits whose individual tiles are odd must fail while the all-even splits
/// pass.
///
/// **Measured 9/9 on hardware: the rule is per tile.** Every case has an even
/// total pixel count, so a per-dispatch reading predicts all nine pass. The
/// all-even splits pass and the odd ones fail, with only the bank split
/// changing between them.
///
/// The width A/B settles the fix, too. `33x8` at banks 3/9 tiles as
/// `[7, 1]` and **fails**; `34x8` at the same banks tiles as the *identical*
/// `[7, 1]` and **passes**, because an even width makes both tiles even.
/// `64x8` split into eight single-row tiles -- every row count odd -- also
/// passes. So padding the width to even is robust however the planner tiles,
/// while an even output *height* is not: it survives only while the shape
/// stays one tile, and greedy row splitting readily produces odd per-tile
/// row counts.
///
/// The row splits below come from `ConvPlan::with_cbuf_banks` and are
/// asserted in `int8_accumulator_multitile_parity_is_planable`, so a planner
/// change that invalidates the experiment fails loudly rather than silently
/// measuring something else.
///
/// The last three carry the other half of the argument: an **even width**
/// should make every tile even no matter how the rows split. 34x8 at banks
/// 3/9 tiles as `[7, 1]`, the same odd row split that fails at 33x8, and
/// 64x8 at 1/11 splits into eight single-row tiles -- every row count odd,
/// every tile still even.
///
/// Cin stays at or below 384 throughout: dense int8 1x1 fails above that for
/// an unrelated reason that would confound this.
#[cfg(feature = "hardware-characterization")]
fn int8_accumulator_multitile_parity_cases() -> Vec<(Conv2dCase, u32, u32, &'static [u32])> {
    [
        // (width, height, cin, data_banks, weight_banks, expected out_rows)
        (33u32, 8u32, 384u32, 1u32, 11u32, &[2u32, 2, 2, 2] as &[u32]),
        (33, 8, 384, 3, 9, &[7, 1]),
        (63, 8, 384, 5, 7, &[6, 2]),
        (63, 8, 384, 4, 8, &[5, 3]),
        (15, 32, 256, 1, 11, &[8, 8, 8, 8]),
        (15, 32, 256, 3, 9, &[25, 7]),
        // The width A/B. 34x8 at banks 3/9 tiles as [7, 1] -- the *identical*
        // odd row split that fails at 33x8 -- but an even width makes both
        // tiles even anyway. 64x8 at 1/11 is the extreme: eight tiles of one
        // row each, every row count odd, every tile still even.
        (34, 8, 384, 3, 9, &[7, 1]),
        (34, 8, 384, 2, 10, &[5, 3]),
        (64, 8, 384, 1, 11, &[1, 1, 1, 1, 1, 1, 1, 1]),
    ]
    .into_iter()
    .map(|(width, height, cin, data_banks, weight_banks, rows)| {
        (
            Conv2dCase {
                width,
                height,
                cin,
                cout: 32,
                kernel: [1, 1],
                stride: 1,
                padding: [0, 0],
                precision: OraclePrecision::Int8Accumulator,
                pattern: OraclePattern::Dense { phase: 0 },
            },
            data_banks,
            weight_banks,
            rows,
        )
    })
    .collect()
}

#[cfg(feature = "hardware-characterization")]
#[test]
fn int8_accumulator_multitile_parity_is_planable() {
    for (case, data_banks, weight_banks, expected_rows) in int8_accumulator_multitile_parity_cases()
    {
        let shape = case.shape();
        let plan = ConvPlan::with_cbuf_banks(shape, case.kernel, data_banks, weight_banks);
        let rows: Vec<u32> = plan.tiles().iter().map(|tile| tile.rows.out_rows).collect();
        assert_eq!(
            rows, expected_rows,
            "{}x{} Cin={} banks={data_banks}/{weight_banks} no longer tiles as the experiment assumes",
            case.width, case.height, case.cin,
        );
        assert_eq!(
            (case.width as usize * case.height as usize) % 2,
            0,
            "every case must have an even total pixel count, or it cannot discriminate"
        );
    }
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- characterizes raw parity across forced CBUF splits"]
fn int8_accumulator_multitile_parity_probe() {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");

    let only = probe_only_index();
    println!("\n=== accumulator programmed Cout across tile splits ===");
    if !accumulator_canary_passes(&file) {
        println!("  CANARY FAILED -- the NPU is sick, reboot the board");
        return;
    }

    for (index, (case, data_banks, weight_banks, expected_rows)) in
        int8_accumulator_multitile_parity_cases()
            .into_iter()
            .enumerate()
    {
        if only.is_some_and(|only| only != index) {
            continue;
        }
        let fixture = match build_raw_fixture(case) {
            Ok(fixture) => fixture,
            Err(error) => {
                println!("  [{index}] build ERROR {error}");
                continue;
            }
        };
        let plan =
            ConvPlan::with_cbuf_banks(fixture.shape, fixture.case.kernel, data_banks, weight_banks);
        let per_tile: Vec<usize> = expected_rows
            .iter()
            .map(|rows| *rows as usize * case.width as usize)
            .collect();
        let all_even = per_tile.iter().all(|pixels| pixels % 2 == 0);
        let verdict = match execute_case_output_with_plan(&file, &fixture, plan) {
            Ok(execution) => {
                let report = compare_output(&fixture, &execution.plan, &execution.output);
                if report.mismatches == 0 {
                    "pass".to_string()
                } else {
                    format!("FAIL ({} mismatches)", report.mismatches)
                }
            }
            Err(error) => format!("ERROR {error}"),
        };

        println!(
            "  [{index}] {}x{} Cin={} banks={data_banks}/{weight_banks} rows={expected_rows:?} \
             tile_pixels={per_tile:?} -> per-tile predicts {}, actual {verdict}",
            case.width,
            case.height,
            case.cin,
            if all_even { "pass" } else { "FAIL" },
        );
    }
}

/// Does padding `Cout` up to an even block count rescue a failing shape,
/// with the padding channels carrying zero coefficients?
///
/// This is the proposed fix for the output-parity rule. The parity is
/// `tile_pixels * blocks`, and `blocks = ceil(Cout/32)` is *static*, so
/// rounding `Cout` up to a multiple of 64 makes the product even however the
/// planner tiles -- no planner constraint, no matcher rejection, and nothing
/// added to the per-dispatch activation path, which is debt slated for
/// removal rather than something to build on.
///
/// Every case has an odd output pixel count and fails at its true `Cout`.
/// The padded form runs the same shape at the next multiple of 64 with the
/// surplus output channels zeroed, which is what padded weights produce.
/// Coefficients pack output-block-major in 32-channel blocks
/// (`WEIGHT_ATOMIC_BYTES`) with every block the same size, so zeroing from
/// `true_cout / 32` blocks onward zeroes precisely the surplus channels --
/// and that geometry is kernel- and stride-independent, which is why 3x3 and
/// stride 2 are here rather than assumed.
///
/// Only coefficients need zeroing: `Int8Accumulator` bypasses BS (asserted
/// by `int8_accumulator_output_uses_the_hardware_validated_bypasses`), so no
/// bias or per-channel multiplier reaches the padding channels.
///
/// Real channels are checked against the oracle for the *padded* case -- a
/// convolution's output channels are independent, so zeroing the surplus
/// must not move them -- and the surplus must come back exactly zero.
///
/// **Result, measured 2026-08-31, four isolated repeats per case.** Eight of
/// the nine cases give `real_bad=0 pad_nonzero=0` every time: 1x1 and 3x3,
/// stride 1 and 2, Cout 32->64 and 96->128. The fix generalizes.
///
/// The exception is index 4, 3x3 extent with a 3x3 kernel, where the
/// *unzeroed* control also fails 576 every time. The padded configuration is
/// broken there on its own, independent of any zeroing, so the case cannot
/// evaluate the fix -- and a compiler applying this pad would emit a broken
/// configuration for that shape. Its cause is not known; nothing else here
/// is that small relative to its kernel.
///
/// Note the trap this probe fell into first. A run over the whole list
/// reported cases 5-8 as failures, and so did a first pass with one case per
/// process, because index 4 fails for real and its failures contaminate
/// *subsequent processes*. Only re-running 5-8 on a rested device showed
/// them clean. Any sweep containing a genuinely failing case invalidates
/// everything measured after it, process isolation included.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "needs /dev/accel/accel0 -- validates padding Cout to an even block count"]
fn int8_accumulator_cout_padding_probe() {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");

    println!("\n=== padding Cout to an even block count ===");
    if !accumulator_canary_passes(&file) {
        println!("  CANARY FAILED -- the NPU is sick, reboot the board");
        return;
    }

    let make = |width: u32, height: u32, kernel: usize, stride: u32, cout: u32| Conv2dCase {
        width,
        height,
        cin: 8,
        cout,
        kernel: [kernel, kernel],
        stride,
        padding: [kernel / 2, kernel / 2],
        precision: OraclePrecision::Int8Accumulator,
        pattern: OraclePattern::Dense { phase: 0 },
    };

    // Three device jobs per case, two of them deliberately failing, so a
    // whole-list run walks the device into the degraded state and the later
    // rows measure that rather than the shape. Run one case per process:
    //   for i in $(seq 0 8); do ROCKET_PROBE_ONLY=$i <bin> ... ; done
    let only = probe_only_index();

    // (width, height, kernel, stride, true_cout, padded_cout)
    for (index, (width, height, kernel, stride, true_cout, padded_cout)) in [
        (3u32, 3u32, 1usize, 1u32, 32u32, 64u32),
        (5, 5, 1, 1, 32, 64),
        (9, 7, 1, 1, 32, 64),
        (5, 5, 1, 1, 96, 128),
        (3, 3, 3, 1, 32, 64),
        (5, 5, 3, 1, 32, 64),
        (9, 7, 3, 1, 32, 64),
        (5, 5, 3, 1, 96, 128),
        (9, 9, 1, 2, 32, 64),
    ]
    .into_iter()
    .enumerate()
    {
        if only.is_some_and(|only| only != index) {
            continue;
        }
        let case = make(width, height, kernel, stride, padded_cout);
        let shape = case.shape();
        let kernels = case.kernel;
        let pixels = shape.output_width(kernels) as usize * shape.output_height(kernels) as usize;

        // `ROCKET_PADDING_MODE` selects which single variant this process
        // measures, so each one lands on a device the canary just proved
        // clean. Running them together silently corrupts whichever comes
        // after the first failure:
        //   zeroed   (default) the proposed fix -- Cout padded, surplus
        //                      channels zeroed
        //   unzeroed           padded Cout, coefficients untouched: should
        //                      pass, so a `zeroed` failure is the zeroing
        //   unpadded           the true Cout: should fail, proving the case
        //                      is a real one
        let mode = std::env::var("ROCKET_PADDING_MODE").unwrap_or_else(|_| "zeroed".into());
        if mode == "unpadded" || mode == "unzeroed" {
            let probe = if mode == "unpadded" {
                make(width, height, kernel, stride, true_cout)
            } else {
                case
            };
            let verdict = match build_raw_fixture(probe).and_then(|fixture| {
                let execution = execute_case_output(&file, &fixture)?;
                Ok(compare_output(&fixture, &execution.plan, &execution.output).mismatches)
            }) {
                Ok(0) => "ok".to_string(),
                Ok(mismatches) => format!("FAILS {mismatches}"),
                Err(error) => format!("ERROR {error}"),
            };
            println!(
                "  [{index}] {width}x{height} k{kernel}x{kernel} s{stride} {pixels}px \
                 Cout {true_cout}->{padded_cout}: {mode} {verdict}"
            );
            continue;
        }

        let mut fixture = match build_raw_fixture(case) {
            Ok(fixture) => fixture,
            Err(error) => {
                println!("  {width}x{height} k{kernel} s{stride}: build ERROR {error}");
                continue;
            }
        };
        let blocks = (padded_cout / 32) as usize;
        assert_eq!(
            fixture.weights.len() % blocks,
            0,
            "packed coefficients should divide evenly into {blocks} output blocks"
        );
        let block_bytes = fixture.weights.len() / blocks;
        fixture.weights[(true_cout as usize / 32) * block_bytes..].fill(0);

        let execution = match execute_case_output(&file, &fixture) {
            Ok(execution) => execution,
            Err(error) => {
                println!("  {width}x{height} k{kernel} s{stride}: padded ERROR {error}");
                continue;
            }
        };

        let (mut real_bad, mut pad_nonzero) = (0usize, 0usize);
        let mut sample = None;
        for y in 0..shape.output_height(kernels) as usize {
            for x in 0..shape.output_width(kernels) as usize {
                for channel in 0..padded_cout as usize {
                    let offset = output_offset(shape, kernels, channel, y, x);
                    let got = i32::from_le_bytes(
                        execution.output[offset..offset + 4].try_into().unwrap(),
                    );
                    if channel < true_cout as usize {
                        let want = expected_output(case, channel, y, x);
                        if got != want {
                            real_bad += 1;
                            sample.get_or_insert(format!(
                                "[y={y},x={x},c={channel}] want {want} got {got}"
                            ));
                        }
                    } else if got != 0 {
                        pad_nonzero += 1;
                    }
                }
            }
        }

        println!(
            "  [{index}] {width}x{height} k{kernel}x{kernel} s{stride} {pixels}px \
             Cout {true_cout}->{padded_cout}: padded real_bad={real_bad} pad_nonzero={pad_nonzero}{}",
            sample.map(|s| format!("  first {s}")).unwrap_or_default(),
        );
    }
}

/// The high-`Cin` shapes whose CBUF split comes from dividing the streamed
/// output-channel group.
///
/// A first attempt at this was reverted on 2026-09-02: it gated the division
/// on whether the *feature map* still fit, which is spatial, and drove 56x56
/// `Cin` 640 to five weight banks against the vendor's seven -- wrong values
/// on hardware, and a hang at `Cin` 768. The spatial corpus
/// (`conv_vendor_fixtures_spatial*.json`, six extents) showed the divisor is
/// only ever one or two and is decided by the coefficient working set alone,
/// so the gate is now "does the undivided grant leave at least two data
/// banks", with no spatial term. All four 56x56 shapes now plan the vendor's
/// 6/7/8/8.
///
/// Run one case per process -- this sweep contaminates itself, and a case can
/// fail in the batch while passing alone:
///
/// ```text
/// for i in $(seq 0 N); do ROCKET_PROBE_ONLY=$i ./conv2d_oracle_hw \
///     group_division_high_channel_splits_match_oracle --ignored --nocapture; done
/// ```
#[cfg(feature = "hardware-characterization")]
fn group_division_split_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for precision in [OraclePrecision::Fp16, OraclePrecision::Int8] {
        // 512 is the last undivided grant and is already capture-backed --
        // it is here as the control that must keep passing.
        for cin in [512u32, 576, 640, 704, 768] {
            let mut patterns = vec![
                // Uniform 1s: the accumulator is exactly `Cin * valid taps`,
                // so a split that reads short of the resident window shows up
                // directly as a low sum. It cannot see a *reordering*, which
                // is why it is not the only pattern here -- uniform data has
                // hidden real layout bugs in this HAL before.
                OraclePattern::Counting,
                // Three signed taps per output at distinct HWCF positions,
                // with inputs varying in y, x and channel: this is the one
                // that catches a permutation. Its term count is tiny, so the
                // fp16 comparison stays exact at every Cin here.
                //
                // int8 must use the *affine* encoding of the same logical
                // filter -- raw `Selectors` is a signed coefficient form that
                // is not the ordinary int8 ABI, and mismatches under it say
                // nothing about the device. The Cartesian sweep above makes
                // the same split for the same reason.
                if precision == OraclePrecision::Int8 {
                    OraclePattern::SelectorsAffine { phase: 0 }
                } else {
                    OraclePattern::Selectors { phase: 0 }
                },
            ];
            // `Dense` is deliberately not used here. At fp16 its exactness
            // argument does not survive this term count -- inputs reach +-3
            // and coefficients +-2 over `Cin * 9` taps, so Cin 768 admits
            // accumulators near 41k, far past the 2048 below which fp16 still
            // represents every integer -- and the rest of the suite only
            // exercises it at Fp16 and Int8Accumulator, never plain Int8.
            let _ = &mut patterns;
            for pattern in patterns {
                cases.push(Conv2dCase {
                    width: 28,
                    height: 28,
                    cin,
                    cout: 256,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision,
                    pattern,
                });
            }
        }
    }
    // 28x28/Cout 256 is the geometry the vendor channel grid captures, so it
    // is where a split disagreement is attributable. It is a single point in
    // (spatial, Cout) though, and the grant is a function of both -- the
    // division threshold depends on how many data banks the feature map needs.
    // Vary each around a divided-group Cin so the region is covered rather
    // than one cell of it.
    for precision in [OraclePrecision::Fp16, OraclePrecision::Int8] {
        let permuting = if precision == OraclePrecision::Int8 {
            OraclePattern::SelectorsAffine { phase: 1 }
        } else {
            OraclePattern::Selectors { phase: 1 }
        };
        for (width, height, cout) in [
            (14u32, 14u32, 256u32),
            (56, 56, 256),
            (112, 112, 256),
            (28, 28, 64),
            (28, 28, 768),
            (14, 14, 768),
        ] {
            for cin in [640u32, 768] {
                for pattern in [OraclePattern::Counting, permuting] {
                    cases.push(Conv2dCase {
                        width,
                        height,
                        cin,
                        cout,
                        kernel: [3, 3],
                        stride: 1,
                        padding: [1, 1],
                        precision,
                        pattern,
                    });
                }
            }
        }
    }
    cases
}

/// Re-measures the dense 3x3 `Cin` cap in **both** int8 output modes.
///
/// The transform spec caps dense int8 3x3 at `Cin` 32 on the strength of
/// "exact to 32, wrong from 33 up". That measurement was made through the
/// accumulator dispatch, and the 1x1 cliff turned out to be a property of the
/// accumulator *output* path rather than of int8 convolution -- plain int8 is
/// exact at every `Cin` where the accumulator is wrong. If the same holds at
/// 3x3, the cap is an artifact of the output mode and far more of MobileNetV2
/// could be offloaded than the spec currently allows.
///
/// Both patterns matter here: `Counting` is uniform 1s and catches a short
/// read, `SelectorsAffine` is the int8 permutation probe (raw `Selectors` is a
/// signed coefficient form that is not the ordinary int8 ABI and says nothing
/// about the device).
///
/// Run one case per process; this sweep contaminates itself.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn dense_int8_3x3_channel_cap_control() {
    let mut cases = Vec::new();
    for precision in [OraclePrecision::Int8, OraclePrecision::Int8Accumulator] {
        for cin in [16u32, 32, 33, 64, 128, 256, 512] {
            for pattern in [
                OraclePattern::Counting,
                OraclePattern::SelectorsAffine { phase: 0 },
            ] {
                cases.push(Conv2dCase {
                    width: 28,
                    height: 28,
                    cin,
                    cout: 256,
                    kernel: [3, 3],
                    stride: 1,
                    padding: [1, 1],
                    precision,
                    pattern,
                });
            }
        }
    }
    run_hardware_case_matrix("dense int8 3x3 cap, both output modes", cases);
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn group_division_high_channel_splits_match_oracle() {
    // NOTE: this sweep contaminates itself -- a case can fail in the batch and
    // pass in isolation (fp16 Cin 512 selectors does exactly that). For a
    // verdict, drive it one case per process with `ROCKET_PROBE_ONLY=<index>`.
    // The planner's channel cap is what this run exists to justify raising, so
    // the shapes have to be reachable before the cap moves.
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    run_hardware_case_matrix(
        "group-division high-channel CBUF splits",
        group_division_split_cases(),
    );
}

/// Dense int8 **accumulator** 1x1 across the `Cin` cliff, for the grains
/// experiment.
///
/// This is the shape family that is exact to `Cin` 384 and wrong from 400 up
/// with exactly one output row correct. The vendor capture diff
/// (`k1_residency_diff`) showed our tile count, bank split, `in_rows` and
/// `cbuf_data_entries` match the vendor *exactly* across the cliff, so the CBUF
/// residency arithmetic is not the cause. The one field that differs is
/// `feature_grains`, which no gate test checks: ours is rows-driven and sits
/// near 33 while the vendor drives it down with channel pressure to 9 and then
/// 6.
///
/// Drive the arms with `ROCKET_FEATURE_GRAINS=<n>` or
/// `ROCKET_FEATURE_GRAINS_MAX=<n>`; `Cin > 384` needs
/// `ROCKET_ALLOW_KNOWN_BAD_SHAPES=1`. `Cin` 384 is the control and must stay
/// exact in every arm -- if it breaks, the arm is invalid, not informative.
/// Locates the accumulator boundary for several kernels at *one* geometry.
///
/// The two boundaries measured so far come from shapes that differ in three
/// ways at once -- k=3 fails above `Cin` 32 at 28x28 Cout 256, k=1 is exact to
/// `Cin` 384 at 32x32 Cout 64 -- so nothing can be concluded about what the
/// boundary is a function of. This holds 32x32 and Cout 64 fixed and sweeps
/// `Cin` finely for k=1, 3 and 5, so the three boundaries are directly
/// comparable.
///
/// `Cin > 384` at k=1 needs `ROCKET_ALLOW_KNOWN_BAD_SHAPES=1`, which the test
/// sets. Run one case per process.
/// Tests the coefficient-footprint hypothesis by varying **Cout** at fixed
/// `Cin`, kernel and geometry.
///
/// Both boundaries in `accumulator_boundary_sweep` bracket the same total
/// coefficient size (`padded_Cin * taps * Cout`): k=3 `Cin` 32 is 18432 bytes
/// and passes, k=1 `Cin` 384 is 24576 and passes, k=1 `Cin` 400 is 25600 and
/// fails, k=3 `Cin` 33 pads to 48 for 27648 and fails. If the accumulator is
/// correct iff that footprint stays under roughly 24-25 KiB, then at k=3
/// `Cin` 48 -- which fails at Cout 64 -- **shrinking Cout alone must fix it**,
/// with the boundary between Cout 56 (24192 bytes) and Cout 64 (27648).
/// Pins the accumulator threshold in coefficient bytes **per output channel**.
///
/// Total coefficient size is ruled out: at k=3 `Cin` 48 every Cout from 8 to
/// 64 fails, including Cout 8 at 3456 bytes. Normalising per output channel
/// fits every point instead -- `padded_Cin * taps` is 288 and 384 where the
/// device is exact, 400 and 432 where it is wrong. This walks k=1 across
/// 384 -> 400 one atom at a time, where `padded_Cin * taps` is just the padded
/// channel count, to place the edge exactly. 384 is 6 whole 64-byte
/// coefficient groups.
/// Discriminating test for the per-output-channel coefficient limit.
///
/// k=1 places the edge exactly between `Cin` 384 (exact) and 385 (wrong), and
/// k=3 between padded `Cin` 32 (288 bytes) and 48 (432). Both fit
/// "correct iff `padded_Cin * taps <= 384`", but they cannot separate that
/// from a plain `Cin` limit that happens to coincide.
///
/// A **1x3** kernel does separate them: taps is 3, so the rule predicts the
/// edge at padded `Cin` 128 (384 bytes) -- nowhere near 384 channels. `Cin` 112
/// (336) and 128 (384) must be exact; `Cin` 129 pads to 144 (432) and must
/// fail. A plain channel limit predicts all four exact.
#[cfg(feature = "hardware-characterization")]
fn accumulator_rectangular_kernel_cases() -> Vec<Conv2dCase> {
    [96u32, 112, 128, 129]
        .into_iter()
        .map(|cin| Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 3],
            stride: 1,
            padding: [0, 1],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Counting,
        })
        .collect()
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_rectangular_kernel_probe() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    run_hardware_case_matrix(
        "int8 accumulator 1x3 kernel, per-channel coefficient limit",
        accumulator_rectangular_kernel_cases(),
    );
}

/// What is the number of *written* output lanes a function of?
///
/// Past the coefficient limit the DPU leaves most lanes untouched
/// (`OUTPUT_SENTINEL`) rather than writing wrong values. With all three
/// `ROCKET_PAD_*` set the job no longer faults, so the written count is stable
/// run to run and the device never wedges -- which makes this sweepable.
///
/// Three axes, each varied with the others held fixed: `Cin` past the limit,
/// `Cout` (which sets `blocks_per_pixel`), and the spatial extent (which sets
/// pixels and tile count).
#[cfg(feature = "hardware-characterization")]
fn accumulator_written_lanes_cases() -> Vec<Conv2dCase> {
    let base = |width, height, cin, cout, kernel: usize| Conv2dCase {
        width,
        height,
        cin,
        cout,
        kernel: [kernel, kernel],
        stride: 1,
        padding: [kernel / 2, kernel / 2],
        precision: OraclePrecision::Int8Accumulator,
        pattern: OraclePattern::Counting,
    };
    let mut cases = Vec::new();
    // Cin axis: 32x32, Cout 64, k=1.
    for cin in [385u32, 400, 448, 512] {
        cases.push(base(32, 32, cin, 64, 1));
    }
    // Cout axis: 32x32, Cin 400, k=1.
    for cout in [32u32, 128, 256] {
        cases.push(base(32, 32, 400, cout, 1));
    }
    // Spatial axis: Cin 400, Cout 64, k=1.
    for extent in [16u32, 64] {
        cases.push(base(extent, extent, 400, 64, 1));
    }
    // k=3 cross-check, just past its own limit.
    cases.push(base(32, 32, 33, 64, 3));
    cases.push(base(32, 32, 64, 64, 3));
    cases
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_written_lanes_probe() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    run_hardware_case_matrix(
        "int8 accumulator written-lane count",
        accumulator_written_lanes_cases(),
    );
}

/// Prints the shape of what the DPU actually wrote for one case.
///
/// The int4 ladder failed with the output sentinel past channel 15, which is
/// a write-out geometry question, not a compute one -- so the useful first
/// measurement is *where* the bytes landed rather than what they were. This
/// reports the contiguous written runs, and the per-surface hit map against
/// the address model `output_offset` assumes.
///
/// `ROCKET_WRITE_MAP_CIN` / `_COUT` / `_K` pick the shape.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn int4_output_write_map_probe() {
    fn env(name: &str, fallback: u32) -> u32 {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(fallback)
    }
    let kernel = env("ROCKET_WRITE_MAP_K", 1) as usize;
    // The control arm matters more than the int4 arm: the same map for a
    // precision that is known good says whether a run-of-256 write pattern
    // is int4-specific or just what this writer always does.
    let precision = match std::env::var("ROCKET_WRITE_MAP_PRECISION").as_deref() {
        Ok("int8") => OraclePrecision::Int8,
        Ok("int16") => OraclePrecision::Int16,
        Ok("fp16") => OraclePrecision::Fp16,
        Ok("bf16") => OraclePrecision::Bf16,
        _ => OraclePrecision::Int4,
    };
    let case = Conv2dCase {
        width: env("ROCKET_WRITE_MAP_W", 8),
        height: env("ROCKET_WRITE_MAP_H", 8),
        cin: env("ROCKET_WRITE_MAP_CIN", 32),
        cout: env("ROCKET_WRITE_MAP_COUT", 64),
        kernel: [kernel, kernel],
        stride: 1,
        padding: [kernel / 2, kernel / 2],
        precision,
        // `Counting` is deliberately not the default: its output is
        // constant, so every address model scores the same and the map
        // cannot tell one from another. `Dense` gives every (pixel,
        // channel) a distinct value.
        pattern: match std::env::var("ROCKET_WRITE_MAP_PATTERN").as_deref() {
            Ok("counting") => OraclePattern::Counting,
            _ => OraclePattern::Dense { phase: 0 },
        },
    };
    let _device_guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let fixture = build_fixture(case).expect("int4 fixture must build");
    let execution = execute_case_output(&file, &fixture).expect("dispatch must complete");
    let output = &execution.output;

    println!("\n=== {} ===", case.label());
    println!(
        "  declared output bytes {} ({} surfaces of {} bytes)",
        output.len(),
        fixture.shape.output_blocks_per_pixel(),
        fixture.shape.output_atom_bytes(),
    );
    let mut runs = Vec::new();
    let mut start = None;
    for (index, &byte) in output.iter().enumerate() {
        match (byte != OUTPUT_SENTINEL, start) {
            (true, None) => start = Some(index),
            (false, Some(begin)) => {
                runs.push((begin, index));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(begin) = start {
        runs.push((begin, output.len()));
    }
    println!("  written runs ({}):", runs.len());
    for (begin, end) in runs.iter().take(24) {
        println!("    @{begin} +{}", end - begin);
    }

    let out_height = fixture.shape.output_height(case.kernel) as usize;
    let out_width = fixture.shape.output_width(case.kernel) as usize;
    // Which logical (channel, y, x) does each written slot actually hold?
    // Scoring the buffer against the whole expected set, rather than only
    // against the address model, is what separates "the DPU stopped early"
    // from "the DPU wrote somewhere else".
    let mut expected = std::collections::HashMap::new();
    for y in 0..out_height {
        for x in 0..out_width {
            for channel in 0..case.cout as usize {
                expected
                    .entry(expected_output(case, channel, y, x))
                    .or_insert_with(Vec::new)
                    .push((channel, y, x));
            }
        }
    }
    let element = fixture.shape.precision.output_element_bytes() as usize;
    println!("  written slots, decoded (byte offset -> candidate logical positions):");
    let mut shown = 0;
    for (begin, end) in &runs {
        for offset in (*begin..*end).step_by(element) {
            if shown >= 16 {
                break;
            }
            let value = i32::from(i16::from_le_bytes([output[offset], output[offset + 1]]));
            let candidates = expected.get(&value).map_or(0, Vec::len);
            let model = (0..case.cout as usize)
                .flat_map(|c| {
                    (0..out_height).flat_map(move |y| (0..out_width).map(move |x| (c, y, x)))
                })
                .find(|&(c, y, x)| output_offset(fixture.shape, case.kernel, c, y, x) == offset);
            println!(
                "    @{offset:<6} value {value:<8} model says {model:?}, {candidates} logical positions hold it"
            );
            shown += 1;
        }
        if shown >= 16 {
            break;
        }
    }

    println!("  per-channel verdict (channel: correct/written/total pixels):");
    for channel in 0..case.cout as usize {
        let mut correct = 0;
        let mut written = 0;
        for y in 0..out_height {
            for x in 0..out_width {
                let offset = output_offset(fixture.shape, case.kernel, channel, y, x);
                let element = fixture.shape.precision.output_element_bytes() as usize;
                let bytes = &output[offset..offset + element];
                if bytes.iter().any(|&byte| byte != OUTPUT_SENTINEL) {
                    written += 1;
                }
                let got = match case.precision {
                    OraclePrecision::Fp16 => f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
                    OraclePrecision::Bf16 => bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
                    OraclePrecision::Int16 | OraclePrecision::Int4 => {
                        f32::from(i16::from_le_bytes([bytes[0], bytes[1]]))
                    }
                    OraclePrecision::Int8 => f32::from(bytes[0] as i8),
                    OraclePrecision::Tf32 | OraclePrecision::Fp16Accumulator => {
                        f32::from_le_bytes(bytes.try_into().unwrap())
                    }
                    OraclePrecision::Int8Accumulator => {
                        i32::from_le_bytes(bytes.try_into().unwrap()) as f32
                    }
                };
                if got == expected_output(case, channel, y, x) as f32 {
                    correct += 1;
                }
            }
        }
        if channel < 20 || correct != 0 || written != 0 {
            println!(
                "    c={channel:<4} {correct}/{written}/{}",
                out_height * out_width
            );
        }
    }
}

#[cfg(feature = "hardware-characterization")]
fn accumulator_per_channel_threshold_cases() -> Vec<Conv2dCase> {
    [352u32, 368, 384, 385, 392, 400, 416]
        .into_iter()
        .map(|cin| Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Counting,
        })
        .collect()
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_per_channel_threshold_probe() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    run_hardware_case_matrix(
        "int8 accumulator per-output-channel coefficient threshold",
        accumulator_per_channel_threshold_cases(),
    );
}

#[cfg(feature = "hardware-characterization")]
fn accumulator_coefficient_footprint_cases() -> Vec<Conv2dCase> {
    [8u32, 16, 32, 48, 56, 64]
        .into_iter()
        .map(|cout| Conv2dCase {
            width: 32,
            height: 32,
            cin: 48,
            cout,
            kernel: [3, 3],
            stride: 1,
            padding: [1, 1],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Counting,
        })
        .collect()
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_coefficient_footprint_probe() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    run_hardware_case_matrix(
        "int8 accumulator coefficient footprint, k=3 Cin 48",
        accumulator_coefficient_footprint_cases(),
    );
}

#[cfg(feature = "hardware-characterization")]
fn accumulator_boundary_sweep_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for kernel in [1usize, 3, 5] {
        for cin in [
            16u32, 24, 32, 33, 40, 48, 64, 96, 128, 192, 256, 320, 352, 384, 400, 448, 512,
        ] {
            cases.push(Conv2dCase {
                width: 32,
                height: 32,
                cin,
                cout: 64,
                kernel: [kernel, kernel],
                stride: 1,
                padding: [kernel / 2, kernel / 2],
                precision: OraclePrecision::Int8Accumulator,
                pattern: OraclePattern::Counting,
            });
        }
    }
    cases
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_boundary_sweep() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    run_hardware_case_matrix(
        "int8 accumulator boundary, 32x32 Cout 64, k=1/3/5",
        accumulator_boundary_sweep_cases(),
    );
}

/// Does the accumulator failure track `Cin`, or output-channel coverage?
///
/// At 3x3 `Cin` 33 Cout 256 the device writes exactly one 128-byte output
/// block -- channels 0..31 are right and the rest is untouched `OUTPUT_SENTINEL`
/// -- so the symptom is *coverage*, not corruption. `blocks_per_pixel` is
/// `padded_out_channels * 4 / 128`, i.e. 1, 2, 4 and 8 at Cout 32, 64, 128 and
/// 256. If only the multi-block Couts fail, the cap is a Cout property that
/// `Cin` merely correlates with.
#[cfg(feature = "hardware-characterization")]
fn accumulator_cout_coverage_cases() -> Vec<Conv2dCase> {
    let mut cases = Vec::new();
    for cin in [32u32, 33, 64] {
        for cout in [32u32, 64, 128, 256] {
            cases.push(Conv2dCase {
                width: 28,
                height: 28,
                cin,
                cout,
                kernel: [3, 3],
                stride: 1,
                padding: [1, 1],
                precision: OraclePrecision::Int8Accumulator,
                pattern: OraclePattern::Counting,
            });
        }
    }
    cases
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_cout_coverage_probe() {
    run_hardware_case_matrix(
        "int8 accumulator output-block coverage",
        accumulator_cout_coverage_cases(),
    );
}

#[cfg(feature = "hardware-characterization")]
fn accumulator_grains_cases() -> Vec<Conv2dCase> {
    // Both precisions at the same shapes. The register diff showed our conv
    // programming is bit-identical to the vendor's across the cliff for every
    // register both sides write, so the remaining suspects are the accumulator
    // *output* path (which the vendor never exercises, so no capture can
    // adjudicate it) and buffer packing. Plain int8 shares the packing and the
    // whole input side but takes the ordinary requantized output, so it
    // separates the two: if plain int8 is exact where the accumulator is
    // wrong, the fault is downstream of the DPU accumulate.
    [OraclePrecision::Int8Accumulator, OraclePrecision::Int8]
        .into_iter()
        .flat_map(|precision| {
            [384u32, 400, 448, 512]
                .into_iter()
                .map(move |cin| (precision, cin))
        })
        .map(|(precision, cin)| Conv2dCase {
            width: 32,
            height: 32,
            cin,
            cout: 64,
            kernel: [1, 1],
            stride: 1,
            padding: [0, 0],
            precision,
            pattern: OraclePattern::Counting,
        })
        .collect()
}

#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_high_channel_grains_probe() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    let grains = std::env::var("ROCKET_FEATURE_GRAINS")
        .or_else(|_| std::env::var("ROCKET_FEATURE_GRAINS_MAX"))
        .unwrap_or_else(|_| "default".to_string());
    run_hardware_case_matrix(
        &format!("int8 accumulator 1x1 Cin cliff, grains={grains}"),
        accumulator_grains_cases(),
    );
}

/// Maps *which* bytes of the accumulator staging buffer the DPU actually
/// wrote, past the per-output-channel coefficient limit.
///
/// The written-lane counts are deterministic under padding but do not fit a
/// clean function of `Cin`, `Cout` or extent, and some are not even pixel
/// aligned. Counting lanes cannot distinguish a prefix from a stride from a
/// scattered pattern, so this reads the staging buffer byte by byte and prints
/// the run structure instead. `OUTPUT_SENTINEL` marks untouched bytes.
///
/// Worth noting up front: bad lanes read `0xA5A5A5B0`, i.e. only the *low*
/// byte of a 4-byte accumulator lane was disturbed, and 0xB0 is not the low
/// byte of the expected 385 (0x181) either. So the write granularity may be
/// finer than a lane.
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_written_region_map() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    let _guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");

    // One axis varied at a time. Tile 0's prefix stopped at exactly 24 pixels
    // for both Cin 385 and 400, so the question is what that 24 is a function
    // of -- and tile 1 differed (63 vs 2 px), so the tiles must be read apart.
    let mut cases: Vec<(u32, u32, u32, usize)> = Vec::new();
    for cin in [385u32, 392, 400, 416, 448, 512] {
        cases.push((32, cin, 64, 1));
    }
    for cout in [32u32, 128, 256] {
        cases.push((32, 400, cout, 1));
    }
    for extent in [16u32, 64, 128] {
        cases.push((extent, 400, 64, 1));
    }
    for cin in [33u32, 48, 64] {
        cases.push((32, cin, 64, 3));
    }

    for (extent, cin, cout, kernel) in cases {
        let case = Conv2dCase {
            width: extent,
            height: extent,
            cin,
            cout,
            kernel: [kernel, kernel],
            stride: 1,
            padding: [kernel / 2, kernel / 2],
            precision: OraclePrecision::Int8Accumulator,
            pattern: OraclePattern::Counting,
        };
        let fixture = match build_fixture(case) {
            Ok(fixture) => fixture,
            Err(error) => {
                println!("  {extent}^2 Cin={cin} Cout={cout} k={kernel}: fixture failed: {error}");
                continue;
            }
        };
        let execution = match execute_case_output(&file, &fixture) {
            Ok(execution) => execution,
            Err(error) => {
                println!("  {extent}^2 Cin={cin} Cout={cout} k={kernel}: execute failed: {error}");
                continue;
            }
        };
        let raw = execution.raw;
        let pixel_bytes = fixture.shape.padded_out_channels() as usize
            * fixture.shape.precision.output_element_bytes() as usize;

        // Written runs with their offsets: the tile partition shows up as the
        // gaps between them, and a prefix per tile as a run at each tile base.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut offset = 0usize;
        while offset < raw.len() {
            if raw[offset] != OUTPUT_SENTINEL {
                let start = offset;
                while offset < raw.len() && raw[offset] != OUTPUT_SENTINEL {
                    offset += 1;
                }
                runs.push((start, offset - start));
            } else {
                offset += 1;
            }
        }
        let total: usize = runs.iter().map(|(_, len)| len).sum();
        let described: Vec<String> = runs
            .iter()
            .take(6)
            .map(|(start, len)| {
                format!(
                    "@{start}+{len}({}px)",
                    if pixel_bytes > 0 {
                        len / pixel_bytes
                    } else {
                        0
                    }
                )
            })
            .collect();
        println!(
            "  {extent}^2 Cin={cin:<4} Cout={cout:<4} k={kernel}  staging={:<7} written={total:<7} tiles={}  runs: {}",
            raw.len(),
            execution.plan.tiles().len(),
            described.join(" ")
        );
    }
}

/// Sweeps `DPU_BS_OW_CFG.SIZE_E` on one shape per process, and records the
/// negative result that closed `ISSUES.md` C1.
///
/// **`SIZE_E` is a BS/OW-stage field: live when that stage runs, inert when it
/// is bypassed.** Measured on planck 2026-09-03, 32x32 Cout=64 k1, one case per
/// process, canary either side, every arm HEALTHY:
///
/// ```text
/// accumulator (OD_BYPASS=1), Cin 384   size_e 0/1/3/7 -> 262144/262144 written, 0 mismatches   (identical)
/// accumulator (OD_BYPASS=1), Cin 385   size_e 1 and 7 -> 6656/262144 written, 63884 mismatches (identical)
///     runs @0+6144 @229376+512 both times -- byte for byte, not merely the same totals
/// requant int8 (OD_BYPASS=0), Cin 384  size_e 1 -> 65536/65536, 0 mismatches, ~30 ms
///                                      size_e 3 -> 1024/65536, 64512 mismatches, 1050 ms  (job hung)
///                                      size_e 7 -> 1024/65536, 64512 mismatches, 1102 ms  (job hung)
/// ```
///
/// The hypothesis this was built to test came from
/// `rockchip-npu-notes/encodings/size-e-quirk.md`, which measured on the same
/// silicon that an *integer* conv output strides as `size_e = 7` with a surface
/// multiplier of 8 regardless of byte width, and that a too-small value "leaves
/// every output column past the first surface as the sentinel" -- which is the
/// accumulator truncation's exact signature. It is **refuted for this path**:
/// the accumulator bypasses the OW stage, so nothing reads the field. The
/// notes' result is real, just about a path that keeps that stage engaged.
///
/// Two things worth keeping from it. On the *requantized* path this register is
/// load-bearing and a wrong value **hangs the NPU** rather than returning wrong
/// data -- the ~1.05 s arms above are two watchdog kills at ~525 ms per tile,
/// cleanly separated from the ~30-40 ms healthy dispatches by nothing more than
/// a wall clock, which is the argument for the dispatch-time guard `ISSUES.md`
/// C3 asks for. And the accumulator truncation is now one more register down:
/// with `size_e` inert and `surf_add` already swept, the output side is
/// exhausted.
///
/// The instrument is the raw staging map, not the oracle compare: an override
/// changes the physical layout, so `assemble_staged_accumulator_output` is
/// wrong by construction under one and its mismatch count is informational.
///
/// Always set `ROCKET_PAD_OUTPUT`. A wider stride can push the write past the
/// allocation, which faults, stalls the rk_iommu and wedges the board until a
/// reboot; the pad turns that into a mapped write `pad_written` counts.
///
///     ROCKET_ACC_PROBE=32/385/64/1 ROCKET_ACC_SIZE_E=7 \
///     ROCKET_ACC_SIZE_E_MIN_CIN=384 ROCKET_ACC_PROBE_PRECISION=int8acc \
///     ROCKET_PAD_OUTPUT=8388608 \
///     ./conv2d_oracle_hw accumulator_size_e_probe --ignored --nocapture
#[cfg(feature = "hardware-characterization")]
#[test]
#[ignore = "requires the RK3588 NPU"]
fn accumulator_size_e_probe() {
    unsafe { std::env::set_var("ROCKET_ALLOW_KNOWN_BAD_SHAPES", "1") };
    unsafe { std::env::set_var("ROCKET_ALLOW_UNBACKED_CHANNELS", "1") };
    let _guard = NPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");

    let spec = std::env::var("ROCKET_ACC_PROBE").unwrap_or_else(|_| "32/385/64/1".to_string());
    let fields: Vec<u32> = spec
        .split('/')
        .map(|field| {
            field
                .parse()
                .expect("ROCKET_ACC_PROBE=extent/cin/cout/kernel")
        })
        .collect();
    assert_eq!(fields.len(), 4, "ROCKET_ACC_PROBE=extent/cin/cout/kernel");
    let (extent, cin, cout, kernel) = (fields[0], fields[1], fields[2], fields[3] as usize);

    let size_e = std::env::var("ROCKET_ACC_SIZE_E").unwrap_or_else(|_| "default(1)".into());
    let surf_add = std::env::var("ROCKET_ACC_SURF_ADD").unwrap_or_else(|_| "default(16)".into());
    let pattern = std::env::var("ROCKET_ACC_PROBE_PATTERN").unwrap_or_else(|_| "dense".into());
    println!(
        "\n  shape {extent}^2 Cin={cin} Cout={cout} k={kernel}  size_e={size_e} surf_add={surf_add} pattern={pattern}"
    );

    // The canary is a Cin=64 shape, so it stays on the shipped program as long
    // as the caller gates the overrides with the `_MIN_CIN` knobs. Checking it
    // first separates "this geometry is wrong" from "the board is already
    // sick", which is the only distinction that matters here.
    println!(
        "  canary before: {}",
        if accumulator_canary_passes(&file) {
            "HEALTHY"
        } else {
            "SICK -- reboot before believing anything below"
        }
    );

    let case = Conv2dCase {
        width: extent,
        height: extent,
        cin,
        cout,
        kernel: [kernel, kernel],
        stride: 1,
        padding: [kernel / 2, kernel / 2],
        precision: match std::env::var("ROCKET_ACC_PROBE_PRECISION").as_deref() {
            // The requantized int8 path leaves `OD_BYPASS` clear, so if
            // `SIZE_E` is a BS/OW-stage field it should be live here and dead
            // in accumulator mode. That is the mechanism check.
            Ok("int8") => OraclePrecision::Int8,
            Ok("fp16") => OraclePrecision::Fp16,
            // fp32 output: the other 4-byte writer, and the case that says
            // whether `size_e` 7 is "integer" or "wide". No oracle readback,
            // so read `written=` and not the mismatch count.
            Ok("fp16acc") => OraclePrecision::Fp16Accumulator,
            // int16 output from int4 operands: the other value the `size_e`
            // rule does not explain, and the second of the two shipped
            // outliers measured at `od_bypass = 1`.
            Ok("int4") => OraclePrecision::Int4,
            _ => OraclePrecision::Int8Accumulator,
        },
        // `Counting` sets every input and coefficient to 1, so at a 1x1 kernel
        // with no padding EVERY output lane is the same constant and any
        // permutation of the output is invisible -- it can only detect
        // unwritten lanes. `Dense` varies by y, x and channel and is the
        // pattern that actually tests addressing. Default to it.
        pattern: match std::env::var("ROCKET_ACC_PROBE_PATTERN").as_deref() {
            Ok("counting") => OraclePattern::Counting,
            Ok("selectors") => OraclePattern::Selectors { phase: 1 },
            _ => OraclePattern::Dense { phase: 1 },
        },
    };
    let fixture = build_fixture(case).expect("fixture");
    let started = std::time::Instant::now();
    let execution = match execute_case_output(&file, &fixture) {
        Ok(execution) => execution,
        Err(error) => {
            println!("  execute failed: {error}");
            return;
        }
    };
    let elapsed = started.elapsed();

    let raw = &execution.raw;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0usize;
    while offset < raw.len() {
        if raw[offset] != OUTPUT_SENTINEL {
            let start = offset;
            while offset < raw.len() && raw[offset] != OUTPUT_SENTINEL {
                offset += 1;
            }
            runs.push((start, offset - start));
        } else {
            offset += 1;
        }
    }
    let written: usize = runs.iter().map(|(_, len)| len).sum();
    let described: Vec<String> = runs
        .iter()
        .take(8)
        .map(|(start, len)| format!("@{start}+{len}"))
        .collect();

    let report = compare_output(&fixture, &execution.plan, &execution.output);
    // The plan structure, so a k=1/k=3 comparison can be reasoned about rather
    // than guessed: the CBUF split and the per-tile output-row counts are what
    // differ between kernel sizes at the same logical shape.
    let tile_rows: Vec<String> = execution
        .plan
        .tiles()
        .iter()
        .map(|tile| format!("{}x{}", tile.rows.out_rows, tile.columns.out_cols))
        .collect();
    println!(
        "  staging={} written={written} ({:.1}%) past_end={} elapsed={:.1}ms",
        raw.len(),
        100.0 * written as f64 / raw.len().max(1) as f64,
        execution.pad_written,
        elapsed.as_secs_f64() * 1000.0,
    );
    println!(
        "  plan: tiles={} banks={}d/{}w out_tiles=[{}] blocks_per_px={} coef_bytes_per_ch={}",
        execution.plan.tiles().len(),
        execution.plan.data_banks(),
        execution.plan.weight_banks(),
        tile_rows.join(","),
        fixture.shape.output_blocks_per_pixel(),
        fixture.shape.padded_channels() * (kernel * kernel) as u32,
    );
    println!("  runs: {}", described.join(" "));
    // Which lanes are wrong matters more than how many: a whole-pixel pattern
    // says addressing, a channel-partial one says surface sequencing.
    for sample in report.samples.iter().take(6) {
        println!("    {sample}");
    }
    println!(
        "  oracle (layout-dependent, informational): {} mismatches, max|diff|={}",
        report.mismatches, report.max_abs_difference
    );

    // Layout scan. The reference writer covers the whole buffer where the
    // shipped one truncates, but lands the lanes somewhere else, so the open
    // question is *which* cube it writes -- not which register to move next.
    // Score candidate address maps against the oracle and name the winner.
    // Single-tile only: a multi-tile plan partitions the staging per tile and
    // the offsets below assume one contiguous image.
    if std::env::var_os("ROCKET_ACC_LAYOUT_SCAN").is_some() {
        let shape = fixture.shape;
        let kernels = fixture.case.kernel;
        let out_h = shape.output_height(kernels) as usize;
        let out_w = shape.output_width(kernels) as usize;
        let cpad = shape.padded_out_channels() as usize;
        let cout = case.cout as usize;

        let read = |offset: usize| -> Option<i32> {
            raw.get(offset..offset + 4)
                .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        };

        // Each tile writes its own contiguous scratch range, so a lane's
        // address is (tile base) + (offset within that tile's own image).
        // Recover the partition the same way the shipped assembler does.
        let staged = execution
            .plan
            .programs_with_staged_accumulator_output(Buffers {
                input: 0,
                weights: 0,
                bias: 0,
                output: 0,
            })
            .tiles;
        let locate = |oy: usize, ox: usize| -> Option<(usize, usize, usize, usize, usize)> {
            staged.iter().find_map(|tile| {
                let within_rows = oy >= tile.output_row && oy < tile.output_row + tile.output_rows;
                let within_cols =
                    ox >= tile.output_column && ox < tile.output_column + tile.output_columns;
                (within_rows && within_cols).then(|| {
                    (
                        tile.scratch_offset,
                        oy - tile.output_row,
                        ox - tile.output_column,
                        tile.output_rows,
                        tile.output_columns,
                    )
                })
            })
        };

        // (name, c2, surface-major?) -- surface stride is derived as
        // pixels * c2 * 4 for the surface-major forms, which is the only
        // stride that tiles the buffer exactly.
        let candidates: [(&str, usize, bool); 6] = [
            ("blocks32-surface-major (shipped model)", 32, true),
            ("C2=4  surface-major", 4, true),
            ("C2=8  surface-major", 8, true),
            ("C2=16 surface-major", 16, true),
            ("C2=4  pixel-major", 4, false),
            ("C2=32 pixel-major", 32, false),
        ];
        for (name, c2, surface_major) in candidates {
            let mut matched = 0usize;
            let mut total = 0usize;
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let Some((base, ty, tx, trows, tcols)) = locate(oy, ox) else {
                        continue;
                    };
                    let tile_pixels = trows * tcols;
                    for oc in 0..cout {
                        let offset = base
                            + if surface_major {
                                (oc / c2) * tile_pixels * c2 * 4
                                    + (ty * tcols + tx) * c2 * 4
                                    + (oc % c2) * 4
                            } else {
                                (ty * tcols + tx) * cpad * 4 + oc * 4
                            };
                        total += 1;
                        if read(offset) == Some(expected_output(case, oc, oy, ox)) {
                            matched += 1;
                        }
                    }
                }
            }
            println!(
                "    layout {name:<38} {matched}/{total} ({:.1}%)",
                100.0 * matched as f64 / total.max(1) as f64
            );
        }
    }
    println!(
        "  canary after:  {}",
        if accumulator_canary_passes(&file) {
            "HEALTHY"
        } else {
            "SICK -- reboot before the next case"
        }
    );
}
