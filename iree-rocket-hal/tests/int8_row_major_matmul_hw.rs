//! Row-major int8 output and input on the requantized `M x 1` matmul path
//! (QDQ BERT's projections, `agent-docs/qdq-bert-profile.md` lever 3).
//!
//! The fp16 matmul already plans as a width-1, height-`M` 1x1 convolution
//! whose DPU writes a row-major `[M, N]` (the notch as the line pitch) and
//! whose CNA reads a row-major `[M, K]` in place (`fc::Plan::
//! place_row_major_output` / `place_row_major_input`,
//! `matmul_dense_output_probe_hw.rs`). This asks the same of the
//! requantized int8 writer and reader, whose atom is 16 channels and whose
//! output passes the BS stage -- per-tensor, and with BERT's per-channel
//! multiplier and shift lanes.
//!
//! Each case runs three ways on the hardware, every tile of a plan as one
//! task of one job, as the driver submits them:
//!
//! - **cube**: today's shipping lowering, width `M`, height 1, an NC1HWC2
//!   input packed by `pack_nhwc_to_nc1hwc2` and the output compacted by
//!   `compact_atomic_output`;
//! - **rm out**: width 1, height `M`, the same packed input, the output
//!   written straight into `[M, N]` by `place_row_major_output`;
//! - **rm in+out**: as **rm out**, reading the dense `[M, K]` input in place
//!   through `place_row_major_input`.
//!
//! The gate is that all three are byte-identical (atol = rtol = 0), and that
//! no row-major writer touches a byte past `[M, N]`. The data is not a
//! counting pattern (which makes a 1x1 output constant and cannot see a
//! misplaced atom): every input, weight and bias is a distinct hash, the
//! requantization is sized so the outputs spread over most of the int8
//! range, and the per-channel factors differ by channel. A float reference
//! is printed alongside as a sanity check that the data is not saturated;
//! the cube path's own exactness is `conv2d_oracle_hw.rs`'s.
//!
//!     ./int8_row_major_matmul_hw-<hash> --ignored --nocapture --test-threads=1
//!
//! `ROCKET_PROBE_SURF_ADD=<n>` overrides `DPU_SURFACE_ADD` on the row-major
//! arms (characterization only).

use std::{fs::OpenOptions, mem, os::unix::io::AsRawFd, ptr, time::Instant};

use iree_rocket_hal::rocket::{
    builders::{Bits, RegCmd, Register, RegisterMeta, dpu::DpuSurfaceAdd},
    conv::{
        Buffers, ConvPlan, Multiplier, Precision, Quantization, Shape,
        pack_int8_bias_to_bs_per_channel,
    },
    device::{Buffer, JobDesc, close_bo, fini_bo, prep_bo, submit_jobs},
    fc,
    tensor_layout::{
        compact_atomic_output, nc1hwc2_storage_size, pack_hwcf_to_rocket_weights,
        pack_nhwc_to_nc1hwc2, rocket_weight_storage_size,
    },
};

const DEVICE_PATH: &str = "/dev/accel/accel0";
const PAGE_BYTES: usize = 4096;
const SENTINEL: u8 = 0xa5;
const OUTPUT_ZERO_POINT: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Cube,
    RowMajorOut,
    RowMajorInOut,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Cube => "cube",
            Arm::RowMajorOut => "rm out",
            Arm::RowMajorInOut => "rm in+out",
        }
    }
}

fn hash(a: usize, b: usize, salt: usize) -> u32 {
    let mut x = (a as u32).wrapping_mul(0x9e37_79b1)
        ^ (b as u32).wrapping_mul(0x85eb_ca77)
        ^ (salt as u32).wrapping_mul(0xc2b2_ae3d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297a_2d39);
    x ^ (x >> 15)
}

fn input_at(m: usize, k: usize) -> i8 {
    hash(m, k, 1) as u8 as i8
}

fn weight_at(k: usize, n: usize) -> i8 {
    hash(k, n, 2) as u8 as i8
}

/// The requantization: the per-tensor ratio maps a typical accumulator
/// (`sqrt(K) * 74 * 74`) to about 40 codes; per channel, a factor in
/// `[0.25, 1)` on top.
fn ratio(k: usize) -> f64 {
    40.0 / ((k as f64).sqrt() * 74.0 * 74.0)
}

fn channel_factor(n: usize) -> f32 {
    0.25 + 0.75 * (hash(n, 0, 3) % 1000) as f32 / 1000.0
}

fn bias_at(k: usize, n: usize) -> i32 {
    let spread = ((k as f64).sqrt() * 74.0 * 74.0) as i64;
    ((hash(n, 0, 4) as i64 % (2 * spread + 1)) - spread) as i32
}

struct Case {
    m: usize,
    k: usize,
    n: usize,
    per_channel: bool,
}

impl Case {
    fn precision(&self) -> Precision {
        Precision::Int8(Quantization {
            input_zero_point: 0,
            output_zero_point: OUTPUT_ZERO_POINT,
            weight_zero_point: 0,
            input_scale: 1.0,
            weights_scale: 1.0,
            multiplier: Multiplier::from_ratio(ratio(self.k)),
            per_channel_shift: self.per_channel,
        })
    }

    fn label(&self) -> String {
        format!(
            "{}x{} -> {} {}",
            self.m,
            self.k,
            self.n,
            if self.per_channel {
                "per-channel"
            } else {
                "per-tensor"
            }
        )
    }

    /// The float reference: `clamp(round((acc + bias) * ratio * f_c) + zp)`.
    fn reference(&self) -> Vec<i8> {
        let (m, k, n) = (self.m, self.k, self.n);
        let mut out = vec![0i8; m * n];
        for row in 0..m {
            for col in 0..n {
                let acc: i64 = (0..k)
                    .map(|i| i64::from(input_at(row, i)) * i64::from(weight_at(i, col)))
                    .sum();
                let factor = if self.per_channel {
                    f64::from(channel_factor(col))
                } else {
                    1.0
                };
                let real = (acc + i64::from(bias_at(k, col))) as f64 * ratio(k) * factor;
                out[row * n + col] =
                    (real.round() as i64 + i64::from(OUTPUT_ZERO_POINT)).clamp(-128, 127) as i8;
            }
        }
        out
    }
}

struct Outcome {
    output: Vec<i8>,
    past: usize,
    tasks: usize,
    best_ms: f64,
}

fn surf_add_override() -> Option<u32> {
    std::env::var("ROCKET_PROBE_SURF_ADD")
        .ok()
        .map(|value| value.parse().expect("ROCKET_PROBE_SURF_ADD is a number"))
}

fn replace<R: RegisterMeta>(program: &mut [RegCmd], value: RegCmd) -> usize {
    let mut count = 0;
    for command in program.iter_mut() {
        if (command.0 >> 48) as u32 == R::DOMAIN && command.0 as u32 & 0xffff == R::OFFSET {
            *command = RegCmd(value.0);
            count += 1;
        }
    }
    count
}

fn run(case: &Case, arm: Arm, reps: usize) -> Outcome {
    let (m, k, n) = (case.m, case.k, case.n);
    let precision = case.precision();
    // The cube arm is planned exactly as the driver's conv arm plans BERT's
    // `1 x M` line today: width M, height 1, default padding.
    let cube_shape =
        Shape::try_with_precision(m as u32, 1, 1, k as u32, n as u32, precision).unwrap();
    let fc_shape = fc::Shape::from_pointwise_conv(cube_shape, [1, 1]).expect("pointwise");
    let row_major = fc::Plan::try_new_row_major_output(fc_shape);
    let (programs_plan, fc_plan) = match arm {
        Arm::Cube => (ConvPlan::new(cube_shape, [1, 1]), None),
        _ => {
            let plan = row_major.expect("row-major output supported");
            if arm == Arm::RowMajorInOut {
                assert!(plan.shape().supports_row_major_input());
            }
            (plan.conv_plan().clone(), Some(plan))
        }
    };

    let dense_input: Vec<u8> = (0..m)
        .flat_map(|row| (0..k).map(move |col| input_at(row, col) as u8))
        .collect();
    let dense_weights: Vec<u8> = (0..k)
        .flat_map(|row| (0..n).map(move |col| weight_at(row, col) as u8))
        .collect();
    let packed_len = nc1hwc2_storage_size(m, k).unwrap();
    let input_len = if arm == Arm::RowMajorInOut {
        m * k
    } else {
        packed_len
    };
    let mut input = vec![0u8; input_len];
    if arm == Arm::RowMajorInOut {
        input.copy_from_slice(&dense_input);
    } else {
        pack_nhwc_to_nc1hwc2(&dense_input, m, k, &mut input).unwrap();
    }
    let weight_len = rocket_weight_storage_size(1, 1, k, n, 1).unwrap();
    let mut packed_weights = vec![0; weight_len];
    pack_hwcf_to_rocket_weights(&dense_weights, 1, 1, k, n, 1, &mut packed_weights).unwrap();
    let bias: Vec<u8> = (0..n).flat_map(|c| bias_at(k, c).to_le_bytes()).collect();
    let scales: Vec<u8> = (0..n)
        .flat_map(|c| channel_factor(c).to_le_bytes())
        .collect();
    let bs_len = cube_shape.bs_buffer_bytes();
    let mut bs = vec![0u8; bs_len];
    pack_int8_bias_to_bs_per_channel(
        &bias,
        case.per_channel.then_some(scales.as_slice()),
        n,
        cube_shape.padded_out_channels() as usize,
        1.0,
        1.0,
        0,
        &mut bs,
    )
    .unwrap();
    let cube_len = cube_shape.output_scratch_bytes([1, 1]);
    // Twice the dense extent and at least the cube, sentinel-filled: a
    // row-major write past `[M, N]` shows up in the tail.
    let output_len = cube_len.max(2 * m * n);

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open NPU device");
    let fd = file.as_raw_fd();
    let page = |bytes: usize| bytes.max(1).next_multiple_of(PAGE_BYTES);
    unsafe {
        let buf_in = Buffer::new(fd, page(input_len), &file);
        ptr::copy_nonoverlapping(input.as_ptr(), buf_in.host_ptr, input_len);
        let buf_weights = Buffer::new(fd, page(weight_len), &file);
        ptr::copy_nonoverlapping(packed_weights.as_ptr(), buf_weights.host_ptr, weight_len);
        let buf_bias = Buffer::new(fd, page(bs_len), &file);
        ptr::copy_nonoverlapping(bs.as_ptr(), buf_bias.host_ptr, bs_len);
        let buf_out = Buffer::new(fd, page(output_len), &file);
        ptr::write_bytes(buf_out.host_ptr, SENTINEL, buf_out.size);

        let buffers = Buffers {
            input: buf_in.dma_address,
            weights: buf_weights.dma_address,
            bias: buf_bias.dma_address,
            output: buf_out.dma_address,
        };
        let mut programs = programs_plan.programs_with_buffers(buffers);
        if let Some(plan) = &fc_plan {
            for (tile, program) in programs.iter_mut().enumerate() {
                plan.place_row_major_output(program, tile, buffers.output);
                if arm == Arm::RowMajorInOut {
                    plan.place_row_major_input(program, tile, buffers.input);
                }
                if let Some(value) = surf_add_override() {
                    replace::<DpuSurfaceAdd>(
                        program,
                        Register::<DpuSurfaceAdd>::new()
                            .surf_add(Bits::new(value))
                            .build(),
                    );
                }
            }
        }
        let mut command_buffers = Vec::new();
        for program in &programs {
            let buffer = Buffer::new(fd, page(program.len() * mem::size_of::<u64>()), &file);
            let words = std::slice::from_raw_parts_mut(buffer.host_ptr as *mut u64, program.len());
            for (word, command) in words.iter_mut().zip(program) {
                *word = command.0;
            }
            fini_bo(fd, buffer.handle).ok();
            command_buffers.push((buffer, program.len() as u32));
        }
        for handle in [
            buf_in.handle,
            buf_weights.handle,
            buf_bias.handle,
            buf_out.handle,
        ] {
            fini_bo(fd, handle).ok();
        }
        let tasks: Vec<(u32, u32)> = command_buffers
            .iter()
            .map(|(buffer, count)| (buffer.dma_address, *count))
            .collect();
        let mut in_handles: Vec<u32> = command_buffers.iter().map(|(b, _)| b.handle).collect();
        in_handles.extend([buf_in.handle, buf_weights.handle, buf_bias.handle]);
        let out_handles = [buf_out.handle];
        let mut best = f64::MAX;
        for _ in 0..reps {
            let jobs = [JobDesc {
                tasks: &tasks,
                in_handles: &in_handles,
                out_handles: &out_handles,
            }];
            let started = Instant::now();
            submit_jobs(fd, &jobs).expect("SUBMIT failed");
            prep_bo(fd, buf_out.handle, 5_000_000_000).ok();
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
        }

        let raw = std::slice::from_raw_parts(buf_out.host_ptr, buf_out.size);
        let mut dense = vec![0u8; m * n];
        let past = if arm == Arm::Cube {
            let written = compact_atomic_output(raw, m, m, n, 16, &mut dense);
            assert_eq!(written, m * n, "cube compaction short");
            0
        } else {
            dense.copy_from_slice(&raw[..m * n]);
            raw[m * n..]
                .iter()
                .filter(|byte| **byte != SENTINEL)
                .count()
        };
        for (buffer, _) in &command_buffers {
            close_bo(fd, buffer.handle).ok();
        }
        for handle in [
            buf_in.handle,
            buf_weights.handle,
            buf_bias.handle,
            buf_out.handle,
        ] {
            close_bo(fd, handle).ok();
        }
        Outcome {
            output: dense.into_iter().map(|byte| byte as i8).collect(),
            past,
            tasks: tasks.len(),
            best_ms: best,
        }
    }
}

/// QDQ BERT's projections at 128 tokens -- Q/K/V/attention-out, FFN up, and
/// FFN down, whose `K` 3072 splits the cube lowering into three column
/// tiles -- at 384 tokens, and partial `M`s that leave a short last tile.
fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for per_channel in [true, false] {
        for (m, k, n) in [
            (128, 768, 768),
            (128, 768, 3072),
            (128, 3072, 768),
            (77, 768, 768),
            (77, 3072, 768),
            (197, 768, 3072),
            (384, 3072, 768),
            (1, 768, 768),
        ] {
            cases.push(Case {
                m,
                k,
                n,
                per_channel,
            });
        }
    }
    cases
}

fn settle() {
    std::thread::sleep(std::time::Duration::from_millis(300));
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn int8_row_major_matmul_matches_cube() {
    let mut failures = Vec::new();
    for case in cases() {
        let reference = case.reference();
        settle();
        let cube = run(&case, Arm::Cube, 3);
        let saturated = cube
            .output
            .iter()
            .filter(|&&value| value == -128 || value == 127)
            .count();
        let max_ref_diff = cube
            .output
            .iter()
            .zip(&reference)
            .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
            .max()
            .unwrap();
        let mut distinct = [false; 256];
        for &value in &cube.output {
            distinct[value as u8 as usize] = true;
        }
        println!(
            "{}: cube {} task(s) {:.3} ms, {} distinct codes, {} saturated of {}, max |cube - \
             float ref| {}",
            case.label(),
            cube.tasks,
            cube.best_ms,
            distinct.iter().filter(|seen| **seen).count(),
            saturated,
            cube.output.len(),
            max_ref_diff,
        );
        for arm in [Arm::RowMajorOut, Arm::RowMajorInOut] {
            settle();
            let outcome = run(&case, arm, 3);
            let mismatches = outcome
                .output
                .iter()
                .zip(&cube.output)
                .filter(|(a, b)| a != b)
                .count();
            let first = outcome
                .output
                .iter()
                .zip(&cube.output)
                .position(|(a, b)| a != b)
                .map(|index| {
                    format!(
                        ", first at ({}, {}) cube {} got {}",
                        index / case.n,
                        index % case.n,
                        cube.output[index],
                        outcome.output[index]
                    )
                })
                .unwrap_or_default();
            println!(
                "    {:9}: {} task(s) {:.3} ms, {} of {} differ from cube, {} bytes past [M, N]{}",
                arm.name(),
                outcome.tasks,
                outcome.best_ms,
                mismatches,
                outcome.output.len(),
                outcome.past,
                first,
            );
            if mismatches != 0 || outcome.past != 0 {
                failures.push(format!("{} {}", case.label(), arm.name()));
            }
        }
    }
    assert!(failures.is_empty(), "not byte-identical: {failures:?}");
}
