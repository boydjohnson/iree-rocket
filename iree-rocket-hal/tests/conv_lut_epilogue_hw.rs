//! P14 lever 2b on the production builder: `Activation::Lut`, GELU in a
//! requantized int8 convolution's own DPU pass, as `conv_2d_tile` emits it.
//!
//! `conv_requant_lut_gelu_hw.rs` proved the register recipe by patching the
//! shipped program by hand. This runs the same recipe as the builder emits
//! it, with the table, domain and multipliers `rocket_core::conv::
//! LutEpilogue::try_program` derives:
//!
//! - `every_code_matches_the_cpu_gelu_table`: the probe's sweep (a 1x1 at
//!   `Cin` 1 and coefficient 1, so 256 pixels are every int8 code) with BERT's
//!   12 FFN-up / GELU quantizations, against lever 2's CPU table;
//! - `row_major_gelu_matmul_matches_reference`: QDQ BERT's FFN-up shape on the
//!   row-major `M x 1` path lever 3 ships, with the per-channel multiplier and
//!   shift lanes, in the three arms of `int8_row_major_matmul_hw.rs`
//!   (byte-identical to each other) and against an f64 reference;
//! - `lut_table_survives_between_tasks`: the same jobs with the table data
//!   stripped from every task but the first.
//!
//!   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
//!     cargo test -p iree-rocket-hal --target aarch64-unknown-linux-gnu --release \
//!       --features hardware-characterization --test conv_lut_epilogue_hw --no-run
//!
//!   ./conv_lut_epilogue_hw-<hash> --ignored --nocapture --test-threads=1

#![cfg(feature = "hardware-characterization")]

#[path = "support/conv2d_oracle.rs"]
mod conv2d_oracle;

use std::{fs::OpenOptions, mem, os::unix::io::AsRawFd, ptr, time::Instant};

use conv2d_oracle::{feature_offset, input_storage_bytes, output_offset, output_storage_bytes};

use iree_rocket_hal::rocket::{
    builders::{DOMAIN_DPU, RegCmd},
    conv::{
        Activation, Buffers, ConvPlan, Kernels, LutEpilogue, LutFunction, Multiplier, Precision,
        Quantization, Shape, Tile, conv_2d_tile, pack_int8_bias_to_bs,
        pack_int8_bias_to_bs_per_channel, relocate,
    },
    device::{Buffer, JobDesc, close_bo, fini_bo, prep_bo, submit_jobs},
    fc,
    registers::{REG_DPU_LUT_ACCESS_CFG, REG_DPU_LUT_ACCESS_DATA},
    tensor_layout::{
        compact_atomic_output, nc1hwc2_storage_size, pack_hwcf_to_rocket_weights,
        pack_nhwc_to_nc1hwc2, rocket_weight_storage_size,
    },
};

unsafe extern "C" {
    fn erf(x: f64) -> f64;
    fn erff(x: f32) -> f32;
}

const DEVICE_PATH: &str = "/dev/accel/accel0";
const PAGE_BYTES: usize = 4096;
const SENTINEL: u8 = 0xa5;

fn page(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(PAGE_BYTES)
}

fn gelu_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + unsafe { erf(x / std::f64::consts::SQRT_2) })
}

/// The ONNX graph's GELU, one f32 op at a time (lever 2's CPU table).
fn gelu_onnx_f32(x: f32) -> f32 {
    let erf = unsafe { erff(x / std::f32::consts::SQRT_2) };
    (x * (erf + 1.0)) * 0.5
}

/// `QuantizeLinear`: round half to even, add the zero point, saturate.
fn quantize(y: f64, scale: f64, zero_point: i32) -> i32 {
    ((y / scale).round_ties_even() as i32 + zero_point).clamp(-128, 127)
}

/// One BERT layer's FFN-up output and GELU output quantization
/// (`bert_qdq_128.onnx`), the pairs `conv_requant_lut_gelu_hw.rs` uses.
#[derive(Clone, Copy, Debug)]
struct Layer {
    s_in: f64,
    zp_in: i32,
    s_out: f64,
    zp_out: i32,
}

const BERT: [Layer; 12] = [
    Layer {
        s_in: 0.1011846661567688,
        zp_in: 45,
        s_out: 0.03332006558775902,
        zp_out: -123,
    },
    Layer {
        s_in: 0.09951622039079666,
        zp_in: 72,
        s_out: 0.022093020379543304,
        zp_out: -120,
    },
    Layer {
        s_in: 0.1145765408873558,
        zp_in: 84,
        s_out: 0.01980004832148552,
        zp_out: -119,
    },
    Layer {
        s_in: 0.11944170296192169,
        zp_in: 70,
        s_out: 0.027469361200928688,
        zp_out: -122,
    },
    Layer {
        s_in: 0.09573585540056229,
        zp_in: 61,
        s_out: 0.02548176608979702,
        zp_out: -121,
    },
    Layer {
        s_in: 0.07598987966775894,
        zp_in: 75,
        s_out: 0.016073549166321754,
        zp_out: -117,
    },
    Layer {
        s_in: 0.06986573338508606,
        zp_in: 71,
        s_out: 0.016052085906267166,
        zp_out: -117,
    },
    Layer {
        s_in: 0.06546510756015778,
        zp_in: 75,
        s_out: 0.014042210765182972,
        zp_out: -116,
    },
    Layer {
        s_in: 0.08343479037284851,
        zp_in: 86,
        s_out: 0.014179647900164127,
        zp_out: -116,
    },
    Layer {
        s_in: 0.123768649995327,
        zp_in: 95,
        s_out: 0.01636764220893383,
        zp_out: -118,
    },
    Layer {
        s_in: 0.10896725952625275,
        zp_in: 96,
        s_out: 0.013974127359688282,
        zp_out: -116,
    },
    Layer {
        s_in: 0.055616796016693115,
        zp_in: -14,
        s_out: 0.03147624060511589,
        zp_out: -123,
    },
];

/// What lever 2's CPU table holds for `code` of `layer`.
fn cpu_table(layer: &Layer, code: i32) -> i32 {
    let x = (code - layer.zp_in) as f32 * layer.s_in as f32;
    let y = gelu_onnx_f32(x);
    ((y / layer.s_out as f32).round_ties_even() as i32 + layer.zp_out).clamp(-128, 127)
}

fn lut(input_scale: f64, output_scale: f64) -> Activation {
    Activation::Lut(
        LutEpilogue::try_new(LutFunction::Gelu, input_scale as f32, output_scale as f32)
            .expect("valid LUT epilogue"),
    )
}

fn requant(output_zero_point: i32, per_channel_shift: bool) -> Precision {
    Precision::Int8(Quantization {
        input_zero_point: 0,
        output_zero_point,
        weight_zero_point: 0,
        input_scale: 1.0,
        weights_scale: 1.0,
        // A LUT epilogue programs its own output conversion; this one is
        // never reached.
        multiplier: Multiplier::from_ratio(1.0),
        per_channel_shift,
    })
}

/// Writes `program` into a fresh command BO.
unsafe fn command_buffer(fd: i32, file: &std::fs::File, program: &[RegCmd]) -> (Buffer, u32) {
    unsafe {
        let buffer = Buffer::new(fd, page(program.len() * mem::size_of::<u64>()), file);
        let words = std::slice::from_raw_parts_mut(buffer.host_ptr as *mut u64, program.len());
        for (word, command) in words.iter_mut().zip(program) {
            *word = command.0;
        }
        fini_bo(fd, buffer.handle).expect("sync command BO");
        (buffer, program.len() as u32)
    }
}

// ---------------------------------------------------------------------------
// Every int8 code through one layer's GELU.

const SWEEP_WIDTH: u32 = 16;
const SWEEP_HEIGHT: u32 = 16;
const SWEEP_OUT_CHANNELS: u32 = 16;
const SWEEP_KERNELS: Kernels = [1, 1];

/// Runs one 16x16 job; pixel `p` holds input code `p - 128`. The BS plane
/// is the production one with bias `-zp_in`, so BS hands BN `code - zp_in`
/// and the LUT epilogue's input scale is the layer's `s_in`.
fn sweep(layer: &Layer) -> Vec<i32> {
    let shape = Shape::with_precision(
        SWEEP_WIDTH,
        SWEEP_HEIGHT,
        1,
        1,
        SWEEP_OUT_CHANNELS,
        requant(layer.zp_out, false),
    )
    .with_activation(lut(layer.s_in, layer.s_out));
    let width = SWEEP_WIDTH as usize;
    let pixels = width * SWEEP_HEIGHT as usize;
    let input_bytes = input_storage_bytes(shape);
    let output_bytes = output_storage_bytes(shape, SWEEP_KERNELS);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let fd = file.as_raw_fd();
    unsafe {
        let buf_input = Buffer::new(fd, page(input_bytes), &file);
        ptr::write_bytes(buf_input.host_ptr, 0, buf_input.size);
        let input = std::slice::from_raw_parts_mut(buf_input.host_ptr, buf_input.size);
        for pixel in 0..pixels {
            input[feature_offset(shape, 0, pixel / width, pixel % width)] =
                (pixel as i32 - 128) as i8 as u8;
        }
        let weight_bytes = shape.weight_bytes(SWEEP_KERNELS) as usize;
        let buf_weights = Buffer::new(fd, page(weight_bytes), &file);
        ptr::write_bytes(buf_weights.host_ptr, 0, buf_weights.size);
        pack_hwcf_to_rocket_weights(
            &vec![1u8; SWEEP_OUT_CHANNELS as usize],
            1,
            1,
            1,
            SWEEP_OUT_CHANNELS as usize,
            1,
            std::slice::from_raw_parts_mut(buf_weights.host_ptr, weight_bytes),
        )
        .expect("pack coefficients");
        let buf_bs = Buffer::new(fd, page(shape.bs_buffer_bytes()), &file);
        ptr::write_bytes(buf_bs.host_ptr, 0, buf_bs.size);
        let bias: Vec<u8> = (0..SWEEP_OUT_CHANNELS)
            .flat_map(|_| (-layer.zp_in).to_le_bytes())
            .collect();
        pack_int8_bias_to_bs(
            &bias,
            SWEEP_OUT_CHANNELS as usize,
            shape.padded_out_channels() as usize,
            1.0,
            1.0,
            0,
            std::slice::from_raw_parts_mut(buf_bs.host_ptr, buf_bs.size),
        )
        .expect("pack bias");
        let buf_output = Buffer::new(fd, page(output_bytes), &file);
        ptr::write_bytes(buf_output.host_ptr, 0x5a, buf_output.size);

        let mut commands = conv_2d_tile(shape, SWEEP_KERNELS, &Tile::whole(shape, SWEEP_KERNELS));
        relocate(
            &mut commands,
            Buffers {
                input: buf_input.dma_address,
                weights: buf_weights.dma_address,
                bias: buf_bs.dma_address,
                output: buf_output.dma_address,
            },
        );
        let (buf_commands, count) = command_buffer(fd, &file, &commands);
        let handles = [
            buf_input.handle,
            buf_weights.handle,
            buf_bs.handle,
            buf_output.handle,
        ];
        for handle in handles {
            fini_bo(fd, handle).expect("sync BO");
        }
        let tasks = [(buf_commands.dma_address, count)];
        let in_handles = [
            buf_commands.handle,
            buf_input.handle,
            buf_weights.handle,
            buf_bs.handle,
        ];
        submit_jobs(
            fd,
            &[JobDesc {
                tasks: &tasks,
                in_handles: &in_handles,
                out_handles: &[buf_output.handle],
            }],
        )
        .expect("SUBMIT failed");
        prep_bo(fd, buf_output.handle, 5_000_000_000).expect("job did not complete");
        let raw = std::slice::from_raw_parts(buf_output.host_ptr as *const i8, output_bytes);
        let observed = (0..pixels)
            .map(|p| i32::from(raw[output_offset(shape, SWEEP_KERNELS, 0, p / width, p % width)]))
            .collect();
        for handle in handles.into_iter().chain([buf_commands.handle]) {
            let _ = close_bo(fd, handle);
        }
        observed
    }
}

/// How close to an exact rounding boundary a disagreement with the CPU table
/// may sit, in output codes: the table's own error (measured < 0.01).
const TIE_BAND: f64 = 0.01;

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn every_code_matches_the_cpu_gelu_table() {
    let mut total = 0;
    let mut max_diff = 0;
    let mut worst_distance = 0f64;
    for (index, layer) in BERT.iter().enumerate() {
        let observed = sweep(layer);
        let mut mismatches = Vec::new();
        for (pixel, &got) in observed.iter().enumerate() {
            let code = pixel as i32 - 128;
            let want = cpu_table(layer, code);
            if got != want {
                let x = f64::from(code - layer.zp_in) * layer.s_in;
                let v = gelu_f64(x) / layer.s_out;
                let distance = ((v - v.floor()) - 0.5).abs();
                worst_distance = worst_distance.max(distance);
                max_diff = max_diff.max((got - want).abs());
                mismatches.push((code, want, got, distance));
            }
        }
        println!(
            "layer.{index:<2}: {} of 256 differ from the CPU table {:?}",
            mismatches.len(),
            mismatches
        );
        total += mismatches.len();
    }
    println!(
        "\nall 12 layers: {total} of 3072 codes differ, max |diff| {max_diff}, every one within \
         {worst_distance:.4} codes of a rounding boundary"
    );
    assert!(max_diff <= 1, "a code is more than one off the CPU table");
    assert!(
        worst_distance < TIE_BAND,
        "a disagreement sits {worst_distance} codes from a rounding boundary"
    );
}

// ---------------------------------------------------------------------------
// QDQ BERT's FFN up on the row-major `M x 1` path.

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

fn channel_factor(n: usize) -> f32 {
    0.25 + 0.75 * (hash(n, 0, 3) % 1000) as f32 / 1000.0
}

fn bias_at(k: usize, n: usize) -> i32 {
    let spread = ((k as f64).sqrt() * 74.0 * 74.0) as i64;
    ((hash(n, 0, 4) as i64 % (2 * spread + 1)) - spread) as i32
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Cube,
    RowMajorOut,
    RowMajorInOut,
}

#[derive(Clone, Copy)]
struct Case {
    m: usize,
    k: usize,
    n: usize,
    per_channel: bool,
    /// Layer 0's output quantization.
    s_out: f64,
    zp_out: i32,
}

impl Case {
    /// The real value of one BS unit: a typical accumulator
    /// (`sqrt(K) * 74 * 74`) lands at `x` of about 2.5, so the outputs sweep
    /// GELU's curved part and its positive tail.
    fn unit(&self) -> f64 {
        2.5 / ((self.k as f64).sqrt() * 74.0 * 74.0)
    }

    fn shape(&self) -> Shape {
        Shape::try_with_precision(
            self.m as u32,
            1,
            1,
            self.k as u32,
            self.n as u32,
            requant(self.zp_out, self.per_channel),
        )
        .unwrap()
        .with_activation(lut(self.unit(), self.s_out))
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

    /// `round(GELU((acc + bias) * f_c * unit) / s_out) + zp`, in f64.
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
                let x = (acc + i64::from(bias_at(k, col))) as f64 * factor * self.unit();
                out[row * n + col] = quantize(gelu_f64(x), self.s_out, self.zp_out) as i8;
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

/// Drops the two banks' data writes (and their access-configuration words)
/// from a program, keeping the LUT configuration around them.
fn strip_lut_tables(program: &mut Vec<RegCmd>) -> usize {
    let before = program.len();
    program.retain(|command| {
        let domain = (command.0 >> 48) as u32;
        let offset = (command.0 & 0xffff) as u32;
        !(domain == DOMAIN_DPU
            && (offset == REG_DPU_LUT_ACCESS_DATA || offset == REG_DPU_LUT_ACCESS_CFG))
    });
    before - program.len()
}

fn run(case: &Case, arm: Arm, tables_in_first_task_only: bool, reps: usize) -> Outcome {
    let (m, k, n) = (case.m, case.k, case.n);
    let cube_shape = case.shape();
    let fc_shape = fc::Shape::from_pointwise_conv(cube_shape, [1, 1]).expect("pointwise");
    let (programs_plan, fc_plan) = match arm {
        Arm::Cube => (ConvPlan::new(cube_shape, [1, 1]), None),
        _ => {
            let plan = fc::Plan::try_new_row_major_output(fc_shape).expect("row-major output");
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
    let output_len = cube_len.max(2 * m * n);

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open NPU device");
    let fd = file.as_raw_fd();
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
            }
        }
        if tables_in_first_task_only {
            for program in programs.iter_mut().skip(1) {
                assert_eq!(strip_lut_tables(program), 2 + 2 * 513);
            }
        }
        let command_buffers: Vec<(Buffer, u32)> = programs
            .iter()
            .map(|program| command_buffer(fd, &file, program))
            .collect();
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

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for per_channel in [true, false] {
        for (m, k, n) in [
            (128, 768, 3072),
            (77, 768, 3072),
            (384, 768, 3072),
            (1, 768, 768),
        ] {
            cases.push(Case {
                m,
                k,
                n,
                per_channel,
                s_out: BERT[0].s_out,
                zp_out: BERT[0].zp_out,
            });
        }
    }
    cases
}

fn settle() {
    std::thread::sleep(std::time::Duration::from_millis(300));
}

fn differ(a: &[i8], b: &[i8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn max_diff(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (i32::from(*x) - i32::from(*y)).abs())
        .max()
        .unwrap_or(0)
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn row_major_gelu_matmul_matches_reference() {
    let mut failures = Vec::new();
    for case in cases() {
        let reference = case.reference();
        settle();
        let cube = run(&case, Arm::Cube, false, 3);
        let mut distinct = [false; 256];
        for &value in &cube.output {
            distinct[value as u8 as usize] = true;
        }
        let off = differ(&cube.output, &reference);
        let worst = max_diff(&cube.output, &reference);
        println!(
            "{}: cube {} task(s) {:.3} ms, {} distinct codes, {} of {} differ from the f64 \
             reference (max {})",
            case.label(),
            cube.tasks,
            cube.best_ms,
            distinct.iter().filter(|seen| **seen).count(),
            off,
            cube.output.len(),
            worst,
        );
        // The BS stage rounds `z` to an integer and the table interpolates,
        // so a code may move where the exact GELU sits near a tie -- by one.
        if worst > 1 || off * 100 > cube.output.len() {
            failures.push(format!("{} cube vs reference", case.label()));
        }
        for arm in [Arm::RowMajorOut, Arm::RowMajorInOut] {
            settle();
            let outcome = run(&case, arm, false, 3);
            let mismatches = differ(&outcome.output, &cube.output);
            println!(
                "    {:?}: {} task(s) {:.3} ms, {} differ from cube, {} bytes past [M, N]",
                arm, outcome.tasks, outcome.best_ms, mismatches, outcome.past
            );
            if mismatches != 0 || outcome.past != 0 {
                failures.push(format!("{} {:?}", case.label(), arm));
            }
        }
    }
    assert!(failures.is_empty(), "failed: {failures:?}");
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn lut_table_survives_between_tasks() {
    for case in cases().into_iter().filter(|case| case.per_channel) {
        settle();
        let full = run(&case, Arm::RowMajorInOut, false, 5);
        settle();
        let first_only = run(&case, Arm::RowMajorInOut, true, 5);
        let mismatches = differ(&full.output, &first_only.output);
        println!(
            "{}: {} task(s); tables in every task {:.3} ms, in the first only {:.3} ms; {} of {} \
             differ (max {})",
            case.label(),
            full.tasks,
            full.best_ms,
            first_only.best_ms,
            mismatches,
            full.output.len(),
            max_diff(&full.output, &first_only.output),
        );
    }
}
