#![cfg(feature = "hardware-characterization")]

//! Hardware characterization for P14 lever 2b: can the DPU LUT run **inside
//! the requantized int8 convolution's own DPU pass**, and can it hold GELU
//! closely enough to replace QDQ BERT's CPU GELU table?
//!
//!   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
//!     cargo test -p iree-rocket-hal --target aarch64-unknown-linux-gnu --release \
//!       --features hardware-characterization \
//!       --test conv_requant_lut_gelu_hw --no-run
//!
//!   ./conv_requant_lut_gelu_hw-<hash> --ignored --nocapture --test-threads=1
//!
//! # Why this is a question at all
//!
//! Every LUT this crate runs is a standalone DPU task in flying mode
//! (`activation::build_lut_regcmd`): the vendor runtime never fuses a LUT into
//! a convolution's DPU pass (bpftrace of the vendor runtime, see
//! `activation.rs`). Lever 2b needs the opposite: the FFN-up projection's DPU
//! pass applies the bias, maps the accumulator into the LUT's fixed domain,
//! looks GELU up and requantizes, so the NPU writes GELU's int8 codes and FFN
//! down can read them in place. Nothing has ever run that register program.
//!
//! # Method
//!
//! A 1x1 convolution at `Cin` 1 with coefficient 1 makes the accumulator at
//! each of 256 pixels exactly that pixel's input byte, so one 16x16 job sweeps
//! every int8 code (the technique of `conv_requant_tie_rule_hw.rs`). The BS
//! plane is the production one (`pack_int8_bias_to_bs`, constant 0, unit
//! multiplier) carrying `bias = -zp_in`, so BS hands BN `code - zp_in`.
//!
//! The shipped `conv_2d_tile` program is then patched, register by register,
//! into the standalone LUT task's recipe:
//! - BN multiplies by `s_in * K`, landing `x = (code - zp_in) * s_in` at
//!   `x * K` in the LUT's fixed domain `[-16384, 16384]`;
//! - EW runs with only its LUT engaged; the LE/LO tables hold
//!   `round(GELU(x_fixed / K) / R * 32768)`, `R` the table's real ceiling;
//! - OUT_CVT multiplies the Q15 result by `R / (32768 * s_out)` and adds
//!   `zp_out`.
//!
//! With `s_in`, `zp_in`, `s_out`, `zp_out` set to one BERT layer's FFN-up
//! output and GELU output quantization, the oracle is **exactly** what the CPU
//! computes today (lever 2's table: dequantize the code, GELU in f32 with
//! `erff`, quantize half to even), so a pass means the NPU reproduces that
//! layer's GELU table code for code.
//!
//! **The probe validates itself first.** An identity table `f(x) = x` runs
//! through the same patched program; it must return `round(x / s_out)`, or the
//! gain bookkeeping is wrong and the GELU results mean nothing.

#[path = "support/conv2d_oracle.rs"]
mod conv2d_oracle;

use std::{fs::OpenOptions, mem, os::unix::io::AsRawFd, ptr};

use conv2d_oracle::{feature_offset, input_storage_bytes, output_offset, output_storage_bytes};

use iree_rocket_hal::rocket::{
    builders::{Bits, DOMAIN_DPU, RegCmd, Register, RegisterMeta, dpu::*},
    conv::{
        Buffers, Kernels, Multiplier, Precision, Quantization, Shape, Tile, conv_2d_tile,
        pack_int8_bias_to_bs, relocate,
    },
    device::{Buffer, JobDesc, close_bo, fini_bo, prep_bo, submit_jobs},
    registers::REG_DPU_LUT_ACCESS_DATA,
    tensor_layout::pack_hwcf_to_rocket_weights,
};

unsafe extern "C" {
    fn erf(x: f64) -> f64;
    fn erff(x: f32) -> f32;
}

const DEVICE_PATH: &str = "/dev/accel/accel0";
const PAGE_BYTES: usize = 4096;
const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;
const IN_CHANNELS: u32 = 1;
const OUT_CHANNELS: u32 = 16;
const KERNELS: Kernels = [1, 1];
/// The BS stage's gain with the production plane (`pack_int8_bias_to_bs`:
/// constant 0, multiplier `2^14`): 1. `BsEntry::default()`'s constant of 128
/// is added to every coefficient, which is where `Multiplier::for_unit_bs`'s
/// "gain of 128" comes from -- with coefficient 1 it is 129, measured here as
/// a 129/128 slope and a bias landing at 1/129 of its value.
const BS_GAIN: f64 = 1.0;

fn page_aligned_size(size: usize) -> usize {
    size.div_ceil(PAGE_BYTES) * PAGE_BYTES
}

/// One layer's quantization around the GELU, from `bert_qdq_128.onnx`
/// (FFN-up output `QuantizeLinear`, GELU output `QuantizeLinear`).
#[derive(Clone, Copy, Debug)]
struct Layer {
    name: &'static str,
    s_in: f64,
    zp_in: i32,
    s_out: f64,
    zp_out: i32,
}

const BERT: [Layer; 12] = [
    Layer {
        name: "layer.0",
        s_in: 0.1011846661567688,
        zp_in: 45,
        s_out: 0.03332006558775902,
        zp_out: -123,
    },
    Layer {
        name: "layer.1",
        s_in: 0.09951622039079666,
        zp_in: 72,
        s_out: 0.022093020379543304,
        zp_out: -120,
    },
    Layer {
        name: "layer.2",
        s_in: 0.1145765408873558,
        zp_in: 84,
        s_out: 0.01980004832148552,
        zp_out: -119,
    },
    Layer {
        name: "layer.3",
        s_in: 0.11944170296192169,
        zp_in: 70,
        s_out: 0.027469361200928688,
        zp_out: -122,
    },
    Layer {
        name: "layer.4",
        s_in: 0.09573585540056229,
        zp_in: 61,
        s_out: 0.02548176608979702,
        zp_out: -121,
    },
    Layer {
        name: "layer.5",
        s_in: 0.07598987966775894,
        zp_in: 75,
        s_out: 0.016073549166321754,
        zp_out: -117,
    },
    Layer {
        name: "layer.6",
        s_in: 0.06986573338508606,
        zp_in: 71,
        s_out: 0.016052085906267166,
        zp_out: -117,
    },
    Layer {
        name: "layer.7",
        s_in: 0.06546510756015778,
        zp_in: 75,
        s_out: 0.014042210765182972,
        zp_out: -116,
    },
    Layer {
        name: "layer.8",
        s_in: 0.08343479037284851,
        zp_in: 86,
        s_out: 0.014179647900164127,
        zp_out: -116,
    },
    Layer {
        name: "layer.9",
        s_in: 0.123768649995327,
        zp_in: 95,
        s_out: 0.01636764220893383,
        zp_out: -118,
    },
    Layer {
        name: "layer.10",
        s_in: 0.10896725952625275,
        zp_in: 96,
        s_out: 0.013974127359688282,
        zp_out: -116,
    },
    Layer {
        name: "layer.11",
        s_in: 0.055616796016693115,
        zp_in: -14,
        s_out: 0.03147624060511589,
        zp_out: -123,
    },
];

fn gelu_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + unsafe { erf(x / std::f64::consts::SQRT_2) })
}

/// The ONNX graph's GELU, one f32 op at a time: `Div`, `Erf`, `Add`, `Mul`,
/// `Mul` -- what lever 2's table evaluates.
fn gelu_onnx_f32(x: f32) -> f32 {
    let erf = unsafe { erff(x / std::f32::consts::SQRT_2) };
    (x * (erf + 1.0)) * 0.5
}

/// `QuantizeLinear`: round half to even, add the zero point, saturate.
fn quantize(y: f32, scale: f32, zero_point: i32) -> i32 {
    let q = (y / scale).round_ties_even() as i32 + zero_point;
    q.clamp(-128, 127)
}

/// A table's real-valued function and its fixed-domain constants.
struct Table {
    /// `x_fixed = x * k`; the table covers real `x` in `[-16384/k, 16384/k]`.
    k: f64,
    /// The real value Q15's `32768` stands for.
    ceiling: f64,
    f: Box<dyn Fn(f64) -> f64>,
}

impl Table {
    fn entries(&self, lo: bool) -> [u16; 513] {
        let mut out = [0u16; 513];
        for (i, slot) in out.iter_mut().enumerate() {
            let x_fixed = if lo {
                32.0 * i as f64
            } else {
                -16384.0 + 32.0 * i as f64
            };
            let y = (self.f)(x_fixed / self.k) / self.ceiling * 32768.0;
            *slot = (y.round().clamp(-32768.0, 32767.0) as i32) as i16 as u16;
        }
        out
    }
}

/// Normalized `(operand, shift)` with `operand` in `[16384, 32768)`, the form
/// `activation.rs`'s `lut_bn_mul`/`lut_out_cvt` use.
fn normalized(multiplier: f64) -> (u32, u32) {
    let e = multiplier.log2().floor() as i32;
    let shift = 14 - e;
    let operand = (multiplier * 2f64.powi(shift)).round() as u32;
    assert!((16384..=32768).contains(&operand) && (0..64).contains(&shift));
    (operand, shift as u32)
}

fn key<R: RegisterMeta>() -> (u32, u32) {
    (R::DOMAIN, R::OFFSET)
}

fn key_of(command: &RegCmd) -> (u32, u32) {
    ((command.0 >> 48) as u32, (command.0 & 0xffff) as u32)
}

fn value_of(command: &RegCmd) -> u32 {
    (command.0 >> 16) as u32
}

/// Replaces the one write of the register `command` addresses.
fn replace(commands: &mut [RegCmd], command: RegCmd) {
    let target = key_of(&command);
    let mut hits = commands.iter_mut().filter(|c| key_of(c) == target);
    let slot = hits.next().expect("register not in the program");
    assert!(hits.next().is_none(), "register written twice");
    *slot = command;
}

/// Emits the LUT block `activation::push_lut_tables_and_config` writes for a
/// standalone task, with our own entries and an optional LO overflow slope.
fn lut_block(table: &Table) -> Vec<RegCmd> {
    let mut block = Vec::new();
    for (id, lo) in [(0u32, false), (1u32, true)] {
        block.push(
            Register::<DpuLutAccessCfg>::new()
                .lut_access_type(Bits::new(1))
                .lut_table_id(Bits::new(id))
                .lut_addr(Bits::new(0))
                .build(),
        );
        for entry in table.entries(lo) {
            block.push(RegCmd::new(
                DOMAIN_DPU,
                REG_DPU_LUT_ACCESS_DATA,
                entry as i16 as i32 as u32,
            ));
        }
    }
    block.push(
        Register::<DpuLutCfg>::new()
            .lut_hybrid_priority(Bits::new(1))
            .lut_oflow_priority(Bits::new(1))
            .lut_lo_le_mux(Bits::new(2))
            .build(),
    );
    block.push(
        Register::<DpuLutInfo>::new()
            .lut_le_index_select(Bits::new(5))
            .lut_lo_index_select(Bits::new(5))
            .build(),
    );
    block.push(
        Register::<DpuLutLeStart>::new()
            .lut_le_start(Bits::new((-16384i32) as u32))
            .build(),
    );
    block.push(
        Register::<DpuLutLeEnd>::new()
            .lut_le_end(Bits::new(0))
            .build(),
    );
    block.push(
        Register::<DpuLutLoStart>::new()
            .lut_lo_start(Bits::new(0))
            .build(),
    );
    block.push(
        Register::<DpuLutLoEnd>::new()
            .lut_lo_end(Bits::new(16384))
            .build(),
    );
    block.push(Register::<DpuLutLeSlopeScale>::new().build());
    block.push(Register::<DpuLutLeSlopeShift>::new().build());
    block.push(Register::<DpuLutLoSlopeScale>::new().build());
    block.push(Register::<DpuLutLoSlopeShift>::new().build());
    block
}

/// Turns the shipped requantized-conv program into conv -> BS -> BN(map into
/// the LUT domain) -> EW(LUT) -> OUT_CVT(Q15 -> int8).
fn patch_in_lut(commands: &mut Vec<RegCmd>, layer: &Layer, table: &Table) -> (u32, u32, u32, u32) {
    let (bn_operand, bn_shift) = normalized(layer.s_in * table.k / BS_GAIN);
    let (cvt_operand, cvt_shift) = normalized(table.ceiling / (32768.0 * layer.s_out));

    // DATA_FORMAT keeps the conv's own fields and gains BN's negative-side shift.
    let format = commands
        .iter()
        .position(|c| key_of(c) == key::<DpuDataFormat>())
        .expect("DPU_DATA_FORMAT");
    let extra = value_of(
        &Register::<DpuDataFormat>::new()
            .bn_mul_shift_value_neg(Bits::new(bn_shift))
            .build(),
    );
    let (domain, offset) = key_of(&commands[format]);
    commands[format] = RegCmd::new(domain, offset, value_of(&commands[format]) | extra);

    replace(
        commands,
        Register::<DpuBnCfg>::new()
            .bn_relu_bypass(Bits::new(1))
            .bn_mul_bypass(Bits::new(0))
            .bn_alu_bypass(Bits::new(1))
            .bn_bypass(Bits::new(0))
            .build(),
    );
    replace(
        commands,
        Register::<DpuBnMulCfg>::new()
            .bn_mul_operand(Bits::new(bn_operand))
            .bn_mul_shift_value(Bits::new(bn_shift))
            .bn_mul_src(Bits::new(0))
            .bn_truncate_src(Bits::new(0))
            .build(),
    );
    replace(
        commands,
        Register::<DpuEwCfg>::new()
            .ew_relu_bypass(Bits::new(1))
            .ew_op_cvt_bypass(Bits::new(1))
            .ew_lut_bypass(Bits::new(0))
            .ew_op_bypass(Bits::new(1))
            .ew_bypass(Bits::new(0))
            .build(),
    );
    replace(
        commands,
        Register::<DpuOutCvtScale>::new()
            .out_cvt_scale(Bits::new(cvt_operand))
            .build(),
    );
    replace(
        commands,
        Register::<DpuOutCvtShift>::new()
            .out_cvt_shift(Bits::new(cvt_shift))
            .build(),
    );

    // Swap the conv's twelve zeroed LUT writes for the real block, in place.
    let lut_keys = [
        key::<DpuLutAccessCfg>(),
        key::<DpuLutAccessData>(),
        key::<DpuLutCfg>(),
        key::<DpuLutInfo>(),
        key::<DpuLutLeStart>(),
        key::<DpuLutLeEnd>(),
        key::<DpuLutLoStart>(),
        key::<DpuLutLoEnd>(),
        key::<DpuLutLeSlopeScale>(),
        key::<DpuLutLeSlopeShift>(),
        key::<DpuLutLoSlopeScale>(),
        key::<DpuLutLoSlopeShift>(),
    ];
    let first = commands
        .iter()
        .position(|c| key_of(c) == lut_keys[0])
        .expect("the conv program writes DPU_LUT_ACCESS_CFG");
    for (i, k) in lut_keys.iter().enumerate() {
        assert_eq!(
            key_of(&commands[first + i]),
            *k,
            "LUT writes are not contiguous"
        );
    }
    commands.splice(first..first + lut_keys.len(), lut_block(table));
    (bn_operand, bn_shift, cvt_operand, cvt_shift)
}

/// Runs one 16x16 job; pixel `p` holds input code `codes[p]`. Returns the int8
/// the hardware wrote at channel 0 for every pixel.
fn run(layer: &Layer, table: &Table, codes: &[i32]) -> Vec<i32> {
    run_with(layer, Some(table), codes)
}

/// `table: None` runs the shipped requantized program unpatched, its output
/// multiplier set to `s_in / s_out`.
fn run_with(layer: &Layer, table: Option<&Table>, codes: &[i32]) -> Vec<i32> {
    let precision = Precision::Int8(Quantization {
        input_zero_point: 0,
        output_zero_point: layer.zp_out,
        weight_zero_point: 0,
        input_scale: 1.0,
        weights_scale: 1.0,
        // Overwritten by `patch_in_lut` when a table is given.
        multiplier: Multiplier::from_ratio(layer.s_in / layer.s_out),
        per_channel_shift: false,
    });
    let shape = Shape::with_precision(WIDTH, HEIGHT, 1, IN_CHANNELS, OUT_CHANNELS, precision);
    let width = WIDTH as usize;
    let pixels = width * HEIGHT as usize;
    assert_eq!(codes.len(), pixels);

    let input_bytes = input_storage_bytes(shape);
    let output_bytes = output_storage_bytes(shape, KERNELS);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open RK3588 NPU device");
    let fd = file.as_raw_fd();

    unsafe {
        let buf_input = Buffer::new(fd, page_aligned_size(input_bytes), &file);
        ptr::write_bytes(buf_input.host_ptr, 0, buf_input.size);
        let input = std::slice::from_raw_parts_mut(buf_input.host_ptr, buf_input.size);
        for (pixel, &code) in codes.iter().enumerate() {
            input[feature_offset(shape, 0, pixel / width, pixel % width)] = code as i8 as u8;
        }

        let weight_bytes = shape.weight_bytes(KERNELS) as usize;
        let buf_weights = Buffer::new(fd, page_aligned_size(weight_bytes), &file);
        ptr::write_bytes(buf_weights.host_ptr, 0, buf_weights.size);
        pack_hwcf_to_rocket_weights(
            &vec![1u8; (IN_CHANNELS * OUT_CHANNELS) as usize],
            1,
            1,
            IN_CHANNELS as usize,
            OUT_CHANNELS as usize,
            1,
            std::slice::from_raw_parts_mut(buf_weights.host_ptr, weight_bytes),
        )
        .expect("failed to pack coefficients");

        let buf_bs = Buffer::new(fd, page_aligned_size(shape.bs_buffer_bytes()), &file);
        ptr::write_bytes(buf_bs.host_ptr, 0, buf_bs.size);
        // The production packer, as a QDQ projection's dispatch calls it:
        // scales 1, symmetric weights, the bias in accumulator units.
        let bias = vec![-layer.zp_in; OUT_CHANNELS as usize]
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect::<Vec<u8>>();
        pack_int8_bias_to_bs(
            &bias,
            OUT_CHANNELS as usize,
            shape.padded_out_channels() as usize,
            1.0,
            1.0,
            0,
            std::slice::from_raw_parts_mut(buf_bs.host_ptr, buf_bs.size),
        )
        .expect("failed to pack the bias");

        let buf_output = Buffer::new(fd, page_aligned_size(output_bytes), &file);
        ptr::write_bytes(buf_output.host_ptr, 0x5a, buf_output.size);

        let mut commands = conv_2d_tile(shape, KERNELS, &Tile::whole(shape, KERNELS));
        if let Some(table) = table {
            patch_in_lut(&mut commands, layer, table);
        }
        relocate(
            &mut commands,
            Buffers {
                input: buf_input.dma_address,
                weights: buf_weights.dma_address,
                bias: buf_bs.dma_address,
                output: buf_output.dma_address,
            },
        );

        let command_bytes = commands.len() * mem::size_of::<u64>();
        let buf_commands = Buffer::new(fd, page_aligned_size(command_bytes), &file);
        ptr::write_bytes(buf_commands.host_ptr, 0, buf_commands.size);
        let words =
            std::slice::from_raw_parts_mut(buf_commands.host_ptr as *mut u64, commands.len());
        for (destination, command) in words.iter_mut().zip(&commands) {
            *destination = command.0;
        }

        let handles = [
            buf_input.handle,
            buf_weights.handle,
            buf_bs.handle,
            buf_output.handle,
            buf_commands.handle,
        ];
        for handle in handles {
            fini_bo(fd, handle).expect("failed to sync BO for the NPU");
        }
        let tasks = [(buf_commands.dma_address, commands.len() as u32)];
        let in_handles = [
            buf_commands.handle,
            buf_input.handle,
            buf_weights.handle,
            buf_bs.handle,
        ];
        let out_handles = [buf_output.handle];
        submit_jobs(
            fd,
            &[JobDesc {
                tasks: &tasks,
                in_handles: &in_handles,
                out_handles: &out_handles,
            }],
        )
        .expect("SUBMIT failed");
        prep_bo(fd, buf_output.handle, 5_000_000_000).expect("job did not complete");

        let raw = std::slice::from_raw_parts(buf_output.host_ptr as *const i8, output_bytes);
        let observed = (0..pixels)
            .map(|p| i32::from(raw[output_offset(shape, KERNELS, 0, p / width, p % width)]))
            .collect();
        for handle in handles {
            let _ = close_bo(fd, handle);
        }
        observed
    }
}

/// The table whose real domain just covers what one layer can produce.
fn gelu_table(layer: &Layer) -> Table {
    let x_max = f64::from(127 - layer.zp_in) * layer.s_in;
    let y_max = f64::from(127 - layer.zp_out) * layer.s_out;
    let edge = x_max.max(y_max) * 1.02;
    Table {
        k: 16384.0 / edge,
        ceiling: edge * 1.001,
        f: Box::new(gelu_f64),
    }
}

struct Outcome {
    mismatches: usize,
    max_diff: i32,
    worst: Vec<(i32, f64, i32, i32)>,
}

fn compare(layer: &Layer, codes: &[i32], observed: &[i32], want: impl Fn(i32) -> i32) -> Outcome {
    let mut outcome = Outcome {
        mismatches: 0,
        max_diff: 0,
        worst: Vec::new(),
    };
    for (&code, &got) in codes.iter().zip(observed) {
        let expected = want(code);
        if got != expected {
            outcome.mismatches += 1;
            outcome.max_diff = outcome.max_diff.max((got - expected).abs());
            if outcome.worst.len() < 8 {
                let x = f64::from(code - layer.zp_in) * layer.s_in;
                outcome.worst.push((code, x, expected, got));
            }
        }
    }
    outcome
}

/// How close to an exact rounding boundary a continuous table's
/// disagreement may sit, in output codes. Measured: 0.0086 at worst.
const TIE_BAND: f64 = 0.01;

fn all_codes() -> Vec<i32> {
    (-128..128).collect()
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn identity_table_validates_the_gain_bookkeeping() {
    let codes = all_codes();
    let mut failed = 0;
    for layer in [BERT[0], BERT[9], BERT[11]] {
        let x_lo = f64::from(-128 - layer.zp_in) * layer.s_in;
        let x_hi = f64::from(127 - layer.zp_in) * layer.s_in;
        let edge = x_lo.abs().max(x_hi) * 1.02;
        let table = Table {
            k: 16384.0 / edge,
            ceiling: edge * 1.001,
            f: Box::new(|x| x),
        };
        let observed = run(&layer, &table, &codes);
        if std::env::var_os("ROCKET_LUT_DUMP").is_some() {
            for (code, got) in codes.iter().zip(&observed) {
                let x = f64::from(code - layer.zp_in) * layer.s_in;
                println!("dump {} {code} {x:.5} {got}", layer.name);
            }
        }
        let outcome = compare(&layer, &codes, &observed, |code| {
            let x = f64::from(code - layer.zp_in) * layer.s_in;
            quantize(x as f32, layer.s_out as f32, layer.zp_out)
        });
        println!(
            "identity {}: {} of 256 codes differ, max |diff| {}, first (code, x, want, got): {:?}",
            layer.name, outcome.mismatches, outcome.max_diff, outcome.worst
        );
        if outcome.max_diff > 1 {
            failed += 1;
        }
    }
    assert_eq!(
        failed, 0,
        "the identity table is more than one code off: the gain bookkeeping is wrong"
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn continuous_gelu_misses_only_near_ties() {
    let codes = all_codes();
    let mut total = 0;
    let mut max_diff = 0;
    let mut worst_distance = 0f64;
    for layer in BERT {
        let table = gelu_table(&layer);
        let observed = run(&layer, &table, &codes);
        // What lever 2's CPU table holds for this code.
        let cpu = compare(&layer, &codes, &observed, |code| cpu_table(&layer, code));
        // The same against an f64 GELU, to separate table error from f32 noise.
        let exact = compare(&layer, &codes, &observed, |code| {
            let x = f64::from(code - layer.zp_in) * layer.s_in;
            quantize(gelu_f64(x) as f32, layer.s_out as f32, layer.zp_out)
        });
        println!(
            "{:>8}: K {:.1} R {:.3} | vs CPU table {} of 256 differ (max {}) | vs f64 {} (max {}) | {:?}",
            layer.name,
            table.k,
            table.ceiling,
            cpu.mismatches,
            cpu.max_diff,
            exact.mismatches,
            exact.max_diff,
            cpu.worst
        );
        total += cpu.mismatches;
        max_diff = max_diff.max(cpu.max_diff);
        // Every disagreement has to be a near-tie: the table's own error is
        // what can move a code, so it must sit within `TIE_BAND` codes of a
        // rounding boundary of the exact GELU.
        for &(code, _, _, _) in &cpu.worst {
            let x = f64::from(code - layer.zp_in) * layer.s_in;
            let v = gelu_f64(x) / layer.s_out;
            let distance = ((v - v.floor()) - 0.5).abs();
            worst_distance = worst_distance.max(distance);
        }
    }
    println!(
        "\nall 12 layers: {total} of 3072 codes differ from the CPU table, max |diff| {max_diff}, \
         every one within {worst_distance:.4} codes of a rounding boundary"
    );
    assert!(
        max_diff <= 1,
        "a continuous GELU table is more than one code off"
    );
    assert!(
        worst_distance < TIE_BAND,
        "a disagreement is {worst_distance} codes from a rounding boundary: the table error is \
         larger than the measured < 0.01 LSB"
    );
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn unpatched_requant_applies_the_bias() {
    let codes = all_codes();
    for layer in [BERT[0], BERT[11]] {
        let observed = run_with(&layer, None, &codes);
        if std::env::var_os("ROCKET_LUT_DUMP").is_some() {
            for (code, got) in codes.iter().zip(&observed) {
                println!("dump {} {code} {got}", layer.name);
            }
        }
        let outcome = compare(&layer, &codes, &observed, |code| {
            let x = f64::from(code - layer.zp_in) * layer.s_in;
            quantize(x as f32, layer.s_out as f32, layer.zp_out)
        });
        println!(
            "unpatched {}: {} of 256 codes differ, max |diff| {}, first (code, x, want, got): {:?}",
            layer.name, outcome.mismatches, outcome.max_diff, outcome.worst
        );
    }
}

/// What lever 2's CPU table holds for `code` of `layer`.
fn cpu_table(layer: &Layer, code: i32) -> i32 {
    let x = (code - layer.zp_in) as f32 * layer.s_in as f32;
    quantize(gelu_onnx_f32(x), layer.s_out as f32, layer.zp_out)
}

/// A table whose nodes sit exactly on the input codes.
///
/// `K = 32 / s_in` puts code `zp_in + j` at fixed-domain `32 * j`, which is
/// table node `j` with a zero interpolation fraction, and `R = 256 * s_out`
/// makes OUT_CVT a multiply by exactly `1/128` (operand `2^14`, shift 21). Each
/// node then stores `128 * (cpu_table(code) - zp_out)`, so the hardware has
/// nothing left to round: the gate is atol = rtol = 0.
///
/// Nodes past the int8 range hold the end codes' values, which is
/// `QuantizeLinear`'s saturation; the fixed domain is never left, because
/// `|code - zp_in| <= 255` and `255 * 32 < 16384`.
fn node_table(layer: Layer) -> Table {
    Table {
        k: 32.0 / layer.s_in,
        ceiling: 256.0 * layer.s_out,
        f: Box::new(move |x| {
            let code = ((x / layer.s_in).round() as i32 + layer.zp_in).clamp(-128, 127);
            f64::from(cpu_table(&layer, code) - layer.zp_out) * layer.s_out
        }),
    }
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn node_aligned_gelu_is_bit_exact() {
    let codes = all_codes();
    let mut total = 0;
    for layer in BERT {
        let table = node_table(layer);
        let observed = run(&layer, &table, &codes);
        let outcome = compare(&layer, &codes, &observed, |code| cpu_table(&layer, code));
        println!(
            "{:>8}: K {:.1} | {} of 256 differ from the CPU table (max {}) | {:?}",
            layer.name, table.k, outcome.mismatches, outcome.max_diff, outcome.worst
        );
        total += outcome.mismatches;
    }
    println!("\nall 12 layers, node-aligned: {total} of 3072 codes differ from the CPU table");
    assert_eq!(total, 0, "a node-aligned table is not bit-exact");
}
