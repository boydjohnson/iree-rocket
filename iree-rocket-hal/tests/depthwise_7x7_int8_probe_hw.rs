//! A 7x7 int8 depthwise convolution at ConvNeXt's four stage shapes on the
//! NPU, bit-exact against an integer reference: the int8 twin of
//! `depthwise_7x7_probe_hw` (fp16).
//!
//! At `--data-type int8` ConvNeXt-T's 18 depthwise 7x7 convolutions stay on
//! the CPU because admission (`rocket_core::admission::conv_ceilings`) has
//! characterized int8 depthwise only at kernels 1 and 3. fp16 admits 7x7 at
//! stride 1 on the strength of the fp16 probe; this is the same measurement
//! for the two int8 forms the compiler emits:
//!
//!   * `Int8Accumulator`: i8 x i8 into i32, written in the depthwise path's
//!     doubled 256-byte output atoms through the driver's staged programs
//!     (each tile its own scratch range), requantized on the host;
//!   * `Int8Requant` (`Precision::Int8`): the DPU's BS and out-convert stages
//!     requantize to i8 on the device, with a nonzero per-channel bias.
//!
//! Each runs the planner's own tiling (`ConvPlan::try_new`) and packing
//! (`WeightPlan::for_conv`) on the pre-padded input (the model's pad 3 folds
//! into the input as zeros), so what passes here is what the compiled module
//! would submit.
//!
//!     ROCKET_RUN_WEDGING_PROBES=1 \
//!       ./depthwise_7x7_int8_probe_hw-<hash> --ignored --nocapture --test-threads=1
//!
//! The accumulator test only runs with `ROCKET_RUN_WEDGING_PROBES=1`; without
//! it, it prints why and passes. It is a known hardware fault, not a
//! regression check: on 2026-12-18 a nightly board run of it wedged the NPU
//! (an rk_iommu stall storm) and every hardware test after it failed until a
//! reboot. A plain `--ignored` loop over the nightly's test binaries must not
//! be able to do that. The requant test needs no opt-in.
//!
//! `ROCKET_DW_STAGE=stage1..4` runs one stage per process and
//! `ROCKET_DW_KERNEL=3|5` another kernel; run `conv_depthwise_requant_hw` as
//! a canary after each (a bad int8 job can leave the NPU wedged until a
//! reboot, which the first unguarded run of this probe did).
//!
//! **Measured 2026-12-01** (orangepi, one stage per process, canary clean
//! after every case):
//!
//!   * requant, 7x7: bit-exact at all four stages (5x5 too).
//!   * accumulator, 3x3: bit-exact at all four stages (the control).
//!   * accumulator, 5x5 and 7x7: **fails at every stage** -- the job ends
//!     early and most of the output is never written (7x7 stage 4: 1024 of
//!     37632 written; 5x5 stage 2: channels 0-127 of 192). Same inputs,
//!     weights and CNA program as the exact requant case; at a fixed output
//!     size the k3 and k7 accumulator DPU programs are identical, so the
//!     fault is the accumulator output mode combined with the larger
//!     kernel's CNA/CBUF configuration.
//!
//! **Narrowed 2026-12-01** with the debugging knobs below, one case per
//! process, canary clean after every one:
//!
//!   * At 7x7 each task writes exactly its first **16 output pixels**, all
//!     correct, and nothing after, at every width (out 5x5 to 56x56), channel
//!     count (16 to 768) and CBUF split (1/11, 2/10, 6/6, 4/8). Out 4x4 (16
//!     pixels) is exact. Two tasks write 2 x 16. At 5x5 the cut lands on
//!     channel-surface boundaries instead (one of 12 surfaces at 13x13x768,
//!     two of three at 34x34x192).
//!   * The trigger is the DPU's **output width**, not its integer writer:
//!     int16, fp16 and fp32 output (`DATA_FORMAT` out_precision 1, 2, 5) stop
//!     at 16 pixels too, and fp32's first value is the exact 416.0. Only int8
//!     output (the requant form) delivers the whole plane.
//!   * Not moved by: `CONV_CON2` feature grains (0x80 corrupts, 0x100 to 0x340
//!     no change), `DPU_SURFACE_ADD` (moves where the 4 KB lands, not how
//!     much), `size_e` 3 or 7, `mc_surf_out`, `DATA_FORMAT` bits 5-7, the BS /
//!     BS_OW / BRDMA bypasses (BS live with BRDMA still 16 pixels),
//!     `CORE_MISC_CFG.qd_en`, a 100 ms settle before the readback, one submit
//!     instead of five, or `journalctl -k` (no fault is raised).
//!
//! So int8 depthwise above 3x3 has only written its whole plane as int8;
//! no setting tried here gets an int32 accumulator out of it (the vendor
//! stack has no capture of one to diff against). ConvNeXt's convs run
//! in the requantized form instead: `Int8Requant` 7x7 stride 1 is admitted
//! on this probe's requant result.
//!
//! Debugging knobs: `ROCKET_DW_SHAPE=side,channels` (one custom shape),
//! `ROCKET_DW_BANKS=data,weight` (force the CBUF split), `ROCKET_DW_POKE=
//! 0xOFFSET=0xVALUE,...` (overwrite register writes), `ROCKET_DW_SETTLE_MS`,
//! `ROCKET_DW_REPS`, `ROCKET_DW_VERBOSE` (print the plan's banks and tiles),
//! `ROCKET_DW_PAD`/`ROCKET_DW_ZP` (the CNA pads, filling with a zero point).

use std::{fs::OpenOptions, mem, os::unix::io::AsRawFd, ptr, time::Instant};

use iree_rocket_hal::rocket::{
    builders::RegCmd,
    conv::{
        BsEntry, Buffers, ConvPlan, Multiplier, Precision, Quantization, Shape,
        pack_int8_bias_to_bs, write_bs_buffer,
    },
    debug::decode,
    device::{Buffer, JobDesc, close_bo, fini_bo, prep_bo, submit_jobs},
    tensor_layout::pack_nhwc_to_nc1hwc2,
    weights::WeightPlan,
};

const DEVICE_PATH: &str = "/dev/accel/accel0";
const PAGE_BYTES: usize = 4096;
const SENTINEL: u8 = 0xa5;

/// Opt-in for hardware tests that are known to leave the NPU wedged until a
/// reboot. `--ignored` alone runs every other hardware test.
const WEDGING_PROBES_ENV: &str = "ROCKET_RUN_WEDGING_PROBES";

/// ConvNeXt-T's depthwise stages: the padded input side (56+6, 28+6, 14+6,
/// 7+6) and the channel count.
const STAGES: [(&str, usize, usize); 4] = [
    ("stage1", 62, 96),
    ("stage2", 34, 192),
    ("stage3", 20, 384),
    ("stage4", 13, 768),
];

/// Accumulators of this input and filter span about +-6000 at 49 taps; this
/// ratio spreads them across most of the signed byte without clamping
/// everywhere.
const RATIO: f64 = 1.0 / 40.0;
const OUTPUT_ZERO_POINT: i32 = -6;

fn page(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(PAGE_BYTES)
}

fn input_at(y: usize, x: usize, c: usize) -> i8 {
    (((y * 31 + x * 13 + c * 7) % 61) as i32 - 30) as i8
}

/// Distinct per (tap, channel), so neither a tap nor a channel permutation
/// can hide.
fn weight_at(ky: usize, kx: usize, c: usize) -> i8 {
    (((ky * 7 + kx) * 5 + c * 3) % 11) as i8 - 5
}

fn bias_at(c: usize) -> i32 {
    (c as i32 % 17) * 37 - 300
}

/// The device's requantization (`conv_depthwise_requant_hw`'s oracle).
fn device_requantize(accumulator: i64, multiplier: &Multiplier) -> i8 {
    let scaled = accumulator * i64::from(multiplier.scale);
    let rounding = 1i64 << (multiplier.shift - 1);
    let shifted = (scaled + rounding) >> multiplier.shift;
    (shifted + i64::from(OUTPUT_ZERO_POINT)).clamp(-128, 127) as i8
}

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Accumulator,
    Requant,
}

struct Outcome {
    tasks: usize,
    best_ms: f64,
    wrong: usize,
    unwritten: usize,
    total: usize,
    first: Option<String>,
    saturated: usize,
}

/// `ROCKET_DW_KERNEL=3|5` runs the same stages at another kernel (3x3 is the
/// known-exact control for the instrument itself).
fn kernel() -> usize {
    std::env::var("ROCKET_DW_KERNEL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7)
}

/// `ROCKET_DW_PAD=3` has the CNA do the padding: the stage's side is the
/// padded one, the tensor handed over is `side - 2 * pad` square, and the
/// border is filled with `ROCKET_DW_ZP` (default -2), programmed as the input
/// zero point -- what `rocket-fold-conv-pad` hands the pad-3 target.
fn cna_pad() -> (usize, i32) {
    let pad = std::env::var("ROCKET_DW_PAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let zp = std::env::var("ROCKET_DW_ZP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(-2);
    (pad, if pad > 0 { zp } else { 0 })
}

fn run_stage(form: Form, side: usize, channels: usize) -> Result<Outcome, String> {
    let k = kernel();
    let (pad, zp) = cna_pad();
    let unpadded = side - 2 * pad;
    // The padded input the reference convolves: the tensor inside, the
    // zero point outside.
    let padded_at = |y: usize, x: usize, c: usize| -> i8 {
        if (pad..pad + unpadded).contains(&y) && (pad..pad + unpadded).contains(&x) {
            input_at(y - pad, x - pad, c)
        } else {
            zp as i8
        }
    };
    let multiplier = Multiplier::from_ratio(if form == Form::Requant { RATIO } else { 1.0 });
    let quantization = Quantization {
        input_zero_point: zp,
        output_zero_point: if form == Form::Requant {
            OUTPUT_ZERO_POINT
        } else {
            0
        },
        weight_zero_point: 0,
        input_scale: 1.0,
        weights_scale: 1.0,
        multiplier,
        per_channel_shift: false,
    };
    let precision = match form {
        Form::Accumulator => Precision::Int8Accumulator(quantization),
        Form::Requant => Precision::Int8(quantization),
    };
    let shape = Shape::try_with_precision(
        unpadded as u32,
        unpadded as u32,
        1,
        channels as u32,
        channels as u32,
        precision,
    )
    .and_then(|s| s.try_with_padding([pad as _, pad as _]))
    .and_then(|s| s.try_with_depthwise())
    .map_err(|e| format!("shape refused: {e}"))?;
    let kernels = [k, k];
    // `ROCKET_DW_BANKS=data,weight` forces the CBUF split.
    let banks = std::env::var("ROCKET_DW_BANKS").ok().and_then(|v| {
        let (d, w) = v.split_once(',')?;
        Some((d.parse().ok()?, w.parse().ok()?))
    });
    let plan = match banks {
        Some((d, w)) => ConvPlan::with_cbuf_banks(shape, kernels, d, w),
        None => ConvPlan::try_new(shape, kernels).map_err(|e| format!("planner refuses: {e}"))?,
    };
    if std::env::var_os("ROCKET_DW_VERBOSE").is_some() {
        println!(
            "    banks {}/{}, {} tile(s): {:?}",
            plan.data_banks(),
            plan.weight_banks(),
            plan.tiles().len(),
            plan.tiles()
        );
    }
    let out_side = side - k + 1;
    let in_pixels = unpadded * unpadded;
    let out_pixels = out_side * out_side;

    let mut dense_input = vec![0u8; in_pixels * channels];
    for y in 0..unpadded {
        for x in 0..unpadded {
            for c in 0..channels {
                dense_input[(y * unpadded + x) * channels + c] = input_at(y, x, c) as u8;
            }
        }
    }
    let mut packed_input = vec![0u8; page(in_pixels * channels.next_multiple_of(16))];
    pack_nhwc_to_nc1hwc2(&dense_input, in_pixels, channels, &mut packed_input)
        .map_err(|e| format!("input pack: {e}"))?;

    // Channel-major `[C][kh][kw]`, what the compiler's depthwise matcher hands
    // the driver.
    let mut dense_filter = vec![0u8; channels * k * k];
    for c in 0..channels {
        for ky in 0..k {
            for kx in 0..k {
                dense_filter[(c * k + ky) * k + kx] = weight_at(ky, kx, c) as u8;
            }
        }
    }
    let weight_plan = WeightPlan::for_conv(shape, kernels);
    let mut packed_filter = vec![0u8; weight_plan.packed_bytes().map_err(|e| e.to_string())?];
    weight_plan
        .pack(&dense_filter, &mut packed_filter)
        .map_err(|e| format!("weight pack: {e}"))?;

    let mut bs = vec![0u8; page(shape.bs_buffer_bytes())];
    match form {
        Form::Accumulator => write_bs_buffer(
            &mut bs,
            &vec![BsEntry::default(); shape.padded_out_channels() as usize],
        ),
        Form::Requant => {
            let dense_bias: Vec<u8> = (0..channels)
                .flat_map(|c| bias_at(c).to_le_bytes())
                .collect();
            pack_int8_bias_to_bs(
                &dense_bias,
                channels,
                shape.padded_out_channels() as usize,
                1.0,
                1.0,
                0,
                &mut bs,
            )
            .map_err(|e| format!("bias pack: {e}"))?;
        }
    }
    // The accumulator form runs the driver's own programs: each tile writes
    // its own contiguous scratch range (`staged_accumulator_programs`,
    // rocket-hal-driver's `SitePrograms::Staged`), not the shared image.
    let staged = (form == Form::Accumulator).then(|| plan.staged_accumulator_programs());
    let out_bytes = staged
        .as_ref()
        .map_or(shape.output_scratch_bytes(kernels), |s| s.scratch_bytes);

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
        .expect("failed to open NPU device");
    let fd = file.as_raw_fd();
    let (raw, best_ms, tasks) = unsafe {
        let upload = |bytes: &[u8]| {
            let buffer = Buffer::new(fd, page(bytes.len()), &file);
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.host_ptr, bytes.len());
            fini_bo(fd, buffer.handle).ok();
            buffer
        };
        let buf_in = upload(&packed_input);
        let buf_w = upload(&packed_filter);
        let buf_b = upload(&bs);
        let buf_out = Buffer::new(fd, page(out_bytes + PAGE_BYTES), &file);
        ptr::write_bytes(buf_out.host_ptr, SENTINEL, buf_out.size);
        fini_bo(fd, buf_out.handle).ok();
        let buffers = Buffers {
            input: buf_in.dma_address,
            weights: buf_w.dma_address,
            bias: buf_b.dma_address,
            output: buf_out.dma_address,
        };
        let mut programs = match &staged {
            None => plan.programs_with_buffers(buffers),
            Some(_) => {
                plan.programs_with_staged_accumulator_output(buffers)
                    .programs
            }
        };
        // `ROCKET_DW_POKE=0x1010=0x340,0x4050=0x36d` overwrites every write
        // of those register offsets (a debugging knob; addresses are not
        // relocated after it).
        if let Ok(pokes) = std::env::var("ROCKET_DW_POKE") {
            let parse = |v: &str| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap();
            for poke in pokes.split(',') {
                let (offset, value) = poke.split_once('=').unwrap();
                let (offset, value) = (parse(offset), parse(value));
                for program in &mut programs {
                    for command in program.iter_mut() {
                        let (domain, at, _) = decode(command);
                        if at == offset && domain != 0 {
                            *command = RegCmd::new(domain, offset, value);
                        }
                    }
                }
            }
        }
        let mut command_buffers = Vec::new();
        let mut in_handles = vec![buf_in.handle, buf_w.handle, buf_b.handle];
        for program in &programs {
            let buffer = Buffer::new(fd, page(program.len() * mem::size_of::<u64>()), &file);
            let words = std::slice::from_raw_parts_mut(buffer.host_ptr as *mut u64, program.len());
            for (word, command) in words.iter_mut().zip(program) {
                *word = command.0;
            }
            fini_bo(fd, buffer.handle).ok();
            in_handles.push(buffer.handle);
            command_buffers.push((buffer, program.len() as u32));
        }
        let tasks: Vec<(u32, u32)> = command_buffers
            .iter()
            .map(|(buffer, count)| (buffer.dma_address, *count))
            .collect();
        let out_handles = [buf_out.handle];
        let mut best = f64::MAX;
        let reps: usize = std::env::var("ROCKET_DW_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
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
        // `ROCKET_DW_SETTLE_MS=50` waits before the readback, then syncs
        // the output for the CPU again.
        if let Some(ms) = std::env::var("ROCKET_DW_SETTLE_MS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            prep_bo(fd, buf_out.handle, 5_000_000_000).ok();
        }
        // `ROCKET_DW_REPS=1` submits once.
        let raw = std::slice::from_raw_parts(buf_out.host_ptr, buf_out.size).to_vec();
        for (buffer, _) in &command_buffers {
            close_bo(fd, buffer.handle).ok();
        }
        for handle in [buf_in.handle, buf_w.handle, buf_b.handle, buf_out.handle] {
            close_bo(fd, handle).ok();
        }
        (raw, best, tasks.len())
    };

    let written = raw
        .iter()
        .rposition(|&b| b != SENTINEL)
        .map_or(0, |i| i + 1);
    if written > out_bytes {
        return Err(format!(
            "DPU wrote {written} bytes past the {out_bytes} byte allocation"
        ));
    }
    let atom = shape.output_atom_bytes() as usize;
    let lane_bytes = if form == Form::Accumulator { 4 } else { 1 };
    let lanes = atom / lane_bytes;
    let mut outcome = Outcome {
        tasks,
        best_ms,
        wrong: 0,
        unwritten: 0,
        total: out_pixels * channels,
        first: None,
        saturated: 0,
    };
    for oy in 0..out_side {
        for ox in 0..out_side {
            for c in 0..channels {
                let mut accumulator = 0i64;
                for ky in 0..k {
                    for kx in 0..k {
                        accumulator += i64::from(padded_at(oy + ky, ox + kx, c))
                            * i64::from(weight_at(ky, kx, c));
                    }
                }
                let offset = match &staged {
                    None => ((c / lanes) * out_pixels + oy * out_side + ox) * atom,
                    Some(staged) => {
                        let tile = staged
                            .tiles
                            .iter()
                            .find(|t| {
                                (t.output_row..t.output_row + t.output_rows).contains(&oy)
                                    && (t.output_column..t.output_column + t.output_columns)
                                        .contains(&ox)
                            })
                            .expect("a tile covers every output pixel");
                        let local = (oy - tile.output_row) * tile.output_columns
                            + (ox - tile.output_column);
                        tile.scratch_offset
                            + ((c / lanes) * tile.output_rows * tile.output_columns + local) * atom
                    }
                } + (c % lanes) * lane_bytes;
                let bytes = &raw[offset..offset + lane_bytes];
                if bytes.iter().all(|&b| b == SENTINEL) {
                    outcome.unwritten += 1;
                }
                let (want, got) = match form {
                    Form::Accumulator => (
                        accumulator,
                        i64::from(i32::from_le_bytes(bytes.try_into().unwrap())),
                    ),
                    Form::Requant => {
                        let want =
                            device_requantize(accumulator + i64::from(bias_at(c)), &multiplier);
                        if want == -128 || want == 127 {
                            outcome.saturated += 1;
                        }
                        (i64::from(want), i64::from(bytes[0] as i8))
                    }
                };
                if want != got {
                    outcome.wrong += 1;
                    outcome
                        .first
                        .get_or_insert(format!("(y {oy}, x {ox}, c {c}): want {want}, got {got}"));
                }
            }
        }
    }
    Ok(outcome)
}

fn probe(form: Form, name: &str) {
    let mut failures = Vec::new();
    // `ROCKET_DW_STAGE=stage2` runs one stage: a failed int8 job can leave
    // the NPU poisoned for the next one (one shape per process).
    let only = std::env::var("ROCKET_DW_STAGE").ok();
    // `ROCKET_DW_SHAPE=side,channels` runs one custom shape instead.
    let custom: Vec<(&str, usize, usize)> = std::env::var("ROCKET_DW_SHAPE")
        .ok()
        .and_then(|v| {
            let (s, c) = v.split_once(',')?;
            Some(vec![("custom", s.parse().ok()?, c.parse().ok()?)])
        })
        .unwrap_or_default();
    let stages: &[(&str, usize, usize)] = if custom.is_empty() { &STAGES } else { &custom };
    for &(label, side, channels) in stages {
        if only.as_deref().is_some_and(|o| o != label) {
            continue;
        }
        std::thread::sleep(std::time::Duration::from_millis(800));
        match run_stage(form, side, channels) {
            Err(error) => {
                println!("  {name} {label} {side}x{side} C{channels}: {error}");
                failures.push(format!("{label}: {error}"));
            }
            Ok(o) => {
                println!(
                    "  {name} {label} {side}x{side} C{channels} k{}: {} task(s), npu {:.2} ms, \
                     {}/{} wrong, {} unwritten, {} saturated{}",
                    kernel(),
                    o.tasks,
                    o.best_ms,
                    o.wrong,
                    o.total,
                    o.unwritten,
                    o.saturated,
                    o.first
                        .as_ref()
                        .map_or(String::new(), |f| format!(", first {f}")),
                );
                if o.wrong > 0 || o.unwritten > 0 || o.best_ms > 150.0 {
                    failures.push(format!(
                        "{label}: {} wrong, {} unwritten",
                        o.wrong, o.unwritten
                    ));
                }
                if form == Form::Requant && o.saturated * 4 >= o.total {
                    failures.push(format!(
                        "{label}: {}/{} saturate -- vacuous",
                        o.saturated, o.total
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{name}: {failures:?}");
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn depthwise_7x7_int8_accumulator_convnext() {
    // Known to wedge the NPU until a reboot (see the module doc), so
    // `--ignored` alone is not enough: the caller has to ask for it.
    if std::env::var_os(WEDGING_PROBES_ENV).is_none_or(|v| v != "1") {
        eprintln!(
            "skipped: the int8 accumulator form above 3x3 can wedge the NPU until a \
             reboot; set {WEDGING_PROBES_ENV}=1 to run it"
        );
        return;
    }
    probe(Form::Accumulator, "accumulator");
}

#[test]
#[ignore = "needs /dev/accel/accel0 -- cross-compile for aarch64 and run on the RK3588 board"]
fn depthwise_7x7_int8_requant_convnext() {
    probe(Form::Requant, "requant");
}
