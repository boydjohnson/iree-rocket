//! Emits the register programs for matmuls past the admission ceilings, so a
//! register field that cannot hold the shape shows up here instead of on the
//! board.
//!
//! `rocket-core`'s `find_structural_limits` asks the *planner*, and the
//! planner does not know every register field: on 2026-11-29 it planned
//! matmul `M` 65536 and `N` 65536 "ok" while the programs it described could
//! not be emitted (ISSUES.md P11). `Bits::new` asserts each field's width, so
//! emitting is the check. Run with:
//!
//!     cargo run -p iree-rocket-hal --example matmul_field_probe
//!
//! An overflow prints the source line of the setter that overflowed.
use iree_rocket_hal::rocket::{
    conv::{Buffers, Precision},
    fc::{Plan, Shape},
};
use rocket_core::policy::{PlanningPolicy, with_policy};

const BUFFERS: Buffers = Buffers {
    input: 0x1000_0000,
    weights: 0x2000_0000,
    bias: 0x3000_0000,
    output: 0x4000_0000,
};

fn probe(label: &str, m: u32, k: u32, n: u32) {
    for row_major in [false, true] {
        let outcome = std::panic::catch_unwind(|| {
            let shape = Shape::try_new(m, k, n, Precision::Fp16).map_err(|e| e.to_string())?;
            let plan = if row_major {
                Plan::try_new_row_major_output(shape).ok_or("no row-major plan".to_string())?
            } else {
                Plan::try_new(shape).map_err(|e| e.to_string())?
            };
            let jobs = plan.programs_with_buffers(BUFFERS).len();
            Ok::<_, String>((jobs, plan.transposed()))
        });
        let lowering = if row_major { "row-major" } else { "cube" };
        let what = format!("{label:<22} {m:>6}x{k:>5}x{n:>6} {lowering:<9}");
        match outcome {
            Ok(Ok((jobs, transposed))) => {
                let geometry = if transposed { "1 x M" } else { "M x 1" };
                println!("{what}: ok, {jobs} job(s), {geometry}");
            }
            Ok(Err(refusal)) => println!("{what}: refused -- {refusal}"),
            Err(_) => println!("{what}: FIELD OVERFLOW"),
        }
    }
}

fn main() {
    // Name the setter that overflowed: the first frame in this crate's
    // sources outside the `Bits` helper.
    std::panic::set_hook(Box::new(|_| {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let site = trace
            .lines()
            .map(str::trim)
            .find(|line| {
                line.starts_with("at ")
                    && line.contains("iree-rocket-hal/src")
                    && !line.contains("builders.rs")
            })
            .unwrap_or("at <no frame>");
        eprintln!("    overflow {site}");
    }));
    let policy = PlanningPolicy {
        allow_unbacked_channels: true,
        allow_large_kernel_probing: false,
    };
    with_policy(policy, || {
        for m in [2048, 4096, 8192, 10000, 12000, 16384, 32768, 65536] {
            probe("M, K 32 N 32", m, 32, 32);
            probe("M, K 64 N 64", m, 64, 64);
        }
        probe("segformer q/o", 16384, 32, 32);
        probe("segformer fc1", 16384, 32, 128);
        probe("segformer fc2", 16384, 128, 32);
        probe("segformer decode c1", 16384, 32, 256);
        probe("segformer fuse", 16384, 1024, 256);
        probe("segformer classifier", 16384, 256, 150);
        for n in [4096, 8192, 8200, 16383, 16384, 32768, 65536] {
            probe("N, M 16 K 768", 16, 768, n);
        }
        probe("blip lm_head", 16, 768, 30524);
        probe("smollm2 lm_head", 128, 960, 49152);
        probe("qwen3 lm_head", 128, 1024, 151936);
    });
    // The default policy: one job stops at the measured 4096 channels, and
    // a wider N is split into jobs of at most that (ISSUES.md P11).
    println!("-- default policy (4096-channel jobs)");
    for n in [4097, 8192, 16384, 30524, 49152, 65536, 151936] {
        probe("N, M 1 K 1024", 1, 1024, n);
    }
    probe("blip lm_head", 16, 768, 30524);
    probe("smollm2 lm_head", 128, 960, 49152);
    probe("smollm2 decode", 1, 960, 49152);
    probe("qwen3 lm_head", 128, 1024, 151936);
    probe("qwen3 decode", 1, 1024, 151936);
}
