//! Where decomposition actually becomes necessary.
//!
//! With `ROCKET_ALLOW_UNBACKED_CHANNELS` lifting the capture-backing
//! ceilings, sweeps each axis until the planner refuses for a reason
//! decomposition cannot argue with -- a hardware field or a CBUF capacity
//! -- and prints the first such extent. Anything refused only as
//! `UnvalidatedConfiguration` below that is a measurement away, not a
//! rewrite away.
//!
//! **"ok" here is the planner's answer, not the register program's.** The
//! planner does not check every field the HAL writes: on 2026-11-29 this
//! printed matmul `M` and `N` "ok" to 65536 while the programs could not be
//! emitted -- a one-slab tile wider than `CNA_DATA_SIZE0.datain_width`, a
//! shared-image notch past `DPU_DATA_CUBE_NOTCH_ADDR`, and `N` past
//! `DPU_DATA_CUBE_CHANNEL` (13 bits, 8192 channels per job) and
//! `CNA_WEIGHT_SIZE2.weight_kernels` (14 bits). The first two are now
//! planner refusals (ISSUES.md P11); the `N` fields are not. Before reading
//! an "ok" as structural headroom, emit the program:
//! `cargo run -p iree-rocket-hal --example matmul_field_probe`.
use rocket_core::{
    conv::{self, ConvPlan, Precision},
    error::PlanErrorCode,
    fc,
    policy::{PlanningPolicy, with_policy},
};

fn conv_at(
    w: u32,
    h: u32,
    cin: u32,
    cout: u32,
    k: usize,
) -> Result<usize, (PlanErrorCode, String)> {
    let shape = conv::Shape::try_with_precision(w, h, 1, cin, cout, Precision::Fp16)
        .map_err(|e| (e.code(), e.to_string()))?;
    ConvPlan::try_new(shape, [k, k])
        .map(|p| p.tiles().len())
        .map_err(|e| (e.code(), e.to_string()))
}

fn matmul_at(m: u32, k: u32, n: u32) -> Result<usize, (PlanErrorCode, String)> {
    let shape =
        fc::Shape::try_new(m, k, n, Precision::Fp16).map_err(|e| (e.code(), e.to_string()))?;
    fc::Plan::try_new(shape)
        .map(|p| p.conv_plan().tiles().len())
        .map_err(|e| (e.code(), e.to_string()))
}

/// [`matmul_at`] for a shape list, labelled.
fn shapes(label: &str, list: &[(&str, u32, u32, u32)]) {
    println!("\n== {label}");
    for &(name, m, k, n) in list {
        match matmul_at(m, k, n) {
            Ok(tiles) => println!("  {name:<22} {m}x{k}x{n}: ok, {tiles} tile(s)"),
            Err((code, message)) => println!("  {name:<22} {m}x{k}x{n}: {code:?} -- {message}"),
        }
    }
}

fn sweep(label: &str, values: &[u32], f: impl Fn(u32) -> Result<usize, (PlanErrorCode, String)>) {
    println!("\n== {label}");
    for &v in values {
        match f(v) {
            Ok(tiles) => println!("  {v:>6}: ok, {tiles} tile(s)"),
            Err((code, message)) => {
                println!("  {v:>6}: {code:?} -- {message}");
                if code != PlanErrorCode::UnvalidatedConfiguration {
                    println!("  ^ first refusal decomposition cannot argue with");
                    return;
                }
            }
        }
    }
}

fn main() {
    let policy = PlanningPolicy {
        allow_unbacked_channels: true,
        allow_large_kernel_probing: true,
    };
    with_policy(policy, || {
        sweep(
            "conv Cout at 14x14 Cin 256 k1x1",
            &[3584, 4096, 8192, 16384, 32768, 65536, 131072],
            |cout| conv_at(14, 14, 256, cout, 1),
        );
        sweep(
            "conv Cin at 14x14 Cout 256 k1x1",
            &[3584, 4096, 8192, 16384, 32768, 65536],
            |cin| conv_at(14, 14, cin, 256, 1),
        );
        sweep(
            "matmul M at K 768 N 768",
            &[2047, 2048, 4096, 8192, 16384, 32768, 65536],
            |m| matmul_at(m, 768, 768),
        );
        // One slab: the slab-base rule says nothing here, so these are the
        // shapes the datain_width cap and the transposed fallback are for.
        sweep(
            "matmul M at K 32 N 32",
            &[2047, 2048, 4096, 10000, 12000, 16384, 65536],
            |m| matmul_at(m, 32, 32),
        );
        shapes(
            "models (ISSUES.md P11)",
            &[
                ("segformer-b0 fc1", 16384, 32, 128),
                ("segformer-b0 fc2", 16384, 128, 32),
                ("segformer-b0 decode c1", 16384, 32, 256),
                ("blip lm_head", 16, 768, 30524),
                ("smollm2 lm_head", 128, 960, 49152),
                ("qwen3 lm_head", 128, 1024, 151936),
            ],
        );
        sweep(
            "matmul N at M 197 K 768",
            &[3584, 4096, 8192, 16384, 32768, 65536],
            |n| matmul_at(197, 768, n),
        );
        sweep(
            "matmul K at M 197 N 768",
            &[3584, 4096, 8192, 16384, 32768],
            |k| matmul_at(197, k, 768),
        );
    });
}
