//! What the CPU half of a compile asks IREE's llvm-cpu backend for, beyond
//! the triple and the CPU name: the LLVM features, and which int8 and float
//! matmuls get data-tiled onto the `mmt4d` ukernel.
//!
//! agent-docs/qdq-bert-profile.md, "Lever 1, measured". QDQ BERT's attention
//! matmuls (`Q·Kᵀ`, `P·V`: int8 batch matmuls, on the CPU by design) ran as a
//! widening multiply-add generic at about 2 MAC/cycle. IREE's data-tiled
//! `mmt4d` ukernel runs them with `sdot`, which takes two things the default
//! compile did not have:
//!
//! - **`+dotprod`.** IREE's CPU encoding resolver only picks an `8x8x4` int8
//!   tile when the target has it (or `+i8mm`). On `generic`, whose features
//!   are `+reserve-x18` alone, it picks no tile at all, and data tiling then
//!   adds a pack dispatch per operand for nothing (QDQ BERT: 77.8 -> 88.8 to
//!   95.3 ms). Every Cortex-A76 and A55 on the RK3588 has it.
//! - **Data tiling, restricted.** IREE's own data tiling is off by default
//!   and, when on, encodes every matmul. Two of those failed to compile here:
//!   the symbolic-length BERT's f32 `P·V` (dynamic dims in the f32 encoding)
//!   and ResNet50 int8's `--no-offload` 1x1 convolutions (a fused residual
//!   tile past the 32 KiB stack limit). Patch 0005 adds the two filters
//!   `attention` uses: integer element types, and a batch dimension.
//!
//! **Float matmuls** (`--float-data-tiling`, 2026-12-02). Without data tiling
//! an fp16 matvec runs IREE's plain codegen at about 2.6 GB/s on the four
//! A76s: Gemma 4 E2B's 1x12288 x 12288x1536 `down_proj` took 17.0 ms, and
//! 1.77 ms data-tiled, bit-identical. That made Gemma's decode step 2.8 s ->
//! 204 ms on `--no-offload` and 744 -> 308 ms with the NPU. Data-tiling every
//! float contraction breaks BERT's f32 attention batch matmuls (stack tiles of
//! 107 and 336 KiB), so patch 0006's `kinds` list tiles float contractions
//! *without* a batch dimension only -- the weight-bearing projections.
//! Patch 0007 keeps each one's activation encoding out of a convolution
//! producer, which otherwise splits unevenly across workers
//! ([`ENCODING_OUT_OF_CONVOLUTIONS_FLAG`]).

use clap::ValueEnum;

/// `--llvmcpu-target-cpu-features`'s default: [`AARCH64_FEATURES`] for an
/// aarch64 triple, nothing for any other.
pub const AUTO_FEATURES: &str = "auto";

/// The features `auto` adds on aarch64. Only the int8 data-tiled matmuls use
/// them: every float model measured (MobileNetV2, ResNet50, ViT-B/16, BLIP,
/// BERT f32) compiles to byte-identical CPU code with or without it.
pub const AARCH64_FEATURES: &str = "+dotprod";

/// Whether `triple` names a 64-bit Arm target. `host` does not: it stands
/// for whatever machine runs the compiler, which this CLI does not guess.
pub fn is_aarch64(triple: &str) -> bool {
    triple.starts_with("aarch64") || triple.starts_with("arm64")
}

/// The `--iree-llvmcpu-target-cpu-features` value to pass, or `None` to
/// leave IREE's own (the target CPU's) alone. An empty request is `None`.
pub fn resolved_features(requested: &str, triple: &str) -> Option<String> {
    match requested {
        AUTO_FEATURES => is_aarch64(triple).then(|| AARCH64_FEATURES.to_string()),
        "" => None,
        other => Some(other.to_string()),
    }
}

/// Which CPU matmuls IREE data-tiles (`--int8-data-tiling`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Int8DataTiling {
    /// `attention` on an aarch64 triple, `off` on any other: an x86 host has
    /// no `+dotprod` tile, so data tiling would only add pack dispatches.
    Auto,
    /// Integer contractions with a batch dimension: the attention matmuls.
    Attention,
    /// Every integer contraction, the weight-bearing ones too. It makes QDQ
    /// BERT's `--no-offload` arm 9.5x faster, bit-identical, but fails to
    /// compile ResNet50 int8's `--no-offload` arm; for measurements.
    All,
    /// No data tiling: IREE's default.
    Off,
}

impl Int8DataTiling {
    /// `Auto` made concrete for `triple`.
    pub fn resolve(self, triple: &str) -> Self {
        match self {
            Int8DataTiling::Auto if is_aarch64(triple) => Int8DataTiling::Attention,
            Int8DataTiling::Auto => Int8DataTiling::Off,
            other => other,
        }
    }

    /// The name the build record and the CLI use.
    pub fn as_str(self) -> &'static str {
        match self {
            Int8DataTiling::Auto => "auto",
            Int8DataTiling::Attention => "attention",
            Int8DataTiling::All => "all",
            Int8DataTiling::Off => "off",
        }
    }

    /// The IREE flags that select it alone, once resolved for `triple`:
    /// patch 0005's two filters, which every library since 2026-11-29 knows.
    fn filter_flags(self, triple: &str) -> Vec<String> {
        let mut flags = Vec::new();
        let resolved = self.resolve(triple);
        if resolved == Int8DataTiling::Off {
            return flags;
        }
        flags.push(DATA_TILING_FLAG.to_string());
        flags.push(
            "--iree-dispatch-creation-experimental-data-tiling-integer-only=true".to_string(),
        );
        if resolved == Int8DataTiling::Attention {
            flags.push(
                "--iree-dispatch-creation-experimental-data-tiling-batch-only=true".to_string(),
            );
        }
        flags
    }

    /// The classes of patch 0006's `kinds` list it selects, once resolved.
    fn kinds(self, triple: &str) -> &'static [&'static str] {
        match self.resolve(triple) {
            Int8DataTiling::Attention => &["integer-batch"],
            Int8DataTiling::All => &["integer-batch", "integer-matmul"],
            Int8DataTiling::Off | Int8DataTiling::Auto => &[],
        }
    }
}

/// Turns IREE's data tiling on; the filters or the `kinds` list narrow it.
const DATA_TILING_FLAG: &str = "--iree-dispatch-creation-data-tiling=true";

/// The stack a CPU dispatch may use once float matmuls are data-tiled.
///
/// IREE refuses a dispatch over 32 KiB by default. Gemma 4 E2B's prefill
/// at 128 tokens fuses a tanh-GELU into a data-tiled projection and needs
/// 40 KiB there (it also builds an 8 KiB vector, which
/// `--iree-llvmcpu-fail-on-large-vector` refuses). A local-task worker
/// thread's stack is 128 KiB (`--task_worker_stack_size`), so 64 KiB leaves
/// it half free. Measured exact against ORT with both limits lifted.
pub const FLOAT_DATA_TILING_STACK_LIMIT: u32 = 64 * 1024;

/// Keeps a data-tiled matmul's activation encoding out of the convolution
/// dispatch that produces the activations (IREE patch 0007).
///
/// IREE fuses that `set_encoding` into its producer by default. A ResNet 3x3
/// convolution then stores straight into the packed layout, plus a loop
/// zero-filling the padded rows (49 pad to 56), and stops splitting evenly
/// across workers: on cpus 4-7 the 7x7x512 ones ran 1254/1673/2085/3341
/// samples per worker against 4 x 2055. `--no-offload` ResNet50 went 833 ->
/// 953 ms and Wide ResNet50 2069 -> 2798 ms; with the encoding in its own
/// dispatch they run 779 and 1973 ms, faster than untiled.
const ENCODING_OUT_OF_CONVOLUTIONS_FLAG: &str =
    "--iree-dispatch-creation-fuse-encoding-into-convolutions=false";

/// Which float CPU matmuls IREE data-tiles (`--float-data-tiling`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FloatDataTiling {
    /// `matmul` on an aarch64 triple, `off` on any other: the measurements
    /// are the RK3588's, and a host build keeps IREE's default.
    Auto,
    /// Floating-point contractions without a batch dimension: the
    /// weight-bearing projections and matvecs. Batch matmuls (attention)
    /// stay on IREE's default path.
    Matmul,
    /// No float data tiling: IREE's default.
    Off,
}

impl FloatDataTiling {
    /// `Auto` made concrete for `triple`.
    pub fn resolve(self, triple: &str) -> Self {
        match self {
            FloatDataTiling::Auto if is_aarch64(triple) => FloatDataTiling::Matmul,
            FloatDataTiling::Auto => FloatDataTiling::Off,
            other => other,
        }
    }

    /// The name the build record and the CLI use.
    pub fn as_str(self) -> &'static str {
        match self {
            FloatDataTiling::Auto => "auto",
            FloatDataTiling::Matmul => "matmul",
            FloatDataTiling::Off => "off",
        }
    }
}

/// The IREE flags for both data-tiling choices, once resolved for `triple`.
///
/// With float tiling off these are exactly the int8 choice's patch 0005
/// filters, as before it existed. With it on they are patch 0006's `kinds`
/// list -- the int8 choice's classes plus `float-matmul` -- and the two
/// codegen limits a data-tiled projection with a fused epilogue can exceed
/// ([`FLOAT_DATA_TILING_STACK_LIMIT`]), and patch 0007's opt-out that keeps
/// an activation encoding out of the convolution producing it
/// ([`ENCODING_OUT_OF_CONVOLUTIONS_FLAG`]).
pub fn data_tiling_flags(
    int8: Int8DataTiling,
    float: FloatDataTiling,
    triple: &str,
) -> Vec<String> {
    if float.resolve(triple) == FloatDataTiling::Off {
        return int8.filter_flags(triple);
    }
    let mut kinds = int8.kinds(triple).to_vec();
    kinds.push("float-matmul");
    vec![
        DATA_TILING_FLAG.to_string(),
        format!(
            "--iree-dispatch-creation-experimental-data-tiling-kinds={}",
            kinds.join(",")
        ),
        "--iree-llvmcpu-fail-on-large-vector=false".to_string(),
        format!("--iree-llvmcpu-stack-allocation-limit={FLOAT_DATA_TILING_STACK_LIMIT}"),
        ENCODING_OUT_OF_CONVOLUTIONS_FLAG.to_string(),
    ]
}

/// `requested` checked against the library: patch 0005's flags are unknown
/// to an IREE without it. A default that the library cannot honour falls
/// back to `off` with a warning, so an older library still compiles (as it
/// did before); an explicit request is refused.
pub fn check_library(
    requested: Int8DataTiling,
    triple: &str,
    library_has_filters: bool,
) -> Result<Int8DataTiling, String> {
    let resolved = requested.resolve(triple);
    if resolved == Int8DataTiling::Off || library_has_filters {
        return Ok(resolved);
    }
    if requested == Int8DataTiling::Auto {
        eprintln!(
            "warning: this libIREECompiler.so predates IREE patch 0005 (the data-tiling \
             filters), so the int8 attention matmuls are not data-tiled; QDQ BERT-base at 128 \
             runs about 13 ms slower. Rebuild the library with iree-build/apply-iree-patches.sh."
        );
        return Ok(Int8DataTiling::Off);
    }
    Err(format!(
        "--int8-data-tiling {} needs a libIREECompiler.so built with IREE patch 0005 \
         (iree-build/patches/0005-*); this one is not. Use a newer library, or \
         --int8-data-tiling off.",
        requested.as_str()
    ))
}

/// `requested` checked against the library: patch 0006's `kinds` list and
/// patch 0007's opt-out are unknown to an IREE without them. As for
/// [`check_library`], a default the library cannot honour falls back to
/// `off` with a warning and an explicit request is refused.
pub fn check_float_library(
    requested: FloatDataTiling,
    triple: &str,
    library_has_patches: bool,
) -> Result<FloatDataTiling, String> {
    let resolved = requested.resolve(triple);
    if resolved == FloatDataTiling::Off || library_has_patches {
        return Ok(resolved);
    }
    if requested == FloatDataTiling::Auto {
        eprintln!(
            "warning: this libIREECompiler.so predates IREE patches 0006 and 0007 (data \
             tiling by contraction kind), so float matmuls on the CPU are not data-tiled; an fp16 \
             matvec runs about 10x slower. Rebuild the library with \
             iree-build/apply-iree-patches.sh."
        );
        return Ok(FloatDataTiling::Off);
    }
    Err(format!(
        "--float-data-tiling {} needs a libIREECompiler.so built with IREE patches 0006 \
         and 0007 (iree-build/patches/000[67]-*); this one is not. Use a newer library, or \
         --float-data-tiling off.",
        requested.as_str()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_default_to_dotprod_on_aarch64_only() {
        assert_eq!(
            resolved_features(AUTO_FEATURES, "aarch64-linux-gnu").as_deref(),
            Some("+dotprod")
        );
        assert_eq!(resolved_features(AUTO_FEATURES, "host"), None);
        assert_eq!(resolved_features(AUTO_FEATURES, "x86_64-linux-gnu"), None);
        assert_eq!(resolved_features("", "aarch64-linux-gnu"), None);
        assert_eq!(
            resolved_features("+dotprod,+i8mm", "aarch64-linux-gnu").as_deref(),
            Some("+dotprod,+i8mm")
        );
    }

    #[test]
    fn int8_data_tiling_flags_by_mode_with_float_off() {
        let triple = "aarch64-linux-gnu";
        let flags = |int8| data_tiling_flags(int8, FloatDataTiling::Off, triple);
        let attention = flags(Int8DataTiling::Auto);
        assert_eq!(attention, flags(Int8DataTiling::Attention));
        assert_eq!(attention.len(), 3);
        assert!(attention[2].contains("batch-only=true"));
        let all = flags(Int8DataTiling::All);
        assert_eq!(all, attention[..2].to_vec());
        assert!(flags(Int8DataTiling::Off).is_empty());
        // Not on a host build, unless asked for.
        let host = |int8, float| data_tiling_flags(int8, float, "host");
        assert!(host(Int8DataTiling::Auto, FloatDataTiling::Auto).is_empty());
        assert_eq!(
            host(Int8DataTiling::Attention, FloatDataTiling::Auto).len(),
            3
        );
    }

    #[test]
    fn float_data_tiling_lists_kinds_and_lifts_the_limits() {
        let triple = "aarch64-linux-gnu";
        let kinds = |int8, float| {
            data_tiling_flags(int8, float, triple)
                .into_iter()
                .find_map(|flag| {
                    flag.strip_prefix("--iree-dispatch-creation-experimental-data-tiling-kinds=")
                        .map(str::to_string)
                })
        };
        // The board default: int8 attention and float projections.
        assert_eq!(
            kinds(Int8DataTiling::Auto, FloatDataTiling::Auto).as_deref(),
            Some("integer-batch,float-matmul")
        );
        assert_eq!(
            kinds(Int8DataTiling::All, FloatDataTiling::Matmul).as_deref(),
            Some("integer-batch,integer-matmul,float-matmul")
        );
        assert_eq!(
            kinds(Int8DataTiling::Off, FloatDataTiling::Matmul).as_deref(),
            Some("float-matmul")
        );
        let flags = data_tiling_flags(Int8DataTiling::Off, FloatDataTiling::Matmul, triple);
        assert_eq!(flags[0], DATA_TILING_FLAG);
        assert!(flags.contains(&"--iree-llvmcpu-fail-on-large-vector=false".to_string()));
        assert!(flags.contains(&"--iree-llvmcpu-stack-allocation-limit=65536".to_string()));
        assert!(flags.contains(&ENCODING_OUT_OF_CONVOLUTIONS_FLAG.to_string()));
        // The `kinds` list replaces patch 0005's filters rather than joining them.
        assert!(!flags.iter().any(|flag| flag.contains("integer-only")));
        // A host build asks for it explicitly.
        assert!(
            data_tiling_flags(Int8DataTiling::Off, FloatDataTiling::Matmul, "host")
                .contains(&DATA_TILING_FLAG.to_string())
        );
    }

    #[test]
    fn a_library_without_patches_0006_and_0007_turns_float_tiling_off_and_refuses_a_request() {
        let triple = "aarch64-linux-gnu";
        assert_eq!(
            check_float_library(FloatDataTiling::Auto, triple, true),
            Ok(FloatDataTiling::Matmul)
        );
        assert_eq!(
            check_float_library(FloatDataTiling::Auto, triple, false),
            Ok(FloatDataTiling::Off)
        );
        assert!(check_float_library(FloatDataTiling::Matmul, triple, false).is_err());
        assert_eq!(
            check_float_library(FloatDataTiling::Off, triple, false),
            Ok(FloatDataTiling::Off)
        );
        assert_eq!(
            check_float_library(FloatDataTiling::Auto, "host", false),
            Ok(FloatDataTiling::Off)
        );
    }

    #[test]
    fn a_library_without_patch_0005_turns_the_default_off_and_refuses_a_request() {
        let triple = "aarch64-linux-gnu";
        assert_eq!(
            check_library(Int8DataTiling::Auto, triple, true),
            Ok(Int8DataTiling::Attention)
        );
        assert_eq!(
            check_library(Int8DataTiling::Auto, triple, false),
            Ok(Int8DataTiling::Off)
        );
        assert!(check_library(Int8DataTiling::All, triple, false).is_err());
        assert_eq!(
            check_library(Int8DataTiling::Off, triple, false),
            Ok(Int8DataTiling::Off)
        );
        assert_eq!(
            check_library(Int8DataTiling::Auto, "host", false),
            Ok(Int8DataTiling::Off)
        );
    }
}
