//! What the CPU half of a compile asks IREE's llvm-cpu backend for, beyond
//! the triple and the CPU name: the LLVM features, and which int8 matmuls get
//! data-tiled onto the `mmt4d` ukernel.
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

    /// The IREE flags that select it, once resolved for `triple`.
    pub fn iree_flags(self, triple: &str) -> Vec<String> {
        let mut flags = Vec::new();
        let resolved = self.resolve(triple);
        if resolved == Int8DataTiling::Off {
            return flags;
        }
        flags.push("--iree-dispatch-creation-data-tiling=true".to_string());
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
    fn data_tiling_flags_by_mode() {
        let triple = "aarch64-linux-gnu";
        let attention = Int8DataTiling::Auto.iree_flags(triple);
        assert_eq!(attention, Int8DataTiling::Attention.iree_flags(triple));
        assert_eq!(attention.len(), 3);
        assert!(attention[2].contains("batch-only=true"));
        let all = Int8DataTiling::All.iree_flags(triple);
        assert_eq!(all, attention[..2].to_vec());
        assert!(Int8DataTiling::Off.iree_flags(triple).is_empty());
        // Not on a host build, unless asked for.
        assert!(Int8DataTiling::Auto.iree_flags("host").is_empty());
        assert_eq!(Int8DataTiling::Attention.iree_flags("host").len(), 3);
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
