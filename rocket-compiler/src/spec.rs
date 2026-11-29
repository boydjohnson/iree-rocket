//! Edits of the Rocket transform spec the CLI makes for one invocation, and
//! the one property every spec has to have.
//!
//! - `--elementwise` and `--batch-matmul` uncomment marked entries
//!   ([`enable_elementwise`], [`enable_batch_matmul`]).
//! - `--rocket-device-name` / `--cpu-device-name` rename the device symbols
//!   the spec hardcodes ([`rename_device`]).
//! - Every matcher in every `transform.foreach_match` list must call a
//!   predicate that reads placement, `transform.rocket.match.admitted` or
//!   `transform.rocket.match.npu_section`
//!   ([`matchers_without_placement_check`]). That is how `--cpu` (the module
//!   attribute `rocket.no_npu`) and `--place` (`rocket.sections`) keep ops
//!   off the NPU, with the same pipeline, spec and device topology as the
//!   offload build, which ISSUES.md M4 showed a CPU baseline needs. A matcher
//!   without one would still claim, and the "CPU-only" baseline would quietly
//!   offload part of the model.
//!
//! Until 2026-11-29 `--cpu` (then `--no-offload`) rewrote the spec instead:
//! `no_offload` on every `admitted`, every `dim_bounds` bound set to
//! 999999, the offload-only rewrites' `offload` option turned off.
//! device-placement-design.md, Phase 2 step C, retired that.

use std::{collections::BTreeSet, error::Error};

/// Prefix on the `foreach_match` entries that ROADMAP Phase 1's element-wise
/// matchers are commented out with in the shipped spec.
///
/// They are disabled in the file itself, not merely absent from a default
/// built here, because ISSUES.md P8 measured that at the current
/// per-dispatch cost more offload sites make a model slower: an element-wise
/// op does less arithmetic than its own dispatch tax. Anything that reads the
/// spec without going through this module -- a bare `iree-compile
/// --iree-preprocessing-transform-spec-filename=...` included -- therefore
/// gets the conservative list.
const ELEMENTWISE_MARKER: &str = "//@ROCKET_ELEMENTWISE@";

/// The marker on the batch-matmul unbatching pass, and the handle rename
/// that has to accompany uncommenting it.
const BATCH_MATMUL_MARKER: &str = "//@ROCKET_BATCH_MATMUL@";
const BATCH_MATMUL_CONSUMER: &str = r#""rocket-record-conv-attrs" to %gemv_funcs"#;
const BATCH_MATMUL_CONSUMER_ENABLED: &str = r#""rocket-record-conv-attrs" to %unbatched_funcs"#;

/// Result of enabling the batch-matmul unbatching pass.
#[derive(Debug)]
pub struct BatchMatmulSpec {
    pub text: String,
    /// How many marked lines were uncommented.
    pub enabled: usize,
}

/// Returns `spec` with `rocket-unbatch-matmul` spliced into the pass chain.
///
/// Two edits, not one, and both are checked. Uncommenting the marked lines
/// defines a new handle; the pass that consumed the old one has to be
/// repointed at it or the new pass runs on nothing and its result is
/// discarded -- which would look exactly like "the flag works and no
/// batch_matmul matched". The transform dialect would not complain: an
/// unused handle is legal, so this cannot be left to the compiler to catch.
///
/// Fails if either edit finds nothing, for the reason
/// [`enable_elementwise`] fails the same way: a flag that silently compiles
/// the default pipeline is worse than one that errors.
pub fn enable_batch_matmul(spec: &str) -> Result<BatchMatmulSpec, Box<dyn Error>> {
    let mut enabled = 0;
    let text = spec
        .lines()
        .map(
            |line| match line.trim_start().strip_prefix(BATCH_MATMUL_MARKER) {
                Some(rest) => {
                    enabled += 1;
                    rest.to_string()
                }
                None => line.to_string(),
            },
        )
        .collect::<Vec<_>>()
        .join("\n");

    if enabled == 0 {
        return Err(format!(
            "--batch-matmul found no `{BATCH_MATMUL_MARKER}` lines in the transform spec, so \
             it would compile exactly the default pass chain under a flag that claims otherwise"
        )
        .into());
    }

    let consumers = text.matches(BATCH_MATMUL_CONSUMER).count();
    if consumers != 1 {
        return Err(format!(
            "--batch-matmul expected exactly one `{BATCH_MATMUL_CONSUMER}` to repoint at the \
             unbatched handle, found {consumers}. Uncommenting the pass without repointing its \
             consumer leaves it running on a handle nobody reads, which the transform dialect \
             accepts silently."
        )
        .into());
    }
    let text = text.replace(BATCH_MATMUL_CONSUMER, BATCH_MATMUL_CONSUMER_ENABLED);

    Ok(BatchMatmulSpec {
        text: if spec.ends_with('\n') {
            format!("{text}\n")
        } else {
            text
        },
        enabled,
    })
}

/// Result of enabling the element-wise matchers, kept together so the caller
/// can report what it did rather than trusting it silently -- the same
/// reasoning as [`NeutralizedSpec`].
#[derive(Debug)]
pub struct ElementwiseSpec {
    pub text: String,
    /// How many marked `foreach_match` entries were uncommented.
    pub enabled: usize,
}

/// Returns `spec` with the marked element-wise `foreach_match` entries
/// uncommented, so they join the match loop.
///
/// Fails if the spec carries no marked entries at all. That would mean the
/// marker was renamed or the entries were deleted, and silently compiling a
/// spec with no element-wise matchers under `--elementwise` would look like
/// "the flag works and nothing matched" -- indistinguishable from a real
/// measurement of zero sites, which is exactly the confusion this check
/// exists to prevent.
pub fn enable_elementwise(spec: &str) -> Result<ElementwiseSpec, Box<dyn Error>> {
    let mut enabled = 0;
    let text = spec
        .lines()
        // `trim_start` so the marker does not have to sit at column 0. It
        // reads better indented with the entries it belongs to, and a rule
        // that depends on a file's leading whitespace is a rule that breaks
        // the first time someone reformats the spec.
        .map(
            |line| match line.trim_start().strip_prefix(ELEMENTWISE_MARKER) {
                Some(rest) => {
                    enabled += 1;
                    rest.to_string()
                }
                None => line.to_string(),
            },
        )
        .collect::<Vec<_>>()
        .join("\n");

    if enabled == 0 {
        return Err(format!(
            "--elementwise found no `{ELEMENTWISE_MARKER}` entries in the transform spec, so \
             it would compile exactly the default match loop under a flag that claims \
             otherwise"
        )
        .into());
    }

    Ok(ElementwiseSpec {
        text: if spec.ends_with('\n') {
            format!("{text}\n")
        } else {
            text
        },
        enabled,
    })
}

/// The plugin's admission matcher; it also reads placement
/// (`RocketSections.h`). A rename in `RocketTransformOps.td` has to land here.
const ADMITTED_OP: &str = "transform.rocket.match.admitted";

/// The matcher half of every `@matcher -> @action` pair in **every**
/// `transform.foreach_match` list in the spec.
///
/// Read from the lists rather than from the `@match_*` naming convention: the
/// spec defines matchers that no list uses (the s3/s4 dense ones), and a
/// matcher that is never invoked cannot offload anything, so demanding bounds
/// of it would fail the build for no reason.
///
/// All of them, not just the first: the spec has run more than one match loop
/// since the requantized int8 path landed, and a matcher in a later loop
/// offloads exactly as much as one in the first. Reading only the first list
/// left the rest unchecked, so a `--no-offload` baseline built from this spec
/// would have quietly offloaded them -- the precise failure this module
/// exists to prevent, and it went unnoticed because the shipped-spec test
/// asserted a *lower bound* on the matcher count that the first list alone
/// could not meet.
fn foreach_match_matchers(spec: &str) -> BTreeSet<&str> {
    const LOOP: &str = "transform.foreach_match";
    let mut matchers = BTreeSet::new();
    let mut search = 0usize;
    while let Some(offset) = spec[search..].find(LOOP) {
        let start = search + offset;
        // The list ends at the op's type signature; everything before it is
        // the `in %handle @a -> @b, ...` clause.
        let body = &spec[start..];
        let end = body.find(" : (").unwrap_or(body.len());
        for pair in body[..end].split(',') {
            let Some((lhs, _)) = pair.split_once("->") else {
                continue;
            };
            if let Some(name) = symbol_after_last_at(lhs) {
                matchers.insert(name);
            }
        }
        search = start + LOOP.len();
    }
    matchers
}

fn symbol_after_last_at(text: &str) -> Option<&str> {
    let at = text.rfind('@')?;
    let name = &text[at + 1..];
    let end = name
        .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$' || c == '.'))
        .unwrap_or(name.len());
    (end > 0).then(|| &name[..end])
}

/// The two predicates that read placement (`RocketSections.h`): every
/// matcher in a `foreach_match` list must call one, or a `--cpu` build and a
/// `--place` rule cannot keep its ops off the NPU.
const PLACEMENT_CHECKS: &[&str] = &[ADMITTED_OP, "transform.rocket.match.npu_section"];

/// Every matcher in the spec's `foreach_match` lists that calls neither
/// placement predicate. Empty is the requirement; see the shipped-spec test.
pub fn matchers_without_placement_check(spec: &str) -> Vec<String> {
    foreach_match_matchers(spec)
        .into_iter()
        .filter(|name| {
            !sequence_lines(spec, name)
                .iter()
                .any(|line| PLACEMENT_CHECKS.iter().any(|check| line.contains(check)))
        })
        .map(str::to_string)
        .collect()
}

/// The non-comment lines of `@name`'s `transform.named_sequence` body.
///
/// Delimited by the next `transform.named_sequence` declaration rather than by
/// brace matching: the spec's sequences are top-level and consecutive, and
/// brace counting would have to understand MLIR's string and attribute
/// literals to be correct.
fn sequence_lines<'a>(spec: &'a str, name: &str) -> Vec<&'a str> {
    const DECL: &str = "transform.named_sequence @";
    let mut search = 0usize;
    while let Some(offset) = spec[search..].find(DECL) {
        let start = search + offset + DECL.len();
        let end = spec[start..]
            .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$' || c == '.'))
            .map(|i| start + i)
            .unwrap_or(spec.len());
        if &spec[start..end] == name {
            let body_end = spec[end..]
                .find(DECL)
                .map(|i| end + i)
                .unwrap_or(spec.len());
            return spec[end..body_end]
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect();
        }
        search = start;
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rename has to reach the attributes the compile actually reads --
    /// `#hal.device.affinity` and the endpoints of `#hal.device.topology` --
    /// and must not truncate a longer name that merely starts the same way.
    #[test]
    fn renaming_a_device_rewrites_whole_symbols_only() {
        let spec = concat!(
            "{stream.affinity = #hal.device.affinity<@cpu_device>}\n",
            "#hal.device.topology<links = [(@rocket_device -> @cpu_device = {})]>\n",
            "@cpu_device_spare\n",
        );
        let renamed = super::rename_device(spec, SPEC_CPU_DEVICE, "gpu_device")
            .expect("the spec names @cpu_device");
        assert_eq!(renamed.renamed, 2);
        assert!(renamed.text.contains("#hal.device.affinity<@gpu_device>"));
        assert!(renamed.text.contains("-> @gpu_device ="));
        assert!(
            renamed.text.contains("@cpu_device_spare"),
            "a longer name sharing the prefix must survive: {}",
            renamed.text
        );
    }

    /// A rename that matched nothing means the caller's `--*-device-name` no
    /// longer corresponds to anything in the spec, and the compile would
    /// crash on a dangling attribute reference much later rather than report
    /// an error -- so it fails here instead of quietly doing nothing.
    #[test]
    fn renaming_a_device_the_spec_does_not_name_is_an_error() {
        let err = super::rename_device("nothing here", SPEC_CPU_DEVICE, "gpu_device")
            .expect_err("no references to rename");
        assert!(err.to_string().contains("@cpu_device"), "{err}");
    }

    /// Renaming to the same name is what an unchanged default does on every
    /// compile, and must be free rather than an error.
    #[test]
    fn renaming_a_device_to_itself_is_a_no_op() {
        let renamed = super::rename_device("@cpu_device", SPEC_CPU_DEVICE, SPEC_CPU_DEVICE)
            .expect("a no-op rename");
        assert_eq!(renamed.renamed, 0);
        assert_eq!(renamed.text, "@cpu_device");
    }

    /// The shipped spec is what `resolve_transform_spec` renames, so the
    /// names this module declares have to be the ones actually in it.
    #[test]
    fn the_shipped_spec_can_be_renamed_onto_a_gpu_device() {
        let spec = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir"),
        )
        .expect("the checked-in spec is readable");
        let renamed = super::rename_device(&spec, SPEC_CPU_DEVICE, "gpu_device")
            .expect("the shipped spec names @cpu_device");
        assert!(renamed.renamed > 0);
        assert!(
            !renamed.text.contains("@cpu_device"),
            "every reference moved"
        );
        assert!(renamed.text.contains("@gpu_device"));
        super::rename_device(&spec, SPEC_ROCKET_DEVICE, "npu_device")
            .expect("the shipped spec names @rocket_device");
    }

    /// Both halves of the edit, and the check that catches the half that is
    /// easy to forget: an uncommented pass whose consumer still reads the
    /// old handle runs on nothing, and the transform dialect accepts that
    /// silently because an unused handle is legal.
    #[test]
    fn enabling_batch_matmul_repoints_the_consumer_too() {
        let spec = concat!(
            "    %gemv_funcs = transform.apply_registered_pass\n",
            "        \"rocket-expand-gemv-to-matmul\" to %x\n",
            "//@ROCKET_BATCH_MATMUL@    %unbatched_funcs = transform.apply_registered_pass\n",
            "//@ROCKET_BATCH_MATMUL@        \"rocket-unbatch-matmul\" to %gemv_funcs\n",
            "    %recorded_funcs = transform.apply_registered_pass\n",
            "        \"rocket-record-conv-attrs\" to %gemv_funcs\n",
        );
        let enabled = super::enable_batch_matmul(spec).expect("both edits apply");
        assert_eq!(enabled.enabled, 2);
        assert!(
            enabled
                .text
                .contains("\"rocket-unbatch-matmul\" to %gemv_funcs")
        );
        assert!(
            enabled
                .text
                .contains("\"rocket-record-conv-attrs\" to %unbatched_funcs"),
            "{}",
            enabled.text
        );
        assert!(!enabled.text.contains("//@ROCKET_BATCH_MATMUL@"));
    }

    #[test]
    fn enabling_batch_matmul_refuses_a_spec_with_no_marker() {
        let err = super::enable_batch_matmul("nothing to see")
            .expect_err("a spec with no marked lines must fail");
        assert!(err.to_string().contains("--batch-matmul"), "{err}");
    }

    /// The consumer check is the point of the second half, so it gets its
    /// own case: markers present, nothing to repoint.
    #[test]
    fn enabling_batch_matmul_refuses_when_the_consumer_is_missing() {
        let spec = "//@ROCKET_BATCH_MATMUL@    %unbatched_funcs = x\n";
        let err = super::enable_batch_matmul(spec).expect_err("no consumer to repoint");
        assert!(err.to_string().contains("found 0"), "{err}");
    }

    /// The shipped spec must carry both halves, or the flag is dead.
    #[test]
    fn the_checked_in_spec_can_be_batch_matmul_enabled() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir");
        let text = std::fs::read_to_string(&path).expect("the shipped spec");
        let enabled = super::enable_batch_matmul(&text).expect("the shipped spec must enable");
        assert_eq!(enabled.enabled, 3, "three marked lines");
    }

    /// Two loops, four matchers: two read placement through `admitted`, two
    /// (pooling-style, with operand `dim_bounds`) through `npu_section`.
    const SPEC: &str = r#"
  transform.named_sequence @match_a(%root: !transform.any_op) {
    transform.match.operation_name %root ["linalg.pooling_nhwc_max"] : !transform.any_op
    transform.rocket.match.npu_section %root : !transform.any_op
    transform.rocket.match.dim_bounds %input_value[3], umin = 1, umax = 512 : !transform.any_value
    transform.yield %root : !transform.any_op
  }
  transform.named_sequence @match_b(%root: !transform.any_op) {
    transform.rocket.match.npu_section %root : !transform.any_op
    transform.rocket.match.dim_bounds %lhs_value[0], umin = 1, umax = 32 : !transform.any_value
    transform.yield %root : !transform.any_op
  }
  transform.named_sequence @match_admitted(%arg: !transform.any_op) {
    transform.rocket.match.admitted %arg : !transform.any_op
    transform.yield %arg : !transform.any_op
  }
  transform.named_sequence @match_admitted_int8(%arg: !transform.any_op) {
    transform.rocket.match.admitted %arg <{precision = "int8_requant"}> : !transform.any_op
    transform.yield %arg : !transform.any_op
  }
  transform.named_sequence @cast_and_call_a(%arg: !transform.any_op) {
    transform.yield
  }
  transform.named_sequence @__transform_main(%module: !transform.any_op) {
    transform.foreach_match in %func
        @match_a -> @cast_and_call_a,
        @match_b -> @cast_and_call_a,
        @match_admitted -> @cast_and_call_a
      : (!transform.any_op) -> (!transform.any_op)
    transform.foreach_match in %requant_func
        @match_admitted_int8 -> @cast_and_call_a
      : (!transform.any_op) -> (!transform.any_op)
  }
"#;

    #[test]
    fn every_matcher_in_both_loops_is_read() {
        assert_eq!(foreach_match_matchers(SPEC).len(), 4);
        assert_eq!(matchers_without_placement_check(SPEC), Vec::<String>::new());
    }

    /// A matcher nothing invokes cannot claim anything, so it needs no check.
    #[test]
    fn only_matchers_in_a_foreach_list_are_held_to_it() {
        let spec = SPEC.replace(
            "  transform.named_sequence @cast_and_call_a",
            "  transform.named_sequence @match_unused(%arg: !transform.any_op) {\n    \
             transform.yield %arg : !transform.any_op\n  }\n  \
             transform.named_sequence @cast_and_call_a",
        );
        assert_eq!(
            matchers_without_placement_check(&spec),
            Vec::<String>::new()
        );
    }

    /// The failure this guards: a matcher in a later loop that reads no
    /// placement would still claim, and `--cpu` would quietly offload.
    #[test]
    fn an_invoked_matcher_without_a_check_is_named_in_any_loop() {
        let spec = SPEC
            .replace(
                "        @match_admitted_int8 -> @cast_and_call_a\n",
                "        @match_admitted_int8 -> @cast_and_call_a,\n        \
                 @match_c -> @cast_and_call_a\n",
            )
            .replace(
                "  transform.named_sequence @cast_and_call_a",
                "  transform.named_sequence @match_c(%arg: !transform.any_op) {\n    \
                 transform.rocket.match.dim_bounds %v[3], umin = 1, umax = 512 \
                 : !transform.any_value\n    \
                 transform.yield %arg : !transform.any_op\n  }\n  \
                 transform.named_sequence @cast_and_call_a",
            );
        assert_eq!(
            matchers_without_placement_check(&spec),
            vec!["match_c".to_string()]
        );
    }

    #[test]
    fn marked_entries_are_uncommented_and_nothing_else_changes() {
        // The marker is indented here on purpose: `enable_elementwise`
        // trims leading whitespace before looking for it, so the rule does
        // not depend on the spec's own formatting.
        let spec = [
            "        transform.foreach_match in %func",
            "    //@ROCKET_ELEMENTWISE@            @match_a -> @call_a,",
            "//@ROCKET_ELEMENTWISE@            @match_b -> @call_b,",
            "            // an ordinary comment",
            "            @match_c -> @call_c",
            "",
        ]
        .join("\n");
        let spec = spec.as_str();
        let out = enable_elementwise(spec).expect("the marked entries must be enabled");
        assert_eq!(out.enabled, 2);
        assert!(out.text.contains("            @match_a -> @call_a,"));
        assert!(out.text.contains("            @match_b -> @call_b,"));
        assert!(!out.text.contains(ELEMENTWISE_MARKER));
        // Untouched lines stay byte-identical, including comments that are
        // not the marker.
        assert!(out.text.contains("// an ordinary comment"));
        assert!(out.text.contains("            @match_c -> @call_c"));
        assert!(out.text.ends_with('\n'));
    }

    /// Without this the flag would silently do nothing on a spec whose marker
    /// was renamed, and a measurement of "zero element-wise sites" would be
    /// indistinguishable from a real one.
    #[test]
    fn a_spec_with_no_marked_entries_is_refused() {
        let err =
            enable_elementwise(SPEC).expect_err("a spec with no marked entries must be refused");
        assert!(err.to_string().contains("--elementwise"));
    }

    /// The shipped spec's own marked entries, checked against the file rather
    /// than a fixture: a renamed matcher or a dropped entry shows up here.
    #[test]
    fn the_shipped_spec_enables_its_elementwise_matchers() {
        let spec = std::fs::read_to_string(crate::default_transform_spec_path())
            .expect("the shipped spec must be readable");
        let enabled =
            enable_elementwise(&spec).expect("the shipped spec must carry marked entries");
        assert_eq!(
            enabled.enabled, 3,
            "expected the add/sub/mul element-wise entries"
        );

        // Enabled, they join a loop, so they are held to the placement check
        // (`every_matcher_in_the_shipped_spec_checks_placement`).
        let matchers = foreach_match_matchers(&enabled.text);
        for name in [
            "match_elementwise_add_f32",
            "match_elementwise_sub_f32",
            "match_elementwise_mul_f32",
        ] {
            assert!(
                matchers.contains(name),
                "{name} must join the foreach_match list once enabled"
            );
        }
    }

    /// `--cpu` and `--place` keep an op off the NPU only through a matcher
    /// predicate that reads placement. A matcher without one would still
    /// claim, and `--cpu` would quietly offload (the run-time guard,
    /// `assert_nothing_offloaded`, would catch it, but only on a model that
    /// reaches that matcher). It is checked here on every variant of the
    /// shipped spec.
    #[test]
    fn every_matcher_in_the_shipped_spec_checks_placement() {
        let spec = std::fs::read_to_string(crate::default_transform_spec_path())
            .expect("the shipped spec");
        assert!(
            foreach_match_matchers(&spec).len() > 100,
            "the loop lists were not read"
        );
        assert_eq!(
            matchers_without_placement_check(&spec),
            Vec::<String>::new()
        );
        let elementwise = enable_elementwise(&spec).unwrap().text;
        assert_eq!(
            matchers_without_placement_check(&elementwise),
            Vec::<String>::new()
        );
        let batch = enable_batch_matmul(&elementwise).unwrap().text;
        assert_eq!(
            matchers_without_placement_check(&batch),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_matcher_without_a_placement_check_is_named() {
        let spec = r#"
    transform.foreach_match in %f @match_a -> @act, @match_b -> @act : (!transform.any_op) -> !transform.any_op
  transform.named_sequence @match_a(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.rocket.match.admitted %root : !transform.any_op
    transform.yield %root : !transform.any_op
  }
  transform.named_sequence @match_b(%root: !transform.any_op {transform.readonly}) -> !transform.any_op {
    // transform.rocket.match.npu_section %root : !transform.any_op
    transform.rocket.match.dim_bounds %v[0], umin = 1, umax = 8 : !transform.any_value
    transform.yield %root : !transform.any_op
  }
"#;
        assert_eq!(
            matchers_without_placement_check(spec),
            vec!["match_b".to_string()]
        );
    }
}

/// The device-global names the shipped transform spec hardcodes. Renaming
/// either one through `--rocket-device-name` / `--cpu-device-name` leaves the
/// spec's `#hal.device.affinity<@...>` and `#hal.device.topology<links = ...>`
/// references dangling, which `check_spec_device_names` refuses -- so the
/// rename has to reach the spec text too.
pub const SPEC_ROCKET_DEVICE: &str = "rocket_device";
pub const SPEC_CPU_DEVICE: &str = "cpu_device";

/// Result of renaming a device global in the spec text.
#[derive(Debug)]
pub struct RenamedSpec {
    pub text: String,
    /// How many `@<from>` references were rewritten.
    pub renamed: usize,
}

/// Returns `spec` with every `@<from>` symbol reference rewritten to
/// `@<to>`.
///
/// Only whole symbols are rewritten: `@cpu_device_2` is left alone, so a
/// rename cannot silently truncate a longer name that happens to share a
/// prefix. Fails if nothing matched, because a rename that found no
/// references means the caller's `--*-device-name` no longer corresponds to
/// anything in the spec and the compile would crash later on a dangling
/// attribute reference rather than report an error (see
/// `check_spec_device_names`).
pub fn rename_device(spec: &str, from: &str, to: &str) -> Result<RenamedSpec, Box<dyn Error>> {
    if from == to {
        return Ok(RenamedSpec {
            text: spec.to_string(),
            renamed: 0,
        });
    }
    let needle = format!("@{from}");
    let mut text = String::with_capacity(spec.len());
    let mut renamed = 0usize;
    let mut rest = spec;
    while let Some(at) = rest.find(&needle) {
        let after = &rest[at + needle.len()..];
        let whole_symbol = !after
            .chars()
            .next()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '$' || c == '.');
        text.push_str(&rest[..at]);
        if whole_symbol {
            text.push('@');
            text.push_str(to);
            renamed += 1;
        } else {
            text.push_str(&needle);
        }
        rest = after;
    }
    text.push_str(rest);
    if renamed == 0 {
        return Err(format!(
            "transform spec has no @{from} references to rename to @{to}: the spec this \
             invocation read does not name that device global, so the rename would leave \
             the spec pointing at a device that is never created"
        )
        .into());
    }
    Ok(RenamedSpec { text, renamed })
}
