//! In-compiler quantization (agent-docs/quantize-in-compiler-design.md):
//! the `--quantize-*` flags, and the per-tap record the `rocket-quantize`
//! pass leaves for the placement report.
//!
//! The pass runs in the plugin's input-conversion preprocessing hook, on the
//! `onnx.*` ops, and writes one dictionary per tap (and per candidate it
//! left float) into a `rocket.quantize_decisions` array attribute on the
//! module. This module reads that back from the same preprocessing-phase IR
//! dump `decisions.rs` reads its record from, with that module's scanner.

use std::{collections::BTreeMap, fmt, path::Path};

use crate::{
    audit::json_string,
    cli::QuantizeArgs,
    compiler::mlir::{MlirApi, MlirOperation, MlirStringRef},
    decisions::{balanced, leading_integer, top_level_groups, top_level_split, unquote},
};

const DECISIONS_ATTR: &str = "rocket.quantize_decisions";

/// With int8 sections: ONNX node -> `int8` or `float: <why>`, every node.
const NODES_ATTR: &str = "rocket.quantize_nodes";

/// The plugin flag that names the ranges file. Its value is a path, so the
/// build record keeps the flag without it and records the file's hash under
/// `ranges` instead.
pub const RANGES_FLAG: &str = "--iree-rocket-quantize-ranges=";

/// The plugin flags (`RocketOptions` in RocketTarget.cpp) for these
/// arguments. None at all without `--quantize-ranges`, so a float model is
/// compiled exactly as before.
pub fn plugin_flags(args: &QuantizeArgs) -> Result<Vec<String>, String> {
    let Some(ranges) = &args.quantize_ranges else {
        if args.quantize_residual_skip
            || args.quantize_classifier
            || args.quantize_per_tensor
            || !args.quantize_exclude.is_empty()
        {
            return Err(
                "--quantize-residual-skip, --quantize-classifier, --quantize-per-tensor \
                        and --quantize-exclude choose what --quantize-ranges quantizes; they \
                        do nothing without it"
                    .to_string(),
            );
        }
        return Ok(Vec::new());
    };
    let ranges = absolute(ranges)?;
    let mut flags = vec![format!("{RANGES_FLAG}{}", ranges.display())];
    if args.quantize_residual_skip {
        flags.push("--iree-rocket-quantize-residual-skip".to_string());
    }
    if args.quantize_classifier {
        flags.push("--iree-rocket-quantize-classifier".to_string());
    }
    if args.quantize_per_tensor {
        flags.push("--iree-rocket-quantize-per-tensor".to_string());
    }
    for node in &args.quantize_exclude {
        flags.push(format!("--iree-rocket-quantize-exclude={node}"));
    }
    Ok(flags)
}

fn absolute(path: &Path) -> Result<std::path::PathBuf, String> {
    std::fs::canonicalize(path)
        .map_err(|err| format!("--quantize-ranges {}: {err}", path.display()))
}

/// One line of the quantization report: a tap and the scale it was given,
/// or a candidate left float and why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuantizeDecision {
    /// `Conv:3:result0` for a tap, `Relu:5` for an op.
    pub key: String,
    /// The ONNX node name, when the import kept it.
    pub node: String,
    /// `quantized` or `float`.
    pub verdict: String,
    /// The tap index, or -1 for a candidate that has none.
    pub tap: i64,
    pub scale: String,
    pub zero_point: i64,
    pub reason: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuantizeRecord {
    pub decisions: Vec<QuantizeDecision>,
    /// With int8 sections (`rocket.quantize_sections`), what the pass did
    /// with every node, by name; empty when it quantized the whole model.
    pub nodes: BTreeMap<String, String>,
}

impl QuantizeRecord {
    /// Reads the `rocket.quantize_decisions` attribute out of `ir_text`.
    pub fn scan(ir_text: &str) -> Self {
        let marker = format!("{DECISIONS_ATTR} = ");
        let nodes_marker = format!("{NODES_ATTR} = ");
        let mut record = QuantizeRecord::default();
        for line in ir_text.lines() {
            if let Some(at) = line.find(&nodes_marker)
                && let Some(dictionary) = balanced(&line[at + nodes_marker.len()..], '{', '}')
            {
                for entry in top_level_split(dictionary, ',') {
                    if let Some((node, status)) = entry.split_once(" = ") {
                        record
                            .nodes
                            .insert(unquote(node.trim()), unquote(status.trim()));
                    }
                }
            }
            let Some(at) = line.find(&marker) else {
                continue;
            };
            let Some(array) = balanced(&line[at + marker.len()..], '[', ']') else {
                continue;
            };
            for entry in top_level_groups(array, '{', '}') {
                let mut fields = BTreeMap::new();
                for field in top_level_split(entry, ',') {
                    if let Some((key, value)) = field.split_once(" = ") {
                        fields.insert(key.trim(), value.trim());
                    }
                }
                let text = |key: &str| fields.get(key).map(|v| unquote(v)).unwrap_or_default();
                let int = |key: &str| fields.get(key).map(|v| leading_integer(v));
                record.decisions.push(QuantizeDecision {
                    key: text("key"),
                    node: text("node"),
                    verdict: text("verdict"),
                    tap: int("tap").unwrap_or(-1),
                    scale: text("scale"),
                    zero_point: int("zero_point").unwrap_or(0),
                    reason: text("reason"),
                });
            }
        }
        record
    }

    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
    }

    fn count(&self, verdict: &str) -> usize {
        self.decisions
            .iter()
            .filter(|d| d.verdict == verdict)
            .count()
    }

    /// The `"quantization"` member of the JSON report.
    pub fn to_json(&self) -> String {
        let mut out = String::from("  \"quantization\": [\n");
        for (i, d) in self.decisions.iter().enumerate() {
            let comma = if i + 1 == self.decisions.len() {
                ""
            } else {
                ","
            };
            out.push_str(&format!(
                "    {{\"key\": {}, \"node\": {}, \"verdict\": {}, \"tap\": {}, \"scale\": {}, \
                 \"zero_point\": {}, \"reason\": {}}}{comma}\n",
                json_string(&d.key),
                json_string(&d.node),
                json_string(&d.verdict),
                d.tap,
                json_string(&d.scale),
                d.zero_point,
                json_string(&d.reason),
            ));
        }
        out.push_str("  ]");
        out
    }
}

impl fmt::Display for QuantizeRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Quantization (--quantize-ranges): {} tensor(s) quantized, {} candidate(s) left float",
            self.count("quantized"),
            self.count("float"),
        )?;
        for d in &self.decisions {
            let node = if d.node.is_empty() {
                String::new()
            } else {
                format!(" {}", d.node)
            };
            if d.verdict == "quantized" {
                write!(
                    f,
                    "  tap {:>3} {}{node} -> uint8 scale {} zero point {}",
                    d.tap, d.key, d.scale, d.zero_point
                )?;
                if !d.reason.is_empty() {
                    write!(f, " ({})", d.reason)?;
                }
                writeln!(f)?;
            } else {
                writeln!(f, "  {}{node} -> float: {}", d.key, d.reason)?;
            }
        }
        Ok(())
    }
}

/// Takes the record off the module once it has been read.
pub fn remove_decisions(api: &MlirApi, module: MlirOperation) {
    unsafe {
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(DECISIONS_ATTR));
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(NODES_ATTR));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_without_ranges_are_refused_and_no_ranges_means_no_flags() {
        let mut args = QuantizeArgs::default();
        assert_eq!(plugin_flags(&args).unwrap(), Vec::<String>::new());
        args.quantize_classifier = true;
        let err = plugin_flags(&args).unwrap_err();
        assert!(err.contains("without it"), "{err}");
    }

    #[test]
    fn the_flags_carry_every_option() {
        let dir = std::env::temp_dir().join(format!("rocket-quantize-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ranges = dir.join("ranges.json");
        std::fs::write(&ranges, "{}").unwrap();
        let args = QuantizeArgs {
            quantize_ranges: Some(ranges.clone()),
            quantize_residual_skip: true,
            quantize_classifier: true,
            quantize_per_tensor: true,
            quantize_exclude: vec!["Conv:0".to_string()],
        };
        let flags = plugin_flags(&args).unwrap();
        assert!(flags[0].starts_with(RANGES_FLAG) && flags[0].ends_with("ranges.json"));
        assert_eq!(
            &flags[1..],
            [
                "--iree-rocket-quantize-residual-skip",
                "--iree-rocket-quantize-classifier",
                "--iree-rocket-quantize-per-tensor",
                "--iree-rocket-quantize-exclude=Conv:0",
            ]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_record_reads_taps_and_float_candidates() {
        let ir = r#"module attributes {rocket.quantize_decisions = [{key = "Conv:0:input0", node = "/conv1/Conv", scale = "0.0186584476", tap = 0 : i64, verdict = "quantized", zero_point = 114 : i64}, {key = "Relu:3", reason = "its input has other consumers", verdict = "float"}]} {"#;
        let record = QuantizeRecord::scan(ir);
        assert_eq!(record.decisions.len(), 2);
        let tap = &record.decisions[0];
        assert_eq!(
            (
                tap.key.as_str(),
                tap.tap,
                tap.zero_point,
                tap.scale.as_str()
            ),
            ("Conv:0:input0", 0, 114, "0.0186584476")
        );
        assert_eq!(record.decisions[1].reason, "its input has other consumers");
        assert!(record.nodes.is_empty());
        let text = record.to_string();
        assert!(
            text.contains("1 tensor(s) quantized, 1 candidate(s) left float"),
            "{text}"
        );
        assert!(
            text.contains(
                "tap   0 Conv:0:input0 /conv1/Conv -> uint8 scale 0.0186584476 zero point 114"
            ),
            "{text}"
        );
        assert!(
            text.contains("Relu:3 -> float: its input has other consumers"),
            "{text}"
        );
        assert!(record.to_json().contains("\"zero_point\": 114"));
    }

    #[test]
    fn the_record_reads_what_each_node_of_an_int8_section_got() {
        let ir = r#"module attributes {rocket.quantize_nodes = {"/a/Conv" = "float: outside the int8 sections (--place)", "/b/Conv" = "int8", "/b/Relu" = "int8: folded into its producer's quantization"}, rocket.quantize_decisions = []} {"#;
        let record = QuantizeRecord::scan(ir);
        assert_eq!(
            record.nodes,
            BTreeMap::from([
                (
                    "/a/Conv".to_string(),
                    "float: outside the int8 sections (--place)".to_string()
                ),
                ("/b/Conv".to_string(), "int8".to_string()),
                (
                    "/b/Relu".to_string(),
                    "int8: folded into its producer's quantization".to_string()
                ),
            ])
        );
    }
}
