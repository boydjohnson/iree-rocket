//! Requested against actual precision (agent-docs/onnx-quantization-dx.md,
//! "Seeing the precision each op ran at"): which convolution and matmul
//! candidates the model asked to run at int8, and which of those did not.
//!
//! The actual precision is the rung `rocket-plan-candidates` recorded for
//! each candidate (`int8_requant`, `fp16`, ...). The requested one comes from
//! the ONNX graph the driver reads at parse (`placement::Graph`) and from what
//! the `rocket-quantize` pass reported:
//!
//! - **A model quantized elsewhere** (QDQ, or QOperator, which the importer
//!   rewrites to QDQ) asks for int8 wherever a candidate's activation is a
//!   `DequantizeLinear` result, possibly through a shape-only op such as a
//!   `Pad`, and wherever the candidate is itself an integer ONNX op
//!   (`QLinearConv`, `ConvInteger`, ...) that reached the importer as one.
//! - **`--quantize-ranges`** (our quantizer) asks for int8 on every node it
//!   quantized: with int8 sections, the pass's per-node verdict; otherwise
//!   every Conv, and the classifier Gemm with `--quantize-classifier`, that
//!   the pass did not report as left float. This needs ONNX node names
//!   (`tools/import_onnx.py` keeps them); a QDQ or integer op is matched by
//!   file position when there are none.
//!
//! A candidate asked for int8 whose rung is not an int8 one is a downgrade:
//! it runs, at fp16 or f32, but slower than the model meant and through a
//! float path its author did not choose. Nothing here changes the module.

use std::collections::{HashMap, HashSet};

use crate::{
    cli::QuantizeArgs,
    decisions::{Decision, DecisionRecord},
    placement::{Graph, Source},
    quantize::QuantizeRecord,
};

/// The precision a candidate asked for, when it asked for int8.
pub const INT8: &str = "int8";

/// Ops a QDQ graph puts between a `DequantizeLinear` and the convolution or
/// matmul that reads it without changing its values.
const VALUE_PRESERVING: &[&str] = &[
    "Pad",
    "Reshape",
    "Transpose",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
];

/// ONNX ops that are int8 by definition.
const INTEGER_OPS: &[&str] = &[
    "QLinearConv",
    "QLinearMatMul",
    "ConvInteger",
    "MatMulInteger",
    "QGemm",
];

/// Whether `node` is an integer op, or its first operand is a
/// `DequantizeLinear` result, looking through a few value-preserving ops.
fn reads_dequantized(graph: &Graph, node: usize) -> bool {
    if INTEGER_OPS.contains(&graph.nodes[node].op_type.as_str()) {
        return true;
    }
    let mut at = node;
    for _ in 0..4 {
        let Some(Source::Node(producer, _)) = graph.nodes[at].operands.first() else {
            return false;
        };
        match graph.nodes[*producer].op_type.as_str() {
            "DequantizeLinear" => return true,
            op if VALUE_PRESERVING.contains(&op) => at = *producer,
            _ => return false,
        }
    }
    false
}

/// The ONNX node names our quantizer asked to run at int8, when
/// `--quantize-ranges` is on.
fn quantized_by_us(
    graph: &Graph,
    quantize: &QuantizeRecord,
    args: &QuantizeArgs,
) -> HashSet<String> {
    if args.quantize_ranges.is_none() {
        return HashSet::new();
    }
    if !quantize.nodes.is_empty() {
        return quantize
            .nodes
            .iter()
            .filter(|(_, verdict)| verdict.as_str() == "int8")
            .map(|(name, _)| name.clone())
            .collect();
    }
    let left_float: HashSet<&str> = quantize
        .decisions
        .iter()
        .filter(|d| d.verdict == "float" && !d.node.is_empty())
        .map(|d| d.node.as_str())
        .collect();
    // Named nodes only: the pass reports what it left float by node name,
    // so in an import that kept no names it cannot be told apart.
    graph
        .nodes
        .iter()
        .filter(|n| !n.name.is_empty())
        .filter(|n| {
            n.op_type == "Conv"
                || (n.op_type == "Gemm" && (args.quantize_classifier || args.quantize_matmul))
                || (n.op_type == "MatMul" && args.quantize_matmul)
        })
        .filter(|n| !left_float.contains(n.name.as_str()))
        .map(|n| n.name.clone())
        .collect()
}

/// Sets `requested` on every candidate that asked for int8.
pub fn mark_requested(
    record: &mut DecisionRecord,
    graph: &Graph,
    quantize: &QuantizeRecord,
    args: &QuantizeArgs,
) {
    // By ONNX node name, or for an import that kept none, by file position:
    // a decision's location is whichever of the two its op carries.
    let mut by_name: HashMap<&str, usize> = HashMap::new();
    for (i, n) in graph.nodes.iter().enumerate() {
        for key in [n.name.as_str(), n.position.as_str()] {
            if !key.is_empty() {
                by_name.entry(key).or_insert(i);
            }
        }
    }
    let ours = quantized_by_us(graph, quantize, args);
    for decision in record.decisions.iter_mut() {
        let Some(&node) = by_name.get(decision.location.as_str()) else {
            continue;
        };
        if reads_dequantized(graph, node) || ours.contains(&graph.nodes[node].name) {
            decision.requested = INT8.to_string();
        }
    }
}

/// Whether a candidate asked for int8 and its rung is not an int8 one.
pub fn is_downgrade(decision: &Decision) -> bool {
    decision.requested == INT8 && !decision.precision.starts_with(INT8)
}

/// One line per downgrade, for the audit and `--strict-precision`.
pub fn downgrade_lines(record: &DecisionRecord) -> Vec<String> {
    let per_function = record.functions().len() > 1;
    record
        .decisions
        .iter()
        .filter(|d| is_downgrade(d))
        .map(|d| {
            let actual = if d.precision.is_empty() {
                "an unrecorded precision"
            } else {
                d.precision.as_str()
            };
            let place = if d.accepted() { "Rocket" } else { "CPU" };
            format!(
                "  {} at {}{}: int8 requested, runs at {actual} on {place} [{}]{}",
                d.kind,
                d.location,
                if per_function {
                    format!(" in @{}", d.function)
                } else {
                    String::new()
                },
                d.status,
                if d.detail.is_empty() {
                    String::new()
                } else {
                    format!(": {}", d.detail)
                }
            )
        })
        .collect()
}

/// The audit's precision summary, or nothing when no candidate asked for
/// int8.
pub fn summary(record: &DecisionRecord) -> Option<String> {
    let asked = record
        .decisions
        .iter()
        .filter(|d| d.requested == INT8)
        .count();
    if asked == 0 {
        return None;
    }
    let lines = downgrade_lines(record);
    let mut out = format!(
        "Precision: {asked} candidate(s) asked for int8; {} run at int8, {} do not",
        asked - lines.len(),
        lines.len()
    );
    if lines.is_empty() {
        out.push('\n');
    } else {
        out.push_str(":\n");
        for line in &lines {
            out.push_str(line);
            out.push('\n');
        }
    }
    Some(out)
}

/// `--strict-precision`: an error naming every downgrade, or `None`.
pub fn strict_failure(record: &DecisionRecord) -> Option<String> {
    let lines = downgrade_lines(record);
    if lines.is_empty() {
        return None;
    }
    Some(format!(
        "--strict-precision: {} candidate(s) asked for int8 and will not run at int8:\n{}",
        lines.len(),
        lines.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{placement::Node, quantize::QuantizeDecision};

    fn node(name: &str, op: &str, operands: Vec<Source>) -> Node {
        Node {
            name: name.to_string(),
            op_type: op.to_string(),
            operands,
            ..Default::default()
        }
    }

    fn candidate(location: &str, precision: &str, decision: &str) -> Decision {
        Decision {
            kind: "dense_conv2d".to_string(),
            location: location.to_string(),
            precision: precision.to_string(),
            decision: decision.to_string(),
            status: "ok".to_string(),
            ..Default::default()
        }
    }

    /// input -> DQ -> /a/Conv ; DQ -> Pad -> /b/Conv ; /c/Conv on a float.
    fn qdq_graph() -> Graph {
        Graph {
            nodes: vec![
                node("/dq", "DequantizeLinear", vec![Source::Input(0)]),
                node("/a/Conv", "Conv", vec![Source::Node(0, 0)]),
                node("/pad", "Pad", vec![Source::Node(0, 0)]),
                node("/b/Conv", "Conv", vec![Source::Node(2, 0)]),
                node("/c/Conv", "Conv", vec![Source::Input(0)]),
                node("/head/Gemm", "Gemm", vec![Source::Node(4, 0)]),
                node("/q/QLinearConv", "QLinearConv", vec![Source::Input(0)]),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn a_qdq_graph_asks_for_int8_where_a_dequantize_feeds_the_candidate() {
        let graph = qdq_graph();
        let mut record = DecisionRecord {
            decisions: vec![
                candidate("/a/Conv", "int8_requant", "direct"),
                candidate("/b/Conv", "fp16", "direct"),
                candidate("/c/Conv", "fp16", "direct"),
                candidate("unknown", "fp16", "cpu"),
                candidate("/q/QLinearConv", "fp16", "cpu"),
            ],
            ..Default::default()
        };
        mark_requested(
            &mut record,
            &graph,
            &QuantizeRecord::default(),
            &QuantizeArgs::default(),
        );
        let requested: Vec<&str> = record
            .decisions
            .iter()
            .map(|d| d.requested.as_str())
            .collect();
        assert_eq!(requested, ["int8", "int8", "", "", "int8"]);
        let lines = downgrade_lines(&record);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[1].starts_with(
                "  dense_conv2d at /q/QLinearConv: int8 requested, runs at fp16 on CPU"
            ),
            "{}",
            lines[1]
        );
        assert!(
            lines[0].starts_with(
                "  dense_conv2d at /b/Conv: int8 requested, runs at fp16 on Rocket [ok]"
            ),
            "{}",
            lines[0]
        );
        let summary = summary(&record).unwrap();
        assert!(
            summary
                .starts_with("Precision: 3 candidate(s) asked for int8; 1 run at int8, 2 do not:"),
            "{summary}"
        );
        assert!(
            strict_failure(&record)
                .unwrap()
                .contains("2 candidate(s) asked for int8")
        );
    }

    #[test]
    fn our_quantizer_asks_for_int8_on_what_it_did_not_leave_float() {
        let graph = qdq_graph();
        let args = QuantizeArgs {
            quantize_ranges: Some("r.json".into()),
            ..Default::default()
        };
        let quantize = QuantizeRecord {
            decisions: vec![QuantizeDecision {
                key: "Conv:4".to_string(),
                node: "/c/Conv".to_string(),
                verdict: "float".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let ours = quantized_by_us(&graph, &quantize, &args);
        assert!(ours.contains("/a/Conv") && ours.contains("/b/Conv"));
        assert!(!ours.contains("/c/Conv"), "reported float");
        assert!(!ours.contains("/head/Gemm"), "no --quantize-classifier");
        let classifier = QuantizeArgs {
            quantize_classifier: true,
            ..args.clone()
        };
        assert!(quantized_by_us(&graph, &quantize, &classifier).contains("/head/Gemm"));

        // Sections: the pass's own per-node verdicts decide.
        let sections = QuantizeRecord {
            nodes: [
                ("/a/Conv".to_string(), "int8".to_string()),
                ("/b/Conv".to_string(), "float: section".to_string()),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let ours = quantized_by_us(&graph, &sections, &args);
        assert_eq!(ours, HashSet::from(["/a/Conv".to_string()]));

        // Without --quantize-ranges, nothing of ours.
        assert!(quantized_by_us(&graph, &quantize, &QuantizeArgs::default()).is_empty());
    }

    #[test]
    fn nothing_asked_means_no_summary_and_no_failure() {
        let record = DecisionRecord {
            decisions: vec![candidate("/c/Conv", "fp16", "direct")],
            ..Default::default()
        };
        assert_eq!(summary(&record), None);
        assert_eq!(strict_failure(&record), None);
    }
}
