//! The node table: every ONNX node, and the dispatches that compute it.
//!
//! The rest of the audit counts: candidates, dispatch sites, executables.
//! This joins the two ends of the pipeline by name instead. Every dispatch
//! the pin leaves (`sections::read_dispatches`) carries its ONNX node names
//! in its location -- a Rocket dispatch the matched op's, an IREE-formed one
//! its root op's, with the ops IREE fused into it in its body -- so each node
//! can list the dispatches that run it, and on which device.
//!
//! A body's names are listed once per executable, not once per call site.
//! IREE deduplicates structurally identical dispatches into one executable,
//! whose body keeps the locations of just one of them: a name in a shared
//! executable's body says the node runs fused into it at one of its sites,
//! not which one, and the other sites' fused nodes go unnamed.
//!
//! A node with no dispatch was folded into a neighbour's: a ReLU into its
//! convolution's epilogue, a Q/DQ pair, a reshape. Its device is the one
//! `sections::outcome` settles for it, marked folded. A node computed from
//! constants alone is folded at compile time and is counted, not listed.
//!
//! Each row also carries what the rest of the audit says about the node,
//! joined by the same names: the planner's decision on it when it was a
//! convolution or matmul candidate (or a contraction no matcher reads), and
//! the layout of each input edge of its Rocket dispatches. Those records name
//! a node by its location and, in a shape set, by the body's function.
//!
//! `rocket audit` hands the table to Python as JSON (`to_json`) and draws it
//! as an ASCII grid (`pip/src/rocket_compiler/node_table.py`); `render` is
//! the plain text it prints when no front end takes it.
//!
//! The microkernels are read from the module at `executable-targets`
//! (`report::PlacementReport`), where a CPU executable's code shows its
//! `iree_uk_*` calls; the join is by executable name.

use std::collections::{HashMap, HashSet};

use crate::{
    audit::json_string,
    decisions::{Decision, DecisionRecord},
    layout::{LayoutEdge, LayoutRecord},
    placement::{Graph, Graphs},
    report::PlacementReport,
    sections::{Effective, Outcome, RanOn, in_body},
};

/// The planner's decision on a node, as the table shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeDecision {
    /// Its index in the decision record's candidates.
    pub candidate: Option<usize>,
    /// Its index in the record's uncovered contractions.
    pub uncovered: Option<usize>,
    pub lines: Vec<String>,
}

/// One input edge of a node's Rocket dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeEdge {
    /// Its index in the layout record's edges.
    pub edge: usize,
    pub line: String,
}

/// The records a row is joined with.
#[derive(Clone, Copy)]
pub struct Records<'a> {
    pub decisions: &'a DecisionRecord,
    pub layout: &'a LayoutRecord,
}

/// A decision in a few short lines: the verdict and precision, the
/// candidate's kind and shape, then why.
pub fn decision_lines(decision: &Decision, uncovered: bool) -> Vec<String> {
    let precision = if decision.precision.is_empty() {
        String::new()
    } else {
        format!(" [{}]", decision.precision)
    };
    let head = match decision.decision.as_str() {
        _ if uncovered => format!("not a candidate: CPU [{}]", decision.status),
        "direct" => format!("Rocket, direct{precision}"),
        "tiled" => format!(
            "Rocket, tiled: {} job(s), {} column(s){precision}",
            decision.jobs, decision.columns
        ),
        "deferred" => format!("deferred to runtime planning{precision}"),
        _ => format!("CPU [{}]{precision}", decision.status),
    };
    let mut lines = vec![head];
    let what: Vec<&str> = [
        decision.kind.as_str(),
        decision.layout.as_str(),
        decision.shape.as_str(),
    ]
    .into_iter()
    .filter(|part| !part.is_empty())
    .collect();
    lines.push(what.join(" "));
    if crate::precision::is_downgrade(decision) {
        lines.push(format!(
            "int8 requested; runs at {}",
            if decision.precision.is_empty() {
                "an unrecorded precision"
            } else {
                &decision.precision
            }
        ));
    }
    let explanation = decision.limit_explanation();
    if !explanation.is_empty() {
        lines.push(explanation.to_string());
    }
    if !decision.detail.is_empty() {
        lines.push(decision.detail.clone());
    }
    lines
}

/// `[0] from npu: packed`, or for a pack the reason it could not read the
/// producer's cube in place.
pub fn edge_line(edge: &LayoutEdge) -> String {
    let from = if edge.npu_to_npu() {
        "npu"
    } else {
        edge.producer.as_str()
    };
    let mut line = format!("[{}] from {from}: {}", edge.binding, edge.verdict);
    if !edge.packed() && !edge.reason.is_empty() {
        line.push_str(&format!(" ({})", edge.reason));
    }
    line
}

/// One dispatch site, as a node's row lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    /// `npu`, `cpu` or `gpu`.
    pub device: String,
    pub executable: String,
    /// The export, without the `@`.
    pub export: String,
    /// IREE fused the node into a dispatch rooted at another node.
    pub fused: bool,
    /// The IREE microkernels the executable calls.
    pub ukernels: Vec<String>,
    /// What the dispatch's location says, for one that names no node.
    pub location: String,
    /// In an initializer: it runs once, when the module loads.
    pub at_load: bool,
    /// How many identical dispatch sites this line stands for.
    pub count: usize,
}

impl Site {
    /// The export, with its executable in front when the export's name does
    /// not already carry it: a Rocket export is the same for every shape, and
    /// the executable names the variant.
    pub fn name(&self) -> String {
        if self.executable.is_empty() || self.export.starts_with(self.executable.as_str()) {
            self.export.clone()
        } else {
            format!("{}::{}", self.executable, self.export)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub name: String,
    pub op_type: String,
    pub ran_on: Effective,
    /// Computed from constants alone: folded at compile time.
    pub constant: bool,
    pub sites: Vec<Site>,
    pub decisions: Vec<NodeDecision>,
    pub layout: Vec<NodeEdge>,
}

/// The table for one graph: the module's, or one shape-set body's.
#[derive(Clone, Debug)]
pub struct NodeTable {
    pub body: Option<String>,
    /// What the fallback device is called (`cpu`, or `gpu` for `--gpu`).
    pub fallback: String,
    pub rows: Vec<Row>,
    /// Dispatches whose location names no node of the graph.
    pub unattributed: Vec<Site>,
}

/// One table per outcome: the module's, or each shape-set body's.
pub fn build(
    graphs: &Graphs,
    outcomes: &[Outcome],
    report: &PlacementReport,
    records: Records<'_>,
) -> Vec<NodeTable> {
    outcomes
        .iter()
        .map(|outcome| {
            let graph = outcome
                .body
                .as_ref()
                .and_then(|body| graphs.bodies.iter().find(|(b, _)| b == body))
                .map(|(_, graph)| graph)
                .unwrap_or(&graphs.graph);
            table(graph, outcome, report, records)
        })
        .collect()
}

pub fn table(
    graph: &Graph,
    outcome: &Outcome,
    report: &PlacementReport,
    records: Records<'_>,
) -> NodeTable {
    // A shape set's bodies share every location; a record belongs to a body
    // by its function.
    let mine = |function: &str| {
        outcome
            .body
            .as_deref()
            .is_none_or(|body| in_body(function, body))
    };
    let mut decisions: HashMap<&str, Vec<NodeDecision>> = HashMap::new();
    for (i, d) in records.decisions.decisions.iter().enumerate() {
        if mine(&d.function) {
            decisions
                .entry(d.location.as_str())
                .or_default()
                .push(NodeDecision {
                    candidate: Some(i),
                    uncovered: None,
                    lines: decision_lines(d, false),
                });
        }
    }
    for (i, d) in records.decisions.uncovered.iter().enumerate() {
        if mine(&d.function) {
            decisions
                .entry(d.location.as_str())
                .or_default()
                .push(NodeDecision {
                    candidate: None,
                    uncovered: Some(i),
                    lines: decision_lines(d, true),
                });
        }
    }
    let mut edges: HashMap<&str, Vec<NodeEdge>> = HashMap::new();
    for (i, edge) in records.layout.edges.iter().enumerate() {
        if mine(&edge.function) {
            edges
                .entry(edge.location.as_str())
                .or_default()
                .push(NodeEdge {
                    edge: i,
                    line: edge_line(edge),
                });
        }
    }
    let site = |k: usize, fused: bool| {
        let dispatch = &outcome.dispatches[k];
        Site {
            device: outcome
                .dispatch_ran_on
                .get(k)
                .map(|d| d.label(&outcome.fallback))
                .unwrap_or_default(),
            executable: dispatch.executable.clone(),
            export: dispatch
                .entry_point
                .trim_start_matches('@')
                .trim_matches('"')
                .to_string(),
            fused,
            ukernels: report.ukernels_of(&dispatch.executable).to_vec(),
            location: if dispatch.nodes.is_empty() && dispatch.body_nodes.is_empty() {
                dispatch.describe()
            } else {
                String::new()
            },
            at_load: dispatch.function.is_empty(),
            count: 1,
        }
    };
    // Node name -> (dispatch, fused) in program order. A dispatch rooted at
    // a node is not listed again as fused into it.
    let mut by_node: HashMap<&str, Vec<(usize, bool)>> = HashMap::new();
    let mut fused_seen: std::collections::HashSet<(&str, &str, &str)> = Default::default();
    for (k, dispatch) in outcome.dispatches.iter().enumerate() {
        for name in &dispatch.nodes {
            by_node.entry(name.as_str()).or_default().push((k, false));
        }
        for name in &dispatch.body_nodes {
            if !dispatch.nodes.contains(name)
                && fused_seen.insert((
                    name.as_str(),
                    dispatch.executable.as_str(),
                    dispatch.entry_point.as_str(),
                ))
            {
                by_node.entry(name.as_str()).or_default().push((k, true));
            }
        }
    }
    let rows = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let mut sites: Vec<Site> = Vec::new();
            for &(k, fused) in by_node.get(node.name.as_str()).into_iter().flatten() {
                let next = site(k, fused);
                match sites.iter_mut().find(|s| {
                    Site {
                        count: 1,
                        ..(*s).clone()
                    } == next
                }) {
                    Some(same) => same.count += 1,
                    None => sites.push(next),
                }
            }
            Row {
                name: node.name.clone(),
                op_type: node.op_type.clone(),
                ran_on: outcome.ran_on.get(i).copied().unwrap_or(Effective {
                    device: RanOn::Folded,
                    folded: true,
                    guessed: false,
                }),
                constant: outcome.constant.get(i).copied().unwrap_or(false),
                sites,
                decisions: decisions.remove(node.name.as_str()).unwrap_or_default(),
                layout: edges.remove(node.name.as_str()).unwrap_or_default(),
            }
        })
        .collect();
    let named: std::collections::HashSet<&str> =
        graph.nodes.iter().map(|n| n.name.as_str()).collect();
    let unattributed = outcome
        .dispatches
        .iter()
        .enumerate()
        .filter(|(_, d)| {
            !d.nodes
                .iter()
                .chain(&d.body_nodes)
                .any(|n| named.contains(n.as_str()))
        })
        .map(|(k, _)| site(k, false))
        .collect();
    NodeTable {
        body: outcome.body.clone(),
        fallback: outcome.fallback.clone(),
        rows,
        unattributed,
    }
}

impl NodeTable {
    fn count(&self, device: RanOn) -> usize {
        self.rows
            .iter()
            .filter(|r| !r.constant && !r.ran_on.folded && r.ran_on.device == device)
            .count()
    }

    pub fn render(&self) -> String {
        let listed: Vec<&Row> = self.rows.iter().filter(|r| !r.constant).collect();
        let folded = listed.iter().filter(|r| r.ran_on.folded).count();
        let gpu = self.count(RanOn::Gpu);
        let mut out = format!(
            "Nodes{} ({} ONNX node(s): {} on the NPU, {} on the {}{}, {} folded into a \
             neighbour's dispatch; {} constant-only node(s) not listed):\n",
            self.body
                .as_ref()
                .map(|b| format!(" in @{b}"))
                .unwrap_or_default(),
            listed.len(),
            self.count(RanOn::Npu),
            self.count(RanOn::Fallback),
            self.fallback.to_uppercase(),
            if gpu > 0 {
                format!(", {gpu} on the GPU")
            } else {
                String::new()
            },
            folded,
            self.rows.len() - listed.len(),
        );
        let width = listed.iter().map(|r| r.name.len()).max().unwrap_or(0);
        let op_width = listed.iter().map(|r| r.op_type.len()).max().unwrap_or(0);
        for row in listed {
            out.push_str(&format!(
                "    {:width$}  {:op_width$}  {}\n",
                row.name,
                row.op_type,
                row.ran_on.label(&self.fallback)
            ));
            for site in &row.sites {
                out.push_str(&render_site(site));
            }
        }
        if !self.unattributed.is_empty() {
            out.push_str(&format!(
                "  {} dispatch(es) name no ONNX node (compiler-made: layout, casts, \
                 initializers):\n",
                self.unattributed.len()
            ));
            for site in &self.unattributed {
                out.push_str(&render_site(site));
            }
        }
        out
    }

    fn json_rows(&self, out: &mut Vec<String>) {
        let body = self
            .body
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_string());
        for row in &self.rows {
            let device = match row.ran_on.device {
                RanOn::Folded => "null".to_string(),
                d => json_string(&d.label(&self.fallback)),
            };
            let index = |i: Option<usize>| i.map_or("null".to_string(), |i| i.to_string());
            let decisions: Vec<String> = row
                .decisions
                .iter()
                .map(|d| {
                    format!(
                        "{{\"candidate\": {}, \"uncovered\": {}, \"lines\": [{}]}}",
                        index(d.candidate),
                        index(d.uncovered),
                        d.lines
                            .iter()
                            .map(|l| json_string(l))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
                .collect();
            let layout: Vec<String> = row
                .layout
                .iter()
                .map(|e| {
                    format!(
                        "{{\"edge\": {}, \"line\": {}}}",
                        e.edge,
                        json_string(&e.line)
                    )
                })
                .collect();
            out.push(format!(
                "    {{\"body\": {body}, \"name\": {}, \"op_type\": {}, \"device\": {device}, \
                 \"folded\": {}, \"guessed\": {}, \"constant\": {}, \"dispatches\": [{}], \
                 \"decisions\": [{}], \"layout\": [{}]}}",
                json_string(&row.name),
                json_string(&row.op_type),
                row.ran_on.folded,
                row.ran_on.guessed,
                row.constant,
                row.sites
                    .iter()
                    .map(site_json)
                    .collect::<Vec<_>>()
                    .join(", "),
                decisions.join(", "),
                layout.join(", ")
            ));
        }
    }
}

fn render_site(site: &Site) -> String {
    let mut line = format!("        {:<3}  {}", site.device, site.name());
    if site.count > 1 {
        line.push_str(&format!(" x{}", site.count));
    }
    if site.at_load {
        line.push_str("  (at load)");
    }
    if site.fused {
        line.push_str("  (fused in)");
    }
    if !site.ukernels.is_empty() {
        line.push_str(&format!("  ukernels: {}", site.ukernels.join(", ")));
    }
    if !site.location.is_empty() {
        line.push_str(&format!("  @ {}", site.location));
    }
    line.push('\n');
    line
}

fn site_json(site: &Site) -> String {
    format!(
        "{{\"device\": {}, \"executable\": {}, \"export\": {}, \"fused\": {}, \
         \"at_load\": {}, \"count\": {}, \"ukernels\": [{}]}}",
        json_string(&site.device),
        json_string(&site.executable),
        json_string(&site.export),
        site.fused,
        site.at_load,
        site.count,
        site.ukernels
            .iter()
            .map(|u| json_string(u))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// What the tables show of the other records: indices of the candidates,
/// uncovered contractions and layout edges some row carries. The audit
/// leaves these out of its own sections when the tables were drawn.
#[derive(Debug, Default)]
pub struct Attributed {
    pub candidates: HashSet<usize>,
    pub uncovered: HashSet<usize>,
    pub edges: HashSet<usize>,
}

pub fn attributed(tables: &[NodeTable]) -> Attributed {
    let mut shown = Attributed::default();
    for row in tables.iter().flat_map(|t| &t.rows) {
        for d in &row.decisions {
            shown.candidates.extend(d.candidate);
            shown.uncovered.extend(d.uncovered);
        }
        shown.edges.extend(row.layout.iter().map(|e| e.edge));
    }
    shown
}

/// Every table, one after another.
pub fn render(tables: &[NodeTable]) -> String {
    tables.iter().map(NodeTable::render).collect()
}

/// `"nodes"` and `"unattributed_dispatches"` for `--report-json`: one entry
/// per node of every table (constant-only ones included, marked), each
/// naming its shape-set `body`, or `null`.
pub fn to_json(tables: &[NodeTable]) -> String {
    let mut rows = Vec::new();
    for table in tables {
        table.json_rows(&mut rows);
    }
    let mut unattributed = Vec::new();
    for table in tables {
        let body = table
            .body
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_string());
        for site in &table.unattributed {
            let fields = site_json(site);
            unattributed.push(format!(
                "    {{\"body\": {body}, \"location\": {}, {}",
                json_string(&site.location),
                &fields[1..]
            ));
        }
    }
    format!(
        "  \"nodes\": [\n{}\n  ],\n  \"unattributed_dispatches\": [\n{}\n  ]",
        rows.join(",\n"),
        unattributed.join(",\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        placement::{Node, Source},
        sections::{Devices, Dispatch, outcome},
    };

    fn node(name: &str, op: &str, operands: Vec<Source>) -> Node {
        Node {
            name: name.to_string(),
            op_type: op.to_string(),
            operands,
            ..Default::default()
        }
    }

    /// input -> Conv -> Clip -> Gemm -> Softmax, the Clip's bound a Cast of
    /// a constant.
    fn graph() -> Graph {
        Graph {
            nodes: vec![
                node("/w/Cast", "Cast", vec![]),
                node("/a/Conv", "Conv", vec![Source::Input(0)]),
                node(
                    "/a/Clip",
                    "Clip",
                    vec![Source::Node(1, 0), Source::Node(0, 0)],
                ),
                node("/head/Gemm", "Gemm", vec![Source::Node(2, 0)]),
                node("/head/Softmax", "Softmax", vec![Source::Node(3, 0)]),
            ],
            inputs: vec!["input".to_string()],
            ..Default::default()
        }
    }

    fn dispatch(device: &str, executable: &str, export: &str, nodes: &[&str]) -> Dispatch {
        Dispatch {
            device: device.to_string(),
            entry_point: format!("@{export}"),
            executable: executable.to_string(),
            nodes: nodes.iter().map(|n| n.to_string()).collect(),
            body_nodes: vec![],
            positions: vec![],
            function: "main_graph$async".to_string(),
        }
    }

    fn devices() -> Devices {
        Devices {
            rocket: "rocket_device".to_string(),
            fallback: "cpu".to_string(),
            gpu_section: None,
        }
    }

    fn sample() -> NodeTable {
        let mut softmax = dispatch(
            "cpu_device",
            "main_graph$async_dispatch_2",
            "main_graph$async_dispatch_2_softmax_10xf32",
            &["/head/Softmax"],
        );
        softmax.body_nodes = vec!["/head/Softmax".to_string(), "/head/Gemm".to_string()];
        let mut transpose = dispatch(
            "cpu_device",
            "main_graph$async_dispatch_0",
            "main_graph$async_dispatch_0_transpose",
            &[],
        );
        transpose.positions = vec!["model.mlir:3:5".to_string()];
        let dispatches = vec![
            transpose,
            dispatch(
                "rocket_device",
                "rocket_dynamic_relu_executable",
                "rocket_dynamic_conv2d",
                &["/a/Conv"],
            ),
            dispatch(
                "cpu_device",
                "main_graph$async_dispatch_1",
                "main_graph$async_dispatch_1_matmul_1x10x64_f32",
                &["/head/Gemm"],
            ),
            softmax,
        ];
        let report = PlacementReport::scan(
            r#"
  hal.executable private @main_graph$async_dispatch_1 attributes {rocket.final = "cpu"} {
          %1 = llvm.call @iree_uk_mmt4d(%a) : (!llvm.ptr) -> i32
  }
"#,
        );
        let decisions = DecisionRecord {
            decisions: vec![
                Decision {
                    function: "main_graph$async".to_string(),
                    kind: "dense_conv2d".to_string(),
                    layout: "nhwc".to_string(),
                    shape: "32x32 Cin 16 Cout 32 k3x3 s1".to_string(),
                    precision: "fp16".to_string(),
                    decision: "direct".to_string(),
                    limit: "none".to_string(),
                    location: "/a/Conv".to_string(),
                    ..Default::default()
                },
                Decision {
                    function: "main_graph$async".to_string(),
                    kind: "matmul".to_string(),
                    layout: "row_major".to_string(),
                    shape: "1x64 x 64x10".to_string(),
                    precision: "fp16".to_string(),
                    decision: "cpu".to_string(),
                    status: "unvalidated_configuration".to_string(),
                    limit: "validation".to_string(),
                    location: "/head/Gemm".to_string(),
                    ..Default::default()
                },
                Decision {
                    location: "model.mlir:9:3".to_string(),
                    decision: "direct".to_string(),
                    ..Default::default()
                },
            ],
            uncovered: vec![],
        };
        let layout = LayoutRecord {
            edges: vec![LayoutEdge {
                function: "main_graph$async".to_string(),
                site: "rocket_dynamic_relu_executable::rocket_dynamic_conv2d".to_string(),
                kind: "conv2d".to_string(),
                binding: 0,
                producer: "argument".to_string(),
                verdict: "dense".to_string(),
                reason: "the value is a function argument".to_string(),
                location: "/a/Conv".to_string(),
            }],
            sites: vec![],
        };
        table(
            &graph(),
            &outcome(&graph(), &dispatches, &devices()),
            &report,
            Records {
                decisions: &decisions,
                layout: &layout,
            },
        )
    }

    /// The decision record and the layout record name nodes by location:
    /// each lands on its node's row, and one that names no node on none.
    #[test]
    fn decisions_and_layout_edges_join_their_nodes() {
        let t = sample();
        assert_eq!(
            t.rows[1].decisions,
            vec![NodeDecision {
                candidate: Some(0),
                uncovered: None,
                lines: vec![
                    "Rocket, direct [fp16]".to_string(),
                    "dense_conv2d nhwc 32x32 Cin 16 Cout 32 k3x3 s1".to_string(),
                ],
            }]
        );
        assert_eq!(
            t.rows[3].decisions[0].lines[0],
            "CPU [unvalidated_configuration] [fp16]"
        );
        assert_eq!(
            t.rows[1].layout,
            vec![NodeEdge {
                edge: 0,
                line: "[0] from argument: dense (the value is a function argument)".to_string(),
            }]
        );
        let shown = attributed(&[t]);
        assert_eq!(shown.candidates, HashSet::from([0, 1]));
        assert_eq!(shown.edges, HashSet::from([0]));
    }

    /// A shape set's bodies share every location: a body's row takes only
    /// the records of its own function.
    #[test]
    fn a_shape_set_body_takes_only_its_own_records() {
        let graph = graph();
        let decision = |function: &str| Decision {
            function: function.to_string(),
            location: "/a/Conv".to_string(),
            decision: "direct".to_string(),
            ..Default::default()
        };
        let decisions = DecisionRecord {
            decisions: vec![
                decision("main_graph$224x224$async"),
                decision("main_graph$160x192$async"),
            ],
            uncovered: vec![],
        };
        let mut body = outcome(&graph, &[], &devices());
        body.body = Some("main_graph$160x192".to_string());
        let t = table(
            &graph,
            &body,
            &PlacementReport::default(),
            Records {
                decisions: &decisions,
                layout: &LayoutRecord::default(),
            },
        );
        assert_eq!(t.rows[1].decisions.len(), 1);
        assert_eq!(t.rows[1].decisions[0].candidate, Some(1));
    }

    #[test]
    fn each_node_lists_the_dispatches_that_run_it() {
        let t = sample();
        let conv = &t.rows[1];
        assert_eq!(conv.ran_on.label("cpu"), "npu");
        assert_eq!(conv.sites.len(), 1);
        assert_eq!(
            conv.sites[0].name(),
            "rocket_dynamic_relu_executable::rocket_dynamic_conv2d"
        );
        let gemm = &t.rows[3];
        assert_eq!(gemm.ran_on.label("cpu"), "cpu");
        assert_eq!(
            gemm.sites
                .iter()
                .map(|s| (s.name(), s.fused))
                .collect::<Vec<_>>(),
            vec![
                (
                    "main_graph$async_dispatch_1_matmul_1x10x64_f32".to_string(),
                    false
                ),
                (
                    "main_graph$async_dispatch_2_softmax_10xf32".to_string(),
                    true
                ),
            ]
        );
        assert_eq!(gemm.sites[0].ukernels, ["iree_uk_mmt4d"]);
        assert!(gemm.sites[1].ukernels.is_empty());
    }

    /// The Clip's other producer is a constant: it ran nowhere, so the
    /// Clip's device is its convolution's, known rather than guessed.
    #[test]
    fn a_node_without_a_dispatch_is_folded_onto_its_producer() {
        let t = sample();
        let clip = &t.rows[2];
        assert!(clip.sites.is_empty());
        assert!(!clip.constant);
        assert_eq!(clip.ran_on.label("cpu"), "npu (folded)");
        assert!(t.rows[0].constant, "a cast of a constant has no operands");
    }

    #[test]
    fn the_text_counts_and_lists_every_non_constant_node() {
        let text = sample().render();
        assert!(
            text.starts_with(
                "Nodes (4 ONNX node(s): 1 on the NPU, 2 on the CPU, 1 folded into a \
                 neighbour's dispatch; 1 constant-only node(s) not listed):\n"
            ),
            "{text}"
        );
        assert!(!text.contains("/w/Cast"), "{text}");
        assert!(
            text.contains(
                "        cpu  main_graph$async_dispatch_1_matmul_1x10x64_f32  ukernels: iree_uk_mmt4d\n"
            ),
            "{text}"
        );
        assert!(
            text.contains("        cpu  main_graph$async_dispatch_2_softmax_10xf32  (fused in)\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "  1 dispatch(es) name no ONNX node (compiler-made: layout, casts, initializers):\n\
                 \x20       cpu  main_graph$async_dispatch_0_transpose  @ model.mlir:3:5\n"
            ),
            "{text}"
        );
    }

    /// Two convolutions share one deduplicated executable, whose body names
    /// only the first one's input Cast: the Cast is fused into the executable
    /// once, not at every site. A node rooted at both sites gets one line,
    /// counted.
    #[test]
    fn a_shared_executables_body_names_a_node_once() {
        let graph = Graph {
            nodes: vec![
                node("/a/Cast", "Cast", vec![Source::Input(0)]),
                node("/a/Conv", "Conv", vec![Source::Node(0, 0)]),
            ],
            inputs: vec!["input".to_string()],
            ..Default::default()
        };
        let mut shared = dispatch("cpu_device", "d_7", "d_7_matmul", &["/a/Conv"]);
        shared.body_nodes = vec!["/a/Conv".to_string(), "/a/Cast".to_string()];
        let dispatches = vec![shared.clone(), shared];
        let t = table(
            &graph,
            &outcome(&graph, &dispatches, &devices()),
            &PlacementReport::default(),
            Records {
                decisions: &DecisionRecord::default(),
                layout: &LayoutRecord::default(),
            },
        );
        assert_eq!(t.rows[0].sites.len(), 1, "{:?}", t.rows[0].sites);
        assert!(t.rows[0].sites[0].fused);
        assert_eq!(t.rows[0].sites[0].count, 1);
        assert_eq!(t.rows[1].sites.len(), 1);
        assert_eq!(t.rows[1].sites[0].count, 2);
        assert!(t.render().contains("        cpu  d_7_matmul x2\n"));
    }

    #[test]
    fn the_json_has_one_entry_per_node_and_parses() {
        let json = format!("{{\n{}\n}}", to_json(&[sample()]));
        assert!(json.contains(
            "{\"body\": null, \"name\": \"/a/Clip\", \"op_type\": \"Clip\", \"device\": \"npu\", \
             \"folded\": true, \"guessed\": false, \"constant\": false, \"dispatches\": [], \
             \"decisions\": [], \"layout\": []}"
        ));
        assert!(json.contains(
            "{\"body\": null, \"location\": \"model.mlir:3:5\", \"device\": \"cpu\", \
             \"executable\": \"main_graph$async_dispatch_0\""
        ));
        assert_eq!(json.matches("\"op_type\"").count(), 5);
    }
}
