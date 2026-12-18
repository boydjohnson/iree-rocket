//! Placement rules: `--place` (agent-docs/device-placement-design.md,
//! "Section selectors", Phase 2).
//!
//! A rule is one line: a device, an optional numerics choice, a selector.
//!
//! ```text
//! # device [numerics]  selector
//! npu  int8   nodes: /features/*              # glob over ONNX node names
//! cpu         op: Softmax                     # every node of an op type
//! gpu  fp16   between: /blocks.3/Add_output_0 -> /head/Gemm_output_0
//! ```
//!
//! Rules are resolved here, in the driver, against the module as it is right
//! after parsing. At that point an ONNX import is still one
//! `torch.operator "onnx.<Op>"` per node, carrying the node's name as its
//! location, with the graph's edges as SSA uses. By the transform spec's
//! preprocessing, op types are gone (a Conv is a `linalg` op) and tensor names
//! never existed in the IR, so this is the one point where every selector can
//! be answered. ONNX tensor names come from `rocket.onnx.node_outputs`, which
//! `tools/import_onnx_named.py` writes on the module: node name -> its output
//! tensor names, in result order.
//!
//! Semantics:
//! - **The last matching rule wins**, and the audit prints the rule behind
//!   each node (decision 1).
//! - **A rule that matches nothing is an error**, so a typo in a name can't
//!   silently place nothing.
//! - **A rule naming a device outside the device set is an error.**
//! - `onnx.Constant` ops (every initializer, and Constant nodes) are data,
//!   not placeable nodes: a constant goes where its consumer goes.
//! - `between: S1, S2 -> E1, E2` selects every node on a path from a start
//!   tensor to an end tensor: nodes that consume a start tensor, or something
//!   computed from one, *and* produce an end tensor, or something an end
//!   tensor is computed from. A start tensor's producer is outside the
//!   selection (the tensor is the boundary); an end tensor's producer is
//!   inside it.
//!
//! Applying the result to the IR (sections, transfers, per-device admission)
//! is Phase 2's next step. For now, `audit` prints the resolution and
//! `compile` refuses `--place` rather than ignore it.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    ffi::c_void,
    fmt, fs,
    path::Path,
};

use crate::{
    compiler::mlir::{MlirApi, MlirAttribute, MlirLocation, MlirOperation, MlirStringRef},
    devices::DeviceSet,
};

/// The module attribute `tools/import_onnx_named.py` writes: node name ->
/// array of its output tensor names, in result order.
pub const NODE_OUTPUTS_ATTR: &str = "rocket.onnx.node_outputs";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Device {
    Npu,
    Cpu,
    Gpu,
}

impl Device {
    fn parse(word: &str) -> Option<Self> {
        match word {
            "npu" => Some(Device::Npu),
            "cpu" => Some(Device::Cpu),
            "gpu" => Some(Device::Gpu),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Device::Npu => "npu",
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
        }
    }

    fn in_set(self, set: DeviceSet) -> bool {
        match self {
            Device::Npu => set.npu,
            Device::Cpu => set.cpu,
            Device::Gpu => set.gpu,
        }
    }
}

/// The numerics words contract 2 uses. Phase 3 acts on them; until then a
/// rule's choice is recorded and printed, not applied.
const NUMERICS: &[&str] = &["fp16", "int8", "f32"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selector {
    /// Any of these globs over node names.
    Nodes(Vec<String>),
    /// Any of these ONNX op types (`Softmax`, not `onnx.Softmax`).
    Op(Vec<String>),
    /// Every node on a path from a start tensor to an end tensor.
    Between {
        starts: Vec<String>,
        ends: Vec<String>,
    },
}

impl fmt::Display for Selector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Selector::Nodes(globs) => write!(f, "nodes: {}", globs.join(" ")),
            Selector::Op(ops) => write!(f, "op: {}", ops.join(" ")),
            Selector::Between { starts, ends } => {
                write!(f, "between: {} -> {}", starts.join(", "), ends.join(", "))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    /// Where the rule came from: `rules.txt:3`, or `--place #2`.
    pub origin: String,
    pub device: Device,
    pub numerics: Option<String>,
    pub selector: Selector,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.device.name())?;
        if let Some(numerics) = &self.numerics {
            write!(f, " {numerics}")?;
        }
        write!(f, " {} ({})", self.selector, self.origin)
    }
}

/// Parses one rule. `origin` says where it came from, for every message.
pub fn parse_rule(text: &str, origin: &str) -> Result<Rule, String> {
    let fail = |why: String| format!("{origin}: {why}: `{}`", text.trim());
    let text = text.trim();
    let (device_word, rest) = split_word(text);
    let device = Device::parse(device_word).ok_or_else(|| {
        fail(format!(
            "a rule starts with a device (npu, cpu or gpu), not `{device_word}`"
        ))
    })?;
    let (mut word, mut rest) = split_word(rest);
    let mut numerics = None;
    if !word.is_empty() && !word.ends_with(':') {
        if !NUMERICS.contains(&word) {
            return Err(fail(format!(
                "`{word}` is neither a numerics choice ({}) nor a selector \
                 (nodes:, op:, between:)",
                NUMERICS.join(", ")
            )));
        }
        numerics = Some(word.to_string());
        (word, rest) = split_word(rest);
    }
    let selector = match word {
        "nodes:" => {
            let globs: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
            if globs.is_empty() {
                return Err(fail("`nodes:` needs at least one glob".to_string()));
            }
            Selector::Nodes(globs)
        }
        "op:" => {
            let ops: Vec<String> = rest
                .split_whitespace()
                .map(|op| op.strip_prefix("onnx.").unwrap_or(op).to_string())
                .collect();
            if ops.is_empty() {
                return Err(fail("`op:` needs at least one op type".to_string()));
            }
            Selector::Op(ops)
        }
        "between:" => {
            let Some((starts, ends)) = rest.split_once("->") else {
                return Err(fail(
                    "`between:` wants `START[, START...] -> END[, END...]`".to_string(),
                ));
            };
            let list = |side: &str| -> Vec<String> {
                side.split(',')
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(str::to_string)
                    .collect()
            };
            let (starts, ends) = (list(starts), list(ends));
            if starts.is_empty() || ends.is_empty() {
                return Err(fail(
                    "`between:` needs at least one start and one end tensor".to_string(),
                ));
            }
            Selector::Between { starts, ends }
        }
        "" => return Err(fail("a rule needs a selector".to_string())),
        other => {
            return Err(fail(format!(
                "unknown selector `{other}`; one of nodes:, op:, between:"
            )));
        }
    };
    Ok(Rule {
        origin: origin.to_string(),
        device,
        numerics,
        selector,
    })
}

fn split_word(text: &str) -> (&str, &str) {
    let text = text.trim_start();
    match text.find(char::is_whitespace) {
        Some(end) => (&text[..end], text[end..].trim_start()),
        None => (text, ""),
    }
}

/// Every rule from the `--place` values, in order. A value with whitespace in
/// it is a rule; anything else is a file of rules, one per line, `#` to the
/// end of a line a comment.
pub fn load_rules(values: &[String]) -> Result<Vec<Rule>, String> {
    let mut rules = Vec::new();
    for (i, value) in values.iter().enumerate() {
        if value.trim().contains(char::is_whitespace) {
            rules.push(parse_rule(value, &format!("--place #{}", i + 1))?);
            continue;
        }
        let path = Path::new(value);
        let text = fs::read_to_string(path).map_err(|err| {
            format!(
                "--place {value}: not a rule (a rule has a device and a selector) and \
                 not a readable file: {err}"
            )
        })?;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| value.clone());
        for (line_no, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            rules.push(parse_rule(line, &format!("{name}:{}", line_no + 1))?);
        }
    }
    Ok(rules)
}

/// `*` is any run of characters, `/` included; `?` is any one character.
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pattern.chars().collect(), text.chars().collect());
    let (mut pi, mut ti) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Where an operand of a node comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// Result `.1` of node `.0`.
    Node(usize, usize),
    /// A graph input, by argument number.
    Input(usize),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub operands: Vec<Source>,
    /// Each result's type as printed (`!torch.vtensor<[1,32,112,112],f16>`).
    pub result_types: Vec<String>,
    /// Each result's ONNX tensor name, when the import recorded them.
    pub outputs: Vec<String>,
    /// The op's file position, `path:line:col`, as a decision record prints
    /// a location that has no ONNX node name; empty when it has none.
    pub position: String,
}

/// Bytes in a `!torch.vtensor<[d0,d1,...],dtype>`; `None` for a symbolic
/// extent or a type this doesn't know.
pub fn tensor_bytes(ty: &str) -> Option<u64> {
    let inner = ty.strip_prefix("!torch.vtensor<[")?;
    let (dims, rest) = inner.split_once("],")?;
    let dtype = rest.strip_suffix('>')?;
    let element: u64 = match dtype {
        "f64" | "si64" | "ui64" | "i64" => 8,
        "f32" | "si32" | "ui32" | "i32" => 4,
        "f16" | "bf16" | "si16" | "ui16" | "i16" => 2,
        "si8" | "ui8" | "i8" | "i1" => 1,
        _ => return None,
    };
    let mut count = 1u64;
    for dim in dims.split(',').filter(|d| !d.is_empty()) {
        count = count.checked_mul(dim.trim().parse::<u64>().ok()?)?;
    }
    count.checked_mul(element)
}

/// The ONNX graph as the module shows it right after parsing.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    /// Placeable nodes, in program order.
    pub nodes: Vec<Node>,
    /// Graph input names, by argument number.
    pub inputs: Vec<String>,
    /// ONNX tensor name -> where it is computed: graph inputs always, node
    /// outputs when the import recorded `rocket.onnx.node_outputs`.
    pub tensors: HashMap<String, Source>,
    /// Whether it did.
    pub has_node_outputs: bool,
}

impl Graph {
    fn tensor(&self, name: &str, rule: &Rule) -> Result<Source, String> {
        if !self.has_node_outputs {
            return Err(format!(
                "{}: `between:` needs ONNX tensor names, and this module has none: \
                 re-import it with `rocket import`, which records them",
                rule.origin
            ));
        }
        self.tensors.get(name).copied().ok_or_else(|| {
            format!(
                "{}: no tensor `{name}` in the model (rule `{rule}`)",
                rule.origin
            )
        })
    }

    fn select(&self, rule: &Rule) -> Result<Vec<usize>, String> {
        Ok(match &rule.selector {
            Selector::Nodes(globs) => (0..self.nodes.len())
                .filter(|&i| globs.iter().any(|g| glob_matches(g, &self.nodes[i].name)))
                .collect(),
            Selector::Op(ops) => (0..self.nodes.len())
                .filter(|&i| ops.contains(&self.nodes[i].op_type))
                .collect(),
            Selector::Between { starts, ends } => {
                let starts: HashSet<Source> = starts
                    .iter()
                    .map(|t| self.tensor(t, rule))
                    .collect::<Result<_, _>>()?;
                let ends: HashSet<Source> = ends
                    .iter()
                    .map(|t| self.tensor(t, rule))
                    .collect::<Result<_, _>>()?;
                let after = self.downstream_of(&starts);
                let before = self.upstream_of(&ends);
                (0..self.nodes.len())
                    .filter(|i| after.contains(i) && before.contains(i))
                    .collect()
            }
        })
    }

    /// Nodes computed from any of `tensors`.
    fn downstream_of(&self, tensors: &HashSet<Source>) -> HashSet<usize> {
        // Program order is a topological order, so one pass suffices.
        let mut after = HashSet::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if node.operands.iter().any(|operand| {
                tensors.contains(operand)
                    || matches!(operand, Source::Node(p, _) if after.contains(p))
            }) {
                after.insert(i);
            }
        }
        after
    }

    /// Nodes producing any of `tensors`, or anything they are computed from.
    fn upstream_of(&self, tensors: &HashSet<Source>) -> HashSet<usize> {
        let mut before = HashSet::new();
        let mut queue: VecDeque<usize> = tensors
            .iter()
            .filter_map(|t| match t {
                Source::Node(p, _) => Some(*p),
                Source::Input(_) => None,
            })
            .collect();
        while let Some(i) = queue.pop_front() {
            if !before.insert(i) {
                continue;
            }
            for operand in &self.nodes[i].operands {
                if let Source::Node(p, _) = operand {
                    queue.push_back(*p);
                }
            }
        }
        before
    }
}

/// The rule that placed each node, if any.
#[derive(Clone, Debug)]
pub struct Resolution {
    pub rules: Vec<Rule>,
    /// Per node of the graph, the index of the rule that placed it.
    pub placed_by: Vec<Option<usize>>,
    /// How many nodes each rule matched (before later rules overrode it).
    pub matched: Vec<usize>,
}

pub fn resolve(graph: &Graph, rules: Vec<Rule>, set: DeviceSet) -> Result<Resolution, String> {
    if !rules.is_empty() && graph.nodes.iter().all(|n| n.name.is_empty()) {
        return Err(
            "--place selects ONNX nodes by name, and this module carries none: import it \
             with `rocket import`, which keeps them"
                .to_string(),
        );
    }
    let mut placed_by = vec![None; graph.nodes.len()];
    let mut matched = Vec::with_capacity(rules.len());
    for (index, rule) in rules.iter().enumerate() {
        if !rule.device.in_set(set) {
            return Err(format!(
                "{}: rule `{rule}` places nodes on the {}, which is not in the device \
                 set `{}`",
                rule.origin,
                rule.device.name(),
                set.spelling()
            ));
        }
        let selected = graph.select(rule)?;
        if selected.is_empty() {
            return Err(format!(
                "{}: rule `{rule}` matches no node, so it would place nothing",
                rule.origin
            ));
        }
        matched.push(selected.len());
        for node in selected {
            placed_by[node] = Some(index);
        }
    }
    Ok(Resolution {
        rules,
        placed_by,
        matched,
    })
}

impl Resolution {
    /// The audit's table: every node, the device and numerics it was given,
    /// and the rule that gave them; `default` for the rest. With outcomes,
    /// where each node ran: once when every shape-set body agrees, per body
    /// when they do not. With int8 sections (`quantized`, node -> what
    /// `rocket-quantize` did with it), that too.
    pub fn render(
        &self,
        graph: &Graph,
        outcomes: &[crate::sections::Outcome],
        quantized: &BTreeMap<String, String>,
    ) -> String {
        let placed = self.placed_by.iter().filter(|r| r.is_some()).count();
        let mut out = format!(
            "Placement rules ({} rule(s); {} of {} node(s) placed by a rule, the rest by \
             the default policy; last matching rule wins):\n",
            self.rules.len(),
            placed,
            graph.nodes.len()
        );
        for (rule, matched) in self.rules.iter().zip(&self.matched) {
            out.push_str(&format!("  {rule}: matched {matched} node(s)\n"));
        }
        let width = graph.nodes.iter().map(|n| n.name.len()).max().unwrap_or(0);
        let op_width = graph
            .nodes
            .iter()
            .map(|n| n.op_type.len())
            .max()
            .unwrap_or(0);
        for (index, (node, rule)) in graph.nodes.iter().zip(&self.placed_by).enumerate() {
            let ran = ran_on_label(outcomes, index);
            let placement = match rule {
                Some(i) => {
                    let rule = &self.rules[*i];
                    format!(
                        "{} {} {}",
                        rule.device.name(),
                        rule.numerics.as_deref().unwrap_or("-"),
                        rule.origin
                    )
                }
                None => "default".to_string(),
            };
            let quantize = quantized
                .get(&node.name)
                .map(|q| format!("  [{q}]"))
                .unwrap_or_default();
            out.push_str(&format!(
                "    {:width$}  {:op_width$}  {placement}{ran}{quantize}\n",
                node.name, node.op_type
            ));
        }
        out
    }

    /// `"node_placement"` for `--report-json`. `ran_on` is a string for a
    /// module with one graph, and an object from body to string for a shape
    /// set; each boundary of a shape set names its `body`.
    pub fn to_json(
        &self,
        graph: &Graph,
        outcomes: &[crate::sections::Outcome],
        quantized: &BTreeMap<String, String>,
    ) -> String {
        use crate::audit::json_string;
        let mut out = String::from("  \"node_placement\": [\n");
        for (i, (node, rule)) in graph.nodes.iter().zip(&self.placed_by).enumerate() {
            let ran = match outcomes {
                [] => "null".to_string(),
                [o] if o.body.is_none() => json_string(&o.ran_on[i].label(&o.fallback)),
                _ => format!(
                    "{{{}}}",
                    outcomes
                        .iter()
                        .map(|o| format!(
                            "{}: {}",
                            json_string(o.body.as_deref().unwrap_or("")),
                            json_string(&o.ran_on[i].label(&o.fallback))
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            };
            let comma = if i + 1 == graph.nodes.len() { "" } else { "," };
            let (device, numerics, origin) = match rule {
                Some(r) => {
                    let rule = &self.rules[*r];
                    (
                        crate::audit::json_string(rule.device.name()),
                        rule.numerics
                            .as_deref()
                            .map(crate::audit::json_string)
                            .unwrap_or_else(|| "null".to_string()),
                        crate::audit::json_string(&rule.origin),
                    )
                }
                None => ("null".into(), "null".into(), "\"default\"".into()),
            };
            // Only with int8 sections, so no other report changes.
            let quantize = quantized
                .get(&node.name)
                .map(|q| format!(", \"quantize\": {}", json_string(q)))
                .unwrap_or_default();
            out.push_str(&format!(
                "    {{\"node\": {}, \"op\": {}, \"device\": {device}, \"numerics\": \
                 {numerics}, \"rule\": {origin}, \"ran_on\": {ran}{quantize}}}{comma}\n",
                crate::audit::json_string(&node.name),
                crate::audit::json_string(&node.op_type),
            ));
        }
        out.push_str("  ]");
        if !outcomes.is_empty() {
            let rows: Vec<String> = outcomes
                .iter()
                .flat_map(|outcome| {
                    let body = outcome
                        .body
                        .as_deref()
                        .map(|b| format!("\"body\": {}, ", json_string(b)))
                        .unwrap_or_default();
                    outcome.boundaries.iter().map(move |b| {
                        format!(
                            "    {{{body}\"tensor\": {}, \"from\": {}, \"to\": {}, \"bytes\": {}}}",
                            json_string(&b.tensor),
                            json_string(&b.from.label(&outcome.fallback)),
                            json_string(&b.to.label(&outcome.fallback)),
                            b.bytes
                                .map(|n| n.to_string())
                                .unwrap_or_else(|| "null".to_string())
                        )
                    })
                })
                .collect();
            out.push_str(",\n  \"boundaries\": [\n");
            for (i, row) in rows.iter().enumerate() {
                out.push_str(row);
                out.push_str(if i + 1 == rows.len() { "\n" } else { ",\n" });
            }
            out.push_str("  ]");
        }
        out
    }
}

/// `  runs on npu`: where node `index` ran, once when every outcome agrees,
/// else per shape-set body (`  runs on npu in @a, cpu in @b`). Empty without
/// outcomes.
fn ran_on_label(outcomes: &[crate::sections::Outcome], index: usize) -> String {
    let labels: Vec<String> = outcomes
        .iter()
        .map(|o| o.ran_on[index].label(&o.fallback))
        .collect();
    let Some(first) = labels.first() else {
        return String::new();
    };
    if labels.iter().all(|l| l == first) {
        return format!("  runs on {first}");
    }
    let per_body: Vec<String> = labels
        .iter()
        .zip(outcomes)
        .map(|(label, o)| format!("{label} in @{}", o.body.as_deref().unwrap_or("?")))
        .collect();
    format!("  runs on {}", per_body.join(", "))
}

/// The module's ONNX graph: one for a static import, one per body for a
/// shape set (`shapeset.rs`).
#[derive(Clone, Debug, Default)]
pub struct Graphs {
    /// What `--place` resolves against: the module's graph, or for a shape
    /// set the first body's. The bodies agree node for node ([`same_nodes`]),
    /// so a node index means the same node in every one of them.
    pub graph: Graph,
    /// For a shape set, each body's function name and graph, in set order;
    /// empty for any other module. The bodies differ only in their types,
    /// which is what a boundary's byte count is read from.
    pub bodies: Vec<(String, Graph)>,
}

/// Reads the ONNX graph off a freshly parsed module: every
/// `torch.operator "onnx.<Op>"` except `onnx.Constant`, its NameLoc as its
/// name, its operands traced back to nodes or graph inputs. Also reads
/// `rocket.onnx.node_outputs` and removes it, so it never rides any further
/// down the pipeline.
///
/// `bodies` names a shape set's entry functions. Each is the same ONNX file
/// pinned at another shape, so every node appears once per body under one
/// name; each body's graph is read from its own function alone, and they must
/// agree node for node.
pub fn read_graphs(
    api: &MlirApi,
    module: MlirOperation,
    bodies: &[String],
) -> Result<Graphs, String> {
    let outputs = read_node_outputs(api, module);
    if bodies.is_empty() {
        return Ok(Graphs {
            graph: read_graph_under(api, module, &outputs),
            bodies: Vec::new(),
        });
    }
    let mut read = Vec::with_capacity(bodies.len());
    for function in bodies {
        let op = top_level_function(api, module, function)
            .ok_or_else(|| format!("shape set: the module has no func.func @{function}"))?;
        let graph = read_graph_under(api, op, &outputs);
        if let Some((first, first_graph)) = read.first() {
            same_nodes(first_graph, &graph).map_err(|difference| {
                format!(
                    "shape set: @{function} is not the same graph as @{first} ({difference}), \
                     so one --place resolution cannot describe both"
                )
            })?;
        }
        read.push((function.clone(), graph));
    }
    Ok(Graphs {
        graph: read[0].1.clone(),
        bodies: read,
    })
}

/// Whether two bodies of a shape set are one graph: the same nodes in the
/// same order, with the same names, op types, edges and inputs. Types may
/// differ; that is what tells the bodies apart. The first difference, if any.
pub fn same_nodes(a: &Graph, b: &Graph) -> Result<(), String> {
    if a.inputs != b.inputs {
        return Err(format!("inputs {:?} against {:?}", a.inputs, b.inputs));
    }
    if a.nodes.len() != b.nodes.len() {
        return Err(format!(
            "{} node(s) against {}",
            a.nodes.len(),
            b.nodes.len()
        ));
    }
    for (i, (x, y)) in a.nodes.iter().zip(&b.nodes).enumerate() {
        if x.name != y.name || x.op_type != y.op_type {
            return Err(format!(
                "node {i} is {} ({}) against {} ({})",
                x.name, x.op_type, y.name, y.op_type
            ));
        }
        if x.operands != y.operands || x.outputs != y.outputs {
            return Err(format!("{} has other operands or outputs", x.name));
        }
    }
    Ok(())
}

/// The top-level `func.func @name`.
fn top_level_function(api: &MlirApi, module: MlirOperation, name: &str) -> Option<MlirOperation> {
    unsafe {
        let block = (api.mlirRegionGetFirstBlock)((api.mlirOperationGetRegion)(module, 0));
        let mut op = (api.mlirBlockGetFirstOperation)(block);
        while !op.is_null() {
            let kind = (api.mlirIdentifierStr)((api.mlirOperationGetName)(op)).to_owned_string();
            let sym = (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("sym_name"));
            if kind == "func.func"
                && !sym.is_null()
                && (api.mlirAttributeIsAString)(sym)
                && (api.mlirStringAttrGetValue)(sym).to_owned_string() == name
            {
                return Some(op);
            }
            op = (api.mlirOperationGetNextInBlock)(op);
        }
    }
    None
}

/// The graph of every node under `root` (the module, or one function), its
/// inputs the first `func.func`'s arguments.
fn read_graph_under(
    api: &MlirApi,
    root: MlirOperation,
    outputs: &BTreeMap<String, Vec<String>>,
) -> Graph {
    struct Walk<'a> {
        api: &'a MlirApi,
        graph: Graph,
        /// Operation -> node index, for every node.
        node_of: HashMap<MlirOperation, usize>,
        /// Whether the entry function's arguments have been read.
        entry_seen: bool,
    }

    unsafe extern "C" fn callback(op: MlirOperation, user_data: *mut c_void) -> u32 {
        let walk = unsafe { &mut *user_data.cast::<Walk<'_>>() };
        walk.visit(op);
        crate::compiler::mlir::WALK_ADVANCE
    }

    impl Walk<'_> {
        fn op_name(&self, op: MlirOperation) -> String {
            unsafe {
                (self.api.mlirIdentifierStr)((self.api.mlirOperationGetName)(op)).to_owned_string()
            }
        }

        fn string_attr(&self, op: MlirOperation, name: &str) -> Option<String> {
            unsafe {
                let attr = (self.api.mlirOperationGetAttributeByName)(op, MlirStringRef::new(name));
                if attr.is_null() || !(self.api.mlirAttributeIsAString)(attr) {
                    return None;
                }
                Some((self.api.mlirStringAttrGetValue)(attr).to_owned_string())
            }
        }

        fn visit(&mut self, op: MlirOperation) {
            let api = self.api;
            let name = self.op_name(op);
            // The ONNX entry function's arguments are the graph inputs.
            if name == "func.func" && !self.entry_seen {
                unsafe {
                    let region = (api.mlirOperationGetRegion)(op, 0);
                    let block = (api.mlirRegionGetFirstBlock)(region);
                    if !block.is_null() {
                        for a in 0..(api.mlirBlockGetNumArguments)(block) {
                            let arg = (api.mlirBlockGetArgument)(block, a);
                            let mut names = Vec::new();
                            location_names(api, (api.mlirValueGetLocation)(arg), &mut names);
                            self.graph
                                .inputs
                                .push(names.into_iter().next().unwrap_or_default());
                        }
                        self.entry_seen = true;
                    }
                }
                return;
            }
            if name != "torch.operator" {
                return;
            }
            let Some(op_type) = self.string_attr(op, "name") else {
                return;
            };
            let op_type = op_type
                .strip_prefix("onnx.")
                .unwrap_or(&op_type)
                .to_string();
            if op_type == "Constant" {
                return;
            }
            let mut names = Vec::new();
            location_names(
                api,
                unsafe { (api.mlirOperationGetLocation)(op) },
                &mut names,
            );
            let mut operands = Vec::new();
            unsafe {
                for i in 0..(api.mlirOperationGetNumOperands)(op) {
                    let value = (api.mlirOperationGetOperand)(op, i);
                    if (api.mlirValueIsAOpResult)(value) {
                        let owner = (api.mlirOpResultGetOwner)(value);
                        if let Some(&p) = self.node_of.get(&owner) {
                            operands.push(Source::Node(
                                p,
                                (api.mlirOpResultGetResultNumber)(value) as usize,
                            ));
                        }
                    } else if (api.mlirValueIsABlockArgument)(value) {
                        operands.push(Source::Input(
                            (api.mlirBlockArgumentGetArgNumber)(value) as usize
                        ));
                    }
                }
            }
            let mut result_types = Vec::new();
            unsafe {
                for i in 0..(api.mlirOperationGetNumResults)(op) {
                    let ty = (api.mlirValueGetType)((api.mlirOperationGetResult)(op, i));
                    result_types.push(print_type(api, ty));
                }
            }
            let position = location_position(api, unsafe { (api.mlirOperationGetLocation)(op) });
            self.node_of.insert(op, self.graph.nodes.len());
            self.graph.nodes.push(Node {
                name: names.into_iter().next().unwrap_or_default(),
                op_type,
                operands,
                result_types,
                outputs: Vec::new(),
                position,
            });
        }
    }

    let mut walk = Walk {
        api,
        graph: Graph::default(),
        node_of: HashMap::new(),
        entry_seen: false,
    };
    unsafe {
        (api.mlirOperationWalk)(
            root,
            callback,
            (&mut walk as *mut Walk<'_>).cast(),
            crate::compiler::mlir::WALK_PRE_ORDER,
        )
    };
    let mut graph = walk.graph;

    for (i, input) in graph.inputs.iter().enumerate() {
        if !input.is_empty() {
            graph.tensors.insert(input.clone(), Source::Input(i));
        }
    }
    graph.has_node_outputs = !outputs.is_empty();
    let by_name: HashMap<&str, usize> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.name.as_str(), i))
        .collect();
    let mut tensors = Vec::new();
    let mut named = Vec::new();
    for (node, names) in outputs {
        if let Some(&i) = by_name.get(node.as_str()) {
            for (k, tensor) in names.iter().enumerate() {
                tensors.push((tensor.clone(), Source::Node(i, k)));
            }
            named.push((i, names.clone()));
        }
    }
    graph.tensors.extend(tensors);
    for (i, names) in named {
        graph.nodes[i].outputs = names;
    }
    graph
}

fn print_type(api: &MlirApi, ty: crate::compiler::mlir::MlirType) -> String {
    unsafe extern "C" fn append(piece: MlirStringRef<'static>, user_data: *mut c_void) {
        let out = unsafe { &mut *user_data.cast::<String>() };
        out.push_str(&unsafe { piece.to_owned_string() });
    }
    let mut out = String::new();
    unsafe { (api.mlirTypePrint)(ty, append, (&mut out as *mut String).cast()) };
    out
}

/// `rocket.onnx.node_outputs`, then removes it from the module.
fn read_node_outputs(api: &MlirApi, module: MlirOperation) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    unsafe {
        let attr: MlirAttribute =
            (api.mlirOperationGetAttributeByName)(module, MlirStringRef::new(NODE_OUTPUTS_ATTR));
        if attr.is_null() || !(api.mlirAttributeIsADictionary)(attr) {
            return out;
        }
        for i in 0..(api.mlirDictionaryAttrGetNumElements)(attr) {
            let element = (api.mlirDictionaryAttrGetElement)(attr, i);
            let node = (api.mlirIdentifierStr)(element.name).to_owned_string();
            let mut names = Vec::new();
            if (api.mlirAttributeIsAArray)(element.attribute) {
                for k in 0..(api.mlirArrayAttrGetNumElements)(element.attribute) {
                    let name = (api.mlirArrayAttrGetElement)(element.attribute, k);
                    if (api.mlirAttributeIsAString)(name) {
                        names.push((api.mlirStringAttrGetValue)(name).to_owned_string());
                    }
                }
            }
            out.insert(node, names);
        }
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(NODE_OUTPUTS_ATTR));
    }
    out
}

/// The first name a location carries: a `NameLoc`'s name, a fused
/// location's first named member, a call site's callee.
/// The first `path:line:col` in `loc`, or empty.
fn location_position(api: &MlirApi, loc: MlirLocation) -> String {
    unsafe {
        if (api.mlirLocationIsAFileLineColRange)(loc) {
            let file = (api.mlirIdentifierStr)((api.mlirLocationFileLineColRangeGetFilename)(loc))
                .to_owned_string();
            return format!(
                "{file}:{}:{}",
                (api.mlirLocationFileLineColRangeGetStartLine)(loc),
                (api.mlirLocationFileLineColRangeGetStartColumn)(loc)
            );
        }
        if (api.mlirLocationIsAName)(loc) {
            return location_position(api, (api.mlirLocationNameGetChildLoc)(loc));
        }
        if (api.mlirLocationIsAFused)(loc) {
            let count = (api.mlirLocationFusedGetNumLocations)(loc) as usize;
            let mut members = vec![MlirLocation::null(); count];
            (api.mlirLocationFusedGetLocations)(loc, members.as_mut_ptr());
            for member in members {
                let found = location_position(api, member);
                if !found.is_empty() {
                    return found;
                }
            }
        }
        if (api.mlirLocationIsACallSite)(loc) {
            return location_position(api, (api.mlirLocationCallSiteGetCallee)(loc));
        }
    }
    String::new()
}

fn location_names(api: &MlirApi, loc: MlirLocation, out: &mut Vec<String>) {
    unsafe {
        if (api.mlirLocationIsAName)(loc) {
            out.push((api.mlirIdentifierStr)((api.mlirLocationNameGetName)(loc)).to_owned_string());
        } else if (api.mlirLocationIsAFused)(loc) {
            let count = (api.mlirLocationFusedGetNumLocations)(loc) as usize;
            let mut members = vec![MlirLocation::null(); count];
            (api.mlirLocationFusedGetLocations)(loc, members.as_mut_ptr());
            for member in members {
                location_names(api, member, out);
            }
        } else if (api.mlirLocationIsACallSite)(loc) {
            location_names(api, (api.mlirLocationCallSiteGetCallee)(loc), out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(text: &str) -> Rule {
        parse_rule(text, "t:1").unwrap()
    }

    /// input -> /a/Conv -> /a/Relu -> /b/Conv -> /head/Softmax
    ///                \-------------------------^ (skip into /b/Conv)
    fn graph() -> Graph {
        let node = |name: &str, op: &str, operands: Vec<Source>| Node {
            name: name.to_string(),
            op_type: op.to_string(),
            operands,
            result_types: vec!["!torch.vtensor<[1,8,4,4],f16>".to_string()],
            outputs: vec![format!("{name}_output_0")],
            position: String::new(),
        };
        let nodes = vec![
            node("/a/Conv", "Conv", vec![Source::Input(0)]),
            node("/a/Relu", "Relu", vec![Source::Node(0, 0)]),
            node(
                "/b/Conv",
                "Conv",
                vec![Source::Node(1, 0), Source::Node(0, 0)],
            ),
            node("/head/Softmax", "Softmax", vec![Source::Node(2, 0)]),
        ];
        let mut tensors = HashMap::new();
        tensors.insert("input".to_string(), Source::Input(0));
        for (i, n) in nodes.iter().enumerate() {
            tensors.insert(format!("{}_output_0", n.name), Source::Node(i, 0));
        }
        Graph {
            nodes,
            inputs: vec!["input".to_string()],
            tensors,
            has_node_outputs: true,
        }
    }

    const BOTH: DeviceSet = DeviceSet::DEFAULT;

    #[test]
    fn tensor_bytes_reads_torch_types() {
        assert_eq!(
            tensor_bytes("!torch.vtensor<[1,32,112,112],f16>"),
            Some(802_816)
        );
        assert_eq!(tensor_bytes("!torch.vtensor<[1,1000],f32>"), Some(4000));
        assert_eq!(tensor_bytes("!torch.vtensor<[],ui8>"), Some(1));
        assert_eq!(tensor_bytes("!torch.vtensor<[1,?],f32>"), None);
        assert_eq!(tensor_bytes("!torch.none"), None);
    }

    #[test]
    fn rules_parse_with_and_without_numerics() {
        assert_eq!(
            rule("npu  int8   nodes: /features/*"),
            Rule {
                origin: "t:1".into(),
                device: Device::Npu,
                numerics: Some("int8".into()),
                selector: Selector::Nodes(vec!["/features/*".into()]),
            }
        );
        assert_eq!(
            rule("cpu op: onnx.Softmax LayerNormalization").selector,
            Selector::Op(vec!["Softmax".into(), "LayerNormalization".into()])
        );
        assert_eq!(
            rule("gpu fp16 between: a, b -> c").selector,
            Selector::Between {
                starts: vec!["a".into(), "b".into()],
                ends: vec!["c".into()]
            }
        );
    }

    #[test]
    fn malformed_rules_say_what_is_wrong() {
        for (text, needle) in [
            ("tpu nodes: x", "starts with a device"),
            ("npu int4 nodes: x", "neither a numerics choice"),
            ("npu", "needs a selector"),
            ("npu nodes:", "at least one glob"),
            ("cpu ops: Softmax", "unknown selector"),
            ("cpu between: a b", "START"),
            ("cpu between: -> b", "at least one start"),
        ] {
            let err = parse_rule(text, "r.txt:4").unwrap_err();
            assert!(
                err.contains(needle) && err.starts_with("r.txt:4"),
                "{text}: {err}"
            );
        }
    }

    #[test]
    fn globs_cross_slashes_and_anchor_both_ends() {
        assert!(glob_matches("/features/*", "/features/features.0/Conv"));
        assert!(glob_matches("*/Conv", "/a/b/Conv"));
        assert!(glob_matches("/a/?/Conv", "/a/b/Conv"));
        assert!(!glob_matches("/a/?/Conv", "/a/bc/Conv"));
        assert!(!glob_matches("/features/*", "/classifier/Gemm"));
        assert!(!glob_matches("Conv", "/a/Conv"));
        assert!(glob_matches("*", ""));
    }

    #[test]
    fn the_last_matching_rule_wins() {
        let g = graph();
        let r = resolve(
            &g,
            vec![rule("npu nodes: *"), rule("cpu op: Softmax")],
            BOTH,
        )
        .unwrap();
        assert_eq!(r.placed_by, vec![Some(0), Some(0), Some(0), Some(1)]);
        assert_eq!(r.matched, vec![4, 1]);
    }

    #[test]
    fn between_takes_the_paths_from_start_to_end() {
        let g = graph();
        // From the first conv's output to the second conv's: the ReLU on one
        // path, the second conv itself, not the first conv (its output is the
        // boundary) and not the softmax (after the end).
        let r = resolve(
            &g,
            vec![rule("cpu between: /a/Conv_output_0 -> /b/Conv_output_0")],
            BOTH,
        )
        .unwrap();
        assert_eq!(r.placed_by, vec![None, Some(0), Some(0), None]);
        // From a graph input.
        let r = resolve(
            &g,
            vec![rule("cpu between: input -> /a/Relu_output_0")],
            BOTH,
        )
        .unwrap();
        assert_eq!(r.placed_by, vec![Some(0), Some(0), None, None]);
    }

    #[test]
    fn a_rule_that_places_nothing_is_an_error() {
        let g = graph();
        let err = resolve(&g, vec![rule("cpu nodes: /typo/*")], BOTH).unwrap_err();
        assert!(err.contains("matches no node"), "{err}");
        let err = resolve(
            &g,
            vec![rule(
                "cpu between: /head/Softmax_output_0 -> /a/Conv_output_0",
            )],
            BOTH,
        )
        .unwrap_err();
        assert!(err.contains("matches no node"), "{err}");
        let err = resolve(
            &g,
            vec![rule("cpu between: nope -> /a/Conv_output_0")],
            BOTH,
        )
        .unwrap_err();
        assert!(err.contains("no tensor `nope`"), "{err}");
    }

    #[test]
    fn a_device_outside_the_set_is_an_error() {
        let g = graph();
        let err = resolve(&g, vec![rule("gpu op: Softmax")], BOTH).unwrap_err();
        assert!(err.contains("not in the device set `--npu --cpu`"), "{err}");
    }

    #[test]
    fn a_module_without_names_or_tensors_says_how_to_get_them() {
        let mut g = graph();
        g.has_node_outputs = false;
        let err = resolve(&g, vec![rule("cpu between: a -> b")], BOTH).unwrap_err();
        assert!(err.contains("re-import"), "{err}");
        for n in &mut g.nodes {
            n.name.clear();
        }
        let err = resolve(&g, vec![rule("cpu op: Softmax")], BOTH).unwrap_err();
        assert!(err.contains("carries none"), "{err}");
    }

    #[test]
    fn a_rule_file_skips_comments_and_names_its_lines() {
        let path = std::env::temp_dir().join(format!("rocket-place-{}.txt", std::process::id()));
        fs::write(
            &path,
            "# placement\nnpu nodes: *   # everything\n\ncpu op: Softmax\n",
        )
        .unwrap();
        let rules = load_rules(&[
            path.to_string_lossy().into_owned(),
            "cpu nodes: /a/*".into(),
        ])
        .unwrap();
        fs::remove_file(&path).unwrap();
        let origins: Vec<&str> = rules.iter().map(|r| r.origin.as_str()).collect();
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(
            origins,
            vec![
                format!("{file}:2"),
                format!("{file}:4"),
                "--place #2".to_string()
            ]
        );
    }

    #[test]
    fn the_report_names_the_rule_per_node() {
        let g = graph();
        let r = resolve(
            &g,
            vec![rule("npu fp16 nodes: /a/*"), rule("cpu op: Softmax")],
            BOTH,
        )
        .unwrap();
        let text = r.render(&g, &[], &Default::default());
        assert!(text.contains("3 of 4 node(s)"), "{text}");
        assert!(
            text.contains("/a/Conv        Conv     npu fp16 t:1"),
            "{text}"
        );
        assert!(text.contains("/b/Conv        Conv     default"), "{text}");
        let json = r.to_json(&g, &[], &Default::default());
        assert!(
            json.contains(r#"{"node": "/head/Softmax", "op": "Softmax", "device": "cpu", "numerics": null, "rule": "t:1", "ran_on": null}"#),
            "{json}"
        );
    }

    /// A shape set's second body: the same nodes, smaller tensors.
    #[test]
    fn shape_set_bodies_agree_on_nodes_and_may_differ_in_types() {
        let a = graph();
        let mut b = graph();
        for node in &mut b.nodes {
            node.result_types = vec!["!torch.vtensor<[1,8,2,2],f16>".to_string()];
        }
        same_nodes(&a, &b).unwrap();

        let mut renamed = graph();
        renamed.nodes[2].name = "/c/Conv".to_string();
        let err = same_nodes(&a, &renamed).unwrap_err();
        assert_eq!(err, "node 2 is /b/Conv (Conv) against /c/Conv (Conv)");

        let mut rewired = graph();
        rewired.nodes[2].operands.pop();
        let err = same_nodes(&a, &rewired).unwrap_err();
        assert!(err.contains("/b/Conv has other operands"), "{err}");

        let mut shorter = graph();
        shorter.nodes.pop();
        assert_eq!(same_nodes(&a, &shorter).unwrap_err(), "4 node(s) against 3");
    }

    /// Where a node ran is printed once when the bodies agree, per body when
    /// they do not; the JSON gives it per body either way.
    #[test]
    fn the_report_names_the_body_where_a_shape_sets_bodies_disagree() {
        use crate::sections::{Effective, Outcome, RanOn};
        let g = graph();
        let r = resolve(&g, vec![rule("cpu op: Softmax")], BOTH).unwrap();
        let ran = |devices: [RanOn; 4]| {
            devices
                .iter()
                .map(|&device| Effective {
                    device,
                    folded: false,
                    guessed: false,
                })
                .collect::<Vec<_>>()
        };
        let body = |name: &str, ran_on: Vec<Effective>| Outcome {
            ran_on,
            fallback: "cpu".to_string(),
            gpu_section: None,
            boundaries: vec![],
            body: Some(name.to_string()),
            dispatches: vec![],
            dispatch_ran_on: vec![],
            constant: vec![],
        };
        let outcomes = [
            body(
                "main_graph$224x224",
                ran([RanOn::Npu, RanOn::Npu, RanOn::Npu, RanOn::Fallback]),
            ),
            body(
                "main_graph$160x192",
                ran([RanOn::Npu, RanOn::Npu, RanOn::Fallback, RanOn::Fallback]),
            ),
        ];
        let text = r.render(&g, &outcomes, &Default::default());
        assert!(
            text.contains("/a/Conv        Conv     default  runs on npu\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "/b/Conv        Conv     default  runs on npu in @main_graph$224x224, cpu in \
                 @main_graph$160x192\n"
            ),
            "{text}"
        );
        let json = r.to_json(&g, &outcomes, &Default::default());
        assert!(
            json.contains(
                r#""node": "/b/Conv", "op": "Conv", "device": null, "numerics": null, "rule": "default", "ran_on": {"main_graph$224x224": "npu", "main_graph$160x192": "cpu"}}"#
            ),
            "{json}"
        );
    }
}
