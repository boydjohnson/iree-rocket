//! Sections: `--place` applied to the IR (agent-docs/device-placement-design.md,
//! Phase 2, step B).
//!
//! The resolution in `placement.rs` gives some ONNX nodes a device. This
//! module carries that into the compile and checks the result:
//!
//! - **Into the compile:** the per-node map goes on the module as
//!   `rocket.sections` (node name -> `npu`/`cpu`/`gpu`) right after parsing.
//!   The spec's two matcher predicates, `transform.rocket.match.admitted` and
//!   `transform.rocket.match.dim_bounds`, read it in C++ and decline any op
//!   whose location names a node placed off the NPU. Those two predicates
//!   cover 175 of the spec's matchers. Locations, not attributes, are the
//!   carrier, because the rewrites inside the spec rebuild ops and keep their
//!   locations but not their attributes.
//! - **Checked after the pin**, against the dispatches as placed
//!   (`read_dispatches`): every dispatch's location says which nodes it
//!   computes. A node a rule put on the CPU must not be in a Rocket dispatch;
//!   a dispatch must not mix nodes that rules put on two different devices.

use std::{collections::BTreeMap, ffi::c_void};

use crate::{
    compiler::mlir::{
        MlirApi, MlirAttribute, MlirLocation, MlirNamedAttribute, MlirOperation, MlirStringRef,
    },
    placement::{Device, Graph, Resolution},
};

/// The module attribute the matcher predicates read.
pub const SECTIONS_ATTR: &str = "rocket.sections";

/// Node name -> the device its rule chose, for every node a rule placed.
pub fn sections(graph: &Graph, resolution: &Resolution) -> BTreeMap<String, Device> {
    graph
        .nodes
        .iter()
        .zip(&resolution.placed_by)
        .filter_map(|(node, rule)| rule.map(|r| (node.name.clone(), resolution.rules[r].device)))
        .collect()
}

/// Node name -> the rule's text, for every node a rule put off the NPU.
pub fn placed_off_npu(
    graph: &Graph,
    resolution: &Resolution,
) -> std::collections::HashMap<String, String> {
    graph
        .nodes
        .iter()
        .zip(&resolution.placed_by)
        .filter_map(|(node, rule)| {
            let rule = &resolution.rules[(*rule)?];
            (rule.device != Device::Npu).then(|| (node.name.clone(), rule.to_string()))
        })
        .collect()
}

/// ONNX ops that move no data through arithmetic: a rule on one can't be
/// broken by where it was folded, since it runs nowhere.
const SHAPE_ONLY: &[&str] = &[
    "Reshape",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
    "Identity",
    "Shape",
    "Size",
];

/// Writes `rocket.sections` on the module.
pub fn write_sections(api: &MlirApi, module: MlirOperation, sections: &BTreeMap<String, Device>) {
    unsafe {
        let context = (api.mlirOperationGetContext)(module);
        let entries: Vec<MlirNamedAttribute> = sections
            .iter()
            .map(|(node, device)| MlirNamedAttribute {
                name: (api.mlirIdentifierGet)(context, MlirStringRef::new(node)),
                attribute: (api.mlirStringAttrGet)(context, MlirStringRef::new(device.name())),
            })
            .collect();
        let dictionary =
            (api.mlirDictionaryAttrGet)(context, entries.len() as isize, entries.as_ptr());
        (api.mlirOperationSetAttributeByName)(
            module,
            MlirStringRef::new(SECTIONS_ATTR),
            dictionary,
        );
    }
}

/// The module attribute that says the device set has no NPU (`--cpu`,
/// `--gpu`, `--no-offload`): every matcher declines and the offload-only
/// rewrites stand down (`RocketSections.h`).
pub const NO_NPU_ATTR: &str = "rocket.no_npu";

pub fn mark_no_npu(api: &MlirApi, module: MlirOperation) {
    unsafe {
        let context = (api.mlirOperationGetContext)(module);
        let value =
            (api.mlirStringAttrGet)(context, MlirStringRef::new("no NPU in the device set"));
        (api.mlirOperationSetAttributeByName)(module, MlirStringRef::new(NO_NPU_ATTR), value);
    }
}

pub fn remove_no_npu(api: &MlirApi, module: MlirOperation) {
    unsafe {
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(NO_NPU_ATTR));
    }
}

/// Takes `rocket.sections` off the module, if it is there.
pub fn remove_sections(api: &MlirApi, module: MlirOperation) {
    unsafe {
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(SECTIONS_ATTR));
    }
}

/// One `flow.dispatch` as the pin left it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    /// The device global its `stream.affinity` names, without the `@`.
    pub device: String,
    /// The export it calls (`@name`).
    pub entry_point: String,
    /// The executable that export is in, without the `@`. A Rocket export's
    /// name is the same for every matched shape; the executable says which
    /// kernel variant (epilogue, stride, packed weights) it runs.
    pub executable: String,
    /// The ONNX node names in its location.
    pub nodes: Vec<String>,
    /// The ONNX node names in its outlined body's op locations, for a
    /// dispatch IREE formed (a Rocket one has no body to read). IREE names a
    /// dispatch after its root op alone, so an op it fused in -- a residual
    /// add feeding the next convolution's relayout, say -- shows up only here.
    pub body_nodes: Vec<String>,
    /// File positions in its location, for an input without names.
    pub positions: Vec<String>,
    /// The function it is in (`main_graph$async`, or a shape-set body's
    /// `main_graph$160x192$async`); empty outside any named function (an
    /// initializer's). A shape set's bodies can share an executable that
    /// IREE folded to one copy, so this, not the export's name, says which
    /// body a dispatch belongs to.
    pub function: String,
}

impl Dispatch {
    /// Names if it has any, else file positions.
    pub fn describe(&self) -> String {
        if !self.nodes.is_empty() {
            self.nodes.join(", ")
        } else if !self.positions.is_empty() {
            self.positions.join(", ")
        } else {
            "no location".to_string()
        }
    }
}

/// Every `flow.dispatch` with a `stream.affinity`, in program order.
pub fn read_dispatches(api: &MlirApi, module: MlirOperation) -> Vec<Dispatch> {
    struct Walk<'a> {
        api: &'a MlirApi,
        found: Vec<Dispatch>,
        /// Outlined function name -> the node names in its body.
        bodies: std::collections::HashMap<String, Vec<String>>,
    }

    struct Body<'a> {
        api: &'a MlirApi,
        names: Vec<String>,
        positions: Vec<String>,
    }

    unsafe extern "C" fn body_callback(op: MlirOperation, user_data: *mut c_void) -> u32 {
        let body = unsafe { &mut *user_data.cast::<Body<'_>>() };
        let api = body.api;
        collect_location(
            api,
            unsafe { (api.mlirOperationGetLocation)(op) },
            &mut body.names,
            &mut body.positions,
        );
        crate::compiler::mlir::WALK_ADVANCE
    }

    unsafe extern "C" fn callback(op: MlirOperation, user_data: *mut c_void) -> u32 {
        let walk = unsafe { &mut *user_data.cast::<Walk<'_>>() };
        let api = walk.api;
        let name =
            unsafe { (api.mlirIdentifierStr)((api.mlirOperationGetName)(op)).to_owned_string() };
        if name == "func.func" {
            // `flow.executable { builtin.module { func.func @export } }`
            let module = unsafe { (api.mlirOperationGetParentOperation)(op) };
            let executable = if module.is_null() {
                module
            } else {
                unsafe { (api.mlirOperationGetParentOperation)(module) }
            };
            let in_executable = !executable.is_null()
                && unsafe {
                    (api.mlirIdentifierStr)((api.mlirOperationGetName)(executable))
                        .to_owned_string()
                } == "flow.executable";
            if in_executable {
                let sym = unsafe {
                    (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("sym_name"))
                };
                if !sym.is_null() && unsafe { (api.mlirAttributeIsAString)(sym) } {
                    let sym = unsafe { (api.mlirStringAttrGetValue)(sym).to_owned_string() };
                    let mut body = Body {
                        api,
                        names: Vec::new(),
                        positions: Vec::new(),
                    };
                    unsafe {
                        (api.mlirOperationWalk)(
                            op,
                            body_callback,
                            (&mut body as *mut Body<'_>).cast(),
                            crate::compiler::mlir::WALK_PRE_ORDER,
                        )
                    };
                    walk.bodies.insert(sym, body.names);
                }
            }
        }
        if name == "flow.dispatch" {
            let affinity = unsafe {
                (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("stream.affinity"))
            };
            if !affinity.is_null() {
                let printed = print_attribute(api, affinity);
                let device = printed
                    .strip_prefix("#hal.device.affinity<@")
                    .and_then(|rest| rest.split(['>', ',', '[']).next())
                    .unwrap_or(&printed)
                    .to_string();
                let entry = unsafe {
                    (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("entry_points"))
                };
                let (executable, entry_point) = if entry.is_null() {
                    (String::new(), "?".to_string())
                } else {
                    // `[@executable::@export]`: the export alone names it.
                    let printed = print_attribute(api, entry);
                    let inner = printed.trim_matches(|c| c == '[' || c == ']');
                    let executable = inner
                        .split("::")
                        .next()
                        .unwrap_or_default()
                        .trim_start_matches('@')
                        .trim_matches('"')
                        .to_string();
                    let export = inner.rsplit("::").next().unwrap_or(inner).to_string();
                    (executable, export)
                };
                let mut dispatch = Dispatch {
                    device,
                    entry_point,
                    executable,
                    nodes: Vec::new(),
                    body_nodes: Vec::new(),
                    positions: Vec::new(),
                    function: enclosing_function(api, op),
                };
                collect_location(
                    api,
                    unsafe { (api.mlirOperationGetLocation)(op) },
                    &mut dispatch.nodes,
                    &mut dispatch.positions,
                );
                walk.found.push(dispatch);
            }
        }
        crate::compiler::mlir::WALK_ADVANCE
    }

    let mut walk = Walk {
        api,
        found: Vec::new(),
        bodies: std::collections::HashMap::new(),
    };
    unsafe {
        (api.mlirOperationWalk)(
            module,
            callback,
            (&mut walk as *mut Walk<'_>).cast(),
            crate::compiler::mlir::WALK_PRE_ORDER,
        )
    };
    let mut found = walk.found;
    for dispatch in &mut found {
        let export = dispatch
            .entry_point
            .trim_start_matches('@')
            .trim_matches('"');
        if let Some(names) = walk.bodies.get(export) {
            dispatch.body_nodes = names.clone();
        }
    }
    found
}

/// The `sym_name` of the nearest enclosing `util.func` or `func.func`, or
/// empty.
fn enclosing_function(api: &MlirApi, op: MlirOperation) -> String {
    let mut parent = unsafe { (api.mlirOperationGetParentOperation)(op) };
    while !parent.is_null() {
        let kind = unsafe {
            (api.mlirIdentifierStr)((api.mlirOperationGetName)(parent)).to_owned_string()
        };
        if kind == "util.func" || kind == "func.func" {
            let sym = unsafe {
                (api.mlirOperationGetAttributeByName)(parent, MlirStringRef::new("sym_name"))
            };
            if !sym.is_null() && unsafe { (api.mlirAttributeIsAString)(sym) } {
                return unsafe { (api.mlirStringAttrGetValue)(sym).to_owned_string() };
            }
            return String::new();
        }
        parent = unsafe { (api.mlirOperationGetParentOperation)(parent) };
    }
    String::new()
}

pub(crate) fn print_attribute(api: &MlirApi, attr: MlirAttribute) -> String {
    unsafe extern "C" fn append(piece: MlirStringRef<'static>, user_data: *mut c_void) {
        let out = unsafe { &mut *user_data.cast::<String>() };
        out.push_str(&unsafe { piece.to_owned_string() });
    }
    let mut out = String::new();
    unsafe { (api.mlirAttributePrint)(attr, append, (&mut out as *mut String).cast()) };
    out
}

/// Every `NameLoc` name in a location (through fused members and both sides
/// of a call site: a dispatch the spec builds from a template is inlined, so
/// the template's position is the callee and the matched op the caller), and
/// every file position, each without repeats.
pub(crate) fn collect_location(
    api: &MlirApi,
    loc: MlirLocation,
    names: &mut Vec<String>,
    positions: &mut Vec<String>,
) {
    let push = |list: &mut Vec<String>, item: String| {
        if !item.is_empty() && !list.contains(&item) {
            list.push(item);
        }
    };
    unsafe {
        if (api.mlirLocationIsAName)(loc) {
            push(
                names,
                (api.mlirIdentifierStr)((api.mlirLocationNameGetName)(loc)).to_owned_string(),
            );
        } else if (api.mlirLocationIsAFused)(loc) {
            let count = (api.mlirLocationFusedGetNumLocations)(loc) as usize;
            let mut members = vec![MlirLocation::null(); count];
            (api.mlirLocationFusedGetLocations)(loc, members.as_mut_ptr());
            for member in members {
                collect_location(api, member, names, positions);
            }
        } else if (api.mlirLocationIsACallSite)(loc) {
            collect_location(
                api,
                (api.mlirLocationCallSiteGetCallee)(loc),
                names,
                positions,
            );
            collect_location(
                api,
                (api.mlirLocationCallSiteGetCaller)(loc),
                names,
                positions,
            );
        } else if (api.mlirLocationIsAFileLineColRange)(loc) {
            let file = (api.mlirIdentifierStr)((api.mlirLocationFileLineColRangeGetFilename)(loc))
                .to_owned_string();
            push(
                positions,
                format!(
                    "{file}:{}:{}",
                    (api.mlirLocationFileLineColRangeGetStartLine)(loc),
                    (api.mlirLocationFileLineColRangeGetStartColumn)(loc)
                ),
            );
        }
    }
}

/// Where each node ended up, read off the dispatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RanOn {
    /// A Rocket dispatch names it.
    Npu,
    /// Only dispatches on the fallback device (the CPU, or the GPU when it is
    /// the only device off the NPU) name it.
    Fallback,
    /// Dispatches on the GPU name it, where the GPU is a section device beside
    /// a CPU fallback (`--gpu --cpu`).
    Gpu,
    /// No dispatch names it: it was folded into a neighbour's (a ReLU into
    /// its convolution's epilogue, a Q/DQ pair, a reshape), or is no
    /// computation at all.
    Folded,
}

impl RanOn {
    pub fn label(self, fallback: &str) -> String {
        match self {
            RanOn::Npu => "npu".to_string(),
            RanOn::Fallback => fallback.to_string(),
            RanOn::Gpu => "gpu".to_string(),
            RanOn::Folded => "(folded)".to_string(),
        }
    }
}

/// A node's device as the audit reports it: its own dispatch's, or for a
/// folded node the device of what it was folded into. That is known when all
/// its producers ran on one device (an epilogue ReLU goes with its
/// convolution). Otherwise it is a guess, its first consumer's: a node with
/// producers on two devices, or one fed only by graph inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Effective {
    pub device: RanOn,
    pub folded: bool,
    /// The device was guessed from a consumer, not known from producers.
    pub guessed: bool,
}

impl Effective {
    pub fn label(self, fallback: &str) -> String {
        match (self.device, self.folded, self.guessed) {
            (RanOn::Folded, _, _) => "(folded)".to_string(),
            (device, true, true) => format!("{}? (folded)", device.label(fallback)),
            (device, true, false) => format!("{} (folded)", device.label(fallback)),
            (device, false, _) => device.label(fallback),
        }
    }
}

/// What placement did, node by node, and the tensors that cross devices:
/// for the whole module, or for one body of a shape set.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub ran_on: Vec<Effective>,
    /// Name of the fallback device (`cpu`, or `gpu` for `--gpu`).
    pub fallback: String,
    /// The GPU's device global when it is a section device here (`--gpu
    /// --cpu`): a node can run on it, [`RanOn::Gpu`], or on the CPU fallback.
    pub gpu_section: Option<String>,
    pub boundaries: Vec<Boundary>,
    /// The shape-set body this is for (`main_graph$160x192`); `None` for a
    /// module with one graph.
    pub body: Option<String>,
    /// The dispatches it was read from: the body's own, plus those outside
    /// every body (an initializer's).
    pub dispatches: Vec<Dispatch>,
    /// Where each of `dispatches` runs, in the same order.
    pub dispatch_ran_on: Vec<RanOn>,
    /// Per node: computed from constants alone and folded at compile time.
    pub constant: Vec<bool>,
}

impl Outcome {
    /// Whether a function belongs to this outcome's body: the body itself or
    /// its `$async` form, which is where the bodies' code lives once the
    /// shape set is installed. Every function, for a module with one graph.
    pub fn owns_function(&self, function: &str) -> bool {
        match &self.body {
            None => true,
            Some(body) => in_body(function, body),
        }
    }

    /// `in @main_graph$160x192: `, or nothing for a module with one graph:
    /// what a message about this outcome starts with.
    pub fn prefix(&self) -> String {
        self.body
            .as_ref()
            .map(|b| format!("in @{b}: "))
            .unwrap_or_default()
    }
}

pub(crate) fn in_body(function: &str, body: &str) -> bool {
    function
        .strip_prefix(body)
        .is_some_and(|rest| rest.is_empty() || rest == "$async")
}

/// The device globals a module's dispatches can name, and how a report
/// calls the fallback.
#[derive(Clone, Debug)]
pub struct Devices {
    pub rocket: String,
    /// `cpu`, or `gpu` when the GPU is the only device off the NPU.
    pub fallback: String,
    /// The GPU's device global when it is a section device (`--gpu --cpu`).
    pub gpu_section: Option<String>,
}

impl Devices {
    pub fn of(common: &crate::options::CommonArgs, set: crate::devices::DeviceSet) -> Self {
        Devices {
            rocket: common.rocket_device_name.clone(),
            fallback: if set.gpu && !set.cpu { "gpu" } else { "cpu" }.to_string(),
            gpu_section: common.gpu_section_device.clone(),
        }
    }

    fn ran_on(&self, dispatch: &Dispatch) -> RanOn {
        if dispatch.device == self.rocket {
            RanOn::Npu
        } else if self.gpu_section.as_deref() == Some(dispatch.device.as_str()) {
            RanOn::Gpu
        } else {
            RanOn::Fallback
        }
    }
}

/// One [`Outcome`] per graph: the module's, or each shape-set body's from
/// that body's dispatches (and the ones outside every body).
pub fn outcomes(
    graphs: &crate::placement::Graphs,
    dispatches: &[Dispatch],
    devices: &Devices,
) -> Vec<Outcome> {
    if graphs.bodies.is_empty() {
        return vec![outcome(&graphs.graph, dispatches, devices)];
    }
    let shared = |d: &Dispatch| !graphs.bodies.iter().any(|(b, _)| in_body(&d.function, b));
    graphs
        .bodies
        .iter()
        .map(|(body, graph)| {
            let own: Vec<Dispatch> = dispatches
                .iter()
                .filter(|d| in_body(&d.function, body) || shared(d))
                .cloned()
                .collect();
            let mut outcome = outcome(graph, &own, devices);
            outcome.body = Some(body.clone());
            outcome
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Boundary {
    pub tensor: String,
    pub from: RanOn,
    pub to: RanOn,
    pub bytes: Option<u64>,
}

pub fn outcome(graph: &Graph, dispatches: &[Dispatch], devices: &Devices) -> Outcome {
    // A dispatch names a node at its root (its location) or fused into its
    // body. The root says where the node runs; a body name only counts for a
    // node no dispatch is rooted at. With the GPU as a section device, a
    // layout transpose IREE moved across a section boundary otherwise puts
    // its producer on the GPU too. (A Rocket dispatch has no body, so for
    // NPU + one device this is the old "the NPU, else the other device".)
    fn note<'a>(map: &mut std::collections::HashMap<&'a str, RanOn>, name: &'a str, d: RanOn) {
        let rank = |d: RanOn| match d {
            RanOn::Npu => 0,
            RanOn::Gpu => 1,
            _ => 2,
        };
        map.entry(name)
            .and_modify(|seen| {
                if rank(d) < rank(*seen) {
                    *seen = d;
                }
            })
            .or_insert(d);
    }
    let mut root = std::collections::HashMap::new();
    let mut body = std::collections::HashMap::new();
    for dispatch in dispatches {
        let d = devices.ran_on(dispatch);
        for name in &dispatch.nodes {
            note(&mut root, name, d);
        }
        for name in &dispatch.body_nodes {
            note(&mut body, name, d);
        }
    }
    let own: Vec<RanOn> = graph
        .nodes
        .iter()
        .map(|node| {
            root.get(node.name.as_str())
                .or_else(|| body.get(node.name.as_str()))
                .copied()
                .unwrap_or(RanOn::Folded)
        })
        .collect();
    // A node computed from constants alone (a Cast of a Clip's bound, say)
    // was folded at compile time: it runs nowhere, so it says nothing about
    // where its consumers ran.
    let mut constant = vec![false; graph.nodes.len()];
    for (i, node) in graph.nodes.iter().enumerate() {
        constant[i] = own[i] == RanOn::Folded
            && node.operands.iter().all(|o| match o {
                crate::placement::Source::Node(p, _) => constant[*p],
                crate::placement::Source::Input(_) => false,
            });
    }
    // Program order is topological: a forward pass settles every folded node
    // with a placed producer, a backward one the rest from their consumers.
    let mut device = own.clone();
    for (i, node) in graph.nodes.iter().enumerate() {
        if device[i] != RanOn::Folded {
            continue;
        }
        let producers: Vec<RanOn> = node
            .operands
            .iter()
            .filter_map(|o| match o {
                crate::placement::Source::Node(p, _) if !constant[*p] => Some(device[*p]),
                _ => None,
            })
            .collect();
        if let Some(&first) = producers.first()
            && first != RanOn::Folded
            && producers.iter().all(|&d| d == first)
        {
            device[i] = first;
        }
    }
    let known = device.clone();
    for i in (0..graph.nodes.len()).rev() {
        if device[i] != RanOn::Folded {
            continue;
        }
        if let Some(c) = graph
            .nodes
            .iter()
            .enumerate()
            .skip(i + 1)
            .find_map(|(c, n)| {
                (device[c] != RanOn::Folded
                    && n.operands
                        .iter()
                        .any(|o| matches!(o, crate::placement::Source::Node(p, _) if *p == i)))
                .then_some(device[c])
            })
        {
            device[i] = c;
        }
    }
    let ran_on: Vec<Effective> = own
        .iter()
        .zip(&device)
        .zip(&known)
        .map(|((own, device), known)| Effective {
            device: *device,
            folded: *own == RanOn::Folded,
            guessed: *known == RanOn::Folded && *device != RanOn::Folded,
        })
        .collect();
    let mut boundaries: Vec<Boundary> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (consumer, node) in graph.nodes.iter().enumerate() {
        for operand in &node.operands {
            let crate::placement::Source::Node(producer, result) = *operand else {
                continue;
            };
            let (from, to) = (ran_on[producer].device, ran_on[consumer].device);
            if from == RanOn::Folded || to == RanOn::Folded || from == to {
                continue;
            }
            if !seen.insert((producer, result, to)) {
                continue;
            }
            let p = &graph.nodes[producer];
            boundaries.push(Boundary {
                tensor: p
                    .outputs
                    .get(result)
                    .cloned()
                    .unwrap_or_else(|| format!("{}#{result}", p.name)),
                from,
                to,
                bytes: p
                    .result_types
                    .get(result)
                    .and_then(|t| crate::placement::tensor_bytes(t)),
            });
        }
    }
    Outcome {
        ran_on,
        fallback: devices.fallback.clone(),
        gpu_section: devices.gpu_section.clone(),
        boundaries,
        body: None,
        dispatches: dispatches.to_vec(),
        dispatch_ran_on: dispatches.iter().map(|d| devices.ran_on(d)).collect(),
        constant,
    }
}

impl Outcome {
    pub fn render_boundaries(&self) -> String {
        let total: u64 = self.boundaries.iter().filter_map(|b| b.bytes).sum();
        let unknown = self.boundaries.iter().filter(|b| b.bytes.is_none()).count();
        let between = if self.gpu_section.is_some() {
            "between devices".to_string()
        } else {
            format!("between the NPU and the {}", self.fallback)
        };
        let mut out = format!(
            "Device boundaries{} ({} tensor(s) cross {between}, {} byte(s) per \
             inference{}; a folded node counts on its producers' device, or its consumer's \
             when they disagree):\n",
            self.body
                .as_ref()
                .map(|b| format!(" in @{b}"))
                .unwrap_or_default(),
            self.boundaries.len(),
            total,
            if unknown > 0 {
                format!(", {unknown} of unknown size")
            } else {
                String::new()
            }
        );
        for b in &self.boundaries {
            out.push_str(&format!(
                "    {}  {} -> {}  {}\n",
                b.tensor,
                b.from.label(&self.fallback),
                b.to.label(&self.fallback),
                b.bytes
                    .map(|n| format!("{n} B"))
                    .unwrap_or_else(|| "? B".to_string())
            ));
        }
        out
    }
}

/// The checks after the pin, on each outcome: the module's, or every
/// shape-set body's, each message naming its body. Every problem, not just
/// the first.
pub fn check(
    graph: &Graph,
    resolution: &Resolution,
    outcomes: &[Outcome],
    rocket_device: &str,
    decisions: &crate::decisions::DecisionRecord,
) -> Result<(), String> {
    let mut problems = Vec::new();
    for outcome in outcomes {
        let prefix = outcome.prefix();
        problems.extend(
            check_outcome(graph, resolution, outcome, rocket_device, decisions)
                .into_iter()
                .map(|p| format!("{prefix}{p}")),
        );
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "--place: {} placement(s) did not hold:\n  {}",
            problems.len(),
            problems.join("\n  ")
        ))
    }
}

fn check_outcome(
    graph: &Graph,
    resolution: &Resolution,
    outcome: &Outcome,
    rocket_device: &str,
    decisions: &crate::decisions::DecisionRecord,
) -> Vec<String> {
    let dispatches = &outcome.dispatches;
    let mut rule_of: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (node, rule) in graph.nodes.iter().zip(&resolution.placed_by) {
        if let Some(r) = rule {
            rule_of.insert(node.name.as_str(), *r);
        }
    }
    let rule_text = |r: usize| resolution.rules[r].to_string();
    let mut problems = Vec::new();
    let mut on_npu = std::collections::HashSet::new();
    for dispatch in dispatches {
        let on_rocket = dispatch.device == rocket_device;
        let mut devices: Vec<(&str, Device, usize)> = Vec::new();
        for name in &dispatch.nodes {
            if on_rocket {
                on_npu.insert(name.as_str());
            }
            if let Some(&r) = rule_of.get(name.as_str()) {
                devices.push((name.as_str(), resolution.rules[r].device, r));
                if on_rocket && resolution.rules[r].device != Device::Npu {
                    problems.push(format!(
                        "{name} was placed on the {} by `{}`, but the NPU claimed it in {}: \
                         the matcher that took it does not check placement",
                        resolution.rules[r].device.name(),
                        rule_text(r),
                        dispatch.entry_point
                    ));
                }
            }
        }
        let first = devices.first().map(|d| d.1);
        if let Some(first) = first
            && devices.iter().any(|d| d.1 != first)
        {
            let parts: Vec<String> = devices
                .iter()
                .map(|(n, d, r)| format!("{n} ({} by {})", d.name(), resolution.rules[*r].origin))
                .collect();
            problems.push(format!(
                "{} computes nodes placed on different devices, {}: they were fused into one \
                 dispatch, which one device has to run",
                dispatch.entry_point,
                parts.join(", ")
            ));
        }
    }
    for (node, rule) in graph.nodes.iter().zip(&resolution.placed_by) {
        let Some(r) = rule else { continue };
        if resolution.rules[*r].device != Device::Npu || on_npu.contains(node.name.as_str()) {
            continue;
        }
        let Some(fallback) = dispatches.iter().find(|d| {
            d.device != rocket_device
                && (d.nodes.contains(&node.name) || d.body_nodes.contains(&node.name))
        }) else {
            continue;
        };
        let reason = decisions
            .decisions
            .iter()
            .find(|d| {
                d.location == node.name && !d.accepted() && outcome.owns_function(&d.function)
            })
            .map(|d| format!("the planner refused it [{}]: {}", d.status, d.detail))
            .unwrap_or_else(|| "no Rocket matcher claimed it".to_string());
        problems.push(format!(
            "{} was placed on the NPU by `{}`, but it runs on the {} in {}: {reason}",
            node.name,
            rule_text(*r),
            fallback.device,
            fallback.entry_point
        ));
    }
    // With the GPU as a section device, a node a rule put on the GPU or the
    // CPU must run there and not on the other one. (A rule's node the NPU
    // claimed is reported above.)
    if outcome.gpu_section.is_some() {
        for (node, rule) in graph.nodes.iter().zip(&resolution.placed_by) {
            let Some(r) = rule else { continue };
            let device = resolution.rules[*r].device;
            if device == Device::Npu {
                continue;
            }
            let wanted = wanted_on(device, outcome);
            let elsewhere = dispatches.iter().find(|d| {
                d.device != rocket_device
                    && d.nodes.contains(&node.name)
                    && outcome_device(outcome, d, rocket_device) != wanted
            });
            if let Some(d) = elsewhere {
                problems.push(format!(
                    "{} was placed on the {} by `{}`, but it runs on the {} in {}",
                    node.name,
                    device.name(),
                    rule_text(*r),
                    outcome_device(outcome, d, rocket_device).label(&outcome.fallback),
                    d.entry_point
                ));
            }
        }
    }
    // A node with no dispatch of its own runs inside a neighbour's: an
    // epilogue ReLU inside its convolution's, which the convolution's matcher
    // claimed. The matcher checked the convolution's placement, not its
    // epilogue's, so a rule on the epilogue alone cannot hold.
    for (i, (node, rule)) in graph.nodes.iter().zip(&resolution.placed_by).enumerate() {
        let Some(r) = rule else { continue };
        let ran = outcome.ran_on[i];
        let wanted = wanted_on(resolution.rules[*r].device, outcome);
        if ran.folded
            && !ran.guessed
            && ran.device != RanOn::Folded
            && ran.device != wanted
            && !SHAPE_ONLY.contains(&node.op_type.as_str())
        {
            problems.push(format!(
                "{} was placed on the {} by `{}`, but it has no dispatch of its own and was \
                 folded into one on the {} (an epilogue fused into its producer, most \
                 likely): place its producer with it, or leave it to the default",
                node.name,
                resolution.rules[*r].device.name(),
                rule_text(*r),
                ran.device.label(&outcome.fallback),
            ));
        }
    }
    problems
}

/// Where a rule's device puts a node, in an outcome's terms.
fn wanted_on(device: Device, outcome: &Outcome) -> RanOn {
    match device {
        Device::Npu => RanOn::Npu,
        Device::Gpu if outcome.gpu_section.is_some() => RanOn::Gpu,
        _ => RanOn::Fallback,
    }
}

/// A dispatch's device in an outcome's terms.
fn outcome_device(outcome: &Outcome, dispatch: &Dispatch, rocket_device: &str) -> RanOn {
    if dispatch.device == rocket_device {
        RanOn::Npu
    } else if outcome.gpu_section.as_deref() == Some(dispatch.device.as_str()) {
        RanOn::Gpu
    } else {
        RanOn::Fallback
    }
}

/// `--strict`: every node no rule places must run on the NPU, when the NPU
/// is in the set, in every outcome (each shape-set body is judged on its
/// own, and named). Rule-placed nodes are [`check`]'s. Returns the failure
/// message, or `None` when every node held.
pub fn strict_failure(
    graph: &Graph,
    resolution: Option<&Resolution>,
    outcomes: &[Outcome],
    rocket_device: &str,
    npu_in_set: bool,
    decisions: &crate::decisions::DecisionRecord,
) -> Option<String> {
    if !npu_in_set {
        return None;
    }
    let failures: Vec<String> = outcomes
        .iter()
        .filter_map(|o| strict_outcome(graph, resolution, o, rocket_device, decisions))
        .collect();
    (!failures.is_empty()).then(|| failures.join("\n"))
}

fn strict_outcome(
    graph: &Graph,
    resolution: Option<&Resolution>,
    outcome: &Outcome,
    rocket_device: &str,
    decisions: &crate::decisions::DecisionRecord,
) -> Option<String> {
    let dispatches = &outcome.dispatches;
    let mut lines = Vec::new();
    let mut by_op: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, node) in graph.nodes.iter().enumerate() {
        if resolution.is_some_and(|r| r.placed_by[i].is_some())
            || SHAPE_ONLY.contains(&node.op_type.as_str())
        {
            continue;
        }
        let ran = outcome.ran_on[i];
        if ran.device != RanOn::Fallback {
            continue;
        }
        let where_ = if ran.folded {
            if ran.guessed {
                "has no dispatch of its own; its consumer runs on the CPU".to_string()
            } else {
                "has no dispatch of its own and was folded into one on the CPU".to_string()
            }
        } else {
            let entry = dispatches
                .iter()
                .find(|d| {
                    d.device != rocket_device
                        && (d.nodes.contains(&node.name) || d.body_nodes.contains(&node.name))
                })
                .map(|d| d.entry_point.as_str())
                .unwrap_or("?");
            format!("runs on the CPU in {entry}")
        };
        let reason = decisions
            .decisions
            .iter()
            .find(|d| {
                d.location == node.name && !d.accepted() && outcome.owns_function(&d.function)
            })
            .map(|d| format!(": the planner refused it [{}]: {}", d.status, d.detail))
            .unwrap_or_default();
        lines.push(format!("{} ({}) {where_}{reason}", node.name, node.op_type));
        *by_op.entry(node.op_type.as_str()).or_default() += 1;
    }
    if lines.is_empty() {
        return None;
    }
    let summary: Vec<String> = by_op.iter().map(|(op, n)| format!("{op} x{n}")).collect();
    Some(format!(
        "--strict: {}{} node(s) fell back to the CPU instead of running on the NPU ({}). Place \
         the ones meant for the CPU with a rule, e.g. --place 'cpu op: {}':\n  {}",
        outcome.prefix(),
        lines.len(),
        summary.join(", "),
        by_op.keys().copied().collect::<Vec<_>>().join(" "),
        lines.join("\n  ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        decisions::DecisionRecord,
        devices::DeviceSet,
        placement::{Node, Source, parse_rule, resolve},
    };

    fn npu_cpu() -> Devices {
        Devices {
            rocket: "rocket_device".to_string(),
            fallback: "cpu".to_string(),
            gpu_section: None,
        }
    }

    /// input -> /a/Conv -> /a/Relu -> /b/Conv -> /head/Softmax
    fn graph() -> Graph {
        let node = |name: &str, op: &str, operands: Vec<Source>| Node {
            name: name.to_string(),
            op_type: op.to_string(),
            operands,
            result_types: vec!["!torch.vtensor<[1,8,4,4],f16>".to_string()],
            outputs: vec![format!("{name}_output_0")],
            position: String::new(),
        };
        Graph {
            nodes: vec![
                node("/a/Conv", "Conv", vec![Source::Input(0)]),
                node("/a/Relu", "Relu", vec![Source::Node(0, 0)]),
                node("/b/Conv", "Conv", vec![Source::Node(1, 0)]),
                node("/head/Softmax", "Softmax", vec![Source::Node(2, 0)]),
            ],
            inputs: vec!["input".to_string()],
            tensors: Default::default(),
            has_node_outputs: true,
        }
    }

    fn dispatch(device: &str, entry: &str, nodes: &[&str]) -> Dispatch {
        Dispatch {
            device: device.to_string(),
            entry_point: entry.to_string(),
            executable: String::new(),
            nodes: nodes.iter().map(|n| n.to_string()).collect(),
            body_nodes: vec![],
            positions: vec![],
            function: "main_graph$async".to_string(),
        }
    }

    fn resolution(rules: &[&str]) -> Resolution {
        let rules = rules
            .iter()
            .map(|r| parse_rule(r, "t:1").unwrap())
            .collect();
        resolve(&graph(), rules, DeviceSet::DEFAULT).unwrap()
    }

    /// /a/Conv and its folded ReLU on the NPU, /b/Conv and the softmax on the
    /// CPU: what `cpu nodes: /b/*` plus the default gives.
    fn split() -> Vec<Dispatch> {
        vec![
            dispatch("rocket_device", "@rocket_conv", &["/a/Conv"]),
            dispatch("cpu_device", "@d0_conv", &["/b/Conv"]),
            dispatch("cpu_device", "@d1_softmax", &["/head/Softmax"]),
        ]
    }

    #[test]
    fn folded_nodes_take_their_producers_device_and_boundaries_are_counted() {
        let g = graph();
        let o = outcome(&g, &split(), &npu_cpu());
        let labels: Vec<String> = o.ran_on.iter().map(|r| r.label("cpu")).collect();
        assert_eq!(labels, vec!["npu", "npu (folded)", "cpu", "cpu"]);
        assert_eq!(
            o.boundaries,
            vec![Boundary {
                tensor: "/a/Relu_output_0".to_string(),
                from: RanOn::Npu,
                to: RanOn::Fallback,
                bytes: Some(256),
            }]
        );
        assert!(
            o.render_boundaries().contains("1 tensor(s)"),
            "{}",
            o.render_boundaries()
        );
    }

    /// `--gpu --cpu`: the GPU as a section device beside the CPU fallback.
    fn gpu_cpu() -> Devices {
        Devices {
            rocket: "rocket_device".to_string(),
            fallback: "cpu".to_string(),
            gpu_section: Some("gpu_device".to_string()),
        }
    }

    fn gpu_cpu_resolution(rules: &[&str]) -> Resolution {
        let rules = rules
            .iter()
            .map(|r| parse_rule(r, "t:1").unwrap())
            .collect();
        let set = DeviceSet {
            npu: false,
            gpu: true,
            cpu: true,
        };
        resolve(&graph(), rules, set).unwrap()
    }

    #[test]
    fn a_gpu_section_is_its_own_device_with_boundaries_both_ways() {
        let g = graph();
        let r = gpu_cpu_resolution(&["gpu nodes: /b/Conv"]);
        let dispatches = vec![
            dispatch("cpu_device", "@d0_conv", &["/a/Conv"]),
            dispatch("gpu_device", "@d1_conv", &["/b/Conv"]),
            dispatch("cpu_device", "@d2_softmax", &["/head/Softmax"]),
        ];
        let o = outcome(&g, &dispatches, &gpu_cpu());
        let labels: Vec<String> = o.ran_on.iter().map(|r| r.label("cpu")).collect();
        assert_eq!(labels, vec!["cpu", "cpu (folded)", "gpu", "cpu"]);
        let crossings: Vec<(RanOn, RanOn)> = o.boundaries.iter().map(|b| (b.from, b.to)).collect();
        assert_eq!(
            crossings,
            vec![(RanOn::Fallback, RanOn::Gpu), (RanOn::Gpu, RanOn::Fallback)]
        );
        assert!(
            o.render_boundaries().contains("cross between devices"),
            "{}",
            o.render_boundaries()
        );
        check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap();
    }

    #[test]
    fn a_gpu_node_left_on_the_cpu_is_reported() {
        let g = graph();
        let r = gpu_cpu_resolution(&["gpu op: Softmax"]);
        let dispatches = vec![
            dispatch("cpu_device", "@d0_conv", &["/a/Conv"]),
            dispatch("cpu_device", "@d1_conv", &["/b/Conv"]),
            dispatch("cpu_device", "@d2_softmax", &["/head/Softmax"]),
        ];
        let o = outcome(&g, &dispatches, &gpu_cpu());
        let err = check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap_err();
        assert!(
            err.contains("/head/Softmax was placed on the gpu by `gpu op: Softmax (t:1)`, but it runs on the cpu in @d2_softmax"),
            "{err}"
        );
    }

    /// A dispatch rooted at a node says where it runs; one that only fused
    /// it into its body does not override that. IREE moves a layout
    /// transpose across a section boundary, so the GPU dispatch of the node
    /// after a section names its producer too.
    #[test]
    fn a_node_runs_where_its_own_dispatch_is_rooted() {
        let g = graph();
        let mut on_gpu = dispatch("gpu_device", "@d2_softmax", &["/head/Softmax"]);
        on_gpu.body_nodes = vec!["/head/Softmax".to_string(), "/b/Conv".to_string()];
        let dispatches = vec![
            dispatch("cpu_device", "@d0_conv", &["/a/Conv"]),
            dispatch("cpu_device", "@d1_conv", &["/b/Conv"]),
            on_gpu,
        ];
        let o = outcome(&g, &dispatches, &gpu_cpu());
        let labels: Vec<String> = o.ran_on.iter().map(|r| r.label("cpu")).collect();
        assert_eq!(labels, vec!["cpu", "cpu (folded)", "cpu", "gpu"]);
    }

    #[test]
    fn a_placement_that_held_passes() {
        let g = graph();
        let r = resolution(&["cpu nodes: /b/*", "npu nodes: /a/Conv"]);
        let o = outcome(&g, &split(), &npu_cpu());
        check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap();
    }

    #[test]
    fn a_cpu_node_the_npu_claimed_is_reported() {
        let g = graph();
        let r = resolution(&["cpu nodes: /a/Conv"]);
        let o = outcome(&g, &split(), &npu_cpu());
        let err = check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap_err();
        assert!(err.contains("/a/Conv was placed on the cpu"), "{err}");
        assert!(err.contains("the NPU claimed it in @rocket_conv"), "{err}");
    }

    #[test]
    fn an_npu_node_left_on_the_cpu_is_reported() {
        let g = graph();
        let r = resolution(&["npu op: Softmax"]);
        let o = outcome(&g, &split(), &npu_cpu());
        let err = check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap_err();
        assert!(err.contains("/head/Softmax was placed on the NPU"), "{err}");
        assert!(
            err.contains("runs on the cpu_device in @d1_softmax"),
            "{err}"
        );
    }

    #[test]
    fn a_dispatch_that_mixes_two_sections_is_reported() {
        let g = graph();
        let r = resolution(&["npu nodes: /a/Conv", "cpu nodes: /b/Conv"]);
        let fused = vec![dispatch("cpu_device", "@d0_fused", &["/a/Conv", "/b/Conv"])];
        let o = outcome(&g, &fused, &npu_cpu());
        let err = check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap_err();
        assert!(
            err.contains("@d0_fused computes nodes placed on different devices"),
            "{err}"
        );
    }

    #[test]
    fn strict_names_every_unplaced_node_that_fell_back() {
        let g = graph();
        let o = outcome(&g, &split(), &npu_cpu());
        let text = strict_failure(
            &g,
            None,
            std::slice::from_ref(&o),
            "rocket_device",
            true,
            &DecisionRecord::default(),
        )
        .expect("two nodes fell back");
        assert!(text.starts_with("--strict: 2 node(s) fell back"), "{text}");
        assert!(text.contains("(Conv x1, Softmax x1)"), "{text}");
        assert!(
            text.contains("/b/Conv (Conv) runs on the CPU in @d0_conv"),
            "{text}"
        );
        assert!(!text.contains("/a/Relu"), "{text}");
        // A rule that puts them on the CPU makes them first choice there.
        let r = resolution(&["cpu nodes: /b/Conv /head/Softmax"]);
        assert_eq!(
            strict_failure(
                &g,
                Some(&r),
                std::slice::from_ref(&o),
                "rocket_device",
                true,
                &DecisionRecord::default()
            ),
            None
        );
        // Without the NPU in the set, the CPU is everyone's first choice.
        assert_eq!(
            strict_failure(
                &g,
                None,
                std::slice::from_ref(&o),
                "rocket_device",
                false,
                &DecisionRecord::default()
            ),
            None
        );
    }

    #[test]
    fn a_rule_on_a_folded_epilogue_alone_is_reported() {
        let g = graph();
        let r = resolution(&["cpu nodes: /a/Relu"]);
        let o = outcome(&g, &split(), &npu_cpu());
        let err = check(
            &g,
            &r,
            std::slice::from_ref(&o),
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap_err();
        assert!(err.contains("/a/Relu was placed on the cpu"), "{err}");
        assert!(err.contains("folded into one on the npu"), "{err}");
    }

    /// A two-body shape set: the same graph at two shapes, the second's
    /// tensors smaller. In @main_graph$224x224 the NPU runs /a/Conv and
    /// /b/Conv; in @main_graph$160x192 it runs /a/Conv alone, and /b/Conv
    /// falls back. Every dispatch of the second body calls an executable
    /// named after the first, which is what IREE does when it folds two
    /// identical executables, so only the enclosing function tells them apart.
    fn shape_set() -> (crate::placement::Graphs, Vec<Dispatch>) {
        let big = graph();
        let mut small = graph();
        for node in &mut small.nodes {
            node.result_types = vec!["!torch.vtensor<[1,8,2,2],f16>".to_string()];
        }
        let graphs = crate::placement::Graphs {
            graph: big.clone(),
            bodies: vec![
                ("main_graph$224x224".to_string(), big),
                ("main_graph$160x192".to_string(), small),
            ],
        };
        let in_fn = |function: &str, d: Dispatch| Dispatch {
            function: function.to_string(),
            ..d
        };
        let dispatches = vec![
            in_fn("", dispatch("cpu_device", "@init_transpose", &[])),
            in_fn(
                "main_graph$224x224$async",
                dispatch("rocket_device", "@rocket_conv_a", &["/a/Conv"]),
            ),
            in_fn(
                "main_graph$224x224$async",
                dispatch("rocket_device", "@rocket_conv_b", &["/b/Conv"]),
            ),
            in_fn(
                "main_graph$224x224$async",
                dispatch(
                    "cpu_device",
                    "@main_graph$224x224$async_dispatch_1",
                    &["/head/Softmax"],
                ),
            ),
            in_fn(
                "main_graph$160x192$async",
                dispatch("rocket_device", "@rocket_conv_a", &["/a/Conv"]),
            ),
            in_fn(
                "main_graph$160x192$async",
                dispatch(
                    "cpu_device",
                    "@main_graph$160x192$async_dispatch_0",
                    &["/b/Conv"],
                ),
            ),
            in_fn(
                "main_graph$160x192$async",
                dispatch(
                    "cpu_device",
                    "@main_graph$224x224$async_dispatch_1",
                    &["/head/Softmax"],
                ),
            ),
        ];
        (graphs, dispatches)
    }

    #[test]
    fn a_shape_set_gets_one_outcome_per_body_from_its_own_dispatches() {
        let (graphs, dispatches) = shape_set();
        let outcomes = outcomes(&graphs, &dispatches, &npu_cpu());
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].body.as_deref(), Some("main_graph$224x224"));
        assert_eq!(outcomes[1].body.as_deref(), Some("main_graph$160x192"));
        // Its own three, plus the initializer's, which belongs to no body.
        assert_eq!(outcomes[0].dispatches.len(), 4);
        assert_eq!(outcomes[1].dispatches.len(), 4);
        let labels = |o: &Outcome| o.ran_on.iter().map(|r| r.label("cpu")).collect::<Vec<_>>();
        assert_eq!(labels(&outcomes[0]), ["npu", "npu (folded)", "npu", "cpu"]);
        assert_eq!(labels(&outcomes[1]), ["npu", "npu (folded)", "cpu", "cpu"]);
        // Each body's boundaries are sized by its own types.
        assert_eq!(outcomes[0].boundaries.len(), 1);
        assert_eq!(outcomes[0].boundaries[0].tensor, "/b/Conv_output_0");
        assert_eq!(outcomes[0].boundaries[0].bytes, Some(256));
        assert_eq!(outcomes[1].boundaries[0].tensor, "/a/Relu_output_0");
        assert_eq!(outcomes[1].boundaries[0].bytes, Some(64));
        let text = outcomes[1].render_boundaries();
        assert!(
            text.starts_with("Device boundaries in @main_graph$160x192 (1 tensor(s)"),
            "{text}"
        );
        // A module with one graph keeps every dispatch and names no body.
        let one = crate::placement::Graphs {
            graph: graph(),
            bodies: vec![],
        };
        let single = outcomes_of(&one, &split());
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].body, None);
        assert!(
            single[0]
                .render_boundaries()
                .starts_with("Device boundaries (1 tensor(s)")
        );
    }

    fn outcomes_of(graphs: &crate::placement::Graphs, dispatches: &[Dispatch]) -> Vec<Outcome> {
        outcomes(graphs, dispatches, &npu_cpu())
    }

    #[test]
    fn a_shape_set_placement_is_checked_per_body_and_names_the_body() {
        let (graphs, dispatches) = shape_set();
        let outcomes = outcomes_of(&graphs, &dispatches);
        let g = &graphs.graph;
        // Held in the first body, broken in the second.
        let r = resolution(&["npu nodes: /b/Conv"]);
        let mut decisions = DecisionRecord::default();
        for function in ["main_graph$224x224$async", "main_graph$160x192$async"] {
            decisions.decisions.push(crate::decisions::Decision {
                function: function.to_string(),
                location: "/b/Conv".to_string(),
                decision: if function.contains("224") {
                    "direct"
                } else {
                    "cpu"
                }
                .to_string(),
                status: if function.contains("224") {
                    "ok"
                } else {
                    "unvalidated_configuration"
                }
                .to_string(),
                detail: if function.contains("224") {
                    ""
                } else {
                    "too narrow"
                }
                .to_string(),
                ..Default::default()
            });
        }
        let err = check(g, &r, &outcomes, "rocket_device", &decisions).unwrap_err();
        assert!(
            err.starts_with("--place: 1 placement(s) did not hold"),
            "{err}"
        );
        assert!(
            err.contains(
                "in @main_graph$160x192: /b/Conv was placed on the NPU by `npu nodes: /b/Conv (t:1)`, \
                 but it runs on the cpu_device in @main_graph$160x192$async_dispatch_0: the \
                 planner refused it [unvalidated_configuration]: too narrow"
            ),
            "{err}"
        );
        // A CPU rule on /b/Conv breaks in the first body only, where the NPU
        // claimed it.
        let r = resolution(&["cpu nodes: /b/Conv"]);
        let err = check(g, &r, &outcomes, "rocket_device", &decisions).unwrap_err();
        assert!(
            err.contains("in @main_graph$224x224: /b/Conv was placed on the cpu"),
            "{err}"
        );
        assert!(!err.contains("@main_graph$160x192:"), "{err}");

        let text = strict_failure(g, None, &outcomes, "rocket_device", true, &decisions)
            .expect("both bodies fall back somewhere");
        let lines: Vec<&str> = text.lines().filter(|l| l.starts_with("--strict")).collect();
        assert_eq!(lines.len(), 2, "one verdict per body that failed:\n{text}");
        assert!(
            lines[0].starts_with("--strict: in @main_graph$224x224: 1 node(s) fell back"),
            "{text}"
        );
        assert!(
            lines[1].starts_with("--strict: in @main_graph$160x192: 2 node(s) fell back"),
            "{text}"
        );
        assert!(
            text.contains(
                "/b/Conv (Conv) runs on the CPU in @main_graph$160x192$async_dispatch_0: the \
                 planner refused it [unvalidated_configuration]"
            ),
            "{text}"
        );
        // A rule for the softmax clears the first body; the second still has
        // /b/Conv on the CPU, and only it is named.
        let r = resolution(&["cpu nodes: /head/Softmax"]);
        let held = strict_failure(g, Some(&r), &outcomes, "rocket_device", true, &decisions)
            .expect("/b/Conv still falls back in the second body");
        assert!(
            held.starts_with("--strict: in @main_graph$160x192: 1 node(s)"),
            "{held}"
        );
        assert!(!held.contains("@main_graph$224x224"), "{held}");
    }
}
