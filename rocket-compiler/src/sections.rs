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
/// rewrites stand down (`RocketSections.h`). It replaces rewriting the spec
/// with `spec::neutralize`.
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
    /// The ONNX node names in its location.
    pub nodes: Vec<String>,
    /// The ONNX node names in its outlined body's op locations, for a
    /// dispatch IREE formed (a Rocket one has no body to read). IREE names a
    /// dispatch after its root op alone, so an op it fused in -- a residual
    /// add feeding the next convolution's relayout, say -- shows up only here.
    pub body_nodes: Vec<String>,
    /// File positions in its location, for an input without names.
    pub positions: Vec<String>,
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
                let entry_point = if entry.is_null() {
                    "?".to_string()
                } else {
                    // `[@executable::@export]`: the export alone names it.
                    let printed = print_attribute(api, entry);
                    let inner = printed.trim_matches(|c| c == '[' || c == ']');
                    inner.rsplit("::").next().unwrap_or(inner).to_string()
                };
                let mut dispatch = Dispatch {
                    device,
                    entry_point,
                    nodes: Vec::new(),
                    body_nodes: Vec::new(),
                    positions: Vec::new(),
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
    /// Only dispatches on the other device name it.
    Fallback,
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

/// What placement did, node by node, and the tensors that cross devices.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub ran_on: Vec<Effective>,
    /// Name of the fallback device (`cpu`, or `gpu` for `--gpu`).
    pub fallback: String,
    pub boundaries: Vec<Boundary>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Boundary {
    pub tensor: String,
    pub from: RanOn,
    pub to: RanOn,
    pub bytes: Option<u64>,
}

pub fn outcome(
    graph: &Graph,
    dispatches: &[Dispatch],
    rocket_device: &str,
    fallback: &str,
) -> Outcome {
    let mut npu = std::collections::HashSet::new();
    let mut other = std::collections::HashSet::new();
    for dispatch in dispatches {
        let set = if dispatch.device == rocket_device {
            &mut npu
        } else {
            &mut other
        };
        set.extend(dispatch.nodes.iter().cloned());
        set.extend(dispatch.body_nodes.iter().cloned());
    }
    let own: Vec<RanOn> = graph
        .nodes
        .iter()
        .map(|node| {
            if npu.contains(&node.name) {
                RanOn::Npu
            } else if other.contains(&node.name) {
                RanOn::Fallback
            } else {
                RanOn::Folded
            }
        })
        .collect();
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
                crate::placement::Source::Node(p, _) => Some(device[*p]),
                crate::placement::Source::Input(_) => None,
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
        fallback: fallback.to_string(),
        boundaries,
    }
}

impl Outcome {
    pub fn render_boundaries(&self) -> String {
        let total: u64 = self.boundaries.iter().filter_map(|b| b.bytes).sum();
        let unknown = self.boundaries.iter().filter(|b| b.bytes.is_none()).count();
        let mut out = format!(
            "Device boundaries ({} tensor(s) cross between the NPU and the {}, {} byte(s) per \
             inference{}; a folded node counts on its producers' device, or its consumer's \
             when they disagree):\n",
            self.boundaries.len(),
            self.fallback,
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

/// The checks after the pin. Every problem, not just the first.
pub fn check(
    graph: &Graph,
    resolution: &Resolution,
    dispatches: &[Dispatch],
    outcome: &Outcome,
    rocket_device: &str,
    decisions: &crate::decisions::DecisionRecord,
) -> Result<(), String> {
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
            .find(|d| d.location == node.name && !d.accepted())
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
    // A node with no dispatch of its own runs inside a neighbour's: an
    // epilogue ReLU inside its convolution's, which the convolution's matcher
    // claimed. The matcher checked the convolution's placement, not its
    // epilogue's, so a rule on the epilogue alone cannot hold.
    for (i, (node, rule)) in graph.nodes.iter().zip(&resolution.placed_by).enumerate() {
        let Some(r) = rule else { continue };
        let ran = outcome.ran_on[i];
        let wanted = match resolution.rules[*r].device {
            Device::Npu => RanOn::Npu,
            _ => RanOn::Fallback,
        };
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

/// `--strict`: every node no rule places must run on the NPU, when the NPU
/// is in the set. Rule-placed nodes are [`check`]'s. Returns the failure
/// message, or `None` when every node held.
pub fn strict_failure(
    graph: &Graph,
    resolution: Option<&Resolution>,
    dispatches: &[Dispatch],
    outcome: &Outcome,
    rocket_device: &str,
    npu_in_set: bool,
    decisions: &crate::decisions::DecisionRecord,
) -> Option<String> {
    if !npu_in_set {
        return None;
    }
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
            .find(|d| d.location == node.name && !d.accepted())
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
        "--strict: {} node(s) fell back to the CPU instead of running on the NPU ({}). Place \
         the ones meant for the CPU with a rule, e.g. --place 'cpu op: {}':\n  {}",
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

    /// input -> /a/Conv -> /a/Relu -> /b/Conv -> /head/Softmax
    fn graph() -> Graph {
        let node = |name: &str, op: &str, operands: Vec<Source>| Node {
            name: name.to_string(),
            op_type: op.to_string(),
            operands,
            result_types: vec!["!torch.vtensor<[1,8,4,4],f16>".to_string()],
            outputs: vec![format!("{name}_output_0")],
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
            nodes: nodes.iter().map(|n| n.to_string()).collect(),
            body_nodes: vec![],
            positions: vec![],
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
        let o = outcome(&g, &split(), "rocket_device", "cpu");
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

    #[test]
    fn a_placement_that_held_passes() {
        let g = graph();
        let r = resolution(&["cpu nodes: /b/*", "npu nodes: /a/Conv"]);
        let o = outcome(&g, &split(), "rocket_device", "cpu");
        check(
            &g,
            &r,
            &split(),
            &o,
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap();
    }

    #[test]
    fn a_cpu_node_the_npu_claimed_is_reported() {
        let g = graph();
        let r = resolution(&["cpu nodes: /a/Conv"]);
        let o = outcome(&g, &split(), "rocket_device", "cpu");
        let err = check(
            &g,
            &r,
            &split(),
            &o,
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
        let o = outcome(&g, &split(), "rocket_device", "cpu");
        let err = check(
            &g,
            &r,
            &split(),
            &o,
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
        let o = outcome(&g, &fused, "rocket_device", "cpu");
        let err = check(
            &g,
            &r,
            &fused,
            &o,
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
        let o = outcome(&g, &split(), "rocket_device", "cpu");
        let text = strict_failure(
            &g,
            None,
            &split(),
            &o,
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
                &split(),
                &o,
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
                &split(),
                &o,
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
        let o = outcome(&g, &split(), "rocket_device", "cpu");
        let err = check(
            &g,
            &r,
            &split(),
            &o,
            "rocket_device",
            &DecisionRecord::default(),
        )
        .unwrap_err();
        assert!(err.contains("/a/Relu was placed on the cpu"), "{err}");
        assert!(err.contains("folded into one on the npu"), "{err}");
    }
}
