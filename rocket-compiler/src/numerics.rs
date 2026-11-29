//! A placement rule's numerics (agent-docs/device-placement-design.md,
//! "Contract 2" and Phase 3).
//!
//! `DEVICE NUMERICS SELECTOR`: the numerics word says what the section
//! computes in. What this compiler can honour today:
//!
//! | device | `fp16` | `int8` | `f32` |
//! |---|---|---|---|
//! | npu | float, or a QDQ section run in float | a QDQ section, as int8 requant | refused: the NPU computes fp16 or int8 |
//! | cpu | refused: no CPU fp16 path yet | a QDQ section, IREE's integer math | float, or a QDQ section run in float |
//! | gpu | refused: no GPU fp16 sections yet | refused: the GPU is float-only | float |
//!
//! `int8` on a section that is not already quantized is refused: quantizing
//! a float section is `rocket-quantize` (quantize-in-compiler-design.md),
//! which is not built.
//!
//! A QDQ section given float numerics runs in float. Two things make that
//! true:
//! - Right after parsing, every QuantizeLinear -> DequantizeLinear pair
//!   *inside* the section is removed: a pair whose producer and every
//!   consumer are nodes in a float section. The tensor between two float
//!   nodes stays float. Pairs on the section's boundary stay, so its input
//!   is still the int8 codes the backbone wrote and its output is quantized
//!   for whatever reads it.
//! - `rocket.numerics` (node -> numerics) goes on the module, and the QDQ
//!   rewrites (`rocket-fuse-qdq-conv` and its siblings, `RocketSections.h`)
//!   leave a node it names in float rather than folding its DQ/Q into int8.
//!
//! The model this computes is the ONNX graph with those same pairs deleted,
//! which is what ONNX Runtime is compared against.

use std::{collections::BTreeMap, ffi::c_void};

use crate::{
    compiler::mlir::{MlirApi, MlirNamedAttribute, MlirOperation, MlirStringRef},
    placement::{Device, Graph, Resolution, Source},
};

/// The module attribute the QDQ rewrites read.
pub const NUMERICS_ATTR: &str = "rocket.numerics";

const QUANTIZE: &str = "QuantizeLinear";
const DEQUANTIZE: &str = "DequantizeLinear";

fn is_float(numerics: &str) -> bool {
    numerics == "fp16" || numerics == "f32"
}

/// Whether a node is part of a QDQ model's quantized computation: a Q or DQ
/// itself, or a node that reads a DequantizeLinear's output.
fn quantized(graph: &Graph, node: usize) -> bool {
    let n = &graph.nodes[node];
    n.op_type == QUANTIZE
        || n.op_type == DEQUANTIZE
        || n.operands.iter().any(|operand| match operand {
            Source::Node(p, _) => graph.nodes[*p].op_type == DEQUANTIZE,
            Source::Input(_) => false,
        })
}

/// Refuses numerics a device does not have here, and `int8` on a section
/// that is not quantized. Every problem, not just the first.
pub fn validate(graph: &Graph, resolution: &Resolution) -> Result<(), String> {
    let mut problems = Vec::new();
    for (index, rule) in resolution.rules.iter().enumerate() {
        let Some(numerics) = rule.numerics.as_deref() else {
            continue;
        };
        let refusal = match (rule.device, numerics) {
            (Device::Npu, "fp16" | "int8")
            | (Device::Cpu, "f32" | "int8")
            | (Device::Gpu, "f32") => None,
            (Device::Npu, _) => Some("the NPU computes fp16 or int8; f32 belongs on the CPU"),
            (Device::Cpu, _) => Some("this compiler has no CPU fp16 path yet; use f32"),
            (Device::Gpu, "int8") => Some("the GPU is float-only (contract 2)"),
            (Device::Gpu, _) => Some("GPU fp16 sections are not built yet; use f32"),
        };
        if let Some(why) = refusal {
            problems.push(format!("{}: `{rule}`: {why}", rule.origin));
            continue;
        }
        if numerics == "int8" {
            let unquantized: Vec<&str> = resolution
                .placed_by
                .iter()
                .enumerate()
                .filter(|(i, r)| **r == Some(index) && !quantized(graph, *i))
                .map(|(i, _)| graph.nodes[i].name.as_str())
                .collect();
            if !unquantized.is_empty() {
                let shown: Vec<&str> = unquantized.iter().take(5).copied().collect();
                problems.push(format!(
                    "{}: `{rule}` asks for int8 on {} node(s) that are not quantized ({}{}): \
                     quantizing a float section needs rocket-quantize \
                     (quantize-in-compiler-design.md), which is not built. Quantize the model \
                     with tools/quantize_onnx_int8.py, or drop `int8` from the rule",
                    rule.origin,
                    unquantized.len(),
                    shown.join(", "),
                    if unquantized.len() > shown.len() {
                        ", ..."
                    } else {
                        ""
                    }
                ));
            }
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "--place: {} rule(s) ask for numerics this compiler cannot give:\n  {}",
            problems.len(),
            problems.join("\n  ")
        ))
    }
}

/// Node name -> `fp16`/`f32`, for every node a rule gives float numerics.
pub fn float_nodes(graph: &Graph, resolution: &Resolution) -> BTreeMap<String, String> {
    graph
        .nodes
        .iter()
        .zip(&resolution.placed_by)
        .filter_map(|(node, rule)| {
            let numerics = resolution.rules[(*rule)?].numerics.as_deref()?;
            is_float(numerics).then(|| (node.name.clone(), numerics.to_string()))
        })
        .collect()
}

/// Whether any float rule touches a quantized node: only then is there
/// anything for the plugin to leave in float.
pub fn dequantizes(graph: &Graph, resolution: &Resolution) -> bool {
    (0..graph.nodes.len()).any(|i| {
        resolution.placed_by[i]
            .and_then(|r| resolution.rules[r].numerics.as_deref())
            .is_some_and(is_float)
            && quantized(graph, i)
    })
}

pub fn write_numerics(api: &MlirApi, module: MlirOperation, nodes: &BTreeMap<String, String>) {
    unsafe {
        let context = (api.mlirOperationGetContext)(module);
        let entries: Vec<MlirNamedAttribute> = nodes
            .iter()
            .map(|(node, numerics)| MlirNamedAttribute {
                name: (api.mlirIdentifierGet)(context, MlirStringRef::new(node)),
                attribute: (api.mlirStringAttrGet)(context, MlirStringRef::new(numerics)),
            })
            .collect();
        let dictionary =
            (api.mlirDictionaryAttrGet)(context, entries.len() as isize, entries.as_ptr());
        (api.mlirOperationSetAttributeByName)(
            module,
            MlirStringRef::new(NUMERICS_ATTR),
            dictionary,
        );
    }
}

pub fn remove_numerics(api: &MlirApi, module: MlirOperation) {
    unsafe {
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(NUMERICS_ATTR));
    }
}

/// A `torch.operator "onnx.<Op>"`, its op type and node name.
fn onnx_op(api: &MlirApi, op: MlirOperation) -> Option<(String, String)> {
    unsafe {
        if op.is_null()
            || (api.mlirIdentifierStr)((api.mlirOperationGetName)(op)).to_owned_string()
                != "torch.operator"
        {
            return None;
        }
        let attr = (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("name"));
        if attr.is_null() || !(api.mlirAttributeIsAString)(attr) {
            return None;
        }
        let op_type = (api.mlirStringAttrGetValue)(attr).to_owned_string();
        let op_type = op_type
            .strip_prefix("onnx.")
            .unwrap_or(&op_type)
            .to_string();
        let mut names = Vec::new();
        let mut positions = Vec::new();
        crate::sections::collect_location(
            api,
            (api.mlirOperationGetLocation)(op),
            &mut names,
            &mut positions,
        );
        Some((op_type, names.into_iter().next().unwrap_or_default()))
    }
}

/// Removes every QuantizeLinear -> DequantizeLinear pair inside a float
/// section: the Q reads a node in `floats`, and every reader of the DQ is a
/// node in `floats`. The DQ's readers read the Q's input instead; the DQ
/// goes, and the Q too once nothing reads it. Returns how many pairs went.
pub fn remove_internal_pairs(
    api: &MlirApi,
    module: MlirOperation,
    floats: &BTreeMap<String, String>,
) -> usize {
    struct Walk<'a> {
        api: &'a MlirApi,
        dequantizes: Vec<MlirOperation>,
    }

    unsafe extern "C" fn callback(op: MlirOperation, user_data: *mut c_void) -> u32 {
        let walk = unsafe { &mut *user_data.cast::<Walk<'_>>() };
        if onnx_op(walk.api, op).is_some_and(|(op_type, _)| op_type == DEQUANTIZE) {
            walk.dequantizes.push(op);
        }
        crate::compiler::mlir::WALK_ADVANCE
    }

    let mut walk = Walk {
        api,
        dequantizes: Vec::new(),
    };
    unsafe {
        (api.mlirOperationWalk)(
            module,
            callback,
            (&mut walk as *mut Walk<'_>).cast(),
            crate::compiler::mlir::WALK_PRE_ORDER,
        )
    };

    let in_float = |op: MlirOperation| {
        onnx_op(api, op).is_some_and(|(op_type, name)| {
            op_type != QUANTIZE && op_type != DEQUANTIZE && floats.contains_key(&name)
        })
    };
    let mut removed = 0;
    for dequantize in walk.dequantizes {
        unsafe {
            if (api.mlirOperationGetNumOperands)(dequantize) < 1 {
                continue;
            }
            let codes = (api.mlirOperationGetOperand)(dequantize, 0);
            if !(api.mlirValueIsAOpResult)(codes) {
                continue;
            }
            let quantize = (api.mlirOpResultGetOwner)(codes);
            if !onnx_op(api, quantize).is_some_and(|(op_type, _)| op_type == QUANTIZE)
                || (api.mlirOperationGetNumOperands)(quantize) < 1
            {
                continue;
            }
            let float_value = (api.mlirOperationGetOperand)(quantize, 0);
            if !(api.mlirValueIsAOpResult)(float_value)
                || !in_float((api.mlirOpResultGetOwner)(float_value))
            {
                continue;
            }
            let result = (api.mlirOperationGetResult)(dequantize, 0);
            let mut use_ = (api.mlirValueGetFirstUse)(result);
            let mut readers = 0;
            let mut all_float = true;
            while !(api.mlirOpOperandIsNull)(use_) {
                readers += 1;
                all_float &= in_float((api.mlirOpOperandGetOwner)(use_));
                use_ = (api.mlirOpOperandGetNextUse)(use_);
            }
            if readers == 0 || !all_float {
                continue;
            }
            (api.mlirValueReplaceAllUsesOfWith)(result, float_value);
            (api.mlirOperationDestroy)(dequantize);
            removed += 1;
            let quantized_result = (api.mlirOperationGetResult)(quantize, 0);
            if (api.mlirOpOperandIsNull)((api.mlirValueGetFirstUse)(quantized_result)) {
                (api.mlirOperationDestroy)(quantize);
            }
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        devices::DeviceSet,
        placement::{Node, parse_rule, resolve},
    };

    /// DQ(in) -> Conv -> Q -> DQ -> Gemm -> Q, and a float node `/f/Add` fed
    /// only by the graph input.
    fn graph() -> Graph {
        let node = |name: &str, op: &str, operands: Vec<Source>| Node {
            name: name.to_string(),
            op_type: op.to_string(),
            operands,
            result_types: vec![],
            outputs: vec![],
        };
        Graph {
            nodes: vec![
                node("in_dq", DEQUANTIZE, vec![Source::Input(0)]),
                node("/a/Conv", "Conv", vec![Source::Node(0, 0)]),
                node("/a/Conv_q", QUANTIZE, vec![Source::Node(1, 0)]),
                node("/a/Conv_dq", DEQUANTIZE, vec![Source::Node(2, 0)]),
                node("/head/Gemm", "Gemm", vec![Source::Node(3, 0)]),
                node("/f/Add", "Add", vec![Source::Input(0)]),
            ],
            inputs: vec!["input".to_string()],
            tensors: Default::default(),
            has_node_outputs: false,
        }
    }

    fn resolution(rules: &[&str]) -> Resolution {
        let rules = rules
            .iter()
            .map(|r| parse_rule(r, "t:1").unwrap())
            .collect();
        resolve(&graph(), rules, DeviceSet::DEFAULT).unwrap()
    }

    #[test]
    fn each_device_takes_only_the_numerics_it_has() {
        let g = graph();
        for ok in [
            "npu fp16 nodes: /head/*",
            "npu int8 nodes: /a/*",
            "cpu f32 nodes: /head/*",
            "cpu int8 nodes: /head/*",
        ] {
            validate(&g, &resolution(&[ok])).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for (bad, why) in [
            ("npu f32 nodes: /head/*", "the NPU computes fp16 or int8"),
            ("cpu fp16 nodes: /head/*", "no CPU fp16 path"),
        ] {
            let err = validate(&g, &resolution(&[bad])).unwrap_err();
            assert!(err.contains(why), "{bad}: {err}");
        }
    }

    #[test]
    fn int8_on_a_float_section_names_rocket_quantize() {
        let err = validate(&graph(), &resolution(&["npu int8 nodes: /f/*"])).unwrap_err();
        assert!(err.contains("rocket-quantize"), "{err}");
        assert!(err.contains("/f/Add"), "{err}");
    }

    #[test]
    fn float_numerics_on_quantized_nodes_dequantize() {
        let g = graph();
        let r = resolution(&["npu fp16 nodes: /head/*"]);
        assert!(dequantizes(&g, &r));
        assert_eq!(
            float_nodes(&g, &r),
            BTreeMap::from([("/head/Gemm".to_string(), "fp16".to_string())])
        );
        // Float numerics on a float node change nothing.
        assert!(!dequantizes(&g, &resolution(&["npu fp16 nodes: /f/*"])));
    }
}
