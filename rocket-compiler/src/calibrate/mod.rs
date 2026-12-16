//! `rocket-compiler calibrate` (agent-docs/quantize-in-compiler-design.md,
//! Phase 1): calibrated ranges for `--quantize-ranges`, from onnxruntime's
//! own kernels.
//!
//! 1. The `rocket-quantize-taps` pass, run on the import through
//!    `ireeCompilerInvocationRunPassPipeline`, lists the tensors the quantize
//!    pass needs a range for, once per option set.
//! 2. Each tap maps to an ONNX tensor by op ordinal (the importer emits nodes
//!    in graph order), checked by op type, node name and shape, exactly as
//!    Phase 0's `tools/quantize_onnx_int8.py --ranges-output` maps it.
//! 3. A copy of the ONNX gets a ReduceMin and a ReduceMax per tapped tensor
//!    as extra outputs (ORT's `MinMaxCalibrater.augment_graph`), plus a
//!    MatMul for a classifier's pre-bias product, which exists only in the
//!    split graph `split_gemms_for_quantization` writes.
//! 4. onnxruntime runs it over the `.npy` inputs, and the ranges merge as
//!    the minimum of minima and the maximum of maxima.

pub mod npy;
pub mod onnx;
pub mod ort;
pub mod ranges;

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    ffi::CString,
    fs,
    path::{Path, PathBuf},
};

use serde_json::Value as Json;

use crate::{
    compiler::{Invocation, Library, Session, Source},
    devices::DeviceSet,
    numerics,
    options::CalibrateArgs,
    placement,
};

use self::{
    onnx::{IntAttribute, Model},
    ranges::{MinMax, Provenance, RangesFile, TapOptions, TapRange},
};

/// One option set and the file its ranges go to.
#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    pub options: TapOptions,
    pub output: PathBuf,
}

/// `--also-output OPTIONS=PATH`: OPTIONS is `none`, or a comma list of
/// `residual-skip`, `classifier`, `matmul` and `exclude:NODE`.
pub fn parse_also_output(spec: &str) -> Result<Variant, String> {
    let (options, path) = spec
        .split_once('=')
        .ok_or_else(|| format!("--also-output {spec}: expected OPTIONS=PATH"))?;
    let mut set = TapOptions::default();
    for token in options.split(',').map(str::trim) {
        match token {
            "none" | "" => {}
            "residual-skip" => set.residual_skip = true,
            "classifier" => set.classifier = true,
            "matmul" => set.matmul = true,
            t => match t.strip_prefix("exclude:") {
                Some(node) if !node.is_empty() => set.exclude.push(node.to_string()),
                _ => {
                    return Err(format!(
                        "--also-output {spec}: unknown option {t:?} (residual-skip, classifier, \
                         exclude:NODE or none)"
                    ));
                }
            },
        }
    }
    Ok(Variant {
        options: set,
        output: PathBuf::from(path),
    })
}

/// A tap as `rocket-quantize-taps` lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tap {
    pub index: usize,
    pub op: String,
    pub ordinal: usize,
    pub slot: String,
    pub shape: Vec<i64>,
    pub dtype: String,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TapList {
    pub fingerprint: String,
    pub options: TapOptions,
    pub taps: Vec<Tap>,
}

pub fn parse_taps(text: &str) -> Result<TapList, String> {
    let root: Json = serde_json::from_str(text).map_err(|e| format!("tap list: {e}"))?;
    if root["version"] != 1 {
        return Err("tap list is not version 1".to_string());
    }
    let s = |v: &Json, key: &str| -> Result<String, String> {
        v[key]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("tap list: no string {key:?}"))
    };
    let n = |v: &Json, key: &str| -> Result<u64, String> {
        v[key]
            .as_u64()
            .ok_or_else(|| format!("tap list: no integer {key:?}"))
    };
    let options = &root["options"];
    let options = TapOptions {
        classifier: options["classifier"].as_bool().unwrap_or(false),
        residual_skip: options["residual_skip"].as_bool().unwrap_or(false),
        matmul: options["matmul"].as_bool().unwrap_or(false),
        exclude: options["exclude"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default(),
    };
    let mut taps = Vec::new();
    for t in root["taps"].as_array().ok_or("tap list: no taps")? {
        taps.push(Tap {
            index: n(t, "index")? as usize,
            op: s(t, "op")?,
            ordinal: n(t, "ordinal")? as usize,
            slot: s(t, "slot")?,
            shape: t["shape"]
                .as_array()
                .ok_or("tap list: no shape")?
                .iter()
                .map(|d| d.as_i64().ok_or("tap list: shape"))
                .collect::<Result<_, _>>()?,
            dtype: s(t, "dtype")?,
            name: t["name"].as_str().unwrap_or_default().to_string(),
        });
    }
    for (i, tap) in taps.iter().enumerate() {
        if tap.index != i {
            return Err(format!("tap list: tap {i} has index {}", tap.index));
        }
    }
    Ok(TapList {
        fingerprint: s(&root, "fingerprint")?,
        options,
        taps,
    })
}

/// Where a tap's range comes from in the augmented graph.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TapSource {
    /// A tensor the model already has.
    Tensor(String),
    /// The pre-bias product of the Gemm at this node index, computed by a
    /// MatMul the augmented graph adds.
    Product(usize),
}

/// A tap mapped to the ONNX graph: the tensor name the ranges file records
/// (Phase 0's), and where the value is computed.
#[derive(Clone, Debug, PartialEq)]
pub struct Mapped {
    pub tensor: String,
    pub source: TapSource,
}

fn has_input(node: &onnx::Node, i: usize) -> bool {
    node.inputs.get(i).is_some_and(|s| !s.is_empty())
}

fn shape_of(graph: &onnx::Graph<'_>, name: &str) -> Option<Vec<i64>> {
    if let Some(v) = graph.value(name) {
        return v
            .shape
            .as_ref()
            .map(|dims| dims.iter().map(|d| d.unwrap_or(-1)).collect());
    }
    graph.initializer(name).map(|t| t.dims.clone())
}

/// Maps `tap` the way `tools/quantize_onnx_int8.py`'s `tap_tensor_name` and
/// `write_ranges` do, and checks it: the ordinal exists, the node name
/// matches where the import kept it, the tensor is a float tensor of the
/// tap's shape. Any mismatch is an error, never a skipped tap.
pub fn map_tap(graph: &onnx::Graph<'_>, tap: &Tap) -> Result<Mapped, String> {
    let what = format!(
        "tap {} ({} #{} {})",
        tap.index, tap.op, tap.ordinal, tap.slot
    );
    let nodes: Vec<(usize, &onnx::Node)> = graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op_type == tap.op)
        .collect();
    let Some(&(node_index, node)) = nodes.get(tap.ordinal) else {
        return Err(format!(
            "{what}: the ONNX model has {} {} node(s). Was the MLIR imported from this model?",
            nodes.len(),
            tap.op
        ));
    };
    if !tap.name.is_empty() && !node.name.is_empty() && tap.name != node.name {
        return Err(format!(
            "{what}: the node is {:?} in the ONNX model but {:?} in the MLIR",
            node.name, tap.name
        ));
    }
    if tap.dtype != "f32" {
        return Err(format!(
            "{what}: the tap is {}; calibrate handles f32 tensors",
            tap.dtype
        ));
    }
    let (tensor, source, shape_name) = match tap.slot.as_str() {
        "result0" => {
            let out = node.outputs.first().ok_or(format!("{what}: no output"))?;
            (out.clone(), TapSource::Tensor(out.clone()), out.clone())
        }
        "product" => {
            check_plain_gemm(graph, node).map_err(|e| format!("{what}: {e}"))?;
            let out = &node.outputs[0];
            let tensor = if has_input(node, 2) {
                format!("{out}_matmul")
            } else {
                out.clone()
            };
            (tensor, TapSource::Product(node_index), out.clone())
        }
        slot => {
            let i: usize = slot
                .strip_prefix("input")
                .and_then(|i| i.parse().ok())
                .ok_or_else(|| format!("{what}: unknown slot {slot:?}"))?;
            let input = node
                .inputs
                .get(i)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("{what}: the node has no input {i}"))?;
            if graph.initializer(input).is_some() {
                return Err(format!(
                    "{what}: {input:?} is an initializer, not an activation"
                ));
            }
            (
                input.clone(),
                TapSource::Tensor(input.clone()),
                input.clone(),
            )
        }
    };
    let Some(shape) = shape_of(graph, &shape_name) else {
        return Err(format!(
            "{what}: the ONNX model records no shape for {shape_name:?}; run it through \
             quant_pre_process (the prepared model) so value_info covers every tensor"
        ));
    };
    if shape != tap.shape {
        return Err(format!(
            "{what}: ONNX tensor {shape_name:?} has shape {shape:?}, the MLIR operand {:?}",
            tap.shape
        ));
    }
    if let TapSource::Tensor(name) = &source
        && let Some(v) = graph.value(name)
        && v.elem_type != Some(onnx::FLOAT)
    {
        return Err(format!(
            "{what}: ONNX tensor {name:?} is {}, not float32; calibration quantizes from an \
             f32 model (tools/export_onnx.py --precision f32)",
            onnx::type_name(v.elem_type)
        ));
    }
    Ok(Mapped { tensor, source })
}

/// The Gemm form `split_gemms_for_quantization` splits: alpha = beta = 1, no
/// transA, a constant 2-D float B and a constant 1-D C (or none).
fn check_plain_gemm(graph: &onnx::Graph<'_>, node: &onnx::Node) -> Result<(), String> {
    let weight = node.inputs.get(1).and_then(|b| graph.initializer(b));
    let bias_ok = !has_input(node, 2)
        || graph
            .initializer(&node.inputs[2])
            .is_some_and(|c| c.dims.len() == 1);
    let plain = node.float_attribute("alpha", 1.0) == 1.0
        && node.float_attribute("beta", 1.0) == 1.0
        && node.int_attribute("transA", 0) == 0
        && weight.is_some_and(|w| w.dims.len() == 2 && w.data_type == onnx::FLOAT)
        && bias_ok;
    if plain {
        Ok(())
    } else {
        Err(format!(
            "Gemm {:?} is not the plain classifier form (alpha = beta = 1, no transA, constant \
             2-D float B, constant 1-D C) whose pre-bias product the classifier quantizes",
            node.name
        ))
    }
}

/// An initializer's float32 values: `raw_data`, `float_data`, or bytes in an
/// external file under `model_dir`.
fn float_values(t: &onnx::Initializer<'_>, model_dir: &Path) -> Result<Vec<f32>, String> {
    let count: usize = t.dims.iter().map(|&d| d as usize).product();
    let from_bytes = |b: &[u8]| -> Result<Vec<f32>, String> {
        if b.len() != count * 4 {
            return Err(format!(
                "initializer {:?}: {} bytes for {count} floats",
                t.name,
                b.len()
            ));
        }
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    };
    if !t.external_data.is_empty() {
        let get = |key: &str| {
            t.external_data
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        let location = get("location")
            .ok_or_else(|| format!("initializer {:?}: external data has no location", t.name))?;
        let offset: usize = get("offset")
            .map_or(Ok(0), str::parse)
            .map_err(|_| "offset")?;
        let file = fs::read(model_dir.join(location))
            .map_err(|e| format!("initializer {:?}: {location}: {e}", t.name))?;
        let bytes = file
            .get(offset..offset + count * 4)
            .ok_or_else(|| format!("initializer {:?}: {location} is too short", t.name))?;
        return from_bytes(bytes);
    }
    if let Some(raw) = t.raw_data {
        return from_bytes(raw);
    }
    if t.float_data.len() == count {
        return Ok(t.float_data.clone());
    }
    Err(format!("initializer {:?} has no float data", t.name))
}

/// Per source, the names of its ReduceMin and ReduceMax graph outputs.
pub type OutputNames = BTreeMap<TapSource, (String, String)>;

/// The additions to the graph that make every source an output: per
/// tensor a `ReduceMin` and a `ReduceMax` (keepdims 1) each followed by a
/// `Reshape` to `[-1]`, as `augment_graph` writes them, and per Gemm product
/// a `MatMul(A, B')` on B' = B (transposed once if transB, the way
/// `split_gemms_for_quantization` stores it). Returns the encoded fields and,
/// per source, its (min, max) output names.
pub fn augment(
    model: &Model<'_>,
    sources: &BTreeSet<TapSource>,
    model_dir: &Path,
) -> Result<(Vec<u8>, OutputNames), String> {
    let graph = &model.graph;
    let mut taken: BTreeSet<&str> = BTreeSet::new();
    for n in &graph.nodes {
        taken.extend(n.inputs.iter().chain(&n.outputs).map(String::as_str));
        taken.insert(&n.name);
    }
    taken.extend(graph.initializers.iter().map(|t| t.name.as_str()));
    taken.extend(
        graph
            .inputs
            .iter()
            .chain(&graph.outputs)
            .map(|v| v.name.as_str()),
    );
    let fresh = |name: &str| -> Result<String, String> {
        if taken.contains(name) {
            Err(format!(
                "the augmented graph needs the name {name:?}, which the model already uses"
            ))
        } else {
            Ok(name.to_string())
        }
    };

    let mut out = Vec::new();
    let shape = fresh("rocket_calibrate_reshape_to_1d")?;
    onnx::put_initializer(&mut out, &shape, onnx::INT64, &[1], &(-1i64).to_le_bytes());
    let mut names = BTreeMap::new();
    for source in sources {
        let tensor = match source {
            TapSource::Tensor(name) => name.clone(),
            &TapSource::Product(index) => {
                let node = &graph.nodes[index];
                let b = graph.initializer(&node.inputs[1]).unwrap();
                let weight = if node.int_attribute("transB", 0) != 0 {
                    let (n, k) = (b.dims[0] as usize, b.dims[1] as usize);
                    let w = float_values(b, model_dir)?;
                    let mut t = Vec::with_capacity(w.len() * 4);
                    for kk in 0..k {
                        for nn in 0..n {
                            t.extend_from_slice(&w[nn * k + kk].to_le_bytes());
                        }
                    }
                    let name = fresh(&format!("{}_matmul", b.name))?;
                    onnx::put_initializer(&mut out, &name, onnx::FLOAT, &[k as i64, n as i64], &t);
                    name
                } else {
                    b.name.clone()
                };
                let out_name = &node.outputs[0];
                let product = if has_input(node, 2) {
                    fresh(&format!("{out_name}_matmul"))?
                } else {
                    fresh(&format!("{out_name}_rocket_calibrate_product"))?
                };
                let name = node.name.clone();
                let base = if name.is_empty() { out_name } else { &name };
                onnx::put_node(
                    &mut out,
                    "MatMul",
                    &fresh(&format!("{base}_MatMul"))?,
                    &[&node.inputs[0], &weight],
                    &[&product],
                    &[],
                );
                product
            }
        };
        let mut pair = Vec::new();
        for op in ["ReduceMin", "ReduceMax"] {
            let reduced = fresh(&format!("{tensor}_{op}"))?;
            let unshaped = fresh(&format!("{reduced}_Reshape"))?;
            onnx::put_node(
                &mut out,
                op,
                &reduced,
                &[&tensor],
                &[&unshaped],
                &[IntAttribute {
                    name: "keepdims",
                    value: 1,
                }],
            );
            onnx::put_node(
                &mut out,
                "Reshape",
                &unshaped,
                &[&unshaped, &shape],
                &[&reduced],
                &[],
            );
            onnx::put_rank1_output(&mut out, &reduced, onnx::FLOAT);
            pair.push(reduced);
        }
        let max = pair.pop().unwrap();
        let min = pair.pop().unwrap();
        names.insert(source.clone(), (min, max));
    }
    Ok((out, names))
}

/// The model's runtime inputs: the graph inputs that are not initializers,
/// in graph order.
fn model_inputs<'g>(graph: &'g onnx::Graph<'_>) -> Result<Vec<&'g onnx::ValueInfo>, String> {
    let inputs: Vec<&onnx::ValueInfo> = graph
        .inputs
        .iter()
        .filter(|v| graph.initializer(&v.name).is_none())
        .collect();
    if inputs.is_empty() {
        return Err("the model has no runtime input to feed".to_string());
    }
    if let Some(half) = inputs.iter().find(|v| v.elem_type == Some(onnx::FLOAT16)) {
        return Err(format!(
            "this import is fp16 (its input {:?} is float16), and calibration quantizes from \
             an f32 model: export it as f32 (tools/export_onnx.py --precision f32) and import \
             that with `rocket import` --for-int8",
            half.name
        ));
    }
    Ok(inputs)
}

/// One calibration sample: a tensor's bytes per model input, in
/// [`model_inputs`] order.
type Sample = Vec<Vec<u8>>;

/// The samples one calibration file holds. An `.npy` feeds a single-input
/// model; an `.npz` (`numpy.savez`) holds one array per model input, by
/// name, and arrays no input names are ignored. Each array is one sample
/// or a stack of them (`samples`), and every input's must agree on how
/// many.
fn file_samples(
    bytes: &[u8],
    path: &Path,
    inputs: &[&onnx::ValueInfo],
) -> Result<Vec<Sample>, String> {
    let named = |v: &[&onnx::ValueInfo]| -> String {
        v.iter()
            .map(|i| format!("{:?}", i.name))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if !bytes.starts_with(b"PK") {
        let [input] = inputs else {
            return Err(format!(
                "{}: the model has {} inputs ({}), so each sample is an .npz with one array per \
                 input, by name: numpy.savez(path, {})",
                path.display(),
                inputs.len(),
                named(inputs),
                inputs
                    .iter()
                    .map(|i| format!("{}=...", i.name))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        };
        let array = npy::parse(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok(samples(array, input, path)?
            .into_iter()
            .map(|data| vec![data])
            .collect());
    }
    let mut arrays = npy::parse_npz(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut per_input: Vec<Vec<Vec<u8>>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        let Some(at) = arrays.iter().position(|(name, _)| *name == input.name) else {
            return Err(format!(
                "{}: no array {:?} for the model input of that name (it holds {})",
                path.display(),
                input.name,
                arrays
                    .iter()
                    .map(|(n, _)| format!("{n:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        };
        let (_, array) = arrays.swap_remove(at);
        per_input.push(samples(array, input, &path.join(&input.name))?);
    }
    let count = per_input[0].len();
    if let Some((i, other)) = per_input.iter().enumerate().find(|(_, s)| s.len() != count) {
        return Err(format!(
            "{}: {:?} holds {count} sample(s) and {:?} {}",
            path.display(),
            inputs[0].name,
            inputs[i].name,
            other.len()
        ));
    }
    let mut out: Vec<Sample> = (0..count)
        .map(|_| Vec::with_capacity(inputs.len()))
        .collect();
    for tensors in per_input {
        for (sample, data) in out.iter_mut().zip(tensors) {
            sample.push(data);
        }
    }
    Ok(out)
}

/// `[1, 3, 224, 224]`, `?` for a symbolic dimension.
fn dims_text(dims: &[Option<i64>]) -> String {
    let parts: Vec<String> = dims
        .iter()
        .map(|d| d.map_or("?".to_string(), |d| d.to_string()))
        .collect();
    format!("[{}]", parts.join(", "))
}

/// The samples one `.npy` holds: one array of the input's shape, or a stack
/// of them along a leading batch dimension when the input's batch is 1.
fn samples(
    array: npy::Array,
    input: &onnx::ValueInfo,
    path: &Path,
) -> Result<Vec<Vec<u8>>, String> {
    let shape = input.shape.as_ref().ok_or("the model input has no shape")?;
    if Some(array.dtype.onnx()) != input.elem_type {
        return Err(format!(
            "{}: {} data, but the model input {:?} is {}; write the samples as {}",
            path.display(),
            array.dtype,
            input.name,
            onnx::type_name(input.elem_type),
            onnx::type_name(input.elem_type),
        ));
    }
    let fits = |dims: &[usize]| {
        dims.len() == shape.len()
            && dims
                .iter()
                .zip(shape)
                .all(|(&a, d)| d.is_none_or(|d| d == a as i64))
    };
    if fits(&array.shape) {
        return Ok(vec![array.data]);
    }
    let mut one = array.shape.clone();
    if !one.is_empty() && shape.first() == Some(&Some(1)) {
        one[0] = 1;
        if fits(&one) {
            let size = array.data.len() / array.shape[0].max(1);
            return Ok(array.data.chunks_exact(size).map(<[u8]>::to_vec).collect());
        }
    }
    let mut stack = shape.clone();
    if let Some(first) = stack.first_mut() {
        *first = None;
    }
    Err(format!(
        "{}: shape {:?} does not fit the model input {:?}: one sample is {}{}",
        path.display(),
        array.shape,
        input.name,
        dims_text(shape),
        if shape.first() == Some(&Some(1)) {
            format!(
                ", or a stack of them {}",
                dims_text(&stack).replacen('?', "N", 1)
            )
        } else {
            String::new()
        }
    ))
}

/// The `.npy` and `.npz` files in `dir`, in name order.
pub fn npy_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "npy" || x == "npz") && p.is_file())
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no .npy or .npz files", dir.display()));
    }
    Ok(files)
}

/// The CPU, as far as ORT's kernel choice can tell: ORT picks its code by
/// CPU feature, so a ranges file says which machine made it.
pub fn machine() -> String {
    let arch = std::env::consts::ARCH;
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let field = |key: &str| {
        cpuinfo.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k.trim() == key).then(|| v.trim().to_string())
        })
    };
    let model = field("model name").unwrap_or_default();
    let flags = field("flags")
        .or_else(|| field("Features"))
        .unwrap_or_default();
    let wanted = [
        "avx",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512bw",
        "avx512vnni",
        "avx512_bf16",
        "avx_vnni",
        "amx_tile",
        "asimd",
        "asimddp",
        "fphp",
        "i8mm",
        "bf16",
        "sve",
    ];
    let present: Vec<&str> = flags
        .split_whitespace()
        .filter(|f| wanted.contains(f))
        .collect();
    let mut out = arch.to_string();
    if !model.is_empty() {
        out.push_str(&format!(", {model}"));
    }
    // ORT's default thread count follows the core count, and the thread
    // count changes the ranges.
    if let Ok(cpus) = std::thread::available_parallelism() {
        out.push_str(&format!(", {cpus} cpus"));
    }
    if !present.is_empty() {
        out.push_str(&format!(", {}", present.join(" ")));
    }
    out
}

/// The pass pipeline text for one option set's tap list.
pub fn taps_pipeline(options: &TapOptions, output: &Path) -> Result<String, String> {
    let path = output.to_string_lossy();
    let unsafe_chars = |s: &str| s.contains([',', '{', '}', ' ', '=']);
    if unsafe_chars(&path) {
        return Err(format!("temporary path {path} cannot be a pass option"));
    }
    let mut text = format!(
        "rocket-quantize-taps{{output={path} residual-skip={} classifier={}",
        options.residual_skip, options.classifier
    );
    if options.matmul {
        text.push_str(" matmul=true");
    }
    if !options.exclude.is_empty() {
        if let Some(bad) = options.exclude.iter().find(|n| unsafe_chars(n)) {
            return Err(format!(
                "--quantize-exclude {bad:?}: calibrate passes it as a pass option, which cannot \
                 hold ',', '{{', '}}', '=' or spaces; use its Op:ordinal form"
            ));
        }
        text.push_str(&format!(" exclude={}", options.exclude.join(",")));
    }
    text.push('}');
    Ok(text)
}

/// `--place`: resolves the rules on the import, as `compile` does, and puts
/// the int8 sections they make on the module before the taps are listed, so
/// the tap list and its fingerprint are the ones the compile will check.
fn place_sections(request: &Request, invocation: &Invocation) -> Result<(), Box<dyn Error>> {
    if request.place.is_empty() {
        return Ok(());
    }
    let set = if request.devices == DeviceSet::default() {
        DeviceSet::DEFAULT
    } else {
        request.devices
    };
    let graphs =
        invocation.edit_module(|api, module| placement::read_graphs(api, module, &[]))??;
    let rules = placement::load_rules(&request.place)?;
    let resolution = placement::resolve(&graphs.graph, rules, set)?;
    numerics::validate(&graphs.graph, &resolution, true)?;
    match numerics::QuantizeScope::of(&graphs.graph, &resolution) {
        Some(scope) => {
            invocation.edit_module(|api, module| scope.write(api, module))?;
            eprintln!(
                "calibrate: --place puts {} of {} node(s) in int8 sections",
                scope.nodes.len(),
                graphs.graph.nodes.len()
            );
        }
        None => eprintln!("calibrate: --place leaves the whole model to quantize"),
    }
    Ok(())
}

fn tap_lists(request: &Request, library: &Library) -> Result<Vec<TapList>, Box<dyn Error>> {
    let session = Session::create(library);
    let source = Source::open_file(&session, &request.import)?;
    let invocation = Invocation::create(&session);
    invocation.enable_console_diagnostics();
    invocation.parse_source(&source)?;
    place_sections(request, &invocation)?;
    let dir = std::env::temp_dir().join(format!("rocket-calibrate-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let mut lists = Vec::new();
    for (i, options) in request.variants.iter().enumerate() {
        let path = dir.join(format!("taps{i}.json"));
        let pipeline = taps_pipeline(options, &path)?;
        let ran = invocation.run_pass_pipeline(&pipeline);
        let text = fs::read_to_string(&path);
        let _ = fs::remove_file(&path);
        ran?;
        let list = parse_taps(&text?)?;
        if &list.options != options {
            return Err(format!(
                "rocket-quantize-taps reports options {:?} for a run asked for {:?}",
                list.options, options
            )
            .into());
        }
        lists.push(list);
    }
    let _ = fs::remove_dir(&dir);
    Ok(lists)
}

/// One calibration, independent of how it was asked for: `rocket-compiler
/// calibrate` builds one from its flags, and `compile` will build one from
/// its own (agent-docs/compile-issues.md, issue 3).
#[derive(Clone, Debug)]
pub struct Request {
    /// The float model's import, whose tap lists the ranges are for.
    pub import: PathBuf,
    /// The ONNX model the import was made from. onnxruntime runs it.
    pub onnx: PathBuf,
    /// The `.npy` inputs, read in this order.
    pub inputs: Vec<PathBuf>,
    /// One tap option set per ranges file; the model runs once over the
    /// union of their tensors. Never empty.
    pub variants: Vec<TapOptions>,
    /// `--place` rules, resolved against `devices` (none means `--npu
    /// --cpu`), that put int8 sections on the import before the taps are
    /// listed.
    pub place: Vec<String>,
    pub devices: DeviceSet,
    pub onnxruntime_lib: Option<PathBuf>,
    pub intra_op_threads: usize,
    /// Also write the augmented ONNX model here.
    pub save_augmented: Option<PathBuf>,
}

/// One option set's ranges: everything a ranges file holds that is not
/// shared by every option set of the run.
pub struct Ranges {
    pub fingerprint: String,
    pub options: TapOptions,
    pub taps: Vec<TapRange>,
}

/// The result of one calibration run: one `Ranges` per requested option
/// set, in the request's order.
pub struct Calibration {
    /// The number of samples the model ran on.
    pub inputs: usize,
    pub provenance: Provenance,
    pub ranges: Vec<Ranges>,
}

impl Calibration {
    /// The ranges file for option set `i`, as `compile --quantize-ranges`
    /// reads it.
    pub fn to_json(&self, i: usize) -> String {
        let r = &self.ranges[i];
        RangesFile {
            fingerprint: &r.fingerprint,
            options: &r.options,
            inputs: self.inputs,
            provenance: &self.provenance,
            taps: &r.taps,
        }
        .to_json()
    }
}

/// Lists the taps, maps them to the ONNX model, and runs onnxruntime over
/// the inputs. Writes nothing but `save_augmented`. `library` is the
/// caller's, already set up: there is one per process, and its global
/// command line can be set only once.
pub fn calibrate(request: &Request, library: &Library) -> Result<Calibration, Box<dyn Error>> {
    match run_calibration(request, library, None)? {
        Outcome::Calibrated(calibration) => Ok(calibration),
        Outcome::Reused { .. } => unreachable!("nothing to reuse"),
    }
}

/// What `calibrate_or_reuse` did.
pub enum Outcome {
    Calibrated(Calibration),
    /// `existing` already holds what this calibration would write.
    Reused {
        taps: usize,
        inputs: usize,
    },
}

/// `calibrate`, unless `existing` is a ranges file this same calibration
/// wrote (`ranges::reuse_mismatch`): then onnxruntime never runs. Says on
/// stderr why a file that exists is not reused. One option set only.
pub fn calibrate_or_reuse(
    request: &Request,
    library: &Library,
    existing: &Path,
) -> Result<Outcome, Box<dyn Error>> {
    if request.variants.len() != 1 {
        return Err("calibrate_or_reuse: one tap option set only".into());
    }
    run_calibration(request, library, Some(existing))
}

/// The `calibration_source` for these inputs: each distinct directory's
/// `calibration.json` (`tools/quantize_prepare.py`), in order of first use.
fn calibration_source(inputs: &[PathBuf]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut seen = BTreeSet::new();
    for dir in inputs.iter().map(|p| p.parent().unwrap_or(Path::new(""))) {
        if !seen.insert(dir.to_path_buf()) {
            continue;
        }
        let manifest = fs::read_to_string(dir.join("calibration.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
        let field = |k: &str| {
            manifest
                .as_ref()
                .and_then(|m| m.get(k))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let part = match (field("source").as_str(), field("detail")) {
            ("", _) => "unmarked".to_string(),
            ("synthetic", _) => "synthetic".to_string(),
            (source, detail) if detail.is_empty() => source.to_string(),
            (source, detail) => format!("{source}: {detail}"),
        };
        if !parts.contains(&part) {
            parts.push(part);
        }
    }
    parts.join(" + ")
}

/// Below this many samples `calibrate` and `compile` warn. The accuracy gate
/// calibrates on 500 (agent-docs/accuracy-gate-imagenet.md).
pub const FEW_SAMPLES: usize = 100;

/// The warning for a calibration on `count` samples.
pub fn few_samples_warning(count: usize) -> String {
    format!(
        "WARNING: calibrating on {count} sample(s). Ranges from fewer than {FEW_SAMPLES} can \
         miss activations the model meets later and clip them; the accuracy gate calibrates \
         on 500 images from the training distribution."
    )
}

/// Reads every input once before onnxruntime is loaded: each must parse and
/// fit the model input (`samples`), so a bad file is named up front rather
/// than after hundreds of runs. Returns the inputs' digest -- sha256 (hex)
/// over each file's sha256 (hex), one line each, in order -- and the number
/// of samples.
fn check_inputs(inputs: &[PathBuf], model: &[&onnx::ValueInfo]) -> Result<(String, usize), String> {
    use sha2::{Digest, Sha256};
    let mut all = Sha256::new();
    let mut count = 0;
    for path in inputs {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        all.update(format!("{:x}\n", Sha256::digest(&bytes)));
        count += file_samples(&bytes, path, model)?.len();
    }
    Ok((format!("{:x}", all.finalize()), count))
}

fn run_calibration(
    request: &Request,
    library: &Library,
    reuse: Option<&Path>,
) -> Result<Outcome, Box<dyn Error>> {
    if request.variants.is_empty() {
        return Err("calibrate: no tap option set to calibrate for".into());
    }
    if request.inputs.is_empty() {
        return Err("calibrate: no calibration inputs".into());
    }

    // Everything that can fail cheaply first, before onnxruntime is loaded:
    // the tap lists, the model's one input, the taps' mapping, and every
    // input file's shape and type.
    let lists = tap_lists(request, library)?;
    let onnx_bytes =
        fs::read(&request.onnx).map_err(|e| format!("--onnx {}: {e}", request.onnx.display()))?;
    let model = Model::parse(&onnx_bytes).map_err(|e| format!("--onnx: {e}"))?;
    let inputs = model_inputs(&model.graph)?;
    let model_dir = request
        .onnx
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let mut mapped: Vec<Vec<Mapped>> = Vec::new();
    let mut sources = BTreeSet::new();
    for list in &lists {
        let taps = list
            .taps
            .iter()
            .map(|t| map_tap(&model.graph, t))
            .collect::<Result<Vec<_>, _>>()?;
        sources.extend(taps.iter().map(|m| m.source.clone()));
        mapped.push(taps);
    }
    let (additions, outputs) = augment(&model, &sources, &model_dir)?;
    let augmented = model.with_graph_additions(&additions);
    if let Some(path) = &request.save_augmented {
        fs::write(path, &augmented)?;
        eprintln!("calibrate: wrote the augmented model to {}", path.display());
    }
    // `compile` warns about too few samples from the ranges file it uses
    // (`CalibrationSummary`), `calibrate` once it has written its own.
    let (inputs_sha256, _samples) = check_inputs(&request.inputs, &inputs)?;

    // Everything a ranges file records about how it was made, before the
    // expensive part, so an existing file can be checked against it.
    let ort = ort::Ort::load(ort::resolve(request.onnxruntime_lib.as_deref()).as_deref())?;
    let provenance = Provenance {
        onnxruntime: ort.version().to_string(),
        machine: machine(),
        intra_op_threads: request.intra_op_threads,
        onnx_sha256: {
            use sha2::{Digest, Sha256};
            format!("{:x}", Sha256::digest(&onnx_bytes))
        },
        inputs_sha256,
        calibration_source: calibration_source(&request.inputs),
    };
    if let Some(existing) = reuse
        && let Ok(text) = fs::read_to_string(existing)
    {
        let list = &lists[0];
        match ranges::reuse_mismatch(
            &text,
            &list.fingerprint,
            &list.options,
            list.taps.len(),
            &provenance,
        ) {
            None => {
                let inputs = serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|j| j.get("inputs").and_then(serde_json::Value::as_u64))
                    .unwrap_or(0) as usize;
                return Ok(Outcome::Reused {
                    taps: list.taps.len(),
                    inputs,
                });
            }
            Some(why) => eprintln!(
                "calibrate: recalibrating, not reusing {}: {why}",
                existing.display()
            ),
        }
    }

    let external = model
        .graph
        .initializers
        .iter()
        .any(|t| !t.external_data.is_empty());
    let session = ort.session(
        &augmented,
        request.intra_op_threads,
        external.then_some(model_dir.as_path()),
    )?;
    eprintln!(
        "calibrate: onnxruntime {}, {} tensor(s) for {} tap list(s), {} file(s)",
        ort.version(),
        sources.len(),
        lists.len(),
        request.inputs.len(),
    );

    let order: Vec<&TapSource> = outputs.keys().collect();
    let names: Vec<CString> = order
        .iter()
        .flat_map(|s| {
            let (min, max) = &outputs[*s];
            [min.clone(), max.clone()]
        })
        .map(|n| CString::new(n).unwrap())
        .collect();
    let shapes: Vec<Vec<i64>> = inputs
        .iter()
        .map(|input| {
            input
                .shape
                .as_ref()
                .map(|dims| dims.iter().map(|d| d.unwrap_or(1)).collect())
                .ok_or_else(|| format!("the model input {:?} has no shape", input.name))
        })
        .collect::<Result<_, _>>()?;
    let mut merged: BTreeMap<&TapSource, MinMax> = BTreeMap::new();
    let mut count = 0usize;
    for path in &request.inputs {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for sample in file_samples(&bytes, path, &inputs)? {
            // `samples` checked each array's type against its input's.
            let fed: Vec<ort::Input> = inputs
                .iter()
                .zip(&shapes)
                .zip(&sample)
                .map(|((input, shape), data)| ort::Input {
                    name: &input.name,
                    elem_type: input.elem_type.unwrap_or(onnx::FLOAT),
                    shape,
                    data,
                })
                .collect();
            let values = session.run_f32(&fed, &names)?;
            for (i, source) in order.iter().enumerate() {
                let (min, max) = (&values[2 * i], &values[2 * i + 1]);
                if min.len() != 1 || max.len() != 1 {
                    return Err(format!(
                        "a reduction returned {} and {} values, not one each",
                        min.len(),
                        max.len()
                    )
                    .into());
                }
                merged.entry(*source).or_default().update(min[0], max[0]);
            }
            count += 1;
        }
    }

    debug_assert_eq!(session.threads, provenance.intra_op_threads);
    let mut ranges = Vec::new();
    for (list, taps) in lists.into_iter().zip(&mapped) {
        let mut entries = Vec::new();
        for (tap, m) in list.taps.iter().zip(taps) {
            let range = merged.get(&m.source).copied().unwrap_or_default();
            let (Some(min), Some(max)) = (range.min, range.max) else {
                return Err(
                    format!("tap {}: every input gave NaN for {}", tap.index, m.tensor).into(),
                );
            };
            if !min.is_finite() || !max.is_finite() {
                return Err(
                    format!("tap {}: {} has range [{min}, {max}]", tap.index, m.tensor).into(),
                );
            }
            entries.push(TapRange {
                index: tap.index,
                tensor: m.tensor.clone(),
                min,
                max,
            });
        }
        ranges.push(Ranges {
            fingerprint: list.fingerprint,
            options: list.options,
            taps: entries,
        });
    }
    Ok(Outcome::Calibrated(Calibration {
        inputs: count,
        provenance,
        ranges,
    }))
}

/// `rocket-compiler calibrate`: one ranges file per option set.
pub fn run(args: &CalibrateArgs) -> Result<(), Box<dyn Error>> {
    let mut variants = vec![Variant {
        options: TapOptions {
            classifier: args.quantize_classifier,
            residual_skip: args.quantize_residual_skip,
            matmul: args.quantize_matmul,
            exclude: args.quantize_exclude.clone(),
        },
        output: args.output.clone(),
    }];
    for spec in &args.also_output {
        variants.push(parse_also_output(spec)?);
    }
    let request = Request {
        import: args.input.clone(),
        onnx: args.onnx.clone(),
        inputs: npy_files(&args.calibration_inputs)?,
        variants: variants.iter().map(|v| v.options.clone()).collect(),
        place: args.place.clone(),
        devices: DeviceSet {
            npu: args.npu,
            cpu: args.cpu,
            gpu: args.gpu,
        },
        onnxruntime_lib: args.onnxruntime_lib.clone(),
        intra_op_threads: args.intra_op_threads,
        save_augmented: args.save_augmented.clone(),
    };
    let lib_path = crate::resolve_lib_path(args.iree_compiler_lib.as_deref())?;
    let library = unsafe { Library::load(&lib_path) }?;
    library.setup_global_cl(&[]);
    let calibration = calibrate(&request, &library)?;
    if calibration.inputs < FEW_SAMPLES {
        eprintln!("{}", few_samples_warning(calibration.inputs));
    }
    for (i, variant) in variants.iter().enumerate() {
        fs::write(&variant.output, calibration.to_json(i))
            .map_err(|e| format!("{}: {e}", variant.output.display()))?;
        println!(
            "wrote {} tap range(s) from {} input(s) to {}",
            calibration.ranges[i].taps.len(),
            calibration.inputs,
            variant.output.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx::{put_bytes, put_initializer, put_node, put_value_info};

    fn tap(index: usize, op: &str, ordinal: usize, slot: &str, shape: &[i64]) -> Tap {
        Tap {
            index,
            op: op.to_string(),
            ordinal,
            slot: slot.to_string(),
            shape: shape.to_vec(),
            dtype: "f32".to_string(),
            name: String::new(),
        }
    }

    /// x -> Relu -> Gemm(transB) with a bias.
    fn classifier_model() -> Vec<u8> {
        let mut graph = Vec::new();
        put_node(&mut graph, "Relu", "/relu/Relu", &["x"], &["r"], &[]);
        put_node(
            &mut graph,
            "Gemm",
            "/fc/Gemm",
            &["r", "w", "b"],
            &["y"],
            &[IntAttribute {
                name: "transB",
                value: 1,
            }],
        );
        // w is [N=3, K=2]: rows (1, 2), (3, 4), (5, 6).
        let w: Vec<u8> = [1f32, 2., 3., 4., 5., 6.]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        put_initializer(&mut graph, "w", onnx::FLOAT, &[3, 2], &w);
        put_initializer(&mut graph, "b", onnx::FLOAT, &[3], &[0; 12]);
        put_value_info(&mut graph, 11, "x", onnx::FLOAT, &[1, 2]);
        put_value_info(&mut graph, 12, "y", onnx::FLOAT, &[1, 3]);
        put_value_info(&mut graph, 13, "r", onnx::FLOAT, &[1, 2]);
        let mut model = Vec::new();
        put_bytes(&mut model, 7, &graph);
        model
    }

    #[test]
    fn taps_map_by_ordinal_and_the_product_gets_its_matmul() {
        let bytes = classifier_model();
        let model = Model::parse(&bytes).unwrap();
        let g = &model.graph;
        let relu = map_tap(g, &tap(0, "Relu", 0, "result0", &[1, 2])).unwrap();
        assert_eq!(relu.tensor, "r");
        let input = map_tap(g, &tap(1, "Relu", 0, "input0", &[1, 2])).unwrap();
        assert_eq!(input.source, TapSource::Tensor("x".to_string()));
        let product = map_tap(g, &tap(2, "Gemm", 0, "product", &[1, 3])).unwrap();
        assert_eq!(product.tensor, "y_matmul");
        assert_eq!(product.source, TapSource::Product(1));

        let sources: BTreeSet<TapSource> = [relu.source, product.source].into_iter().collect();
        let (add, outputs) = augment(&model, &sources, Path::new(".")).unwrap();
        let out = model.with_graph_additions(&add);
        let again = Model::parse(&out).unwrap();
        let ag = &again.graph;
        // The transposed weight is [K=2, N=3], columns of w.
        let wt = ag.initializer("w_matmul").unwrap();
        assert_eq!(wt.dims, [2, 3]);
        let wt: Vec<f32> = wt
            .raw_data
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(wt, [1., 3., 5., 2., 4., 6.]);
        let matmul = ag.nodes.iter().find(|n| n.op_type == "MatMul").unwrap();
        assert_eq!(matmul.inputs, ["r", "w_matmul"]);
        assert_eq!(matmul.outputs, ["y_matmul"]);
        assert_eq!(matmul.name, "/fc/Gemm_MatMul");
        // Two reductions and two reshapes per source, one output each.
        assert_eq!(ag.nodes.len(), 2 + 1 + 8);
        assert_eq!(ag.outputs.len(), 1 + 4);
        assert_eq!(
            outputs[&TapSource::Tensor("r".to_string())],
            ("r_ReduceMin".to_string(), "r_ReduceMax".to_string())
        );
        let reduce = ag.nodes.iter().find(|n| n.name == "r_ReduceMin").unwrap();
        assert_eq!(reduce.outputs, ["r_ReduceMin_Reshape"]);
        assert_eq!(reduce.int_attribute("keepdims", 0), 1);
    }

    #[test]
    fn mismatches_are_errors() {
        let bytes = classifier_model();
        let model = Model::parse(&bytes).unwrap();
        let g = &model.graph;
        let shape = map_tap(g, &tap(0, "Relu", 0, "result0", &[1, 4])).unwrap_err();
        assert!(shape.contains("shape [1, 2]"), "{shape}");
        let ordinal = map_tap(g, &tap(0, "Relu", 1, "result0", &[1, 2])).unwrap_err();
        assert!(ordinal.contains("1 Relu node(s)"), "{ordinal}");
        let mut named = tap(0, "Relu", 0, "result0", &[1, 2]);
        named.name = "/other/Relu".to_string();
        assert!(map_tap(g, &named).unwrap_err().contains("\"/relu/Relu\""));
        let weight = map_tap(g, &tap(0, "Gemm", 0, "input1", &[3, 2])).unwrap_err();
        assert!(weight.contains("initializer"), "{weight}");
    }

    #[test]
    fn the_tap_list_reads_back() {
        let text = r#"{"fingerprint": "f52aa24b1f8e3efb",
            "options": {"classifier": true, "exclude": ["Conv:3"], "residual_skip": false},
            "taps": [{"dtype": "f32", "index": 0, "name": "/conv1/Conv", "op": "Conv",
                      "ordinal": 0, "shape": [1, 3, 224, 224], "slot": "input0"}],
            "version": 1}"#;
        let list = parse_taps(text).unwrap();
        assert_eq!(list.fingerprint, "f52aa24b1f8e3efb");
        assert_eq!(
            list.options,
            TapOptions {
                classifier: true,
                exclude: vec!["Conv:3".to_string()],
                residual_skip: false,
                matmul: false
            }
        );
        assert_eq!(list.taps[0].shape, [1, 3, 224, 224]);
        assert_eq!(list.taps[0].name, "/conv1/Conv");
    }

    #[test]
    fn option_sets_parse_and_become_pass_options() {
        let v = parse_also_output("classifier,residual-skip=r50.json").unwrap();
        assert_eq!(v.output, PathBuf::from("r50.json"));
        assert!(v.options.classifier && v.options.residual_skip);
        let none = parse_also_output("none=a=b.json").unwrap();
        assert_eq!(none.options, TapOptions::default());
        assert_eq!(none.output, PathBuf::from("a=b.json"));
        assert!(parse_also_output("classifer=x.json").is_err());
        let ex = parse_also_output("exclude:Conv:0=x.json").unwrap();
        assert_eq!(ex.options.exclude, ["Conv:0"]);
        assert_eq!(
            taps_pipeline(&ex.options, Path::new("/tmp/t.json")).unwrap(),
            "rocket-quantize-taps{output=/tmp/t.json residual-skip=false classifier=false \
             exclude=Conv:0}"
        );
        let bad = TapOptions {
            exclude: vec!["a,b".to_string()],
            ..Default::default()
        };
        assert!(taps_pipeline(&bad, Path::new("/tmp/t.json")).is_err());
    }

    #[test]
    fn the_source_comes_from_each_directory_manifest() {
        let dir = std::env::temp_dir().join(format!("rocket-source-{}", std::process::id()));
        let (img, syn, bare) = (dir.join("img"), dir.join("syn"), dir.join("bare"));
        for d in [&img, &syn, &bare] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(
            img.join("calibration.json"),
            r#"{"version": 1, "source": "images", "detail": "ResNet50_Weights.DEFAULT", "count": 2}"#,
        )
        .unwrap();
        fs::write(
            syn.join("calibration.json"),
            r#"{"version": 1, "source": "synthetic", "detail": "random", "count": 1}"#,
        )
        .unwrap();
        let (a, b, c, d) = (
            img.join("a.npy"),
            img.join("b.npy"),
            syn.join("c.npy"),
            bare.join("d.npy"),
        );
        assert_eq!(
            calibration_source(&[a.clone(), b.clone()]),
            "images: ResNet50_Weights.DEFAULT"
        );
        assert_eq!(calibration_source(std::slice::from_ref(&c)), "synthetic");
        assert_eq!(calibration_source(std::slice::from_ref(&d)), "unmarked");
        assert_eq!(
            calibration_source(&[a, c, b, d]),
            "images: ResNet50_Weights.DEFAULT + synthetic + unmarked"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    fn float_input(shape: &[i64]) -> onnx::ValueInfo {
        onnx::ValueInfo {
            name: "x".to_string(),
            elem_type: Some(onnx::FLOAT),
            shape: Some(shape.iter().map(|&d| Some(d)).collect()),
        }
    }

    fn f32_npy(shape: &str, values: &[f32]) -> Vec<u8> {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        npy::tests::npy("<f4", shape, &data)
    }

    /// The inputs' digest follows their bytes and their order, not their
    /// names, so a renamed copy reuses and a reordered set does not; the
    /// count is of samples, so a stack counts each.
    #[test]
    fn checked_inputs_digest_by_content_and_order_and_count_samples() {
        let dir = std::env::temp_dir().join(format!("rocket-digest-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (a, b, c) = (
            dir.join("a.npy"),
            dir.join("b.npy"),
            dir.join("copy-of-a.npy"),
        );
        fs::write(&a, f32_npy("(1, 2)", &[1., 2.])).unwrap();
        fs::write(&b, f32_npy("(3, 2)", &[3., 4., 5., 6., 7., 8.])).unwrap();
        fs::write(&c, f32_npy("(1, 2)", &[1., 2.])).unwrap();
        let input = float_input(&[1, 2]);
        let (ab, count) = check_inputs(&[a.clone(), b.clone()], &[&input]).unwrap();
        assert_eq!(count, 4);
        assert_eq!(
            ab,
            check_inputs(&[c.clone(), b.clone()], &[&input]).unwrap().0
        );
        assert_ne!(
            ab,
            check_inputs(&[b.clone(), a.clone()], &[&input]).unwrap().0
        );
        assert_ne!(
            ab,
            check_inputs(std::slice::from_ref(&a), &[&input]).unwrap().0
        );
        fs::write(&b, f32_npy("(1, 2)", &[9., 9.])).unwrap();
        assert_ne!(
            ab,
            check_inputs(&[a.clone(), b.clone()], &[&input]).unwrap().0
        );
        assert!(check_inputs(&[dir.join("missing.npy")], &[&input]).is_err());

        // A bad file is named, with what would have fit.
        let wide = dir.join("wide.npy");
        fs::write(&wide, f32_npy("(1, 3)", &[0.; 3])).unwrap();
        let err = check_inputs(&[a.clone(), wide], &[&input]).unwrap_err();
        assert!(err.contains("wide.npy: shape [1, 3]"), "{err}");
        assert!(
            err.contains("one sample is [1, 2], or a stack of them [N, 2]"),
            "{err}"
        );
        let doubles = dir.join("doubles.npy");
        fs::write(&doubles, npy::tests::npy("<f8", "(1, 2)", &[0; 16])).unwrap();
        let err = check_inputs(&[doubles], &[&input]).unwrap_err();
        assert!(
            err.contains("doubles.npy: float64 data, but the model input \"x\" is float32; write the samples as float32"),
            "{err}"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn model_inputs_are_every_runtime_input_and_refuse_fp16() {
        let model = |inputs: &[(&str, i32)]| {
            let mut graph = Vec::new();
            for (name, t) in inputs {
                put_value_info(&mut graph, 11, name, *t, &[1, 2]);
            }
            let mut model = Vec::new();
            put_bytes(&mut model, 7, &graph);
            model
        };
        let two = model(&[("input_ids", onnx::INT64), ("attention_mask", onnx::INT64)]);
        let parsed = Model::parse(&two).unwrap();
        let names: Vec<&str> = model_inputs(&parsed.graph)
            .unwrap()
            .iter()
            .map(|v| v.name.as_str())
            .collect();
        assert_eq!(names, ["input_ids", "attention_mask"]);
        let half = model(&[("input", onnx::FLOAT16)]);
        let err = model_inputs(&Model::parse(&half).unwrap().graph).unwrap_err();
        assert!(err.contains("this import is fp16"), "{err}");
        assert!(err.contains("--precision f32"), "{err}");
    }

    /// An `.npz` feeds every input by name, stacks agree, extras are
    /// ignored, and an `.npy` is refused for a two-input model.
    #[test]
    fn npz_samples_feed_every_input_by_name() {
        let ids = onnx::ValueInfo {
            name: "input_ids".to_string(),
            elem_type: Some(onnx::INT64),
            shape: Some(vec![Some(1), Some(2)]),
        };
        let mask = onnx::ValueInfo {
            name: "attention_mask".to_string(),
            ..ids.clone()
        };
        let inputs = [&ids, &mask];
        let i64s = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        // numpy.savez(p, input_ids=[[1,2],[3,4]], attention_mask=[[1,1],[1,0]],
        // token_type_ids=[[0,0],[0,0]]), entries written by hand as stored.
        let mut zip = Vec::new();
        let mut central = Vec::new();
        let entries = [
            (
                "input_ids.npy",
                npy::tests::npy("<i8", "(2, 2)", &i64s(&[1, 2, 3, 4])),
            ),
            (
                "attention_mask.npy",
                npy::tests::npy("<i8", "(2, 2)", &i64s(&[1, 1, 1, 0])),
            ),
            (
                "token_type_ids.npy",
                npy::tests::npy("<i8", "(2, 2)", &i64s(&[0, 0, 0, 0])),
            ),
        ];
        for (name, data) in &entries {
            let offset = zip.len() as u32;
            zip.extend_from_slice(b"PK\x03\x04");
            zip.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name.as_bytes());
            zip.extend_from_slice(data);
            central.extend_from_slice(b"PK\x01\x02");
            central.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&[0; 12]);
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd = zip.len() as u32;
        zip.extend_from_slice(&central);
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&[0, 0, 0, 0, 3, 0, 3, 0]);
        zip.extend_from_slice(&(central.len() as u32).to_le_bytes());
        zip.extend_from_slice(&cd.to_le_bytes());
        zip.extend_from_slice(&[0, 0]);

        let got = file_samples(&zip, Path::new("s.npz"), &inputs).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[1], [i64s(&[3, 4]), i64s(&[1, 0])]);

        // A missing input is named.
        let err = file_samples(
            &zip,
            Path::new("s.npz"),
            &[
                &ids,
                &mask,
                &onnx::ValueInfo {
                    name: "pixel_values".to_string(),
                    ..ids.clone()
                },
            ],
        )
        .unwrap_err();
        assert!(err.contains("no array \"pixel_values\""), "{err}");
        // An .npy cannot feed two inputs.
        let npy_bytes = npy::tests::npy("<i8", "(1, 2)", &i64s(&[1, 2]));
        let err = file_samples(&npy_bytes, Path::new("x.npy"), &inputs).unwrap_err();
        assert!(
            err.contains("numpy.savez(path, input_ids=..., attention_mask=...)"),
            "{err}"
        );
    }

    #[test]
    fn types_and_shapes_read_as_text() {
        assert_eq!(onnx::type_name(Some(1)), "float32");
        assert_eq!(onnx::type_name(Some(10)), "float16");
        assert_eq!(onnx::type_name(Some(99)), "element type 99");
        assert_eq!(dims_text(&[Some(1), None, Some(224)]), "[1, ?, 224]");
        assert!(few_samples_warning(8).contains("calibrating on 8 sample(s)"));
    }

    #[test]
    fn a_stacked_npy_splits_into_batch_one_samples() {
        let input = onnx::ValueInfo {
            name: "x".to_string(),
            elem_type: Some(onnx::FLOAT),
            shape: Some(vec![Some(1), Some(2)]),
        };
        let data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let stack = npy::Array {
            dtype: npy::Dtype::F32,
            shape: vec![3, 2],
            data: data.clone(),
        };
        let split = samples(stack, &input, Path::new("s.npy")).unwrap();
        assert_eq!(split.len(), 3);
        assert_eq!(split[1], data[8..16]);
        let one = npy::Array {
            dtype: npy::Dtype::F32,
            shape: vec![1, 2],
            data: data[..8].to_vec(),
        };
        assert_eq!(samples(one, &input, Path::new("o.npy")).unwrap().len(), 1);
        let wrong = npy::Array {
            dtype: npy::Dtype::F64,
            shape: vec![1, 2],
            data: vec![0; 16],
        };
        assert!(samples(wrong, &input, Path::new("w.npy")).is_err());
    }
}
