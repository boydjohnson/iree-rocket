//! Just enough of the ONNX protobuf for `calibrate`
//! (agent-docs/quantize-in-compiler-design.md, "ONNX protobuf in Rust"): a
//! raw wire-format reader for node order, tensor names, shapes and the
//! initializers, and an append-only writer.
//!
//! The augmented model is the original `ModelProto` bytes with only the
//! `graph` field (7) rewritten: the original graph bytes, unchanged, followed
//! by the encoded nodes (1), initializers (5) and outputs (12) to add, under
//! a new length. Protobuf concatenates repeated fields in wire order, so the
//! additions land after everything the graph already has, and every field
//! this reader does not know about survives byte for byte.

use std::{fmt, ops::Range};

/// ONNX `TensorProto.DataType` values this module names.
pub const FLOAT: i32 = 1;
pub const FLOAT16: i32 = 10;

/// An ONNX `TensorProto.DataType` by name, for messages.
pub fn type_name(elem_type: Option<i32>) -> String {
    let name = match elem_type {
        None => return "of unknown element type".to_string(),
        Some(1) => "float32",
        Some(2) => "uint8",
        Some(3) => "int8",
        Some(4) => "uint16",
        Some(5) => "int16",
        Some(6) => "int32",
        Some(7) => "int64",
        Some(9) => "bool",
        Some(10) => "float16",
        Some(11) => "float64",
        Some(12) => "uint32",
        Some(13) => "uint64",
        Some(16) => "bfloat16",
        Some(other) => return format!("element type {other}"),
    };
    name.to_string()
}
pub const INT64: i32 = 7;

#[derive(Debug)]
pub struct ProtoError(pub String);

impl fmt::Display for ProtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProtoError {}

type Result<T> = std::result::Result<T, ProtoError>;

fn err<T>(what: impl Into<String>) -> Result<T> {
    Err(ProtoError(what.into()))
}

// ---------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// One field of a message: its number, its value, and the byte range of the
/// whole field (tag included) inside the buffer it was read from.
#[derive(Clone, Copy, Debug)]
pub struct Field<'a> {
    pub number: u32,
    pub value: Value<'a>,
    pub span: (usize, usize),
}

fn read_varint(buf: &[u8], at: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&byte) = buf.get(*at) else {
            return err("truncated varint");
        };
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    err("varint longer than 10 bytes")
}

/// Every field of the message in `buf`, in wire order.
pub fn fields(buf: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < buf.len() {
        let start = at;
        let tag = read_varint(buf, &mut at)?;
        let number = u32::try_from(tag >> 3).map_err(|_| ProtoError("field number".into()))?;
        let value = match tag & 7 {
            0 => Value::Varint(read_varint(buf, &mut at)?),
            1 => {
                let bytes = buf
                    .get(at..at + 8)
                    .ok_or_else(|| ProtoError("truncated fixed64".into()))?;
                at += 8;
                Value::Fixed64(u64::from_le_bytes(bytes.try_into().unwrap()))
            }
            2 => {
                let len = usize::try_from(read_varint(buf, &mut at)?)
                    .map_err(|_| ProtoError("length".into()))?;
                let end = at
                    .checked_add(len)
                    .filter(|&end| end <= buf.len())
                    .ok_or_else(|| ProtoError("truncated length-delimited field".into()))?;
                let bytes = &buf[at..end];
                at = end;
                Value::Bytes(bytes)
            }
            5 => {
                let bytes = buf
                    .get(at..at + 4)
                    .ok_or_else(|| ProtoError("truncated fixed32".into()))?;
                at += 4;
                Value::Fixed32(u32::from_le_bytes(bytes.try_into().unwrap()))
            }
            wire => return err(format!("unsupported wire type {wire} (field {number})")),
        };
        if number == 0 {
            return err("field number 0");
        }
        out.push(Field {
            number,
            value,
            span: (start, at),
        });
    }
    Ok(out)
}

fn string(value: Value<'_>, what: &str) -> Result<String> {
    match value {
        Value::Bytes(bytes) => String::from_utf8(bytes.to_vec())
            .map_err(|_| ProtoError(format!("{what} is not UTF-8"))),
        _ => err(format!("{what}: expected a string")),
    }
}

fn bytes<'a>(value: Value<'a>, what: &str) -> Result<&'a [u8]> {
    match value {
        Value::Bytes(bytes) => Ok(bytes),
        _ => err(format!("{what}: expected a length-delimited field")),
    }
}

fn varint(value: Value<'_>, what: &str) -> Result<u64> {
    match value {
        Value::Varint(v) => Ok(v),
        _ => err(format!("{what}: expected a varint")),
    }
}

/// A repeated int64, packed or not; `value` is one occurrence of the field.
fn push_int64s(value: Value<'_>, out: &mut Vec<i64>, what: &str) -> Result<()> {
    match value {
        Value::Varint(v) => out.push(v as i64),
        Value::Bytes(packed) => {
            let mut at = 0;
            while at < packed.len() {
                out.push(read_varint(packed, &mut at)? as i64);
            }
        }
        _ => return err(format!("{what}: expected int64s")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The schema subset
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Attribute {
    pub name: String,
    pub f: Option<f32>,
    pub i: Option<i64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<Attribute>,
}

impl Node {
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
    }

    pub fn int_attribute(&self, name: &str, default: i64) -> i64 {
        self.attribute(name).and_then(|a| a.i).unwrap_or(default)
    }

    pub fn float_attribute(&self, name: &str, default: f32) -> f32 {
        self.attribute(name).and_then(|a| a.f).unwrap_or(default)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Initializer<'a> {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub raw_data: Option<&'a [u8]>,
    pub float_data: Vec<f32>,
    /// `external_data` key/value pairs; non-empty for an initializer whose
    /// bytes live in a side file.
    pub external_data: Vec<(String, String)>,
}

/// A dimension: `Some(n)` for `dim_value`, `None` for `dim_param` or unset.
pub type Dim = Option<i64>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ValueInfo {
    pub name: String,
    /// `TensorProto.DataType` of a tensor type, `None` for any other type.
    pub elem_type: Option<i32>,
    /// `None` when the tensor type has no shape.
    pub shape: Option<Vec<Dim>>,
}

#[derive(Clone, Debug, Default)]
pub struct Graph<'a> {
    pub nodes: Vec<Node>,
    pub initializers: Vec<Initializer<'a>>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    pub value_info: Vec<ValueInfo>,
}

impl Graph<'_> {
    pub fn initializer(&self, name: &str) -> Option<&Initializer<'_>> {
        self.initializers.iter().find(|i| i.name == name)
    }

    /// The type and shape of `name`: a graph input's, else a graph output's,
    /// else its `value_info`, the precedence ORT's
    /// `select_tensors_to_calibrate` gives them.
    pub fn value(&self, name: &str) -> Option<&ValueInfo> {
        self.inputs
            .iter()
            .chain(&self.outputs)
            .chain(&self.value_info)
            .find(|v| v.name == name)
    }
}

#[derive(Debug)]
pub struct Model<'a> {
    pub bytes: &'a [u8],
    /// Byte range of the one `graph` field, tag included.
    pub graph_span: Range<usize>,
    /// The graph message's own bytes.
    pub graph_bytes: &'a [u8],
    pub graph: Graph<'a>,
}

fn parse_attribute(buf: &[u8]) -> Result<Attribute> {
    let mut a = Attribute::default();
    for field in fields(buf)? {
        match field.number {
            1 => a.name = string(field.value, "AttributeProto.name")?,
            2 => {
                if let Value::Fixed32(bits) = field.value {
                    a.f = Some(f32::from_bits(bits));
                }
            }
            3 => a.i = Some(varint(field.value, "AttributeProto.i")? as i64),
            _ => {}
        }
    }
    Ok(a)
}

fn parse_node(buf: &[u8]) -> Result<Node> {
    let mut n = Node::default();
    for field in fields(buf)? {
        match field.number {
            1 => n.inputs.push(string(field.value, "NodeProto.input")?),
            2 => n.outputs.push(string(field.value, "NodeProto.output")?),
            3 => n.name = string(field.value, "NodeProto.name")?,
            4 => n.op_type = string(field.value, "NodeProto.op_type")?,
            5 => n
                .attributes
                .push(parse_attribute(bytes(field.value, "attribute")?)?),
            7 => n.domain = string(field.value, "NodeProto.domain")?,
            _ => {}
        }
    }
    Ok(n)
}

fn parse_initializer(buf: &[u8]) -> Result<Initializer<'_>> {
    let mut t = Initializer::default();
    for field in fields(buf)? {
        match field.number {
            1 => push_int64s(field.value, &mut t.dims, "TensorProto.dims")?,
            2 => t.data_type = varint(field.value, "TensorProto.data_type")? as i32,
            4 => match field.value {
                Value::Fixed32(bits) => t.float_data.push(f32::from_bits(bits)),
                Value::Bytes(packed) => {
                    if packed.len() % 4 != 0 {
                        return err("TensorProto.float_data: ragged packed floats");
                    }
                    t.float_data.extend(
                        packed
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes(c.try_into().unwrap())),
                    );
                }
                _ => return err("TensorProto.float_data: expected floats"),
            },
            8 => t.name = string(field.value, "TensorProto.name")?,
            9 => t.raw_data = Some(bytes(field.value, "TensorProto.raw_data")?),
            13 => {
                let mut key = String::new();
                let mut value = String::new();
                for entry in fields(bytes(field.value, "external_data")?)? {
                    match entry.number {
                        1 => key = string(entry.value, "external_data.key")?,
                        2 => value = string(entry.value, "external_data.value")?,
                        _ => {}
                    }
                }
                t.external_data.push((key, value));
            }
            _ => {}
        }
    }
    Ok(t)
}

fn parse_value_info(buf: &[u8]) -> Result<ValueInfo> {
    let mut v = ValueInfo::default();
    for field in fields(buf)? {
        match field.number {
            1 => v.name = string(field.value, "ValueInfoProto.name")?,
            2 => {
                // TypeProto.tensor_type (1): elem_type (1), shape (2).
                for ty in fields(bytes(field.value, "ValueInfoProto.type")?)? {
                    if ty.number != 1 {
                        continue;
                    }
                    for tensor in fields(bytes(ty.value, "TypeProto.tensor_type")?)? {
                        match tensor.number {
                            1 => v.elem_type = Some(varint(tensor.value, "elem_type")? as i32),
                            2 => {
                                let mut shape = Vec::new();
                                for dim in fields(bytes(tensor.value, "shape")?)? {
                                    if dim.number != 1 {
                                        continue;
                                    }
                                    let mut value = None;
                                    for d in fields(bytes(dim.value, "dim")?)? {
                                        if d.number == 1 {
                                            value = Some(varint(d.value, "dim_value")? as i64);
                                        }
                                    }
                                    shape.push(value);
                                }
                                v.shape = Some(shape);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(v)
}

fn parse_graph(buf: &[u8]) -> Result<Graph<'_>> {
    let mut g = Graph::default();
    for field in fields(buf)? {
        match field.number {
            1 => g.nodes.push(parse_node(bytes(field.value, "node")?)?),
            5 => g
                .initializers
                .push(parse_initializer(bytes(field.value, "initializer")?)?),
            11 => g
                .inputs
                .push(parse_value_info(bytes(field.value, "input")?)?),
            12 => g
                .outputs
                .push(parse_value_info(bytes(field.value, "output")?)?),
            13 => g
                .value_info
                .push(parse_value_info(bytes(field.value, "value_info")?)?),
            _ => {}
        }
    }
    Ok(g)
}

impl<'a> Model<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut graph = None;
        for field in fields(bytes)? {
            if field.number == 7 {
                if graph.is_some() {
                    return err("ModelProto has more than one graph field");
                }
                graph = Some((field.span, self::bytes(field.value, "ModelProto.graph")?));
            }
        }
        let Some(((start, end), graph_bytes)) = graph else {
            return err("ModelProto has no graph");
        };
        Ok(Model {
            bytes,
            graph_span: start..end,
            graph_bytes,
            graph: parse_graph(graph_bytes)?,
        })
    }

    /// The model with `additions` (encoded `GraphProto` fields) appended to
    /// its graph. Everything outside the graph field, and the graph's own
    /// bytes, are copied unchanged.
    pub fn with_graph_additions(&self, additions: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes.len() + additions.len() + 16);
        out.extend_from_slice(&self.bytes[..self.graph_span.start]);
        put_tag(&mut out, 7, 2);
        put_varint(&mut out, (self.graph_bytes.len() + additions.len()) as u64);
        out.extend_from_slice(self.graph_bytes);
        out.extend_from_slice(additions);
        out.extend_from_slice(&self.bytes[self.graph_span.end..]);
        out
    }
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

pub fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn put_tag(out: &mut Vec<u8>, number: u32, wire: u8) {
    put_varint(out, (u64::from(number) << 3) | u64::from(wire));
}

pub fn put_bytes(out: &mut Vec<u8>, number: u32, value: &[u8]) {
    put_tag(out, number, 2);
    put_varint(out, value.len() as u64);
    out.extend_from_slice(value);
}

fn put_int(out: &mut Vec<u8>, number: u32, value: i64) {
    put_tag(out, number, 0);
    put_varint(out, value as u64);
}

/// An `AttributeProto` of type INT.
pub struct IntAttribute<'s> {
    pub name: &'s str,
    pub value: i64,
}

/// Appends a `GraphProto.node` entry.
pub fn put_node(
    out: &mut Vec<u8>,
    op_type: &str,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: &[IntAttribute<'_>],
) {
    let mut node = Vec::new();
    for input in inputs {
        put_bytes(&mut node, 1, input.as_bytes());
    }
    for output in outputs {
        put_bytes(&mut node, 2, output.as_bytes());
    }
    put_bytes(&mut node, 3, name.as_bytes());
    put_bytes(&mut node, 4, op_type.as_bytes());
    for attribute in attributes {
        let mut a = Vec::new();
        put_bytes(&mut a, 1, attribute.name.as_bytes());
        put_int(&mut a, 3, attribute.value);
        put_int(&mut a, 20, 2); // AttributeProto.AttributeType INT
        put_bytes(&mut node, 5, &a);
    }
    put_bytes(out, 1, &node);
}

/// Appends a `GraphProto.initializer` entry with `raw_data`.
pub fn put_initializer(out: &mut Vec<u8>, name: &str, data_type: i32, dims: &[i64], raw: &[u8]) {
    let mut t = Vec::new();
    for &d in dims {
        put_int(&mut t, 1, d);
    }
    put_int(&mut t, 2, i64::from(data_type));
    put_bytes(&mut t, 8, name.as_bytes());
    put_bytes(&mut t, 9, raw);
    put_bytes(out, 5, &t);
}

/// Appends a `ValueInfoProto` for a tensor of `elem_type` and static `dims`
/// as `field` (11 input, 12 output, 13 value_info) of a graph.
#[cfg(test)]
pub fn put_value_info(out: &mut Vec<u8>, field: u32, name: &str, elem_type: i32, dims: &[i64]) {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        put_int(&mut dim, 1, d);
        put_bytes(&mut shape, 1, &dim);
    }
    let mut tensor = Vec::new();
    put_int(&mut tensor, 1, i64::from(elem_type));
    put_bytes(&mut tensor, 2, &shape);
    let mut ty = Vec::new();
    put_bytes(&mut ty, 1, &tensor);
    let mut info = Vec::new();
    put_bytes(&mut info, 1, name.as_bytes());
    put_bytes(&mut info, 2, &ty);
    put_bytes(out, field, &info);
}

/// Appends a `GraphProto.output` entry: a tensor of `elem_type` with a
/// rank-1 shape of unknown size, as `make_tensor_value_info(name, t, [None])`
/// writes it.
pub fn put_rank1_output(out: &mut Vec<u8>, name: &str, elem_type: i32) {
    let mut shape = Vec::new();
    put_bytes(&mut shape, 1, &[]);
    let mut tensor = Vec::new();
    put_int(&mut tensor, 1, i64::from(elem_type));
    put_bytes(&mut tensor, 2, &shape);
    let mut ty = Vec::new();
    put_bytes(&mut ty, 1, &tensor);
    let mut info = Vec::new();
    put_bytes(&mut info, 1, name.as_bytes());
    put_bytes(&mut info, 2, &ty);
    put_bytes(out, 12, &info);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small model: ir_version, a producer string, an unknown field (99)
    /// and opset 17 around a graph with one Relu, a float initializer stored
    /// as packed `float_data`, `value_info`, and an unknown graph field (77)
    /// in the middle.
    pub fn sample_model() -> Vec<u8> {
        let mut graph = Vec::new();
        put_node(&mut graph, "Relu", "/relu/Relu", &["x"], &["y"], &[]);
        let mut t = Vec::new();
        let mut packed = Vec::new();
        put_varint(&mut packed, 2);
        put_varint(&mut packed, 3);
        put_bytes(&mut t, 1, &packed);
        put_int(&mut t, 2, i64::from(FLOAT));
        let floats: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        put_bytes(&mut t, 4, &floats);
        put_bytes(&mut t, 8, b"w");
        put_bytes(&mut graph, 5, &t);
        put_bytes(&mut graph, 77, b"keep me");
        put_value_info(&mut graph, 11, "x", FLOAT, &[1, 4]);
        put_value_info(&mut graph, 12, "y", FLOAT, &[1, 4]);
        let mut model = Vec::new();
        put_int(&mut model, 1, 8);
        put_bytes(&mut model, 2, b"pytorch");
        put_bytes(&mut model, 7, &graph);
        put_bytes(&mut model, 99, b"unknown model field");
        let mut opset = Vec::new();
        put_bytes(&mut opset, 1, b"");
        put_int(&mut opset, 2, 17);
        put_bytes(&mut model, 8, &opset);
        model
    }

    #[test]
    fn reads_nodes_initializers_and_shapes() {
        let bytes = sample_model();
        let model = Model::parse(&bytes).unwrap();
        let g = &model.graph;
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(
            (g.nodes[0].op_type.as_str(), g.nodes[0].name.as_str()),
            ("Relu", "/relu/Relu")
        );
        assert_eq!(
            (g.nodes[0].inputs.clone(), g.nodes[0].outputs.clone()),
            (vec!["x".to_string()], vec!["y".to_string()])
        );
        let w = g.initializer("w").unwrap();
        assert_eq!(w.dims, [2, 3]);
        assert_eq!(w.float_data, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(g.value("y").unwrap().shape, Some(vec![Some(1), Some(4)]));
        assert_eq!(g.value("x").unwrap().elem_type, Some(FLOAT));
    }

    #[test]
    fn appending_preserves_every_untouched_byte_and_round_trips() {
        let bytes = sample_model();
        let model = Model::parse(&bytes).unwrap();
        let mut add = Vec::new();
        put_node(
            &mut add,
            "ReduceMin",
            "y_ReduceMin",
            &["y"],
            &["y_ReduceMin_Reshape"],
            &[IntAttribute {
                name: "keepdims",
                value: 1,
            }],
        );
        put_initializer(&mut add, "shape", INT64, &[1], &(-1i64).to_le_bytes());
        put_rank1_output(&mut add, "y_ReduceMin", FLOAT);
        let out = model.with_graph_additions(&add);

        // Everything before and after the graph field is unchanged, and the
        // original graph bytes sit, unchanged, at the start of the new one.
        let prefix = &bytes[..model.graph_span.start];
        let suffix = &bytes[model.graph_span.end..];
        assert!(out.starts_with(prefix));
        assert!(out.ends_with(suffix));
        let again = Model::parse(&out).unwrap();
        assert!(again.graph_bytes.starts_with(model.graph_bytes));
        assert_eq!(&again.graph_bytes[model.graph_bytes.len()..], &add[..]);
        assert!(
            out.windows(b"keep me".len()).any(|w| w == b"keep me")
                && out
                    .windows(b"unknown model field".len())
                    .any(|w| w == b"unknown model field")
        );

        let g = &again.graph;
        assert_eq!(g.nodes.len(), 2);
        let reduce = &g.nodes[1];
        assert_eq!(reduce.op_type, "ReduceMin");
        assert_eq!(reduce.int_attribute("keepdims", 0), 1);
        assert_eq!(g.initializers.len(), 2);
        assert_eq!(
            g.initializer("shape").unwrap().raw_data.unwrap(),
            (-1i64).to_le_bytes()
        );
        assert_eq!(g.outputs.len(), 2);
        assert_eq!(g.outputs[1].name, "y_ReduceMin");
        assert_eq!(g.outputs[1].shape, Some(vec![None]));

        // Appending nothing gives the input back exactly.
        assert_eq!(model.with_graph_additions(&[]), bytes);
    }

    #[test]
    fn a_truncated_model_is_an_error() {
        let bytes = sample_model();
        assert!(Model::parse(&bytes[..bytes.len() - 3]).is_err());
    }
}
