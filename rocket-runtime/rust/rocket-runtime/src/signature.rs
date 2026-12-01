//! A function's input shapes, read from the `iree.abi.declaration`
//! reflection attribute IREE's ABI wrapping puts on every exported function:
//!
//! ```text
//! sync func @main_graph(%input0: tensor<1x3x224x224xf16>) -> (%output0: tensor<1x1000xf16>)
//! ```

use crate::{
    ElementType,
    error::{Error, Result, StatusCode},
};

/// A tensor's shape and element type, without its data: what
/// [`Function::warm_up`](crate::Function::warm_up) builds a zero-filled input
/// from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSpec {
    pub shape: Vec<usize>,
    pub element_type: ElementType,
}

impl TensorSpec {
    pub fn new(shape: &[usize], element_type: ElementType) -> Self {
        Self {
            shape: shape.to_vec(),
            element_type,
        }
    }
}

/// The input specs of the function `declaration` declares. `function` names
/// it in errors.
///
/// Fails, naming the input and the dimension, if any input is not a tensor or
/// has a dynamic dimension: a dynamic shape is the caller's to choose, and
/// the shape a warm-up runs is the only one it warms.
pub(crate) fn input_specs(function: &str, declaration: &str) -> Result<Vec<TensorSpec>> {
    let arguments = argument_list(declaration).ok_or_else(|| {
        Error::new(
            StatusCode::InvalidArgument,
            format!("{function}: cannot parse its iree.abi.declaration {declaration:?}"),
        )
    })?;
    split_top_level(arguments)
        .into_iter()
        .enumerate()
        .map(|(index, argument)| argument_spec(function, index, argument))
        .collect()
}

/// The text between the parentheses of the argument list: after the `@name`,
/// up to its matching `)`.
fn argument_list(declaration: &str) -> Option<&str> {
    let after_name = &declaration[declaration.find('@')?..];
    let open = after_name.find('(')?;
    let mut depth = 0usize;
    for (i, c) in after_name[open..].char_indices() {
        match c {
            '(' | '<' | '{' | '[' => depth += 1,
            ')' | '>' | '}' | ']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(&after_name[open + 1..open + i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Splits at commas outside any bracket, so `tensor<4xf32, #encoding>` and
/// `{attr = [1, 2]}` stay whole. Empty pieces (a function with no
/// arguments) are dropped.
fn split_top_level(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    for (i, c) in text.char_indices() {
        match c {
            '(' | '<' | '{' | '[' => depth += 1,
            ')' | '>' | '}' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                pieces.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    pieces.push(text[start..].trim());
    pieces.retain(|piece| !piece.is_empty());
    pieces
}

/// One `%name: type {attrs}` argument.
fn argument_spec(function: &str, index: usize, argument: &str) -> Result<TensorSpec> {
    let ty = match argument.split_once(':') {
        Some((name, ty)) if name.trim_start().starts_with('%') => ty.trim(),
        _ => argument,
    };
    // Drop the argument's attribute dictionary: `tensor<4xf32> {iree.abi.name = ...}`.
    let ty = ty.find(" {").map_or(ty, |i| &ty[..i]).trim();
    let refuse = |why: String| {
        Error::new(
            StatusCode::InvalidArgument,
            format!(
                "{function} input {index} ({ty}): {why}; pass its shape to warm_up with \
                 WarmUp::Shapes, or example inputs with WarmUp::Inputs"
            ),
        )
    };
    let Some(body) = ty
        .strip_prefix("tensor<")
        .and_then(|rest| rest.strip_suffix('>'))
    else {
        return Err(refuse("not a tensor".into()));
    };
    // Drop an encoding: `4xf32, #encoding<...>`.
    let body = split_top_level(body).first().copied().unwrap_or_default();
    // Dimensions from the front, so an element type with an `x` in it
    // (`complex<f32>`) stays whole.
    let mut dims = Vec::new();
    let mut element = body;
    while let Some((dim, rest)) = element.split_once('x') {
        if dim != "?" && (dim.is_empty() || !dim.bytes().all(|b| b.is_ascii_digit())) {
            break;
        }
        dims.push(dim);
        element = rest;
    }
    let element_type = element_type(element)
        .ok_or_else(|| refuse(format!("element type {element} is not supported")))?;
    let shape = dims
        .iter()
        .enumerate()
        .map(|(dim, size)| match *size {
            "?" => Err(refuse(format!(
                "dimension {dim} is dynamic, and a warm-up warms only the shape it runs"
            ))),
            size => size
                .parse::<usize>()
                .map_err(|_| refuse(format!("cannot parse dimension {dim} ({size:?})"))),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TensorSpec {
        shape,
        element_type,
    })
}

/// An MLIR element type's name as the IREE HAL element type its buffers
/// carry. Signless integers map to the signless HAL types, as the ABI does.
fn element_type(name: &str) -> Option<ElementType> {
    Some(match name {
        "f16" => ElementType::Float16,
        "bf16" => ElementType::BFloat16,
        "f32" => ElementType::Float32,
        "f64" => ElementType::Float64,
        "i1" => ElementType::Bool8,
        "i4" => ElementType::Int4,
        "i8" => ElementType::Int8,
        "i16" => ElementType::Int16,
        "i32" => ElementType::Int32,
        "i64" => ElementType::Int64,
        "si8" => ElementType::Sint8,
        "si16" => ElementType::Sint16,
        "si32" => ElementType::Sint32,
        "si64" => ElementType::Sint64,
        "ui8" => ElementType::Uint8,
        "ui16" => ElementType::Uint16,
        "ui32" => ElementType::Uint32,
        "ui64" => ElementType::Uint64,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specs(declaration: &str) -> Result<Vec<TensorSpec>> {
        input_specs("module.f", declaration)
    }

    #[test]
    fn a_static_signature_gives_every_input() {
        // Verbatim from a rocket-compiler BERT module.
        let declaration = "sync func @main_graph(%input0: tensor<1x128xi64>, \
                           %input1: tensor<1x128xi64>) -> (%output0: tensor<1x2xf32>)";
        assert_eq!(
            specs(declaration).unwrap(),
            vec![
                TensorSpec::new(&[1, 128], ElementType::Int64),
                TensorSpec::new(&[1, 128], ElementType::Int64),
            ]
        );
    }

    #[test]
    fn scalars_zero_sized_dims_and_every_element_type() {
        let declaration = "sync func @f(%input0: tensor<f32>, %input1: tensor<1x8x0x128xf16>, \
                           %input2: tensor<2xbf16>, %input3: tensor<3xi1>, %input4: tensor<4xui8>) \
                           -> (%output0: tensor<f32>)";
        assert_eq!(
            specs(declaration).unwrap(),
            vec![
                TensorSpec::new(&[], ElementType::Float32),
                TensorSpec::new(&[1, 8, 0, 128], ElementType::Float16),
                TensorSpec::new(&[2], ElementType::BFloat16),
                TensorSpec::new(&[3], ElementType::Bool8),
                TensorSpec::new(&[4], ElementType::Uint8),
            ]
        );
    }

    #[test]
    fn encodings_and_attributes_are_skipped() {
        let declaration = "async func @f(%input0: tensor<4x4xf32, #enc<a, b>> {iree.abi.name = \"x\", \
                           k = [1, 2]}, %input1: tensor<2xi32>) -> (%output0: tensor<4xf32>)";
        assert_eq!(
            specs(declaration).unwrap(),
            vec![
                TensorSpec::new(&[4, 4], ElementType::Float32),
                TensorSpec::new(&[2], ElementType::Int32),
            ]
        );
    }

    #[test]
    fn no_arguments_is_no_inputs() {
        assert_eq!(
            specs("sync func @f() -> (%output0: tensor<4xf32>)").unwrap(),
            vec![]
        );
    }

    #[test]
    fn a_dynamic_dimension_is_refused_by_name() {
        let error = specs(
            "sync func @main_graph(%input0: tensor<1x3x?x?xf16>) -> (%output0: tensor<1x1000xf16>)",
        )
        .unwrap_err();
        assert_eq!(error.code(), StatusCode::InvalidArgument);
        assert!(
            error
                .message()
                .contains("module.f input 0 (tensor<1x3x?x?xf16>): dimension 2 is dynamic"),
            "{error}"
        );
    }

    #[test]
    fn the_first_dynamic_input_is_the_one_named() {
        let error = specs(
            "sync func @f(%input0: tensor<4xf32>, %input1: tensor<?x4xf32>) -> (%output0: tensor<4xf32>)",
        )
        .unwrap_err();
        assert!(
            error
                .message()
                .contains("input 1 (tensor<?x4xf32>): dimension 0"),
            "{error}"
        );
    }

    #[test]
    fn a_non_tensor_input_is_refused() {
        let error = specs("sync func @f(%input0: !util.list<?>, %input1: tensor<4xf32>) -> ()")
            .unwrap_err();
        assert!(
            error
                .message()
                .contains("input 0 (!util.list<?>): not a tensor"),
            "{error}"
        );
    }

    #[test]
    fn an_unknown_element_type_is_refused() {
        let error = specs("sync func @f(%input0: tensor<4xcomplex<f32>>) -> ()").unwrap_err();
        assert!(
            error
                .message()
                .contains("element type complex<f32> is not supported"),
            "{error}"
        );
        let error = specs("sync func @f(%input0: tensor<4xf8E4M3FN>) -> ()").unwrap_err();
        assert!(
            error
                .message()
                .contains("element type f8E4M3FN is not supported"),
            "{error}"
        );
    }

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        for declaration in ["", "sync func", "sync func @f(", "@f(%a: tensor<4xf32>"] {
            assert_eq!(
                specs(declaration).unwrap_err().code(),
                StatusCode::InvalidArgument,
                "{declaration:?}"
            );
        }
    }
}
