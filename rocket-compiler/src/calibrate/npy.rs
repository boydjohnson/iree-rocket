//! `.npy` input tensors for `calibrate`.
//!
//! The header is parsed, not skipped: `iree-run-module --input=@x.npy` reads
//! the file as raw bytes, header included, and shifts the tensor by it
//! (agent-docs, "npy input trap"). Format: the magic `\x93NUMPY`, a major and
//! minor version, a little-endian header length (u16 in version 1, u32 in 2
//! and 3), then a Python dict literal `{'descr': '<f4', 'fortran_order':
//! False, 'shape': (1, 3, 224, 224), }` padded with spaces to a 64-byte
//! boundary, then the data.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F64,
    F16,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl Dtype {
    fn from_descr(descr: &str) -> Option<Self> {
        Some(match descr {
            "<f4" => Dtype::F32,
            "<f8" => Dtype::F64,
            "<f2" => Dtype::F16,
            "<i8" => Dtype::I64,
            "<i4" => Dtype::I32,
            "|i1" => Dtype::I8,
            "|u1" => Dtype::U8,
            "|b1" => Dtype::Bool,
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        match self {
            Dtype::F64 | Dtype::I64 => 8,
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::Bool => 1,
        }
    }

    /// The ONNX `TensorProto.DataType` (and ORT element type) with this layout.
    pub fn onnx(self) -> i32 {
        match self {
            Dtype::F32 => 1,
            Dtype::U8 => 2,
            Dtype::I8 => 3,
            Dtype::I32 => 6,
            Dtype::I64 => 7,
            Dtype::Bool => 9,
            Dtype::F16 => 10,
            Dtype::F64 => 11,
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Dtype::F32 => "float32",
            Dtype::F64 => "float64",
            Dtype::F16 => "float16",
            Dtype::I64 => "int64",
            Dtype::I32 => "int32",
            Dtype::I8 => "int8",
            Dtype::U8 => "uint8",
            Dtype::Bool => "bool",
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Little-endian, C order, exactly `shape.product() * dtype.size()` bytes.
    pub data: Vec<u8>,
}

impl Array {
    #[cfg(test)]
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

pub fn parse(bytes: &[u8]) -> Result<Array, String> {
    const MAGIC: &[u8] = b"\x93NUMPY";
    if !bytes.starts_with(MAGIC) || bytes.len() < 10 {
        return Err("not an .npy file (no \\x93NUMPY magic)".to_string());
    }
    let major = bytes[6];
    let (header_len, start) = match major {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        2 | 3 => {
            let b = bytes.get(8..12).ok_or("truncated .npy header length")?;
            (u32::from_le_bytes(b.try_into().unwrap()) as usize, 12)
        }
        _ => return Err(format!(".npy format version {major} is not supported")),
    };
    let header = bytes
        .get(start..start + header_len)
        .ok_or("truncated .npy header")?;
    let header = std::str::from_utf8(header).map_err(|_| ".npy header is not text")?;
    let descr = dict_value(header, "descr")?;
    let descr = descr
        .strip_prefix('\'')
        .and_then(|d| d.strip_suffix('\''))
        .ok_or_else(|| format!(".npy descr {descr} is not a plain dtype string"))?;
    // A one-byte type is written `|u1`, but `<u1` and `>u1` are the same.
    let normalized = match descr {
        "<u1" | ">u1" => "|u1",
        "<i1" | ">i1" => "|i1",
        "<b1" | ">b1" => "|b1",
        other => other,
    };
    let dtype = Dtype::from_descr(normalized).ok_or_else(|| {
        format!(".npy dtype '{descr}' is not supported (little-endian numeric types only)")
    })?;
    match dict_value(header, "fortran_order")? {
        "False" => {}
        "True" => {
            return Err(".npy is in Fortran order; save it C-contiguous \
                        (np.ascontiguousarray) instead"
                .to_string());
        }
        other => return Err(format!(".npy fortran_order {other} is not a boolean")),
    }
    let shape_text = dict_value(header, "shape")?;
    let inner = shape_text
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| format!(".npy shape {shape_text} is not a tuple"))?;
    let shape = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| format!(".npy shape {shape_text} has a non-integer dimension"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let data = &bytes[start + header_len..];
    let expected = shape.iter().product::<usize>() * dtype.size();
    if data.len() != expected {
        return Err(format!(
            ".npy data is {} bytes, but shape {shape:?} of {dtype} needs {expected}",
            data.len()
        ));
    }
    Ok(Array {
        dtype,
        shape,
        data: data.to_vec(),
    })
}

/// The text of `key`'s value in the header dict: up to the next top-level
/// comma, with a parenthesized tuple kept whole.
fn dict_value<'h>(header: &'h str, key: &str) -> Result<&'h str, String> {
    let quoted = format!("'{key}'");
    let at = header
        .find(&quoted)
        .ok_or_else(|| format!(".npy header has no '{key}'"))?;
    let rest = header[at + quoted.len()..].trim_start();
    let rest = rest
        .strip_prefix(':')
        .ok_or_else(|| format!(".npy header: no ':' after '{key}'"))?
        .trim_start();
    let end = if rest.starts_with('(') {
        rest.find(')').map(|i| i + 1)
    } else if let Some(quoted) = rest.strip_prefix('\'') {
        quoted.find('\'').map(|i| i + 2)
    } else {
        rest.find([',', '}'])
    }
    .ok_or_else(|| format!(".npy header: unterminated value for '{key}'"))?;
    Ok(rest[..end].trim())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What `np.save` writes: version 1, header padded so the data starts on
    /// a 64-byte boundary, ending in a newline.
    pub fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        npy_order(descr, "False", shape, data)
    }

    fn npy_order(descr: &str, fortran: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': {shape}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn reads_the_header_and_not_the_header_as_data() {
        let values: Vec<u8> = [1.5f32, -2.0, 3.25, 0.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let a = parse(&npy("<f4", "(1, 2, 3)", &values)).unwrap();
        assert_eq!(a.dtype, Dtype::F32);
        assert_eq!(a.shape, [1, 2, 3]);
        assert_eq!(a.data, values);
        assert_eq!(a.elements(), 6);
    }

    #[test]
    fn scalars_one_dimensional_shapes_and_version_2() {
        let a = parse(&npy("<i8", "()", &5i64.to_le_bytes())).unwrap();
        assert_eq!((a.dtype, a.shape.clone()), (Dtype::I64, vec![]));
        let b = parse(&npy("|u1", "(3,)", &[1, 2, 3])).unwrap();
        assert_eq!(b.shape, [3]);

        let mut v2 = npy("<f4", "(1,)", &1.0f32.to_le_bytes());
        // Rewrite as version 2: a u32 header length.
        let len = u16::from_le_bytes([v2[8], v2[9]]) as u32;
        v2[6] = 2;
        v2.splice(8..10, len.to_le_bytes());
        assert_eq!(parse(&v2).unwrap().data, 1.0f32.to_le_bytes());
    }

    #[test]
    fn wrong_sizes_fortran_order_and_big_endian_are_refused() {
        let short = parse(&npy("<f4", "(2, 2)", &[0; 12])).unwrap_err();
        assert!(short.contains("needs 16"), "{short}");
        let fortran = npy_order("<f4", "True", "(1,)", &[0; 4]);
        assert!(parse(&fortran).unwrap_err().contains("Fortran"));
        assert!(
            parse(&npy(">f4", "(1,)", &[0; 4]))
                .unwrap_err()
                .contains("not supported")
        );
        assert!(parse(b"PK\x03\x04 not npy").is_err());
    }
}
