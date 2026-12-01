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

/// The arrays of an `.npz` (`numpy.savez`): a zip of `.npy` files, one
/// per array, named `<name>.npy`. Stored entries only: `numpy.savez` writes
/// them; `numpy.savez_compressed` deflates and is refused with that hint.
/// Sizes and offsets come from the central directory, since numpy's local
/// headers carry zip64 placeholders; zip64 there is read too.
pub fn parse_npz(bytes: &[u8]) -> Result<Vec<(String, Array)>, String> {
    let u16_at = |at: usize| -> Result<u64, String> {
        bytes
            .get(at..at + 2)
            .map(|b| u64::from(u16::from_le_bytes([b[0], b[1]])))
            .ok_or_else(|| "truncated .npz".to_string())
    };
    let u32_at = |at: usize| -> Result<u64, String> {
        bytes
            .get(at..at + 4)
            .map(|b| u64::from(u32::from_le_bytes(b.try_into().unwrap())))
            .ok_or_else(|| "truncated .npz".to_string())
    };
    let u64_at = |at: usize| -> Result<u64, String> {
        bytes
            .get(at..at + 8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .ok_or_else(|| "truncated .npz".to_string())
    };
    // The end of central directory record: the last PK\x05\x06 within the
    // trailing 64 KiB comment window.
    const EOCD: &[u8] = b"PK\x05\x06";
    let floor = bytes.len().saturating_sub(22 + 65535);
    let eocd = (floor..=bytes.len().saturating_sub(22))
        .rev()
        .find(|&i| bytes[i..].starts_with(EOCD))
        .ok_or("not an .npz (no zip end-of-central-directory record)")?;
    let mut count = u16_at(eocd + 10)?;
    let mut offset = u32_at(eocd + 16)?;
    if (count == 0xffff || offset == 0xffff_ffff) && eocd >= 20 {
        // Zip64: the locator just before names the zip64 end record.
        let locator = eocd - 20;
        if bytes[locator..].starts_with(b"PK\x06\x07") {
            let record = u64_at(locator + 8)? as usize;
            if !bytes
                .get(record..)
                .is_some_and(|b| b.starts_with(b"PK\x06\x06"))
            {
                return Err("bad zip64 end-of-central-directory record".to_string());
            }
            count = u64_at(record + 32)?;
            offset = u64_at(record + 48)?;
        }
    }
    let mut arrays = Vec::new();
    let mut at = offset as usize;
    for _ in 0..count {
        if !bytes
            .get(at..)
            .is_some_and(|b| b.starts_with(b"PK\x01\x02"))
        {
            return Err("bad .npz central directory entry".to_string());
        }
        let method = u16_at(at + 10)?;
        let mut size = u32_at(at + 20)?;
        let name_len = u16_at(at + 28)? as usize;
        let extra_len = u16_at(at + 30)? as usize;
        let comment_len = u16_at(at + 32)? as usize;
        let mut local = u32_at(at + 42)?;
        let name = std::str::from_utf8(
            bytes
                .get(at + 46..at + 46 + name_len)
                .ok_or("truncated .npz")?,
        )
        .map_err(|_| "an .npz entry name is not UTF-8")?
        .to_string();
        // Zip64 extended information: the fields that read 0xffffffff
        // above, in order (uncompressed size, compressed size, offset).
        let mut e = at + 46 + name_len;
        let extra_end = e + extra_len;
        while e + 4 <= extra_end {
            let (id, len) = (u16_at(e)?, u16_at(e + 2)? as usize);
            if id == 1 {
                let mut f = e + 4;
                if size == 0xffff_ffff {
                    size = u64_at(f)?;
                    f += 8;
                }
                if u32_at(at + 24)? == 0xffff_ffff {
                    f += 8;
                }
                if local == 0xffff_ffff {
                    local = u64_at(f)?;
                }
            }
            e += 4 + len;
        }
        at = extra_end + comment_len;
        if method != 0 {
            return Err(format!(
                ".npz entry {name:?} is compressed (numpy.savez_compressed); write the samples \
                 with numpy.savez"
            ));
        }
        let local = local as usize;
        if !bytes
            .get(local..)
            .is_some_and(|b| b.starts_with(b"PK\x03\x04"))
        {
            return Err(format!(".npz entry {name:?}: bad local header"));
        }
        let start = local + 30 + u16_at(local + 26)? as usize + u16_at(local + 28)? as usize;
        let data = bytes
            .get(start..start + size as usize)
            .ok_or_else(|| format!(".npz entry {name:?} is truncated"))?;
        let array = parse(data).map_err(|e| format!(".npz entry {name:?}: {e}"))?;
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        arrays.push((key, array));
    }
    Ok(arrays)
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

    /// What `numpy.savez(f, input_ids=..., attention_mask=...)` (numpy
    /// 2.5) wrote: zip64 placeholders in the local headers, plain sizes in
    /// the central directory.
    const SAVEZ: &str = "504b03042d0000000000000021005959fa4effffffffffffffff0d001400696e7075745f6964732e6e707901001000b000000000000000b000000000000000934e554d5059010076007b276465736372273a20273c6938272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028312c2036292c207d202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a000000000000000001000000000000000200000000000000030000000000000004000000000000000500000000000000504b03042d000000000000002100d9a27c9dffffffffffffffff12001400617474656e74696f6e5f6d61736b2e6e707901001000b000000000000000b000000000000000934e554d5059010076007b276465736372273a20273c6938272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028312c2036292c207d202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a010000000000000001000000000000000100000000000000010000000000000001000000000000000100000000000000504b01022d032d0000000000000021005959fa4eb0000000b00000000d0000000000000000000000800100000000696e7075745f6964732e6e7079504b01022d032d000000000000002100d9a27c9db0000000b00000001200000000000000000000008001ef000000617474656e74696f6e5f6d61736b2e6e7079504b050600000000020002007b000000e30100000000";

    #[test]
    fn an_npz_from_numpy_savez_reads_back_by_name() {
        let bytes: Vec<u8> = (0..SAVEZ.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&SAVEZ[i..i + 2], 16).unwrap())
            .collect();
        let arrays = parse_npz(&bytes).unwrap();
        let names: Vec<&str> = arrays.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["input_ids", "attention_mask"]);
        let ids = &arrays[0].1;
        assert_eq!(ids.dtype, Dtype::I64);
        assert_eq!(ids.shape, [1, 6]);
        let values: Vec<i64> = ids
            .data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, [0, 1, 2, 3, 4, 5]);
        assert!(parse_npz(b"not a zip").is_err());
    }

    #[test]
    fn a_compressed_npz_is_refused_with_the_fix() {
        let bytes: Vec<u8> = (0..SAVEZ_COMPRESSED.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&SAVEZ_COMPRESSED[i..i + 2], 16).unwrap())
            .collect();
        let err = parse_npz(&bytes).unwrap_err();
        assert!(err.contains("numpy.savez_compressed"), "{err}");
    }

    const SAVEZ_COMPRESSED: &str = "504b03042d000000080000002100a9f69b18ffffffffffffffff05001400782e6e7079010010008c0000000000000047000000000000009bec17ea1b10c9c850c650ad9e925a9c5ca46ea5a06e9366a2aea3a09e965f54529498179f5f94920a12774bcc294e058a17672416a402f91ac63a9a3a0ab50a14002e06240000504b01022d032d000000080000002100a9f69b18470000008c000000050000000000000000000000800100000000782e6e7079504b05060000000001000100330000007e0000000000";
}
