//! The range merge and `ranges.json`.
//!
//! The merge is ORT's `MinMaxCalibrater` with moving average off: the
//! minimum of the per-input minima and the maximum of the maxima, ignoring
//! NaN (`np.nanmin` / `np.nanmax` over the inputs). min and max are exact, so
//! the order inputs arrive in does not matter, except for which zero a tie
//! between `0.0` and `-0.0` keeps; like numpy's `minimum`, the earlier one
//! stays.
//!
//! The file is written the way Phase 0's `tools/quantize_onnx_int8.py
//! --ranges-output` writes it (`json.dumps(..., indent=1)`), numbers in
//! Python's `repr`, so the tap entries of the two are byte-comparable.

/// One tap's running range.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MinMax {
    pub min: Option<f32>,
    pub max: Option<f32>,
}

impl MinMax {
    /// Folds in one input's ReduceMin and ReduceMax.
    pub fn update(&mut self, min: f32, max: f32) {
        if !min.is_nan() && self.min.is_none_or(|m| min < m) {
            self.min = Some(min);
        }
        if !max.is_nan() && self.max.is_none_or(|m| max > m) {
            self.max = Some(max);
        }
    }
}

/// The shortest decimal digits that round-trip `x` (positive, finite) and
/// their exponent, as CPython's `repr` picks them. Rust's `{:e}` gives the
/// shortest digits too, and the closest of them to `x`, but when `x` lies
/// exactly halfway between two such candidates it can take the upper one;
/// David Gay's `dtoa`, which CPython uses, takes the one with the even last
/// digit. f32 values widened to f64 hit this: -87.881378173828125 is
/// `-87.88137817382812` in Python and `-87.88137817382813` from `{:e}`.
fn shortest_digits(x: f64) -> (String, i32) {
    let split = |text: String| {
        let (mantissa, exponent) = text.split_once('e').unwrap();
        let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
        (digits, exponent.parse::<i32>().unwrap())
    };
    let (digits, exponent) = split(format!("{x:e}"));
    // Every finite f64 has a finite decimal expansion, at most 767
    // significant digits long; `{:.800e}` prints it exactly.
    let (exact, exact_exponent) = split(format!("{x:.800e}"));
    let n = digits.len();
    if exact_exponent != exponent || n >= exact.len() {
        return (digits, exponent);
    }
    let (lower, rest) = exact.split_at(n);
    let tie = rest.starts_with('5') && rest[1..].bytes().all(|b| b == b'0');
    if !tie {
        return (digits, exponent);
    }
    // Halfway between `lower` and `lower + 1` in the last place: the even one.
    let last = lower.as_bytes()[n - 1] - b'0';
    if last % 2 == 0 {
        return (lower.trim_end_matches('0').to_string(), exponent);
    }
    let mut up = lower.as_bytes().to_vec();
    let mut i = n;
    while i > 0 {
        i -= 1;
        if up[i] == b'9' {
            up[i] = b'0';
        } else {
            up[i] += 1;
            break;
        }
    }
    let mut up = String::from_utf8(up).unwrap();
    let mut exponent = exponent;
    if up.starts_with('0') {
        // Carried out of the top digit: 99.5 -> 100.
        up.insert(0, '1');
        exponent += 1;
    }
    (up.trim_end_matches('0').to_string(), exponent)
}

/// `repr(float(x))` in CPython: the shortest digits that round-trip
/// (`float_repr_style == 'short'`), in fixed notation unless the decimal
/// exponent is below -4 or above 15, with `.0` on an integral value and a
/// signed two-digit exponent.
pub fn python_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let (digits, exponent) = shortest_digits(x.abs());
    let sign = if x < 0.0 { "-" } else { "" };
    let decpt = exponent + 1;
    if decpt <= -4 || decpt > 16 {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let esign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{first}{fraction}e{esign}{:02}", exponent.abs());
    }
    let n = digits.len() as i32;
    let body = if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat((-decpt) as usize))
    } else if decpt >= n {
        format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        let (int, frac) = digits.split_at(decpt as usize);
        format!("{int}.{frac}")
    };
    format!("{sign}{body}")
}

/// A JSON string as Python's `json.dumps` writes it (`ensure_ascii=True`).
pub fn python_json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The option set a tap list was made for, as `rocket-quantize-taps` writes
/// it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TapOptions {
    pub classifier: bool,
    pub exclude: Vec<String>,
    pub residual_skip: bool,
    /// `--quantize-matmul`. Written to a file and the tap list only when
    /// set, so files without it keep their bytes.
    pub matmul: bool,
}

pub struct TapRange {
    pub index: usize,
    pub tensor: String,
    pub min: f32,
    pub max: f32,
}

/// How the file was made. Together with the fingerprint and options, it is
/// what `compile --calibration-file` compares before reusing a file
/// (`reuse_mismatch`).
pub struct Provenance {
    pub onnxruntime: String,
    pub machine: String,
    pub intra_op_threads: usize,
    /// sha256 (hex) of the ONNX model onnxruntime ran.
    pub onnx_sha256: String,
    /// sha256 (hex) over the calibration inputs' own sha256s, one line each,
    /// in the order they were read.
    pub inputs_sha256: String,
    /// Where the inputs came from, from the `calibration.json` manifest
    /// `tools/quantize_prepare.py --calibration-out` writes beside them:
    /// `images: <weights>`, `npy: <file>`, `synthetic`, or `unmarked` for a
    /// directory without one; several directories join with ` + `.
    pub calibration_source: String,
}

/// Whether a `calibration_source` includes random inputs.
pub fn is_synthetic(source: &str) -> bool {
    source.split(" + ").any(|part| part == "synthetic")
}

pub struct RangesFile<'a> {
    pub fingerprint: &'a str,
    pub options: &'a TapOptions,
    pub inputs: usize,
    pub provenance: &'a Provenance,
    pub taps: &'a [TapRange],
}

impl RangesFile<'_> {
    /// Phase 0's layout, key for key, then the provenance fields Phase 1
    /// adds. `rocket-quantize` reads only `version`, `fingerprint` and the
    /// taps.
    pub fn to_json(&self) -> String {
        let b = |v: bool| if v { "true" } else { "false" };
        let mut out = String::from("{\n \"version\": 1,\n");
        out.push_str(&format!(
            " \"fingerprint\": {},\n",
            python_json_string(self.fingerprint)
        ));
        out.push_str(" \"options\": {\n");
        out.push_str(&format!(
            "  \"classifier\": {},\n",
            b(self.options.classifier)
        ));
        if self.options.exclude.is_empty() {
            out.push_str("  \"exclude\": [],\n");
        } else {
            out.push_str("  \"exclude\": [\n");
            let names: Vec<String> = self
                .options
                .exclude
                .iter()
                .map(|n| format!("   {}", python_json_string(n)))
                .collect();
            out.push_str(&names.join(",\n"));
            out.push_str("\n  ],\n");
        }
        if self.options.matmul {
            out.push_str("  \"matmul\": true,\n");
        }
        out.push_str(&format!(
            "  \"residual_skip\": {}\n }},\n",
            b(self.options.residual_skip)
        ));
        let p = self.provenance;
        out.push_str(&format!(
            " \"source\": {},\n",
            python_json_string(&format!(
                "onnxruntime {} MinMax (rocket-compiler calibrate)",
                p.onnxruntime
            ))
        ));
        out.push_str(&format!(" \"inputs\": {},\n", self.inputs));
        out.push_str(&format!(
            " \"onnxruntime\": {},\n",
            python_json_string(&p.onnxruntime)
        ));
        out.push_str(&format!(
            " \"machine\": {},\n",
            python_json_string(&p.machine)
        ));
        out.push_str(&format!(" \"intra_op_threads\": {},\n", p.intra_op_threads));
        out.push_str(&format!(
            " \"onnx_sha256\": {},\n",
            python_json_string(&p.onnx_sha256)
        ));
        out.push_str(&format!(
            " \"inputs_sha256\": {},\n",
            python_json_string(&p.inputs_sha256)
        ));
        out.push_str(&format!(
            " \"calibration_source\": {},\n",
            python_json_string(&p.calibration_source)
        ));
        out.push_str(" \"taps\": [");
        let taps: Vec<String> = self
            .taps
            .iter()
            .map(|t| {
                format!(
                    "\n  {{\n   \"index\": {},\n   \"tensor\": {},\n   \"min\": {},\n   \"max\": {}\n  }}",
                    t.index,
                    python_json_string(&t.tensor),
                    python_repr(f64::from(t.min)),
                    python_repr(f64::from(t.max)),
                )
            })
            .collect();
        out.push_str(&taps.join(","));
        out.push_str(if self.taps.is_empty() {
            "]\n}\n"
        } else {
            "\n ]\n}\n"
        });
        out
    }
}

/// Why an existing ranges file is not the one a calibration with this tap
/// list, these options and this provenance would write, or `None` when it
/// is: same taps, same model, same inputs in the same order, same
/// onnxruntime, machine and thread count. Only the merged ranges are left,
/// and they follow from those. A file from before the hashes were recorded
/// never matches.
pub fn reuse_mismatch(
    existing: &str,
    fingerprint: &str,
    options: &TapOptions,
    taps: usize,
    provenance: &Provenance,
) -> Option<String> {
    let Ok(json) = serde_json::from_str::<serde_json::Value>(existing) else {
        return Some("it is not JSON".to_string());
    };
    let text = |key: &str| json.get(key).and_then(serde_json::Value::as_str);
    let number = |key: &str| json.get(key).and_then(serde_json::Value::as_u64);
    if number("version") != Some(1) {
        return Some("its version is not 1".to_string());
    }
    if text("fingerprint") != Some(fingerprint) {
        return Some(
            "its tap list differs (another import, or other --quantize-* or --place options)"
                .to_string(),
        );
    }
    let o = json.get("options");
    let flag = |key: &str| {
        o.and_then(|o| o.get(key))
            .and_then(serde_json::Value::as_bool)
    };
    let exclude: Option<Vec<&str>> = o
        .and_then(|o| o.get("exclude"))
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_str).collect());
    if flag("classifier") != Some(options.classifier)
        || flag("residual_skip") != Some(options.residual_skip)
        || flag("matmul").unwrap_or(false) != options.matmul
        || exclude != Some(options.exclude.iter().map(String::as_str).collect())
    {
        return Some("its options differ".to_string());
    }
    let p = provenance;
    for (key, want) in [
        ("onnx_sha256", p.onnx_sha256.as_str()),
        ("inputs_sha256", p.inputs_sha256.as_str()),
        ("onnxruntime", p.onnxruntime.as_str()),
        ("machine", p.machine.as_str()),
        ("calibration_source", p.calibration_source.as_str()),
    ] {
        match text(key) {
            None => return Some(format!("it records no {key}")),
            Some(have) if have != want => {
                return Some(format!("its {key} is {have:?}, not {want:?}"));
            }
            _ => {}
        }
    }
    if number("intra_op_threads") != Some(p.intra_op_threads as u64) {
        return Some(format!(
            "it was calibrated on another thread count than {}",
            p.intra_op_threads
        ));
    }
    let have = json
        .get("taps")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len);
    if have != Some(taps) {
        return Some(format!("it holds {have:?} tap range(s), not {taps}"));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_is_any_part_of_the_source() {
        assert!(is_synthetic("synthetic"));
        assert!(is_synthetic("npy: calib.npy + synthetic"));
        assert!(!is_synthetic("images: ResNet50_Weights.DEFAULT"));
        assert!(!is_synthetic("unmarked"));
        assert!(!is_synthetic("npy: synthetic.npy"));
    }

    #[test]
    fn the_merge_is_min_of_minima_and_max_of_maxima() {
        let mut r = MinMax::default();
        r.update(-1.0, 2.0);
        r.update(-3.0, 1.0);
        r.update(f32::NAN, f32::NAN);
        r.update(0.5, 4.0);
        assert_eq!(
            r,
            MinMax {
                min: Some(-3.0),
                max: Some(4.0)
            }
        );
        // A tie between the two zeros keeps the earlier one, as np.minimum does.
        let mut z = MinMax::default();
        z.update(0.0, -0.0);
        z.update(-0.0, 0.0);
        assert!(z.min.unwrap().is_sign_positive() && z.max.unwrap().is_sign_negative());
        // All NaN leaves nothing.
        let mut n = MinMax::default();
        n.update(f32::NAN, f32::NAN);
        assert_eq!(n, MinMax::default());
    }

    #[test]
    fn floats_print_as_python_repr() {
        // f32 values from Phase 0's ranges.json, as Python printed them.
        for (value, text) in [
            (-2.1179039478302f32, "-2.1179039478302"),
            (2.640000104904175, "2.640000104904175"),
            (51.49366760253906, "51.49366760253906"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (6.0, "6.0"),
            (105.95700073242188, "105.95700073242188"),
        ] {
            assert_eq!(python_repr(f64::from(value)), text);
        }
        // Halfway between two shortest candidates: the even last digit.
        assert_eq!(
            python_repr(f64::from(-87.88137817382812f32)),
            "-87.88137817382812"
        );
        assert_eq!(python_repr(0.5), "0.5");
        assert_eq!(python_repr(1e-5), "1e-05");
        assert_eq!(python_repr(0.0001), "0.0001");
        assert_eq!(python_repr(1.5e-7), "1.5e-07");
        assert_eq!(python_repr(1e16), "1e+16");
        assert_eq!(python_repr(1234567890123456.0), "1234567890123456.0");
        assert_eq!(python_repr(-123.0), "-123.0");
        assert_eq!(python_repr(f64::from(f32::MAX)), "3.4028234663852886e+38");
    }

    #[test]
    fn strings_escape_as_json_dumps_does() {
        assert_eq!(
            python_json_string("/conv1/Conv_output_0"),
            "\"/conv1/Conv_output_0\""
        );
        assert_eq!(python_json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(python_json_string("é😀"), "\"\\u00e9\\ud83d\\ude00\"");
    }

    #[test]
    fn the_file_matches_phase_0s_layout() {
        let options = TapOptions {
            classifier: true,
            exclude: vec!["Conv:0".to_string()],
            residual_skip: false,
            matmul: false,
        };
        let provenance = Provenance {
            onnxruntime: "1.28.0".to_string(),
            machine: "x86_64".to_string(),
            intra_op_threads: 1,
            onnx_sha256: "ab".to_string(),
            inputs_sha256: "cd".to_string(),
            calibration_source: "npy: calib.npy".to_string(),
        };
        let taps = [TapRange {
            index: 0,
            tensor: "input".to_string(),
            min: -2.1179039478302,
            max: 2.640000104904175,
        }];
        let text = RangesFile {
            fingerprint: "f52aa24b1f8e3efb",
            options: &options,
            inputs: 500,
            provenance: &provenance,
            taps: &taps,
        }
        .to_json();
        // The file it writes is the one it would reuse; any field changed,
        // and it is not.
        assert_eq!(
            reuse_mismatch(&text, "f52aa24b1f8e3efb", &options, 1, &provenance),
            None
        );
        let other = |f: &dyn Fn(&mut Provenance)| {
            let mut p = Provenance {
                onnxruntime: provenance.onnxruntime.clone(),
                machine: provenance.machine.clone(),
                intra_op_threads: provenance.intra_op_threads,
                onnx_sha256: provenance.onnx_sha256.clone(),
                inputs_sha256: provenance.inputs_sha256.clone(),
                calibration_source: provenance.calibration_source.clone(),
            };
            f(&mut p);
            reuse_mismatch(&text, "f52aa24b1f8e3efb", &options, 1, &p)
        };
        assert!(
            other(&|p| p.inputs_sha256 = "ce".into())
                .unwrap()
                .contains("inputs_sha256")
        );
        assert!(
            other(&|p| p.onnx_sha256 = "ac".into())
                .unwrap()
                .contains("onnx_sha256")
        );
        assert!(
            other(&|p| p.onnxruntime = "1.29.0".into())
                .unwrap()
                .contains("onnxruntime")
        );
        assert!(
            other(&|p| p.machine = "aarch64".into())
                .unwrap()
                .contains("machine")
        );
        assert!(
            other(&|p| p.calibration_source = "synthetic".into())
                .unwrap()
                .contains("calibration_source")
        );
        assert!(
            other(&|p| p.intra_op_threads = 0)
                .unwrap()
                .contains("thread count")
        );
        assert!(
            reuse_mismatch(&text, "0000000000000000", &options, 1, &provenance)
                .unwrap()
                .contains("tap list")
        );
        let fewer = TapOptions {
            exclude: vec![],
            ..options.clone()
        };
        assert!(
            reuse_mismatch(&text, "f52aa24b1f8e3efb", &fewer, 1, &provenance)
                .unwrap()
                .contains("options")
        );
        assert!(
            reuse_mismatch(&text, "f52aa24b1f8e3efb", &options, 2, &provenance)
                .unwrap()
                .contains("tap range")
        );
        // A file from before the hashes were recorded never matches.
        let old = text.replace(" \"onnx_sha256\": \"ab\",\n", "");
        assert!(
            reuse_mismatch(&old, "f52aa24b1f8e3efb", &options, 1, &provenance)
                .unwrap()
                .contains("no onnx_sha256")
        );
        assert!(reuse_mismatch("{", "f", &options, 1, &provenance).is_some());
        assert_eq!(
            text,
            "{\n \"version\": 1,\n \"fingerprint\": \"f52aa24b1f8e3efb\",\n \"options\": {\n  \
             \"classifier\": true,\n  \"exclude\": [\n   \"Conv:0\"\n  ],\n  \"residual_skip\": \
             false\n },\n \"source\": \"onnxruntime 1.28.0 MinMax (rocket-compiler calibrate)\",\n \
             \"inputs\": 500,\n \"onnxruntime\": \"1.28.0\",\n \"machine\": \"x86_64\",\n \
             \"intra_op_threads\": 1,\n \"onnx_sha256\": \"ab\",\n \"inputs_sha256\": \"cd\",\n \
             \"calibration_source\": \"npy: calib.npy\",\n \"taps\": [\n  {\n   \"index\": 0,\n   \"tensor\": \
             \"input\",\n   \"min\": -2.1179039478302,\n   \"max\": 2.640000104904175\n  }\n ]\n}\n"
        );
    }
}
