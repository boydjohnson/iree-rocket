//! In-compiler quantization (agent-docs/quantize-in-compiler-design.md):
//! the `--quantize-*` flags, and the per-tap record the `rocket-quantize`
//! pass leaves for the placement report.
//!
//! The pass runs in the plugin's input-conversion preprocessing hook, on the
//! `onnx.*` ops, and writes one dictionary per tap (and per candidate it
//! left float) into a `rocket.quantize_decisions` array attribute on the
//! module. This module reads that back from the same preprocessing-phase IR
//! dump `decisions.rs` reads its record from, with that module's scanner.

use std::{
    collections::BTreeMap,
    error::Error,
    fmt, fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use crate::{
    audit::json_string,
    calibrate::{self, ranges::TapOptions},
    compiler::{
        Library,
        mlir::{MlirApi, MlirOperation, MlirStringRef},
    },
    decisions::{balanced, leading_integer, top_level_groups, top_level_split, unquote},
    devices::DeviceSet,
    identity,
    options::{CommonArgs, DataType, QuantizeArgs},
};

const DECISIONS_ATTR: &str = "rocket.quantize_decisions";

/// With int8 sections: ONNX node -> `int8` or `float: <why>`, every node.
const NODES_ATTR: &str = "rocket.quantize_nodes";

/// The plugin flag that names the ranges file. Its value is a path, so the
/// build record keeps the flag without it and records the file's hash under
/// `ranges` instead.
pub const RANGES_FLAG: &str = "--iree-rocket-quantize-ranges=";

/// The plugin flags (`RocketOptions` in RocketTarget.cpp) for these
/// arguments. None at all without `--quantize-ranges`, so a float model is
/// compiled exactly as before.
pub fn plugin_flags(args: &QuantizeArgs) -> Result<Vec<String>, String> {
    let Some(ranges) = &args.quantize_ranges else {
        if args.quantize_residual_skip
            || args.quantize_classifier
            || args.quantize_matmul
            || args.quantize_per_tensor
            || !args.quantize_exclude.is_empty()
        {
            return Err(
                "--quantize-residual-skip, --quantize-classifier, --quantize-matmul, \
                        --quantize-per-tensor and --quantize-exclude choose what --quantize-ranges \
                        quantizes; they \
                        do nothing without it"
                    .to_string(),
            );
        }
        return Ok(Vec::new());
    };
    let ranges = absolute(ranges)?;
    let mut flags = vec![format!("{RANGES_FLAG}{}", ranges.display())];
    if args.quantize_residual_skip {
        flags.push("--iree-rocket-quantize-residual-skip".to_string());
    }
    if args.quantize_classifier {
        flags.push("--iree-rocket-quantize-classifier".to_string());
    }
    if args.quantize_per_tensor {
        flags.push("--iree-rocket-quantize-per-tensor".to_string());
    }
    if args.quantize_matmul {
        flags.push("--iree-rocket-quantize-matmul".to_string());
    }
    for node in &args.quantize_exclude {
        flags.push(format!("--iree-rocket-quantize-exclude={node}"));
    }
    Ok(flags)
}

/// The ranges path as the plugin gets it. A file `--calibration-file` is
/// about to write does not exist yet when the flags are made, so only an
/// existing one is canonicalized; `validate` has already refused a
/// `--quantize-ranges` that names nothing.
fn absolute(path: &Path) -> Result<PathBuf, String> {
    if path.exists() {
        fs::canonicalize(path)
    } else {
        std::path::absolute(path)
    }
    .map_err(|err| format!("--quantize-ranges {}: {err}", path.display()))
}

/// Checks the `--data-type`, `--calibration-file` and `--quantize-*`
/// combinations before anything is loaded.
pub fn validate(args: &QuantizeArgs) -> Result<(), String> {
    let calibrating = !args.calibration_file.is_empty();
    let calibration_only = [
        ("--onnx", args.onnx.is_some()),
        ("--onnxruntime-lib", args.onnxruntime_lib.is_some()),
        ("--calibration-threads", args.calibration_threads.is_some()),
        ("--ranges-out", args.ranges_out.is_some()),
        ("--recalibrate", args.recalibrate),
    ];
    if args.quantize_matmul && args.no_quantize_matmul {
        return Err("--quantize-matmul and --no-quantize-matmul are contradictory".to_string());
    }
    if args.no_quantize_matmul && args.data_type != Some(DataType::Int8) {
        return Err(
            "--no-quantize-matmul goes with --data-type int8, where --quantize-matmul \
                    can be on by default"
                .to_string(),
        );
    }
    if !calibrating && let Some((flag, _)) = calibration_only.iter().find(|(_, set)| *set) {
        return Err(format!("{flag} goes with --calibration-file"));
    }
    if calibrating && args.quantize_ranges.is_some() {
        return Err(
            "--calibration-file calibrates the ranges --quantize-ranges would read; \
                    pass one or the other"
                .to_string(),
        );
    }
    match args.data_type {
        Some(DataType::Int8) if !calibrating && args.quantize_ranges.is_none() => {
            return Err(
                "--data-type int8 needs ranges: --calibration-file FILE... to \
                        calibrate them in this run, or --quantize-ranges from `rocket-compiler \
                        calibrate`"
                    .to_string(),
            );
        }
        Some(DataType::Fp16) if calibrating || args.quantize_ranges.is_some() => {
            return Err("--data-type fp16 quantizes nothing, so it takes no \
                        --calibration-file or --quantize-ranges"
                .to_string());
        }
        None if calibrating => {
            return Err("--calibration-file calibrates for an int8 compile: add \
                        --data-type int8"
                .to_string());
        }
        _ => {}
    }
    if let Some(ranges) = &args.quantize_ranges
        && !ranges.is_file()
    {
        return Err(format!(
            "--quantize-ranges {}: no such file",
            ranges.display()
        ));
    }
    if !calibrating
        && args.quantize_ranges.is_none()
        && (args.quantize_residual_skip
            || args.quantize_classifier
            || args.quantize_matmul
            || args.quantize_per_tensor
            || !args.quantize_exclude.is_empty())
    {
        // `plugin_flags` words this one.
        plugin_flags(args)?;
    }
    Ok(())
}

/// How many `onnx.MatMul` and `onnx.Gemm` ops an import holds, counted on
/// its text (an import is one op per line), without parsing it.
pub fn matmul_census(mlir: &Path) -> Result<(usize, usize), String> {
    let file = fs::File::open(mlir).map_err(|e| format!("{}: {e}", mlir.display()))?;
    let (mut matmuls, mut gemms) = (0, 0);
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| format!("{}: {e}", mlir.display()))?;
        if line.contains("torch.operator \"onnx.MatMul\"") {
            matmuls += 1;
        } else if line.contains("torch.operator \"onnx.Gemm\"") {
            gemms += 1;
        }
    }
    Ok((matmuls, gemms))
}

/// Whether a model with these counts gets `--quantize-matmul` by default:
/// any MatMul, or more than the one Gemm a CNN's classifier is
/// (int8-matmul-plan.md Phase 3: ViT-B/16 -0.20 pp top-1 at 2.1x, ConvNeXt
/// -0.15 pp at 1.24x, SST-2 BERT -0.57 pp at 1.35x).
pub fn matmul_by_default(matmuls: usize, gemms: usize) -> bool {
    matmuls > 0 || gemms > 1
}

/// Settles `--quantize-matmul` before anything reads it. Explicit flags
/// win. Otherwise, with `--data-type int8` and `--calibration-file`, it is on
/// when the model's matmuls are more than a classifier; with
/// `--quantize-ranges`, it is what the file was calibrated for (else the
/// fingerprint refuses the file). Says so when it turns it on.
pub fn settle_matmul(common: &mut CommonArgs) -> Result<(), Box<dyn Error>> {
    let args = &common.quantize;
    if args.quantize_matmul || args.no_quantize_matmul {
        return Ok(());
    }
    if let Some(ranges) = &args.quantize_ranges {
        let recorded = fs::read_to_string(ranges)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|j| j["options"]["matmul"].as_bool())
            .unwrap_or(false);
        if recorded {
            eprintln!(
                "--quantize-ranges {}: calibrated with --quantize-matmul, so it is on",
                ranges.display()
            );
            common.quantize.quantize_matmul = true;
        }
        return Ok(());
    }
    if args.data_type != Some(DataType::Int8) || args.calibration_file.is_empty() {
        return Ok(());
    }
    let (matmuls, gemms) = matmul_census(&common.input)?;
    if matmul_by_default(matmuls, gemms) {
        eprintln!(
            "--data-type int8: quantizing MatMul and Gemm too ({matmuls} MatMul, {gemms} Gemm); \
             --no-quantize-matmul keeps them float"
        );
        common.quantize.quantize_matmul = true;
    }
    Ok(())
}

/// The ONNX file an import names in `rocket.source_onnx`, with its
/// recorded sha256, resolved against the import's directory. `None` when
/// the module has no such attribute.
pub fn source_onnx(mlir: &Path) -> Result<Option<(PathBuf, String)>, String> {
    let file = fs::File::open(mlir).map_err(|e| format!("{}: {e}", mlir.display()))?;
    // ``rocket import`` writes the attribute on the `module` line, and
    // an import can run to hundreds of megabytes, so stop there.
    let line = BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .find(|l| l.starts_with("module"))
        .unwrap_or_default();
    let Some(at) = line.find(SOURCE_ONNX_ATTR) else {
        return Ok(None);
    };
    let rest = &line[at + SOURCE_ONNX_ATTR.len()..];
    let field = |name: &str| -> Result<String, String> {
        let key = format!("{name} = \"");
        let start = rest
            .find(&key)
            .ok_or_else(|| format!("{}: {SOURCE_ONNX_ATTR} has no {name}", mlir.display()))?
            + key.len();
        let mut out = String::new();
        let mut chars = rest[start..].chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return Ok(out),
                '\\' => out.push(chars.next().unwrap_or('\\')),
                c => out.push(c),
            }
        }
        Err(format!(
            "{}: {SOURCE_ONNX_ATTR}'s {name} is unterminated",
            mlir.display()
        ))
    };
    let path = PathBuf::from(field("path")?);
    let path = if path.is_absolute() {
        path
    } else {
        mlir.parent().unwrap_or(Path::new("")).join(path)
    };
    Ok(Some((path, field("sha256")?)))
}

/// ``rocket import``'s module attribute naming the ONNX it imported.
const SOURCE_ONNX_ATTR: &str = "rocket.source_onnx";

/// The ONNX model `--calibration-file` runs: `--onnx`, else the import's
/// `rocket.source_onnx`. Either way, a recorded hash must match.
fn calibration_onnx(args: &QuantizeArgs, input: &Path) -> Result<PathBuf, String> {
    let recorded = source_onnx(input)?;
    let (path, expected) = match (&args.onnx, recorded) {
        (Some(onnx), recorded) => (onnx.clone(), recorded.map(|(_, hash)| hash)),
        (None, Some((path, hash))) => (path, Some(hash)),
        (None, None) => {
            return Err(format!(
                "--calibration-file: {} does not say which ONNX model it was imported from \
                 (no {SOURCE_ONNX_ATTR}); re-import it with `rocket import`, or pass \
                 --onnx with the model it was made from",
                input.display()
            ));
        }
    };
    if let Some(expected) = expected {
        // The record's form is `sha256:<hex>`; ``rocket import``
        // writes the bare hex.
        let actual = identity::sha256_file(&path)?;
        let actual = actual
            .strip_prefix("sha256:")
            .unwrap_or(&actual)
            .to_string();
        if actual != expected {
            return Err(format!(
                "--calibration-file: {} has changed since {} was imported from it \
                 (sha256 {actual}, recorded {expected}); re-import the model",
                path.display(),
                input.display()
            ));
        }
    }
    Ok(path)
}

/// The `.npy` files `--calibration-file` names, directories expanded.
fn calibration_inputs(files: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for file in files {
        if file.is_dir() {
            out.extend(calibrate::npy_files(file)?);
        } else if file.is_file() {
            out.push(file.clone());
        } else {
            return Err(format!(
                "--calibration-file {}: no such file",
                file.display()
            ));
        }
    }
    Ok(out)
}

/// A calibration `compile` or `audit` will run once the compiler library is
/// set up. Making it points `--quantize-ranges` at the file it will write,
/// so everything after it is the `--quantize-ranges` path.
pub struct PendingCalibration {
    request: calibrate::Request,
    ranges: PathBuf,
    temporary: bool,
    recalibrate: bool,
}

impl PendingCalibration {
    /// `None` without `--calibration-file`. `output` is the module `compile`
    /// writes; `audit` has none and gets a temporary file.
    pub fn plan(
        common: &mut CommonArgs,
        output: Option<&Path>,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        let args = &common.quantize;
        if args.calibration_file.is_empty() {
            return Ok(None);
        }
        let onnx = calibration_onnx(args, &common.input)?;
        let inputs = calibration_inputs(&args.calibration_file)?;
        let (ranges, temporary) = match (&args.ranges_out, output) {
            (Some(path), _) => (path.clone(), false),
            (None, Some(output)) => (output.with_extension("ranges.json"), false),
            (None, None) => (
                std::env::temp_dir()
                    .join(format!("rocket-audit-{}.ranges.json", std::process::id())),
                true,
            ),
        };
        let request = calibrate::Request {
            import: common.input.clone(),
            onnx,
            inputs,
            variants: vec![TapOptions {
                classifier: args.quantize_classifier,
                residual_skip: args.quantize_residual_skip,
                matmul: args.quantize_matmul,
                exclude: args.quantize_exclude.clone(),
            }],
            place: common.place.clone(),
            devices: DeviceSet {
                npu: common.npu,
                cpu: common.cpu,
                gpu: common.gpu,
            },
            onnxruntime_lib: args.onnxruntime_lib.clone(),
            intra_op_threads: args.calibration_threads.unwrap_or(1),
            save_augmented: None,
        };
        let recalibrate = args.recalibrate;
        common.quantize.quantize_ranges = Some(ranges.clone());
        Ok(Some(PendingCalibration {
            request,
            ranges,
            temporary,
            recalibrate,
        }))
    }

    /// Calibrates with the library the caller already set up (one per
    /// process) and writes the ranges file, or keeps the one already there
    /// when it records this same calibration (issue 6).
    pub fn run(&self, library: &Library) -> Result<(), Box<dyn Error>> {
        let outcome = if self.recalibrate || self.temporary {
            calibrate::Outcome::Calibrated(calibrate::calibrate(&self.request, library)?)
        } else {
            calibrate::calibrate_or_reuse(&self.request, library, &self.ranges)?
        };
        let calibration = match outcome {
            calibrate::Outcome::Reused { taps, inputs } => {
                eprintln!(
                    "reusing {}: {taps} tap range(s) from {inputs} input(s), made by this same \
                     calibration (--recalibrate to run it again)",
                    self.ranges.display()
                );
                return check_taps(taps);
            }
            calibrate::Outcome::Calibrated(calibration) => calibration,
        };
        check_taps(calibration.ranges[0].taps.len())?;
        fs::write(&self.ranges, calibration.to_json(0))
            .map_err(|e| format!("{}: {e}", self.ranges.display()))?;
        eprintln!(
            "calibrated {} tap range(s) from {} input(s) into {}",
            calibration.ranges[0].taps.len(),
            calibration.inputs,
            self.ranges.display()
        );
        Ok(())
    }
}

/// A model with no taps would compile float under an int8 label.
fn check_taps(taps: usize) -> Result<(), Box<dyn Error>> {
    if taps == 0 {
        return Err(
            "--data-type int8: calibration found nothing to quantize in this \
                    model. It quantizes Conv, max pooling, residual Add and a classifier \
                    Gemm, and MatMul and Gemm only with --quantize-matmul (a transformer: \
                    agent-docs/int8-matmul-plan.md); a model quantized elsewhere (QDQ) \
                    compiles at int8 without --data-type"
                .into(),
        );
    }
    Ok(())
}

impl Drop for PendingCalibration {
    fn drop(&mut self) {
        if self.temporary {
            let _ = fs::remove_file(&self.ranges);
        }
    }
}

/// One line of the quantization report: a tap and the scale it was given,
/// or a candidate left float and why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuantizeDecision {
    /// `Conv:3:result0` for a tap, `Relu:5` for an op.
    pub key: String,
    /// The ONNX node name, when the import kept it.
    pub node: String,
    /// `quantized` or `float`.
    pub verdict: String,
    /// The tap index, or -1 for a candidate that has none.
    pub tap: i64,
    pub scale: String,
    pub zero_point: i64,
    pub reason: String,
}

/// How the ranges a build quantized with were calibrated, read back from
/// the ranges file (issue 7 of agent-docs/compile-issues.md).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CalibrationSummary {
    /// Samples onnxruntime ran.
    pub inputs: u64,
    /// `calibration_source`, or `not recorded` for a file from before it.
    pub source: String,
    pub onnxruntime: String,
    pub synthetic: bool,
}

impl CalibrationSummary {
    /// Reads the summary out of a ranges file; `None` when it cannot be read.
    pub fn read(ranges: &Path) -> Option<Self> {
        let text = fs::read_to_string(ranges).ok()?;
        let json: serde_json::Value = serde_json::from_str(&text).ok()?;
        let text = |k: &str| json.get(k).and_then(serde_json::Value::as_str);
        let source = text("calibration_source")
            .unwrap_or("not recorded")
            .to_string();
        Some(CalibrationSummary {
            inputs: json
                .get("inputs")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            synthetic: calibrate::ranges::is_synthetic(&source),
            source,
            onnxruntime: text("onnxruntime").unwrap_or("unknown").to_string(),
        })
    }

    /// The warnings `compile` and `audit` print: random inputs, and too
    /// few samples (`calibrate::FEW_SAMPLES`; a file that records no count
    /// draws none).
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.synthetic {
            out.push(format!(
                "WARNING: the int8 ranges were calibrated on random inputs ({}): the module \
                 runs, but its accuracy is meaningless. Calibrate on a few hundred real \
                 samples before judging accuracy.",
                self.source
            ));
        }
        if self.inputs > 0 && (self.inputs as usize) < calibrate::FEW_SAMPLES {
            out.push(calibrate::few_samples_warning(self.inputs as usize));
        }
        out
    }
}

impl fmt::Display for CalibrationSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Calibration: {} input(s) from {}, onnxruntime {}",
            self.inputs, self.source, self.onnxruntime
        )
    }
}

/// The calibration summary of the ranges this build quantizes with, if
/// any, with its warnings printed. Call once the ranges
/// file exists (after a `--calibration-file` calibration).
pub fn announce_calibration(args: &QuantizeArgs) -> Option<CalibrationSummary> {
    let summary = CalibrationSummary::read(args.quantize_ranges.as_deref()?)?;
    for warning in summary.warnings() {
        eprintln!("{warning}");
    }
    Some(summary)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuantizeRecord {
    /// How the ranges were calibrated; set by the driver, not the pass.
    pub calibration: Option<CalibrationSummary>,
    pub decisions: Vec<QuantizeDecision>,
    /// With int8 sections (`rocket.quantize_sections`), what the pass did
    /// with every node, by name; empty when it quantized the whole model.
    pub nodes: BTreeMap<String, String>,
}

impl QuantizeRecord {
    /// Reads the `rocket.quantize_decisions` attribute out of `ir_text`.
    pub fn scan(ir_text: &str) -> Self {
        let marker = format!("{DECISIONS_ATTR} = ");
        let nodes_marker = format!("{NODES_ATTR} = ");
        let mut record = QuantizeRecord::default();
        for line in ir_text.lines() {
            if let Some(at) = line.find(&nodes_marker)
                && let Some(dictionary) = balanced(&line[at + nodes_marker.len()..], '{', '}')
            {
                for entry in top_level_split(dictionary, ',') {
                    if let Some((node, status)) = entry.split_once(" = ") {
                        record
                            .nodes
                            .insert(unquote(node.trim()), unquote(status.trim()));
                    }
                }
            }
            let Some(at) = line.find(&marker) else {
                continue;
            };
            let Some(array) = balanced(&line[at + marker.len()..], '[', ']') else {
                continue;
            };
            for entry in top_level_groups(array, '{', '}') {
                let mut fields = BTreeMap::new();
                for field in top_level_split(entry, ',') {
                    if let Some((key, value)) = field.split_once(" = ") {
                        fields.insert(key.trim(), value.trim());
                    }
                }
                let text = |key: &str| fields.get(key).map(|v| unquote(v)).unwrap_or_default();
                let int = |key: &str| fields.get(key).map(|v| leading_integer(v));
                record.decisions.push(QuantizeDecision {
                    key: text("key"),
                    node: text("node"),
                    verdict: text("verdict"),
                    tap: int("tap").unwrap_or(-1),
                    scale: text("scale"),
                    zero_point: int("zero_point").unwrap_or(0),
                    reason: text("reason"),
                });
            }
        }
        record
    }

    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
    }

    fn count(&self, verdict: &str) -> usize {
        self.decisions
            .iter()
            .filter(|d| d.verdict == verdict)
            .count()
    }

    /// The `"quantization"` member of the JSON report.
    pub fn to_json(&self) -> String {
        let mut out = String::from("  \"quantization\": [\n");
        for (i, d) in self.decisions.iter().enumerate() {
            let comma = if i + 1 == self.decisions.len() {
                ""
            } else {
                ","
            };
            out.push_str(&format!(
                "    {{\"key\": {}, \"node\": {}, \"verdict\": {}, \"tap\": {}, \"scale\": {}, \
                 \"zero_point\": {}, \"reason\": {}}}{comma}\n",
                json_string(&d.key),
                json_string(&d.node),
                json_string(&d.verdict),
                d.tap,
                json_string(&d.scale),
                d.zero_point,
                json_string(&d.reason),
            ));
        }
        out.push_str("  ]");
        if let Some(c) = &self.calibration {
            out.push_str(&format!(
                ",\n  \"calibration\": {{\"inputs\": {}, \"source\": {}, \"onnxruntime\": {}, \
                 \"synthetic\": {}}}",
                c.inputs,
                json_string(&c.source),
                json_string(&c.onnxruntime),
                c.synthetic
            ));
        }
        out
    }
}

impl fmt::Display for QuantizeRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Quantization (--quantize-ranges): {} tensor(s) quantized, {} candidate(s) left float",
            self.count("quantized"),
            self.count("float"),
        )?;
        if let Some(c) = &self.calibration {
            writeln!(f, "  {c}")?;
            for warning in c.warnings() {
                writeln!(f, "  {warning}")?;
            }
        }
        for d in &self.decisions {
            let node = if d.node.is_empty() {
                String::new()
            } else {
                format!(" {}", d.node)
            };
            if d.verdict == "quantized" {
                write!(
                    f,
                    "  tap {:>3} {}{node} -> uint8 scale {} zero point {}",
                    d.tap, d.key, d.scale, d.zero_point
                )?;
                if !d.reason.is_empty() {
                    write!(f, " ({})", d.reason)?;
                }
                writeln!(f)?;
            } else {
                writeln!(f, "  {}{node} -> float: {}", d.key, d.reason)?;
            }
        }
        Ok(())
    }
}

/// Takes the record off the module once it has been read.
pub fn remove_decisions(api: &MlirApi, module: MlirOperation) {
    unsafe {
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(DECISIONS_ATTR));
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(NODES_ATTR));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rocket-quantize-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn data_type_and_calibration_flags_are_checked_together() {
        let ok = |args: &QuantizeArgs| validate(args).unwrap();
        let err = |args: &QuantizeArgs| validate(args).unwrap_err();
        let base = QuantizeArgs::default();
        assert!(validate(&base).is_ok());

        // int8 needs ranges from somewhere.
        let int8 = QuantizeArgs {
            data_type: Some(DataType::Int8),
            ..Default::default()
        };
        assert!(err(&int8).contains("needs ranges"));
        let calibrating = QuantizeArgs {
            calibration_file: vec![PathBuf::from("a.npy")],
            ..int8.clone()
        };
        ok(&calibrating);
        // The quantize-* options are satisfied by a calibration too.
        ok(&QuantizeArgs {
            quantize_classifier: true,
            quantize_residual_skip: true,
            ..calibrating.clone()
        });

        // --calibration-file needs --data-type int8, and not fp16.
        assert!(
            err(&QuantizeArgs {
                data_type: None,
                ..calibrating.clone()
            })
            .contains("add --data-type int8")
        );
        assert!(
            err(&QuantizeArgs {
                data_type: Some(DataType::Fp16),
                ..calibrating.clone()
            })
            .contains("quantizes nothing")
        );

        // Not both sources of ranges.
        let dir = scratch("validate");
        let ranges = dir.join("r.json");
        std::fs::write(&ranges, "{}").unwrap();
        assert!(
            err(&QuantizeArgs {
                quantize_ranges: Some(ranges.clone()),
                ..calibrating.clone()
            })
            .contains("one or the other")
        );
        // --quantize-ranges alone keeps working, with or without int8.
        let legacy = QuantizeArgs {
            quantize_ranges: Some(ranges.clone()),
            ..Default::default()
        };
        ok(&legacy);
        ok(&QuantizeArgs {
            data_type: Some(DataType::Int8),
            ..legacy.clone()
        });
        assert!(
            err(&QuantizeArgs {
                quantize_ranges: Some(dir.join("missing.json")),
                ..Default::default()
            })
            .contains("no such file")
        );

        // Calibration settings without a calibration.
        for (args, flag) in [
            (
                QuantizeArgs {
                    onnx: Some(PathBuf::from("m.onnx")),
                    ..legacy.clone()
                },
                "--onnx",
            ),
            (
                QuantizeArgs {
                    calibration_threads: Some(2),
                    ..legacy.clone()
                },
                "--calibration-threads",
            ),
            (
                QuantizeArgs {
                    ranges_out: Some(PathBuf::from("r.json")),
                    ..Default::default()
                },
                "--ranges-out",
            ),
            (
                QuantizeArgs {
                    recalibrate: true,
                    ..legacy.clone()
                },
                "--recalibrate",
            ),
        ] {
            assert!(err(&args).starts_with(flag), "{flag}");
        }
        // The old rule still holds without either source.
        assert!(
            err(&QuantizeArgs {
                quantize_classifier: true,
                ..Default::default()
            })
            .contains("without it")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_source_onnx_attribute_reads_back_and_is_checked() {
        let dir = scratch("source");
        std::fs::create_dir_all(dir.join("m")).unwrap();
        let onnx = dir.join("m/model \"q\".pinned.onnx");
        std::fs::write(&onnx, b"not really onnx").unwrap();
        // Bare hex, as ``rocket import``'s `file_sha256` writes it.
        let hash = {
            use sha2::{Digest, Sha256};
            format!("{:x}", Sha256::digest(b"not really onnx"))
        };
        let mlir = dir.join("m/model.mlir");
        std::fs::write(
            &mlir,
            format!(
                "#loc = loc(unknown)\nmodule attributes {{{SOURCE_ONNX_ATTR} = {{path = \
                 \"model \\\"q\\\".pinned.onnx\", sha256 = \"{hash}\"}}, torch.x = 1}} {{\n}}\n"
            ),
        )
        .unwrap();
        let (path, recorded) = source_onnx(&mlir).unwrap().unwrap();
        assert_eq!(path, onnx);
        assert_eq!(recorded, hash);
        let args = QuantizeArgs::default();
        assert_eq!(calibration_onnx(&args, &mlir).unwrap(), onnx);

        // A changed model is refused, by its recorded hash, even via --onnx.
        let other = dir.join("other.onnx");
        std::fs::write(&other, b"something else").unwrap();
        let named = QuantizeArgs {
            onnx: Some(other.clone()),
            ..Default::default()
        };
        assert!(
            calibration_onnx(&named, &mlir)
                .unwrap_err()
                .contains("has changed")
        );
        std::fs::write(&onnx, b"edited").unwrap();
        assert!(
            calibration_onnx(&args, &mlir)
                .unwrap_err()
                .contains("re-import")
        );

        // No attribute: --onnx is taken as given, and its absence is an error.
        let plain = dir.join("plain.mlir");
        std::fs::write(&plain, "module {\n}\n").unwrap();
        assert_eq!(source_onnx(&plain).unwrap(), None);
        assert!(
            calibration_onnx(&args, &plain)
                .unwrap_err()
                .contains("--onnx")
        );
        assert_eq!(calibration_onnx(&named, &plain).unwrap(), other);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn calibration_inputs_keep_order_and_expand_directories() {
        let dir = scratch("inputs");
        let sub = dir.join("calib");
        std::fs::create_dir_all(&sub).unwrap();
        for name in ["b.npy", "a.npy", "notes.txt"] {
            std::fs::write(sub.join(name), b"").unwrap();
        }
        let single = dir.join("z.npy");
        std::fs::write(&single, b"").unwrap();
        let got = calibration_inputs(&[single.clone(), sub.clone()]).unwrap();
        assert_eq!(got, [single, sub.join("a.npy"), sub.join("b.npy")]);
        assert!(
            calibration_inputs(&[dir.join("nope.npy")])
                .unwrap_err()
                .contains("no such file")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_calibration_summary_reads_back_and_warns_on_random_inputs() {
        let dir = scratch("summary");
        let new = dir.join("new.json");
        std::fs::write(
            &new,
            r#"{"version": 1, "inputs": 8, "onnxruntime": "1.29.0",
                "calibration_source": "synthetic", "taps": []}"#,
        )
        .unwrap();
        let summary = CalibrationSummary::read(&new).unwrap();
        assert!(summary.synthetic);
        assert_eq!(
            summary.to_string(),
            "Calibration: 8 input(s) from synthetic, onnxruntime 1.29.0"
        );
        // 8 random inputs: both warnings.
        let warnings = summary.warnings();
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("accuracy is meaningless"));
        assert!(warnings[1].contains("calibrating on 8 sample(s)"));

        // A file from before the field, and one from real images.
        let old = dir.join("old.json");
        std::fs::write(
            &old,
            r#"{"version": 1, "inputs": 500, "onnxruntime": "1.29.0"}"#,
        )
        .unwrap();
        let summary = CalibrationSummary::read(&old).unwrap();
        assert_eq!(summary.source, "not recorded");
        assert_eq!(summary.warnings(), Vec::<String>::new());
        assert_eq!(CalibrationSummary::read(&dir.join("missing.json")), None);

        // The audit's text and JSON carry it.
        let record = QuantizeRecord {
            calibration: CalibrationSummary::read(&new),
            ..Default::default()
        };
        let text = record.to_string();
        assert!(
            text.contains("  Calibration: 8 input(s) from synthetic"),
            "{text}"
        );
        assert!(text.contains("  WARNING: the int8 ranges"), "{text}");
        let json = record.to_json();
        assert!(
            json.ends_with(
                "\"calibration\": {\"inputs\": 8, \"source\": \"synthetic\", \
                 \"onnxruntime\": \"1.29.0\", \"synthetic\": true}"
            ),
            "{json}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn matmul_defaults_on_for_more_than_a_classifier() {
        assert!(!matmul_by_default(0, 0), "a CNN without a head Gemm");
        assert!(
            !matmul_by_default(0, 1),
            "ResNet, MobileNetV2: one classifier Gemm"
        );
        assert!(matmul_by_default(0, 37), "ConvNeXt: MLP Gemms");
        assert!(matmul_by_default(24, 49), "ViT");
        assert!(matmul_by_default(72, 0), "BERT, MatMul spelling");
    }

    #[test]
    fn settle_matmul_follows_flags_ranges_and_the_census() {
        let dir = scratch("settle");
        let model = |name: &str, matmuls: usize, gemms: usize| {
            let path = dir.join(name);
            let mut text = String::from("module {\n");
            for _ in 0..matmuls {
                text.push_str("  %0 = torch.operator \"onnx.MatMul\"(%a, %b)\n");
            }
            for _ in 0..gemms {
                text.push_str("  %1 = torch.operator \"onnx.Gemm\"(%a, %b, %c)\n");
            }
            text.push_str("}\n");
            std::fs::write(&path, text).unwrap();
            path
        };
        let common = |input: PathBuf, quantize: QuantizeArgs| CommonArgs {
            input,
            quantize,
            ..crate::tests::common_args("rocket_device", "cpu_device", "aarch64-linux-gnu")
        };
        let calibrating = QuantizeArgs {
            data_type: Some(DataType::Int8),
            calibration_file: vec![PathBuf::from("c.npy")],
            ..Default::default()
        };
        let vit = model("vit.mlir", 24, 49);
        let cnn = model("cnn.mlir", 0, 1);
        assert_eq!(matmul_census(&vit).unwrap(), (24, 49));

        let mut c = common(vit.clone(), calibrating.clone());
        settle_matmul(&mut c).unwrap();
        assert!(c.quantize.quantize_matmul, "a ViT gets it");
        let mut c = common(cnn.clone(), calibrating.clone());
        settle_matmul(&mut c).unwrap();
        assert!(
            !c.quantize.quantize_matmul,
            "a CNN's classifier alone does not"
        );
        let mut c = common(
            vit.clone(),
            QuantizeArgs {
                no_quantize_matmul: true,
                ..calibrating.clone()
            },
        );
        settle_matmul(&mut c).unwrap();
        assert!(!c.quantize.quantize_matmul, "--no-quantize-matmul wins");
        let mut c = common(
            vit.clone(),
            QuantizeArgs {
                data_type: None,
                ..calibrating.clone()
            },
        );
        settle_matmul(&mut c).unwrap();
        assert!(!c.quantize.quantize_matmul, "only under --data-type int8");

        // --quantize-ranges: what the file was calibrated for.
        let with = dir.join("with.json");
        std::fs::write(&with, r#"{"version": 1, "options": {"matmul": true}}"#).unwrap();
        let without = dir.join("without.json");
        std::fs::write(&without, r#"{"version": 1, "options": {}}"#).unwrap();
        for (ranges, expect) in [(with, true), (without, false)] {
            let mut c = common(
                cnn.clone(),
                QuantizeArgs {
                    quantize_ranges: Some(ranges),
                    ..Default::default()
                },
            );
            settle_matmul(&mut c).unwrap();
            assert_eq!(c.quantize.quantize_matmul, expect);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn quantize_matmul_and_its_negation_are_refused_together() {
        let err = validate(&QuantizeArgs {
            data_type: Some(DataType::Int8),
            calibration_file: vec![PathBuf::from("a.npy")],
            quantize_matmul: true,
            no_quantize_matmul: true,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.contains("contradictory"), "{err}");
    }

    #[test]
    fn no_quantize_matmul_needs_data_type_int8() {
        let err = validate(&QuantizeArgs {
            no_quantize_matmul: true,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.contains("--data-type int8"), "{err}");
    }

    #[test]
    fn options_without_ranges_are_refused_and_no_ranges_means_no_flags() {
        let mut args = QuantizeArgs::default();
        assert_eq!(plugin_flags(&args).unwrap(), Vec::<String>::new());
        args.quantize_classifier = true;
        let err = plugin_flags(&args).unwrap_err();
        assert!(err.contains("without it"), "{err}");
    }

    #[test]
    fn the_flags_carry_every_option() {
        let dir = std::env::temp_dir().join(format!("rocket-quantize-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ranges = dir.join("ranges.json");
        std::fs::write(&ranges, "{}").unwrap();
        let args = QuantizeArgs {
            quantize_ranges: Some(ranges.clone()),
            quantize_residual_skip: true,
            quantize_classifier: true,
            quantize_per_tensor: true,
            quantize_exclude: vec!["Conv:0".to_string()],
            ..Default::default()
        };
        let flags = plugin_flags(&args).unwrap();
        assert!(flags[0].starts_with(RANGES_FLAG) && flags[0].ends_with("ranges.json"));
        assert_eq!(
            &flags[1..],
            [
                "--iree-rocket-quantize-residual-skip",
                "--iree-rocket-quantize-classifier",
                "--iree-rocket-quantize-per-tensor",
                "--iree-rocket-quantize-exclude=Conv:0",
            ]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_record_reads_taps_and_float_candidates() {
        let ir = r#"module attributes {rocket.quantize_decisions = [{key = "Conv:0:input0", node = "/conv1/Conv", scale = "0.0186584476", tap = 0 : i64, verdict = "quantized", zero_point = 114 : i64}, {key = "Relu:3", reason = "its input has other consumers", verdict = "float"}]} {"#;
        let record = QuantizeRecord::scan(ir);
        assert_eq!(record.decisions.len(), 2);
        let tap = &record.decisions[0];
        assert_eq!(
            (
                tap.key.as_str(),
                tap.tap,
                tap.zero_point,
                tap.scale.as_str()
            ),
            ("Conv:0:input0", 0, 114, "0.0186584476")
        );
        assert_eq!(record.decisions[1].reason, "its input has other consumers");
        assert!(record.nodes.is_empty());
        let text = record.to_string();
        assert!(
            text.contains("1 tensor(s) quantized, 1 candidate(s) left float"),
            "{text}"
        );
        assert!(
            text.contains(
                "tap   0 Conv:0:input0 /conv1/Conv -> uint8 scale 0.0186584476 zero point 114"
            ),
            "{text}"
        );
        assert!(
            text.contains("Relu:3 -> float: its input has other consumers"),
            "{text}"
        );
        assert!(record.to_json().contains("\"zero_point\": 114"));
    }

    #[test]
    fn the_record_reads_what_each_node_of_an_int8_section_got() {
        let ir = r#"module attributes {rocket.quantize_nodes = {"/a/Conv" = "float: outside the int8 sections (--place)", "/b/Conv" = "int8", "/b/Relu" = "int8: folded into its producer's quantization"}, rocket.quantize_decisions = []} {"#;
        let record = QuantizeRecord::scan(ir);
        assert_eq!(
            record.nodes,
            BTreeMap::from([
                (
                    "/a/Conv".to_string(),
                    "float: outside the int8 sections (--place)".to_string()
                ),
                ("/b/Conv".to_string(), "int8".to_string()),
                (
                    "/b/Relu".to_string(),
                    "int8: folded into its producer's quantization".to_string()
                ),
            ])
        );
    }
}
