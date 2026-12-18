//! `rocket_compiler._compiler`: the compiler half of the `rocket` command.
//!
//! The Python package parses the command line (`rocket_compiler/options.py`),
//! imports the ONNX model, then calls [`compile`](_compiler::compile),
//! [`audit`](_compiler::audit) or [`calibrate`](_compiler::calibrate) with a
//! dict of options keyed by the fields of the matching
//! `rocket_compiler::options` struct. The keys are checked against the
//! struct's `FIELDS` first, both ways, so an option the two sides spell
//! differently is an error rather than a default.
//!
//! The compiler library underneath (`libIREECompiler.so`) can be loaded once
//! per process, so a second compile in the same interpreter is an error (see
//! `rocket_compiler::compiler::Library`); the `rocket` command never makes
//! one.

use std::io::Write;

use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::*,
    types::PyDict,
};
use rocket_compiler::{AuditArgs, CalibrateArgs, CommonArgs, CompileArgs, QuantizeArgs};

pyo3::create_exception!(
    _compiler,
    CompileError,
    PyRuntimeError,
    "A compile, audit or calibration that failed; the message says why."
);

/// Refuses `options` unless its keys are exactly `fields`.
fn check_keys(options: &Bound<'_, PyDict>, fields: &[&str], what: &str) -> PyResult<()> {
    let mut given = Vec::new();
    for key in options.keys() {
        given.push(key.extract::<String>()?);
    }
    let unknown: Vec<&str> = given
        .iter()
        .map(String::as_str)
        .filter(|key| !fields.contains(key))
        .collect();
    let missing: Vec<&str> = fields
        .iter()
        .copied()
        .filter(|field| !given.iter().any(|key| key == field))
        .collect();
    if unknown.is_empty() && missing.is_empty() {
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "{what} options: unknown {unknown:?}, missing {missing:?}"
    )))
}

fn nested<'py>(options: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyDict>> {
    Ok(options
        .get_item(key)?
        .ok_or_else(|| PyTypeError::new_err(format!("no {key:?} options")))?
        .cast_into::<PyDict>()?)
}

fn check_common(common: &Bound<'_, PyDict>) -> PyResult<()> {
    check_keys(common, CommonArgs::FIELDS, "common")?;
    check_keys(
        &nested(common, "quantize")?,
        QuantizeArgs::FIELDS,
        "quantize",
    )
}

/// Runs `body` with the GIL released, then turns its error into
/// [`CompileError`].
fn run<T: Send>(
    py: Python<'_>,
    args: T,
    body: impl FnOnce(&T) -> Result<(), String> + Send,
) -> PyResult<()> {
    let result = py.detach(move || body(&args));
    // Rust buffers stdout apart from Python's, and nothing flushes it at
    // interpreter exit.
    let _ = std::io::stdout().flush();
    result.map_err(CompileError::new_err)
}

#[pymodule]
mod _compiler {
    use super::*;

    #[pymodule_export]
    use super::CompileError;

    /// Name the directory holding `lib/libIREECompiler.so`,
    /// `share/rocket/<spec>` and `bin/iree-lld`. Returns False if one was
    /// already named.
    #[pyfunction]
    fn set_package_dir(dir: std::path::PathBuf) -> bool {
        rocket_compiler::set_package_dir(dir)
    }

    /// Compile `options["common"]["input"]` to `options["output"]`.
    /// `options` holds every field of `CompileArgs`, with `common` and
    /// `common["quantize"]` as dicts of theirs.
    #[pyfunction]
    fn compile(py: Python<'_>, options: &Bound<'_, PyDict>) -> PyResult<()> {
        check_keys(options, CompileArgs::FIELDS, "compile")?;
        check_common(&nested(options, "common")?)?;
        let args: CompileArgs = options.extract()?;
        run(py, args, rocket_compiler::compile)
    }

    /// Print where each convolution and matmul runs, and why, compiling as
    /// `compile` would without writing a .vmfb. `options` holds every field
    /// of `AuditArgs`.
    ///
    /// With `nodes`, the node table is not printed: `nodes` is called with
    /// it as a JSON string (`nodes` and `unattributed_dispatches`, as in
    /// `--report-json`) where it would have been, to show it itself. An
    /// exception it raises ends the audit.
    #[pyfunction]
    #[pyo3(signature = (options, nodes=None))]
    fn audit(
        py: Python<'_>,
        options: &Bound<'_, PyDict>,
        nodes: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        check_keys(options, AuditArgs::FIELDS, "audit")?;
        check_common(&nested(options, "common")?)?;
        let args: AuditArgs = options.extract()?;
        let Some(nodes) = nodes else {
            return run(py, args, rocket_compiler::audit);
        };
        run(py, args, move |args| {
            rocket_compiler::audit_with_nodes(args, &mut |json| {
                Python::attach(|py| {
                    nodes
                        .call1(py, (json,))
                        .map(drop)
                        .map_err(|err| format!("showing the node table: {err}"))
                })
            })
        })
    }

    /// Calibrate a float import for int8, writing a ranges.json. `options`
    /// holds every field of `CalibrateArgs`.
    #[pyfunction]
    fn calibrate(py: Python<'_>, options: &Bound<'_, PyDict>) -> PyResult<()> {
        check_keys(options, CalibrateArgs::FIELDS, "calibrate")?;
        let args: CalibrateArgs = options.extract()?;
        run(py, args, rocket_compiler::calibrate)
    }

    /// The fields each options dict must hold, by struct: `compile`,
    /// `audit`, `common`, `quantize` and `calibrate`. For tests of the front
    /// end.
    #[pyfunction]
    fn fields() -> std::collections::BTreeMap<&'static str, Vec<&'static str>> {
        [
            ("compile", CompileArgs::FIELDS),
            ("audit", AuditArgs::FIELDS),
            ("common", CommonArgs::FIELDS),
            ("quantize", QuantizeArgs::FIELDS),
            ("calibrate", CalibrateArgs::FIELDS),
        ]
        .into_iter()
        .map(|(name, fields)| (name, fields.to_vec()))
        .collect()
    }
}
