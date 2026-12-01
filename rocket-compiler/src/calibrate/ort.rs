//! onnxruntime through its C API, loaded at run time.
//!
//! The library exports one symbol, `OrtGetApiBase`; `GetApi(ORT_API_VERSION)`
//! returns the `OrtApi` function table for the vendored header's version
//! (`vendor/onnxruntime`, 1.23.2). The C API is backward compatible, so any
//! library at that version or later serves it, and an older one returns
//! null. Only `rocket-compiler calibrate` loads it.

use std::{
    env,
    ffi::{CStr, CString, c_char, c_void},
    path::{Path, PathBuf},
    ptr,
};

use crate::ort_bindings::{
    GraphOptimizationLevel_ORT_DISABLE_ALL, ORT_API_VERSION, OrtAllocatorType_OrtArenaAllocator,
    OrtApi, OrtApiBase, OrtLoggingLevel_ORT_LOGGING_LEVEL_WARNING, OrtMemType_OrtMemTypeDefault,
};

/// Opaque handle types; only pointers to them cross the API.
use crate::ort_bindings::{
    OrtEnv, OrtMemoryInfo, OrtSession, OrtSessionOptions, OrtStatus, OrtValue,
};

pub const ORT_HELP: &str = "Calibration (`rocket-compiler calibrate`, or `compile \
    --calibration-file`) runs the model with onnxruntime's shared library, version 1.23 or \
    later. Pass --onnxruntime-lib or set ORT_DYLIB_PATH to it. \
    `tools/quantize_prepare.py --print-onnxruntime-lib` prints the one in this Python's \
    onnxruntime wheel (<site-packages>/onnxruntime/capi/libonnxruntime.so.<version>), and the \
    rocket-compiler pip wheel's launcher sets ORT_DYLIB_PATH from it itself";

/// The library to load: the flag, then `$ORT_DYLIB_PATH`, then the dynamic
/// loader's own search (`None`).
pub fn library_path(explicit: Option<&Path>, from_env: Option<PathBuf>) -> Option<PathBuf> {
    explicit
        .map(Path::to_path_buf)
        .or_else(|| from_env.filter(|p| !p.as_os_str().is_empty()))
}

pub struct Ort {
    api: &'static OrtApi,
    version: String,
    env: *mut OrtEnv,
    // Last: the table and every handle point into the library.
    _library: libloading::Library,
}

pub struct Session<'o> {
    ort: &'o Ort,
    raw: *mut OrtSession,
    pub threads: usize,
}

/// Calls an `OrtApi` entry and turns a non-null status into an error.
macro_rules! ort_call {
    ($ort:expr, $name:ident ( $($arg:expr),* $(,)? )) => {{
        let f = $ort.api.$name.ok_or(concat!("onnxruntime has no ", stringify!($name)))?;
        let status = unsafe { f($($arg),*) };
        $ort.check(status, stringify!($name))
    }};
}

impl Ort {
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        let library = match path {
            Some(path) => unsafe { libloading::Library::new(path) }
                .map_err(|e| format!("cannot load {}: {e}\n{ORT_HELP}", path.display()))?,
            None => ["libonnxruntime.so", "libonnxruntime.so.1"]
                .iter()
                .find_map(|name| unsafe { libloading::Library::new(name) }.ok())
                .ok_or_else(|| {
                    format!(
                        "no --onnxruntime-lib, ORT_DYLIB_PATH is not set, and the dynamic \
                         loader finds no libonnxruntime.so\n{ORT_HELP}"
                    )
                })?,
        };
        let get_base: libloading::Symbol<unsafe extern "C" fn() -> *const OrtApiBase> =
            unsafe { library.get(b"OrtGetApiBase\0") }
                .map_err(|e| format!("not an onnxruntime library (no OrtGetApiBase): {e}"))?;
        let base = unsafe { get_base() };
        if base.is_null() {
            return Err("OrtGetApiBase returned null".to_string());
        }
        let base = unsafe { &*base };
        let version = base
            .GetVersionString
            .map(|f| {
                unsafe { CStr::from_ptr(f()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .unwrap_or_default();
        let get_api = base.GetApi.ok_or("OrtApiBase has no GetApi")?;
        let api = unsafe { get_api(ORT_API_VERSION) };
        if api.is_null() {
            return Err(format!(
                "onnxruntime {version} does not serve C API version {ORT_API_VERSION}; \
                 calibrate needs onnxruntime 1.23 or later"
            ));
        }
        let mut ort = Ort {
            api: unsafe { &*api },
            version,
            env: ptr::null_mut(),
            _library: library,
        };
        let name = CString::new("rocket-compiler-calibrate").unwrap();
        let mut env = ptr::null_mut();
        ort_call!(
            ort,
            CreateEnv(
                OrtLoggingLevel_ORT_LOGGING_LEVEL_WARNING,
                name.as_ptr(),
                &mut env
            )
        )?;
        ort.env = env;
        Ok(ort)
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    fn check(&self, status: *mut OrtStatus, what: &str) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let message = self
            .api
            .GetErrorMessage
            .map(|f| {
                unsafe { CStr::from_ptr(f(status)) }
                    .to_string_lossy()
                    .into_owned()
            })
            .unwrap_or_default();
        if let Some(release) = self.api.ReleaseStatus {
            unsafe { release(status) };
        }
        Err(format!("onnxruntime {what}: {message}"))
    }

    /// A session the way ORT's own calibrator creates one
    /// (`CalibraterBase.create_inference_session`): the CPU execution
    /// provider, `ORT_DISABLE_ALL`. `threads` is the intra-op thread count, 0
    /// for ORT's default. `external_data_dir` is where initializers stored
    /// outside the model are found, since the model comes from memory.
    pub fn session(
        &self,
        model: &[u8],
        threads: usize,
        external_data_dir: Option<&Path>,
    ) -> Result<Session<'_>, String> {
        let mut options: *mut OrtSessionOptions = ptr::null_mut();
        ort_call!(self, CreateSessionOptions(&mut options))?;
        let guard = OptionsGuard(self, options);
        ort_call!(
            self,
            SetSessionGraphOptimizationLevel(options, GraphOptimizationLevel_ORT_DISABLE_ALL)
        )?;
        let count = i32::try_from(threads).map_err(|_| "thread count")?;
        ort_call!(self, SetIntraOpNumThreads(options, count))?;
        let folder;
        if let Some(dir) = external_data_dir {
            let key = CString::new("session.model_external_initializers_file_folder_path").unwrap();
            folder = CString::new(dir.to_string_lossy().as_bytes())
                .map_err(|_| "model directory contains NUL")?;
            ort_call!(
                self,
                AddSessionConfigEntry(options, key.as_ptr(), folder.as_ptr())
            )?;
        }
        let mut raw: *mut OrtSession = ptr::null_mut();
        ort_call!(
            self,
            CreateSessionFromArray(
                self.env,
                model.as_ptr().cast::<c_void>(),
                model.len(),
                options,
                &mut raw,
            )
        )?;
        drop(guard);
        Ok(Session {
            ort: self,
            raw,
            threads,
        })
    }
}

struct OptionsGuard<'o>(&'o Ort, *mut OrtSessionOptions);

impl Drop for OptionsGuard<'_> {
    fn drop(&mut self) {
        if let Some(release) = self.0.api.ReleaseSessionOptions {
            unsafe { release(self.1) };
        }
    }
}

impl Drop for Ort {
    fn drop(&mut self) {
        if !self.env.is_null()
            && let Some(release) = self.api.ReleaseEnv
        {
            unsafe { release(self.env) };
        }
    }
}

/// An input tensor: element type (ONNX `TensorProto.DataType`, which ORT's
/// `ONNXTensorElementDataType` numbers the same way), shape and bytes.
pub struct Input<'d> {
    pub name: &'d str,
    pub elem_type: i32,
    pub shape: &'d [i64],
    pub data: &'d [u8],
}

struct Values<'o>(&'o Ort, Vec<*mut OrtValue>);

impl Drop for Values<'_> {
    fn drop(&mut self) {
        if let Some(release) = self.0.api.ReleaseValue {
            for &v in &self.1 {
                if !v.is_null() {
                    unsafe { release(v) };
                }
            }
        }
    }
}

impl Session<'_> {
    /// Runs the session on `inputs` (every graph input, by name) and returns
    /// each of `outputs` as f32 values. The outputs must be float tensors.
    pub fn run_f32(
        &self,
        inputs: &[Input<'_>],
        outputs: &[CString],
    ) -> Result<Vec<Vec<f32>>, String> {
        let ort = self.ort;
        let mut memory: *mut OrtMemoryInfo = ptr::null_mut();
        ort_call!(
            ort,
            CreateCpuMemoryInfo(
                OrtAllocatorType_OrtArenaAllocator,
                OrtMemType_OrtMemTypeDefault,
                &mut memory
            )
        )?;
        struct MemoryGuard<'o>(&'o Ort, *mut OrtMemoryInfo);
        impl Drop for MemoryGuard<'_> {
            fn drop(&mut self) {
                if let Some(release) = self.0.api.ReleaseMemoryInfo {
                    unsafe { release(self.1) };
                }
            }
        }
        let _memory = MemoryGuard(ort, memory);
        let mut values = Values(ort, Vec::with_capacity(inputs.len()));
        let mut names = Vec::with_capacity(inputs.len());
        for input in inputs {
            let mut value: *mut OrtValue = ptr::null_mut();
            ort_call!(
                ort,
                CreateTensorWithDataAsOrtValue(
                    memory,
                    // ORT only reads an input tensor.
                    input.data.as_ptr().cast_mut().cast::<c_void>(),
                    input.data.len(),
                    input.shape.as_ptr(),
                    input.shape.len(),
                    input.elem_type as _,
                    &mut value,
                )
            )?;
            values.1.push(value);
            names.push(CString::new(input.name).map_err(|_| "input name contains NUL")?);
        }
        let input_names: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        let output_names: Vec<*const c_char> = outputs.iter().map(|n| n.as_ptr()).collect();
        let mut results = Values(ort, vec![ptr::null_mut(); outputs.len()]);
        ort_call!(
            ort,
            Run(
                self.raw,
                ptr::null(),
                input_names.as_ptr(),
                values.1.as_ptr().cast(),
                values.1.len(),
                output_names.as_ptr(),
                output_names.len(),
                results.1.as_mut_ptr(),
            )
        )?;
        let mut out = Vec::with_capacity(outputs.len());
        for (&value, name) in results.1.iter().zip(outputs) {
            let mut info = ptr::null_mut();
            ort_call!(ort, GetTensorTypeAndShape(value, &mut info))?;
            let mut elem_type = 0;
            let mut count = 0usize;
            let typed = ort_call!(ort, GetTensorElementType(info, &mut elem_type))
                .and_then(|()| ort_call!(ort, GetTensorShapeElementCount(info, &mut count)));
            if let Some(release) = ort.api.ReleaseTensorTypeAndShapeInfo {
                unsafe { release(info) };
            }
            typed?;
            if elem_type as i32 != super::onnx::FLOAT {
                return Err(format!(
                    "output {} is element type {elem_type}, not float",
                    name.to_string_lossy()
                ));
            }
            let mut data: *mut c_void = ptr::null_mut();
            ort_call!(ort, GetTensorMutableData(value, &mut data))?;
            let slice = unsafe { std::slice::from_raw_parts(data.cast::<f32>(), count) };
            out.push(slice.to_vec());
        }
        Ok(out)
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if let Some(release) = self.ort.api.ReleaseSession {
            unsafe { release(self.raw) };
        }
    }
}

/// The library path from the flag or the environment.
pub fn resolve(explicit: Option<&Path>) -> Option<PathBuf> {
    library_path(explicit, env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_beats_the_environment_and_neither_means_the_loader() {
        let flag = Path::new("/opt/ort/libonnxruntime.so.1.28.0");
        assert_eq!(
            library_path(Some(flag), Some(PathBuf::from("/env/libonnxruntime.so"))),
            Some(flag.to_path_buf())
        );
        assert_eq!(
            library_path(None, Some(PathBuf::from("/env/libonnxruntime.so"))),
            Some(PathBuf::from("/env/libonnxruntime.so"))
        );
        assert_eq!(library_path(None, Some(PathBuf::new())), None);
        assert_eq!(library_path(None, None), None);
    }

    #[test]
    fn a_missing_library_names_the_pip_wheels_copy() {
        let err = Ort::load(Some(Path::new("/nonexistent/libonnxruntime.so")))
            .err()
            .unwrap();
        assert!(err.contains("onnxruntime/capi/libonnxruntime.so"), "{err}");
    }
}
