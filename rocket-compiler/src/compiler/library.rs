use std::{
    error::Error,
    ffi::{CString, OsStr},
    os::raw::c_char,
    sync::atomic::{AtomicBool, Ordering},
};

use crate::{bindings::IREECompilerApi, compiler::mlir::MlirApi};

/// A loaded `libIREECompiler.so`. Global compiler state (`ireeCompilerGlobalInitialize`
/// / `ireeCompilerGlobalShutdown`) is tied to this value's lifetime -- one `Library`
/// is allowed per process, ever: `GlobalShutdown` cannot be undone and
/// `SetupGlobalCL` runs once, so [`Library::load`] refuses a second load
/// even after the first was dropped. The binary runs one command per
/// process anyway; the Python extension can be called twice, and the second
/// call gets this error rather than a compiler shut down under it.
pub struct Library {
    pub(crate) api: IREECompilerApi,
    /// The MLIR C API entry points the embedding header does not declare; see
    /// `compiler/mlir.rs`.
    pub(crate) mlir: MlirApi,
}

impl Library {
    /// Loads `libIREECompiler.so` from `path` and initializes the compiler.
    ///
    /// # Safety
    /// The loaded library must actually be a build of IREE's compiler
    /// embedding API matching the vendored header this crate binds against.
    /// Loading an unrelated or ABI-incompatible library is undefined behavior.
    pub unsafe fn load(path: impl AsRef<OsStr>) -> Result<Self, Box<dyn Error>> {
        static LOADED: AtomicBool = AtomicBool::new(false);
        if LOADED.swap(true, Ordering::SeqCst) {
            return Err(
                "the IREE compiler can be loaded once per process, and this process \
                        already compiled: run each compile, audit or calibrate in its own \
                        process"
                    .into(),
            );
        }
        let path = path.as_ref();
        let api = unsafe { IREECompilerApi::new(path)? };
        let mlir = unsafe { MlirApi::load(path)? };
        unsafe { api.ireeCompilerGlobalInitialize() };
        Ok(Library { api, mlir })
    }

    /// `ireeCompilerGetRevision()`: the IREE source revision the library was
    /// built from, or an empty string for a build that was not given one
    /// (every local and nightly build of this repository's, as of 3.14).
    pub fn revision(&self) -> String {
        let ptr = unsafe { self.api.ireeCompilerGetRevision() };
        if ptr.is_null() {
            return String::new();
        }
        unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// `ireeCompilerGetAPIVersion()`: `(major << 16) | minor`.
    pub fn api_version(&self) -> i32 {
        unsafe { self.api.ireeCompilerGetAPIVersion() }
    }

    /// Parses `flags` (each entry a single CLI argument, no program name)
    /// as IREE's global command-line options -- the same mechanism
    /// `iree-compile` itself uses for everything except the input/output
    /// file arguments. Must be called at most once per process, before any
    /// [`crate::compiler::Session`] is created.
    pub fn setup_global_cl(&self, flags: &[String]) {
        let banner = CString::new("rocket-compiler").unwrap();
        let program_name = CString::new("rocket-compiler").unwrap();
        let cstrings: Vec<CString> = flags
            .iter()
            .map(|flag| CString::new(flag.as_str()).expect("flag must not contain NUL"))
            .collect();
        let mut argv: Vec<*const c_char> = std::iter::once(program_name.as_ptr())
            .chain(cstrings.iter().map(|c| c.as_ptr()))
            .collect();
        unsafe {
            self.api.ireeCompilerSetupGlobalCL(
                argv.len() as i32,
                argv.as_mut_ptr(),
                banner.as_ptr(),
                /*installSignalHandlers=*/ true,
            )
        };
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // Must run before `self.api`'s internal libloading::Library is
        // dropped (which dlcloses the .so) -- custom Drop::drop runs before
        // a struct's ordinary field drops, so this ordering is automatic.
        unsafe { self.api.ireeCompilerGlobalShutdown() };
    }
}
