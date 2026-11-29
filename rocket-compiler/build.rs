use std::{env, path::PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    let include_dir = manifest_dir.join("vendor/iree-headers");
    let header = include_dir.join("iree/compiler/embedding_api.h");

    println!("cargo:rerun-if-changed={}", header.display());

    // Dynamic loading (not link-time linking): libIREECompiler.so's path is only
    // known at runtime (this repo has multiple build dirs -- host, host-aarch64,
    // build -- with no single correct default), so bindgen emits a struct that
    // dlopens the library and resolves every symbol in its ::new() constructor
    // instead of generating `extern "C"` declarations for the linker to resolve.
    let bindings = bindgen::Builder::default()
        .header(header.to_str().unwrap())
        .clang_arg(format!("-I{}", include_dir.display()))
        .dynamic_library_name("IREECompilerApi")
        .dynamic_link_require_all(true)
        .allowlist_function("ireeCompiler.*")
        .allowlist_type("iree_compiler_.*")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("failed to generate IREE compiler embedding API bindings");
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("failed to write bindings.rs");

    // onnxruntime's C API, for `rocket-compiler calibrate` only. The library
    // exports one symbol, `OrtGetApiBase`, and everything else is a function
    // pointer in the `OrtApi` table it returns, so only types are bound here;
    // `calibrate/ort.rs` looks the symbol up with libloading at run time.
    let ort_dir = manifest_dir.join("vendor/onnxruntime");
    let ort_header = ort_dir.join("onnxruntime_c_api.h");
    println!("cargo:rerun-if-changed={}", ort_header.display());
    println!(
        "cargo:rerun-if-changed={}",
        ort_dir.join("onnxruntime_ep_c_api.h").display()
    );
    let ort = bindgen::Builder::default()
        .header(ort_header.to_str().unwrap())
        .clang_arg(format!("-I{}", ort_dir.display()))
        .allowlist_type("OrtApiBase")
        .allowlist_type("OrtApi")
        .allowlist_type("GraphOptimizationLevel")
        .allowlist_type("ONNXTensorElementDataType")
        .allowlist_type("OrtLoggingLevel")
        .allowlist_type("OrtAllocatorType")
        .allowlist_type("OrtMemType")
        .allowlist_var("ORT_API_VERSION")
        .layout_tests(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("failed to generate onnxruntime C API bindings");
    ort.write_to_file(out_path.join("ort_bindings.rs"))
        .expect("failed to write ort_bindings.rs");
}
