//! Finds the installed IreeRocketRuntime package and links its shared library.
//!
//! The bindings themselves are checked in (`src/bindings/<arch>.rs`, one per
//! target the runtime is built for: aarch64 for the board, x86_64 for a host
//! build that runs CPU-only): this repository
//! owns `rocket/runtime.h`, and the IREE runtime API under it is pinned by the
//! library's SONAME (`libiree_rocket_runtime.so.<IREE major><minor>`), so one
//! crate version describes exactly one runtime. The build script checks the
//! package it finds is that runtime rather than trusting it.
//!
//! The package is found, in order, at:
//!
//! 1. `ROCKET_RUNTIME_DIR` -- the prefix of an unpacked package (the directory
//!    holding `include/` and `lib/`). The simplest choice when
//!    cross-compiling: no pkg-config configuration needed.
//! 2. pkg-config's `iree-rocket-runtime`. When cross-compiling, the
//!    `pkg-config` crate needs `PKG_CONFIG_ALLOW_CROSS=1` (or a
//!    target-specific `PKG_CONFIG_PATH_<target>`).
//!
//! On docs.rs (`DOCS_RS`) nothing is found or linked: documentation needs only
//! the checked-in bindings.
//!
//! With the `regenerate-bindings` feature, bindgen regenerates the bindings
//! from the package's own headers, the crate compiles against those instead,
//! and `ROCKET_RUNTIME_BINDINGS_OUT=<path>` also writes them there. That is
//! how `src/bindings/*.rs` are refreshed after an IREE bump, and how CI checks they
//! have not drifted (iree-build.yml, "Link-test the runtime package"): the
//! headers are the same for every target, so one package regenerates both,
//! with `--target` choosing the layouts.

use std::{
    env, fs,
    path::{Path, PathBuf},
};

/// The IREE `<major><minor>` the checked-in bindings were generated from: the
/// SONAME suffix of the library they describe.
const IREE_SOVERSION: &str = "314";

/// `ROCKET_RUNTIME_API_VERSION` in the `rocket/runtime.h` they were generated
/// from.
const ROCKET_RUNTIME_API_VERSION: u32 = 1;

/// The allocator the library was built with: its .pc file's
/// `-DIREE_ALLOCATOR_SYSTEM_CTL=`, which `iree_allocator_system()` in
/// `src/lib.rs` names.
const ALLOCATOR_SYSTEM_CTL: &str = "iree_allocator_libc_ctl";

struct Package {
    include_dirs: Vec<PathBuf>,
    lib_dir: PathBuf,
    /// `NAME=VALUE` compile definitions the headers need from their consumer.
    defines: Vec<(String, Option<String>)>,
}

fn main() {
    println!("cargo:rerun-if-env-changed=ROCKET_RUNTIME_DIR");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        return;
    }

    let package = match env::var_os("ROCKET_RUNTIME_DIR") {
        Some(dir) => from_prefix(Path::new(&dir)),
        None => from_pkg_config(),
    };
    check_matches_bindings(&package);

    // Dynamic only. The package's static archive carries the Rocket driver's
    // own copy of the Rust standard library, which would collide with this
    // program's; the .so hides it behind its version script.
    println!(
        "cargo:rustc-link-search=native={}",
        package.lib_dir.display()
    );
    println!("cargo:rustc-link-lib=dylib=iree_rocket_runtime");
    // Read by dependents' build scripts as DEP_IREE_ROCKET_RUNTIME_LIBDIR, so
    // their tests and examples can find the .so without LD_LIBRARY_PATH.
    println!("cargo:libdir={}", package.lib_dir.display());

    #[cfg(feature = "regenerate-bindings")]
    regenerate(&package);
}

/// Refuses a package the checked-in bindings do not describe: another IREE
/// (a different SONAME), another `rocket/runtime.h` API version, or another
/// system allocator.
fn check_matches_bindings(package: &Package) {
    let soname = package
        .lib_dir
        .join(format!("libiree_rocket_runtime.so.{IREE_SOVERSION}"));
    assert!(
        soname.exists(),
        "{} has no {}: this rocket-runtime-sys's bindings describe the runtime \
         built on IREE {IREE_SOVERSION}. Use the rocket-runtime-sys release that \
         matches the installed runtime.",
        package.lib_dir.display(),
        soname.file_name().unwrap().to_string_lossy()
    );
    for dir in &package.include_dirs {
        let header = dir.join("rocket/runtime.h");
        let Ok(text) = fs::read_to_string(&header) else {
            continue;
        };
        println!("cargo:rerun-if-changed={}", header.display());
        let api = text.lines().find_map(|line| {
            line.trim()
                .strip_prefix("#define ROCKET_RUNTIME_API_VERSION")
                .and_then(|value| value.trim().parse::<u32>().ok())
        });
        assert_eq!(
            api,
            Some(ROCKET_RUNTIME_API_VERSION),
            "{} declares ROCKET_RUNTIME_API_VERSION {api:?}; these bindings \
             describe version {ROCKET_RUNTIME_API_VERSION}",
            header.display()
        );
    }
    let ctl = package
        .defines
        .iter()
        .find(|(name, _)| name == "IREE_ALLOCATOR_SYSTEM_CTL")
        .and_then(|(_, value)| value.as_deref());
    assert_eq!(
        ctl,
        Some(ALLOCATOR_SYSTEM_CTL),
        "the package's IREE_ALLOCATOR_SYSTEM_CTL is {ctl:?}; these bindings \
         call {ALLOCATOR_SYSTEM_CTL}"
    );
}

#[cfg(feature = "regenerate-bindings")]
fn regenerate(package: &Package) {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=ROCKET_RUNTIME_BINDINGS_OUT");
    // The target decides layouts (`pthread_mutex_t` is 48 bytes on aarch64,
    // 40 on x86_64) and `va_list`, so each target gets its own file.
    let target = env::var("TARGET").unwrap();
    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .raw_line("// Generated by rocket-runtime-sys's build script (feature")
        .raw_line("// `regenerate-bindings`) from the IreeRocketRuntime package's headers,")
        .raw_line(format!("// for {target}. Do not edit: see build.rs."))
        .allowlist_function("(iree|rocket_runtime)_.*")
        .allowlist_type("(iree|rocket_runtime)_.*")
        .allowlist_var("(IREE|ROCKET_RUNTIME)_.*")
        .derive_default(true)
        // Formatted by the pinned prettyplease, never by whatever rustfmt is
        // on PATH: bindgen's default leaves the output unformatted when
        // there is none, and CI's minimal toolchain has none.
        .formatter(bindgen::Formatter::Prettyplease)
        .generate_comments(false)
        .layout_tests(false);
    for dir in &package.include_dirs {
        builder = builder.clang_arg(format!("-I{}", dir.display()));
    }
    for (name, value) in &package.defines {
        builder = builder.clang_arg(match value {
            Some(value) => format!("-D{name}={value}"),
            None => format!("-D{name}"),
        });
    }
    let bindings = builder
        .generate()
        .expect("generating bindings from rocket/runtime.h");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("bindings.rs");
    bindings.write_to_file(&out).expect("writing bindings.rs");
    if let Some(copy) = env::var_os("ROCKET_RUNTIME_BINDINGS_OUT") {
        fs::copy(&out, &copy).expect("writing ROCKET_RUNTIME_BINDINGS_OUT");
    }
}

/// An unpacked package: `include/iree-rocket-runtime/` and `lib/` under one
/// prefix. The compile definitions come from the package's own .pc file, read
/// directly so no pkg-config binary or configuration is needed.
fn from_prefix(prefix: &Path) -> Package {
    let include = prefix.join("include/iree-rocket-runtime");
    let lib_dir = prefix.join("lib");
    let pc = lib_dir.join("pkgconfig/iree-rocket-runtime.pc");
    assert!(
        include.join("rocket/runtime.h").is_file(),
        "ROCKET_RUNTIME_DIR={} has no include/iree-rocket-runtime/rocket/runtime.h; \
         point it at an unpacked IreeRocketRuntime package (the directory holding \
         include/ and lib/)",
        prefix.display()
    );
    println!("cargo:rerun-if-changed={}", pc.display());
    let pc_text =
        fs::read_to_string(&pc).unwrap_or_else(|e| panic!("reading {}: {e}", pc.display()));
    let cflags = pc_text
        .lines()
        .find_map(|line| line.strip_prefix("Cflags:"))
        .unwrap_or("");
    Package {
        include_dirs: vec![include],
        lib_dir,
        defines: cflags
            .split_whitespace()
            .filter_map(|flag| flag.strip_prefix("-D"))
            .map(split_define)
            .collect(),
    }
}

fn from_pkg_config() -> Package {
    let library = pkg_config::Config::new()
        // Link directives are emitted above, dynamic only; this is only asked
        // for paths and definitions.
        .cargo_metadata(false)
        .probe("iree-rocket-runtime")
        .unwrap_or_else(|e| {
            panic!(
                "the IreeRocketRuntime package was not found. Set ROCKET_RUNTIME_DIR \
                 to an unpacked package, or put its lib/pkgconfig on PKG_CONFIG_PATH \
                 (with PKG_CONFIG_ALLOW_CROSS=1 when cross-compiling).\n{e}"
            )
        });
    // pkg-config drops `-L` for a system directory, which is where the
    // Debian package installs the library (/usr/lib/<triplet>); the .pc's
    // own `libdir` still names it.
    let lib_dir = library.link_paths.into_iter().next().unwrap_or_else(|| {
        PathBuf::from(
            pkg_config::get_variable("iree-rocket-runtime", "libdir")
                .expect("iree-rocket-runtime.pc names no library directory"),
        )
    });
    Package {
        include_dirs: library.include_paths,
        lib_dir,
        defines: library.defines.into_iter().collect(),
    }
}

fn split_define(define: &str) -> (String, Option<String>) {
    match define.split_once('=') {
        Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
        None => (define.to_owned(), None),
    }
}
