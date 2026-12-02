mod audit;
mod bindings;
mod calibrate;
mod cli;
mod compiler;
mod cpu_target;
mod decisions;
mod devices;
mod identity;
mod layout;
mod numerics;
mod ort_bindings;
mod placement;
mod precision;
mod quantize;
mod report;
mod sections;
mod shapeset;
mod spec;

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;

use compiler::{Invocation, Library, Output, Pipeline, Session, Source};

fn main() -> ExitCode {
    let cli = cli::Cli::parse();
    let result = match &cli.command {
        cli::Command::Compile(args) => run_compile(args),
        cli::Command::Audit(args) => run_audit(args),
        cli::Command::Calibrate(args) => calibrate::run(args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Where the unpacked nightly tarball keeps things, relative to the
/// directory holding `bin/rocket-compiler`. The `iree-compile-x86_64` tarball
/// is laid out this way (see `.github/workflows/iree-build.yml`): an unpacked
/// copy compiles with no `--iree-compiler-lib`, no `IREE_COMPILER_LIB` and no
/// `--transform-spec`.
const PACKAGED_LIB: &str = "../lib/libIREECompiler.so";
const PACKAGED_SPEC: &str = "../share/rocket/rocket_conv2d_transform_spec.mlir";

const LIB_NAME: &str = "libIREECompiler.so";
const SPEC_NAME: &str = "rocket_conv2d_transform_spec.mlir";

/// Absolute install directories baked in at build time, for a distribution
/// package whose files do not sit in the tarball's `bin/ lib/ share/` shape
/// (debian/rules sets both: the private library under
/// `/usr/lib/<triplet>/rocket-compiler`, the spec under
/// `/usr/share/rocket-compiler`). Unset for every other build.
///
/// Never in a test binary: the package build runs the tests with these set,
/// and on a machine that already has the package installed they would
/// otherwise read the installed spec instead of the checked-in one.
#[cfg(not(test))]
const INSTALLED_LIB_DIR: Option<&str> = option_env!("ROCKET_COMPILER_LIBDIR");
#[cfg(not(test))]
const INSTALLED_SPEC_DIR: Option<&str> = option_env!("ROCKET_COMPILER_DATADIR");
#[cfg(test)]
const INSTALLED_LIB_DIR: Option<&str> = None;
#[cfg(test)]
const INSTALLED_SPEC_DIR: Option<&str> = None;

/// The spec in the source checkout this binary was built from. Right for
/// `cargo run`; meaningless on any machine but the one that built it.
fn source_tree_transform_spec_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir")
}

/// `relative` resolved against the running executable's directory, if that
/// file exists. `current_exe` is `/proc/self/exe` on Linux, so a symlink to
/// the binary (say from `~/.local/bin`) still resolves inside the package.
fn beside_executable(relative: &str) -> Option<PathBuf> {
    let exe = env::current_exe().ok()?;
    packaged_path(&exe, relative).filter(|path| path.is_file())
}

fn packaged_path(exe: &Path, relative: &str) -> Option<PathBuf> {
    Some(exe.parent()?.join(relative))
}

/// `name` inside a build-time install directory, if one was configured and
/// the file is there. A package that lost its library falls through to the
/// tarball lookup and then to the "nothing to load" error, rather than
/// failing on a path the user never chose.
fn installed(dir: Option<&str>, name: &str) -> Option<PathBuf> {
    Some(Path::new(dir?).join(name)).filter(|path| path.is_file())
}

/// Where this binary's own copy of the library lives, if it has one: the
/// distribution install first (so a stray `/usr/lib/libIREECompiler.so`
/// beside `/usr/bin` can never shadow the package's), then the tarball.
fn installed_lib_path() -> Option<PathBuf> {
    installed(INSTALLED_LIB_DIR, LIB_NAME).or_else(|| beside_executable(PACKAGED_LIB))
}

fn resolve_lib_path(explicit: Option<&Path>) -> Result<PathBuf, Box<dyn Error>> {
    pick_lib_path(
        explicit,
        env::var_os("IREE_COMPILER_LIB").map(PathBuf::from),
        installed_lib_path(),
    )
}

/// Flag, then environment, then the installed copy -- an explicit choice
/// always beats the one the binary happens to ship with.
fn pick_lib_path(
    explicit: Option<&Path>,
    from_env: Option<PathBuf>,
    installed: Option<PathBuf>,
) -> Result<PathBuf, Box<dyn Error>> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = from_env.filter(|path| !path.as_os_str().is_empty()) {
        return Ok(path);
    }
    if let Some(path) = installed {
        return Ok(path);
    }
    let system = INSTALLED_LIB_DIR
        .map(|dir| format!("{}, nor ", Path::new(dir).join(LIB_NAME).display()))
        .unwrap_or_default();
    Err(format!(
        "no --iree-compiler-lib given, IREE_COMPILER_LIB is not set, and there is \
         no {system}{PACKAGED_LIB} beside this executable"
    )
    .into())
}

/// The installed spec (distribution package, then unpacked tarball), else the
/// source checkout's. `--no-offload`, `--elementwise` and `--batch-matmul`
/// all derive their specs from this one.
fn default_transform_spec_path() -> PathBuf {
    installed(INSTALLED_SPEC_DIR, SPEC_NAME)
        .or_else(|| beside_executable(PACKAGED_SPEC))
        .unwrap_or_else(source_tree_transform_spec_path)
}

fn transform_spec_path(common: &cli::CommonArgs) -> PathBuf {
    common
        .transform_spec
        .clone()
        .unwrap_or_else(default_transform_spec_path)
}

/// The transform spec an invocation will actually be given, plus ownership of
/// it when `--no-offload` had to derive one.
struct SpecFile {
    path: PathBuf,
    temporary: bool,
}

impl SpecFile {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SpecFile {
    fn drop(&mut self) {
        if self.temporary {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Resolves the spec to compile with, deriving the no-offload variant when
/// asked. The derived spec goes to a file because IREE takes it by filename
/// (`--iree-preprocessing-transform-spec-filename`); it is removed when the
/// returned handle drops.
fn resolve_transform_spec(
    common: &cli::CommonArgs,
    no_npu_marker: bool,
) -> Result<SpecFile, Box<dyn Error>> {
    let source = transform_spec_path(common);
    let renames = device_renames(common);
    // `--cpu` is a module attribute (`sections::mark_no_npu`), which needs a
    // plugin that reads it (2026-11-28, PR #151). An older library would
    // simply claim everything, so it is refused here, before any compiling.
    if common.no_offload && !no_npu_marker {
        return Err(
            "--cpu / --no-offload needs a libIREECompiler.so whose Rocket plugin reads \
                    rocket.no_npu (built from 2026-11-28, PR #151, or later); this one does \
                    not, and would offload. Use a newer library, or a rocket-compiler from \
                    before 2026-11-29, which rewrote the spec instead."
                .into(),
        );
    }
    if !common.elementwise && !common.batch_matmul && renames.is_empty() {
        return Ok(SpecFile {
            path: source,
            temporary: false,
        });
    }

    let mut text = fs::read_to_string(&source)
        .map_err(|err| format!("failed to read transform spec {}: {err}", source.display()))?;

    // `--cpu --elementwise` is a true baseline for `--elementwise`: the
    // enabled matchers read placement like every other one
    // (`spec::matchers_without_placement_check`), so `rocket.no_npu` defeats
    // them too.
    if common.elementwise {
        let enabled = spec::enable_elementwise(&text)?;
        eprintln!(
            "--elementwise: {} matcher entries enabled in {}",
            enabled.enabled,
            source.display()
        );
        text = enabled.text;
    }

    // The same for `--batch-matmul`: the baseline arm runs the identical
    // pipeline, pass included, and its matchers decline.
    if common.batch_matmul {
        let enabled = spec::enable_batch_matmul(&text)?;
        eprintln!(
            "--batch-matmul: rocket-unbatch-matmul spliced in ({} line(s)) in {}",
            enabled.enabled,
            source.display()
        );
        text = enabled.text;
    }

    // After the matcher edits, so the names every later message and the
    // compiled module use are the renamed ones.
    // `check_spec_device_names` runs on the file this writes, so a rename
    // that missed would be caught there rather than crashing the compiler on
    // a dangling attribute reference.
    for (from, to) in &renames {
        let renamed = spec::rename_device(&text, from, to)?;
        eprintln!(
            "--*-device-name: @{from} -> @{to}, {} reference(s) in {}",
            renamed.renamed,
            source.display()
        );
        text = renamed.text;
    }

    let suffix = if !renames.is_empty() {
        "renamed"
    } else if common.batch_matmul {
        "batch-matmul"
    } else {
        "elementwise"
    };

    let path = env::temp_dir().join(format!(
        "rocket-compiler-{suffix}-{}.mlir",
        std::process::id()
    ));
    fs::write(&path, &text).map_err(|err| format!("failed to write {}: {err}", path.display()))?;

    Ok(SpecFile {
        path,
        temporary: true,
    })
}

/// Says out loud that this is a CPU-only build and which spec it compiles
/// with, since a baseline that silently stopped being one is the failure
/// this mode exists to prevent (ISSUES.md M4). The spec path is load-bearing:
/// the nightly's and the Debian package's smoke tests check that a packaged
/// `rocket-compiler --no-offload` found its own packaged spec by grepping for
/// it here (`neutralize` used to print it).
fn announce_no_npu(
    common: &cli::CommonArgs,
    lib_identity: &identity::LibraryIdentity,
    transform_spec: &Path,
) {
    if common.no_offload && lib_identity.no_npu_marker {
        eprintln!(
            "--cpu: the NPU is not in the device set: compiling with {} as it is, and the \
             module carries rocket.no_npu, so every matcher declines and the offload-only \
             rewrites stand down",
            transform_spec.display()
        );
    }
}

/// `--cpu` (through `rocket.no_npu`) and `--place` keep ops off the NPU only
/// through matchers that read placement, and a spec given with
/// `--transform-spec` may have one that does not.
///
/// For `--cpu` that is an error before compiling: a "CPU-only" module that
/// quietly offloads is the failure the baseline exists to prevent (`cargo
/// test` holds the shipped spec to it).
/// For `--place` it is a warning: the check after the pin
/// (`sections::check`) is what decides, node by node, and a spec that
/// predates `npu_section` (the nightly a CI job borrows) still holds every
/// rule whose nodes no unchecked matcher would claim.
fn check_spec_reads_placement(
    common: &cli::CommonArgs,
    transform_spec: &Path,
    no_npu: bool,
) -> Result<(), Box<dyn Error>> {
    if !no_npu && common.place.is_empty() {
        return Ok(());
    }
    let text = fs::read_to_string(transform_spec).map_err(|err| {
        format!(
            "failed to read transform spec {}: {err}",
            transform_spec.display()
        )
    })?;
    let unchecked = spec::matchers_without_placement_check(&text);
    if unchecked.is_empty() {
        return Ok(());
    }
    let names = unchecked
        .iter()
        .map(|name| format!("@{name}"))
        .collect::<Vec<_>>()
        .join(", ");
    let message = format!(
        "transform spec {} has {} matcher(s) that read no placement: {names}. They call \
         neither `transform.rocket.match.admitted` nor `transform.rocket.match.npu_section`, \
         so they can claim an op whatever its placement",
        transform_spec.display(),
        unchecked.len()
    );
    if no_npu {
        return Err(format!(
            "{message}, and --cpu would quietly offload. Add `transform.rocket.match.npu_section \
             %root : !transform.any_op` to each."
        )
        .into());
    }
    eprintln!("warning: {message}; a --place rule they break fails after placement, by node.");
    Ok(())
}

/// The device-global renames this invocation's `--*-device-name` flags ask
/// for, relative to the names the shipped transform spec hardcodes.
fn device_renames(common: &cli::CommonArgs) -> Vec<(&'static str, String)> {
    let mut renames = Vec::new();
    if common.rocket_device_name != spec::SPEC_ROCKET_DEVICE {
        renames.push((spec::SPEC_ROCKET_DEVICE, common.rocket_device_name.clone()));
    }
    if common.cpu_device_name != spec::SPEC_CPU_DEVICE {
        renames.push((spec::SPEC_CPU_DEVICE, common.cpu_device_name.clone()));
    }
    renames
}

fn compile_flags(common: &cli::CommonArgs, transform_spec: &Path) -> Vec<String> {
    let mut flags = vec![
        format!(
            "--iree-preprocessing-transform-spec-filename={}",
            transform_spec.display()
        ),
        format!(
            "--iree-hal-target-device={}=rocket",
            common.rocket_device_name
        ),
        format!(
            "--iree-hal-target-device={}={}",
            common.cpu_device_name, common.cpu_device_backend
        ),
    ];
    // `--gpu --cpu`: the GPU is a third device, which only GPU sections reach.
    if let Some(gpu) = &common.gpu_section_device {
        flags.push(format!("--iree-hal-target-device={gpu}=vulkan"));
    }
    flags.push(format!(
        "--iree-hal-default-device={}",
        common.cpu_device_name
    ));
    // The Rocket HAL builds its register program when a dispatch is recorded,
    // so it needs every binding's buffer then: no binding tables. local-task
    // binds a Vulkan buffer late (patch 0004), so a module with a GPU section
    // needs nothing else.
    flags.push("--iree-hal-indirect-command-buffers=false".to_string());
    // Only meaningful for IREE's `local` device, which is the only backend
    // that fans out to llvm-cpu. Setting them for, say, a Vulkan device
    // would be inert at best -- and `--iree-llvmcpu-target-triple` on a
    // module with no llvm-cpu executable is a flag that describes nothing.
    if common.cpu_device_backend == "local" {
        flags.push("--iree-hal-local-target-device-backends=llvm-cpu".to_string());
        flags.push(format!(
            "--iree-llvmcpu-target-cpu={}",
            common.llvmcpu_target_cpu
        ));
        // `host` leaves the flag off so IREE keeps its own host-triple
        // default, rather than us guessing a spelling for the host here.
        if common.llvmcpu_target_triple != cli::HOST_TARGET_TRIPLE {
            flags.push(format!(
                "--iree-llvmcpu-target-triple={}",
                common.llvmcpu_target_triple
            ));
        }
        if let Some(features) = cpu_target::resolved_features(
            &common.llvmcpu_target_cpu_features,
            &common.llvmcpu_target_triple,
        ) {
            flags.push(format!("--iree-llvmcpu-target-cpu-features={features}"));
        }
        flags.extend(cpu_target::data_tiling_flags(
            common.int8_data_tiling,
            common.float_data_tiling,
            &common.llvmcpu_target_triple,
        ));
    }
    // Validated in `check_quantize_flags` before anything reads them.
    flags.extend(quantize::plugin_flags(&common.quantize).unwrap_or_default());
    flags.extend(common.iree_flags.iter().cloned());
    flags
}

/// The flag that hands IREE the transform spec. Its value is a path -- a
/// per-process temporary file under `--no-offload` -- so the build record
/// replaces it with the spec's content hash.
const SPEC_FLAG: &str = "--iree-preprocessing-transform-spec-filename=";

/// Flags whose value says where a tool lives, not what to build. The record
/// keeps the flag and drops the value, so moving `iree-lld` does not change
/// the module's bytes.
const TOOL_PATH_FLAGS: &[&str] = &[
    "--iree-llvmcpu-embedded-linker-path=",
    "--iree-llvmcpu-system-linker-path=",
];

/// The IREE flags as the build record states them: everything this
/// invocation set, in order, except the spec path (recorded as a hash
/// instead) and tool locations.
fn recorded_flags(flags: &[String]) -> Vec<String> {
    flags
        .iter()
        .filter(|flag| !flag.starts_with(SPEC_FLAG))
        .map(|flag| {
            // The ranges file's content is hashed under `ranges`.
            if flag.starts_with(quantize::RANGES_FLAG) {
                return format!("{}<path>", quantize::RANGES_FLAG);
            }
            match TOOL_PATH_FLAGS
                .iter()
                .find(|prefix| flag.starts_with(**prefix))
            {
                Some(prefix) => format!("{prefix}<path>"),
                None => flag.clone(),
            }
        })
        .collect()
}

/// The passes this CLI runs itself between IREE's phases, which no IREE
/// flag records.
fn driver_passes(common: &cli::CommonArgs) -> String {
    let mut passes = Vec::new();
    if let Some(sections) = sections_pass(common) {
        passes.push(sections);
    }
    passes.push(pin_pass(common));
    passes.push(ASSIGN_LAYOUT_PASS.to_string());
    if !common.no_pack_weights {
        passes.push(PACK_WEIGHTS_PASS.to_string());
    }
    passes.join(",")
}

/// The pin, told where GPU-section dispatches go when the GPU is a section
/// device.
fn pin_pass(common: &cli::CommonArgs) -> String {
    match &common.gpu_section_device {
        Some(gpu) => format!("{PIN_PASS}{{gpu-device={gpu}}}"),
        None => PIN_PASS.to_string(),
    }
}

/// `rocket-assign-sections` with its devices, when a `--place` rule can put
/// a node on a GPU that is a section device; `None` otherwise, and the pass
/// does not run.
fn sections_pass(common: &cli::CommonArgs) -> Option<String> {
    let gpu = common.gpu_section_device.as_ref()?;
    if common.place.is_empty() {
        return None;
    }
    let rocket = if common.no_offload {
        String::new()
    } else {
        format!(" rocket-device={}", common.rocket_device_name)
    };
    Some(format!(
        "{ASSIGN_SECTIONS_PASS}{{gpu-device={gpu} cpu-device={}{rocket}}}",
        common.cpu_device_name
    ))
}

/// The build record a compile embeds (agent-docs/device-placement-design.md,
/// "Determinism contract"): enough to reproduce the module, and nothing that
/// depends on where or when it was built.
fn build_record(
    common: &cli::CommonArgs,
    library: &Library,
    lib_identity: &identity::LibraryIdentity,
    transform_spec: &Path,
    flags: &[String],
) -> Result<identity::BuildRecord, Box<dyn Error>> {
    let mut record = identity::BuildRecord::default();
    record.push("format", "1");
    record.push("input", identity::sha256_file(&common.input)?);
    record.push(
        "rocket_compiler",
        concat!("rocket-compiler ", env!("CARGO_PKG_VERSION")),
    );
    let revision = library.revision();
    record.push(
        "iree_compiler",
        format!(
            "libIREECompiler api {}.{} revision {} {}",
            library.api_version() >> 16,
            library.api_version() & 0xffff,
            if revision.is_empty() {
                "unknown"
            } else {
                revision.as_str()
            },
            lib_identity.sha256,
        ),
    );
    // The constant this driver was built against. The library checks its own
    // plugin against its own planner; its hash above is what pins the pair.
    record.push(
        "rocket_plan_abi",
        rocket_plan_ffi::ROCKET_PLAN_ABI_VERSION.to_string(),
    );
    // The spec as this invocation rewrote it, so --no-offload, --elementwise,
    // --batch-matmul and the device renames are all in this one hash.
    record.push("transform_spec", identity::sha256_file(transform_spec)?);
    record.push("iree_flags", recorded_flags(flags).join(" "));
    record.push("driver_passes", driver_passes(common));
    // Only a `local` device builds llvm-cpu executables; for any other
    // backend the triple and CPU describe nothing in the module.
    let (triple, cpu, features, data_tiling, float_data_tiling) =
        if common.cpu_device_backend == "local" {
            let triple = &common.llvmcpu_target_triple;
            (
                triple.clone(),
                common.llvmcpu_target_cpu.clone(),
                cpu_target::resolved_features(&common.llvmcpu_target_cpu_features, triple)
                    .unwrap_or_else(|| "none".to_string()),
                common.int8_data_tiling.resolve(triple).as_str().to_string(),
                common
                    .float_data_tiling
                    .resolve(triple)
                    .as_str()
                    .to_string(),
            )
        } else {
            let none = || "none".to_string();
            (none(), none(), none(), none(), none())
        };
    record.push("llvmcpu_target_triple", triple);
    record.push("llvmcpu_target_cpu", cpu);
    record.push("llvmcpu_target_cpu_features", features);
    record.push("int8_data_tiling", data_tiling);
    record.push("float_data_tiling", float_data_tiling);
    // The calibration ranges `--quantize-ranges` quantized the model with
    // (quantize-in-compiler-design.md); the flag itself is recorded without
    // its path.
    match &common.quantize.quantize_ranges {
        Some(ranges) => record.push("ranges", identity::sha256_file(ranges)?),
        None => record.push("ranges", "none"),
    }
    // The hash of the resolved `--place` (node, device, numerics), written
    // over this once the rules resolve; see `apply_placement`.
    record.push("placement", "none");
    Ok(record)
}

/// Parses the input, gives the module its fixed name and build record before
/// any pass can read the file-derived name, and reads the ONNX graph off it
/// while it is still one torch op per node (`placement::read_graphs`, which
/// also takes the importer's tensor-name attribute off the module). A shape
/// set's graph is read once per body, from that body's function.
fn parse_with_identity(
    invocation: &Invocation,
    source: &Source,
    common: &cli::CommonArgs,
    record: &identity::BuildRecord,
    no_npu: bool,
) -> Result<placement::Graphs, Box<dyn Error>> {
    invocation.parse_source(source)?;
    let graphs = invocation.edit_module(|api, module| {
        identity::set_module_identity(api, module, &common.module_name, record);
        if no_npu {
            sections::mark_no_npu(api, module);
        }
        let bodies: Vec<String> = shapeset::read(api, module)?
            .map(|set| set.bodies.into_iter().map(|b| b.function).collect())
            .unwrap_or_default();
        placement::read_graphs(api, module, &bodies)
    })??;
    Ok(graphs)
}

/// Phase 4 shape sets (`shapeset`): a module `tools/import_onnx.py` wrote
/// with a set-valued `--dim` holds one entry function per shape. Runs it to
/// the `abi` phase, puts one dispatching entry point in front of the bodies,
/// records the set, and leaves the invocation set to resume. `None`, and
/// nothing run, for any other module.
fn install_shape_set(
    invocation: &Invocation,
    common: &cli::CommonArgs,
) -> Result<Option<shapeset::ShapeSet>, Box<dyn Error>> {
    let Some(set) = invocation.edit_module(shapeset::read)?? else {
        return Ok(None);
    };
    invocation.set_compile_to_phase(shapeset::PHASE);
    invocation.run_pipeline(Pipeline::Std)?;
    let installed = invocation.edit_module(|api, module| {
        let installed = shapeset::install(api, module, &set)?;
        let mut record = identity::BuildRecord::default();
        record.push("shape_set", set.record());
        identity::set_module_identity(api, module, &common.module_name, &record);
        Ok::<_, String>(installed)
    })??;
    invocation.set_compile_from_phase(shapeset::PHASE);
    eprintln!(
        "shape set: @{} dispatches on {} input dim(s) to {} specialization(s): {}",
        set.entry,
        installed.dims,
        installed.bodies,
        set.bodies
            .iter()
            .map(|b| format!("@{} ({})", b.function, b.shape))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(Some(set))
}

/// Loads and resolves `--place` against the graph; `None` without rules.
fn resolve_placement(
    common: &cli::CommonArgs,
    graph: &placement::Graph,
    set: devices::DeviceSet,
) -> Result<Option<placement::Resolution>, Box<dyn Error>> {
    if common.place.is_empty() {
        return Ok(None);
    }
    let rules = placement::load_rules(&common.place)?;
    let resolution = placement::resolve(graph, rules, set)?;
    numerics::validate(
        graph,
        &resolution,
        common.quantize.quantize_ranges.is_some(),
    )?;
    if common.strict_offload && !sections::placed_off_npu(graph, &resolution).is_empty() {
        return Err(
            "--strict-offload fails any convolution or matmul left on the CPU, and \
                    --place puts some there on purpose; use --strict, which holds every node \
                    to its rule's device and every other node to the NPU"
                .into(),
        );
    }
    Ok(Some(resolution))
}

/// Collects the device globals a transform spec refers to: every `@symbol`
/// inside a `#hal.device.*` attribute, i.e. `#hal.device.affinity<@d>` and
/// the endpoints of `#hal.device.topology<links = [(@a -> @b = {...})]>`.
///
/// The shipped spec hardcodes these names, and the device globals themselves
/// are created from `--iree-hal-target-device=<name>=...`, which this CLI
/// derives from `--rocket-device-name` / `--cpu-device-name`. A rename of
/// either is carried into a copy of the spec by `device_renames` +
/// `spec::rename_device`; what this scan is for is the leftovers -- a spec
/// supplied with `--transform-spec` that names some third device nothing
/// will create.
fn spec_device_symbols(spec: &str) -> BTreeSet<&str> {
    const MARKER: &str = "#hal.device.";
    let mut symbols = BTreeSet::new();
    for (start, _) in spec.match_indices(MARKER) {
        let rest = &spec[start + MARKER.len()..];
        // Only step over the attribute's mnemonic (`affinity`, `topology`,
        // ...); if what follows isn't a `<...>` body this is not an attribute
        // we can read, and scanning on would run into unrelated text.
        let Some(open) = rest.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')) else {
            continue;
        };
        if !rest[open..].starts_with('<') {
            continue;
        }
        symbols.extend(scan_symbol_refs(attribute_body(&rest[open + 1..])));
    }
    symbols
}

/// Returns the text up to the `>` closing an already-opened `<`, tracking
/// nesting. `->` and `=>` are skipped: MLIR spells topology links with an
/// arrow, whose `>` does not close anything.
fn attribute_body(body: &str) -> &str {
    let mut depth = 1usize;
    let mut previous = ' ';
    for (i, c) in body.char_indices() {
        match c {
            '<' => depth += 1,
            '>' if previous != '-' && previous != '=' => {
                depth -= 1;
                if depth == 0 {
                    return &body[..i];
                }
            }
            _ => {}
        }
        previous = c;
    }
    body
}

/// Yields each bare `@symbol` in `text`, without the leading `@`. Stops a name
/// at the first character that can't appear in an unquoted MLIR symbol.
fn scan_symbol_refs(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices('@').map(|(at, _)| {
        let start = at + 1;
        let end = text[start..]
            .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$' || c == '.'))
            .map(|i| start + i)
            .unwrap_or(text.len());
        &text[start..end]
    })
}

/// Fails if the transform spec names a device global this invocation won't
/// create.
///
/// Worth checking up front because the failure is otherwise awful: these
/// references live in attributes, and attributes are not symbol-verified, so
/// a dangling one survives until a later pass resolves it and dereferences
/// null -- the compiler segfaults instead of reporting an error.
///
/// This runs on the spec file the compile will actually read, which for a
/// renamed device is the rewritten copy -- so a rename the rewrite handled
/// passes here, and only a name nothing creates is caught.
fn check_spec_device_names(
    common: &cli::CommonArgs,
    transform_spec: &Path,
) -> Result<(), Box<dyn Error>> {
    let spec = fs::read_to_string(transform_spec).map_err(|err| {
        format!(
            "failed to read transform spec {}: {err}",
            transform_spec.display()
        )
    })?;
    let mut declared = vec![
        common.rocket_device_name.as_str(),
        common.cpu_device_name.as_str(),
    ];
    if let Some(gpu) = &common.gpu_section_device {
        declared.push(gpu.as_str());
    }
    let dangling: Vec<&str> = spec_device_symbols(&spec)
        .into_iter()
        .filter(|symbol| !declared.contains(symbol))
        .collect();
    if dangling.is_empty() {
        return Ok(());
    }
    let named: Vec<String> = dangling.iter().map(|s| format!("@{s}")).collect();
    Err(format!(
        "transform spec {spec_path} refers to device global(s) {dangling} that this \
         invocation does not create: it declares @{rocket} (--rocket-device-name) and \
         @{cpu} (--cpu-device-name). A rename of either of those two is rewritten into \
         the spec automatically, so this is a third name the spec carries and nothing \
         will create. Compiling anyway would crash the compiler rather than report an \
         error.",
        spec_path = transform_spec.display(),
        dangling = named.join(", "),
        rocket = common.rocket_device_name,
        cpu = common.cpu_device_name,
    )
    .into())
}

/// The phase `rocket-plan-candidates` runs in, and therefore the only phase
/// at which its decision record is certainly still on the function.
///
/// The record does survive to `executable-targets` on every model measured
/// here, so reading it out of the placement dump would work today. It is
/// taken at its own phase anyway: whether a discardable attribute survives
/// is a property of which passes IREE happens to run, and `report.rs` above
/// documents the `rocket.origin` tags that did not. A placement report that
/// silently loses its "why" the next time a pass is added is exactly what
/// COMPILER_ROADMAP.md section 3 asks not to build.
const DECISIONS_PHASE: &str = "preprocessing";

/// Runs the pipeline up to the end of preprocessing, reads the decision
/// record off the IR, and leaves the invocation set to resume from there.
fn capture_decisions(
    library: &Library,
    invocation: &Invocation,
) -> Result<(decisions::DecisionRecord, quantize::QuantizeRecord), Box<dyn Error>> {
    invocation.set_compile_to_phase(DECISIONS_PHASE);
    invocation.run_pipeline(Pipeline::Std)?;
    let output = Output::open_membuffer(library)?;
    invocation.output_ir(&output)?;
    let ir_bytes = output.map_memory()?;
    let ir_text = String::from_utf8_lossy(ir_bytes);
    let record = decisions::DecisionRecord::scan(&ir_text);
    // Written at input conversion, which this phase includes.
    let quantized = quantize::QuantizeRecord::scan(&ir_text);
    invocation.set_compile_from_phase(DECISIONS_PHASE);
    Ok((record, quantized))
}

/// Runs the rest of the pipeline to `executable-targets`, tags placement,
/// and reads the resulting module. Leaves the invocation set to resume.
fn capture_placement(
    library: &Library,
    invocation: &Invocation,
    emit_ir: Option<&Path>,
) -> Result<report::PlacementReport, Box<dyn Error>> {
    invocation.set_compile_to_phase("executable-targets");
    invocation.run_pipeline(Pipeline::Std)?;
    // Bare pass name, not "builtin.module(rocket-annotate-final-placement)":
    // the invocation's PassManager (unlike iree-opt's generic tool machinery)
    // is already module-anchored, so wrapping it re-nests one level too deep
    // and silently matches zero ops instead of erroring.
    invocation.run_pass_pipeline("rocket-annotate-final-placement")?;
    let output = Output::open_membuffer(library)?;
    invocation.output_ir(&output)?;
    let ir_bytes = output.map_memory()?;
    let ir_text = String::from_utf8_lossy(ir_bytes);
    if let Some(path) = emit_ir {
        fs::write(path, ir_text.as_bytes())?;
    }
    let report = report::PlacementReport::scan(&ir_text);
    invocation.set_compile_from_phase("executable-targets");
    Ok(report)
}

/// The phase the Rocket placement pin runs at. `flow` is the last point where
/// every dispatch in the program is still a `flow.dispatch` carrying a plain
/// `stream.affinity` attribute: dispatch regions have been formed and
/// outlined, and Stream's affinity analysis -- which is what pulls an
/// IREE-formed dispatch onto the NPU when its only consumer is a Rocket one
/// -- has not run yet.
const PIN_PHASE: &str = "flow";

/// Registered by the compiler plugin; see RocketPinUnclaimedDispatchesPass.cpp.
const PIN_PASS: &str = "rocket-pin-unclaimed-dispatches";

/// Registered by the compiler plugin; see RocketAssignSectionsPass.cpp. Runs
/// after preprocessing, once the spec's matchers have declined every op in a
/// GPU section, and before global optimization would delete the GPU device
/// that nothing references yet.
const ASSIGN_SECTIONS_PASS: &str = "rocket-assign-sections";

/// Registered by the compiler plugin; see RocketAssignLayoutPass.cpp. Runs at
/// the same phase as the pin for the same reason: it needs every reader of a
/// Rocket dispatch's result to be a formed dispatch, and it needs the
/// dispatch's push constants to still be plain SSA operands. It writes the
/// `rocket.layout_decisions` record the audit prints (COMPILER_ROADMAP.md
/// 6.2).
const ASSIGN_LAYOUT_PASS: &str = "rocket-assign-layout";

/// Registered by the compiler plugin; see RocketPackWeightsPass.cpp. Runs
/// after the reader count, at the same phase: a filter is a
/// `util.global.load` of a folded constant by now, and the dispatch's
/// dimensions are still constant push-constant operands it can read.
/// COMPILER_ROADMAP.md 6.3.
const PACK_WEIGHTS_PASS: &str = "rocket-pack-weights";

/// Runs `Pipeline::Std` up to and including the `flow` phase and pins every
/// dispatch the Rocket transform spec did not explicitly claim to the
/// default (CPU) device, then leaves the invocation set to resume from
/// `flow`. The caller sets its own compile-to phase and runs the pipeline
/// again to continue.
///
/// This is split out of a single `Pipeline::Std` run because the Rocket
/// backend has no codegen at all -- `serializeExecutable` only knows how to
/// read the config dict the transform spec stamps onto its hand-authored
/// executables. Anything else that reaches it (an auto-formed pad copy, say)
/// fails to serialize, so "Rocket runs only what the spec put there" has to
/// be enforced rather than hoped for, and the only hook a plugin gets --
/// `extendPreprocessingPassPipeline` -- runs long before dispatches exist.
///
/// When `capture` is set the layout record is read off the IR right after
/// `rocket-assign-layout` wrote it -- at the phase that produced it, for the
/// same reason `capture_decisions` reads its record at preprocessing.
fn pin_unclaimed_dispatches(
    library: &Library,
    invocation: &Invocation,
    common: &cli::CommonArgs,
    capture: bool,
) -> Result<layout::LayoutRecord, Box<dyn Error>> {
    invocation.set_compile_to_phase(PIN_PHASE);
    invocation.run_pipeline(Pipeline::Std)?;
    invocation.run_pass_pipeline(&pin_pass(common))?;
    invocation.run_pass_pipeline(ASSIGN_LAYOUT_PASS)?;
    let record = if capture {
        let output = Output::open_membuffer(library)?;
        invocation.output_ir(&output)?;
        let ir_bytes = output.map_memory()?;
        layout::LayoutRecord::scan(&String::from_utf8_lossy(ir_bytes))
    } else {
        layout::LayoutRecord::default()
    };
    if !common.no_pack_weights {
        invocation.run_pass_pipeline(PACK_WEIGHTS_PASS)?;
    }
    invocation.set_compile_from_phase(PIN_PHASE);
    Ok(record)
}

/// `--gpu --cpu --place 'gpu ...'`: transfers on the GPU sections' boundaries
/// and the GPU linked to the CPU, at the end of preprocessing, where
/// `capture_decisions` (which every `--place` compile runs) left the
/// invocation.
fn assign_sections(
    invocation: &Invocation,
    common: &cli::CommonArgs,
) -> Result<(), Box<dyn Error>> {
    if let Some(pass) = sections_pass(common) {
        invocation.run_pass_pipeline(&pass)?;
    }
    Ok(())
}

/// The `--no-offload` baseline's last line of defence: after placement is
/// pinned, refuse to emit a module with a single Rocket executable in it.
///
/// `rocket.no_npu` makes every matcher decline through the placement
/// predicate it calls, and the driver refuses a spec with a matcher that calls
/// none (`check_spec_reads_placement`). That check is on the spec text; this
/// one is on the module, and it is the property the baseline actually needs. A "CPU-only" arm that quietly
/// offloads is exactly the error ISSUES.md M4 exists to prevent, and it must
/// fail loudly here rather than skew a measurement.
fn assert_nothing_offloaded(report: &report::PlacementReport) -> Result<(), Box<dyn Error>> {
    if report.rocket_executables.is_empty() {
        return Ok(());
    }
    let names: Vec<&str> = report
        .rocket_executables
        .iter()
        .map(|executable| executable.name.as_str())
        .collect();
    Err(format!(
        "--cpu produced {} Rocket executable(s) ({}); some matcher claimed an op despite \
         rocket.no_npu, so this is not a CPU-only baseline. Refusing to write it.",
        names.len(),
        names.join(", "),
    )
    .into())
}

/// Whether this invocation has to stop at `executable-targets` to look at
/// the module before finishing the compile.
fn needs_placement_pass(common: &cli::CommonArgs) -> bool {
    // `--place` and `--strict` read the decision record for the planner's
    // reason when a node that should be on the NPU did not get there.
    !common.place.is_empty()
        || common.strict
        || common.no_offload
        || common.strict_offload
        || common.strict_precision
        || common.strict_layout
        || common.report_json.is_some()
}

/// Writes the machine-readable report when one was asked for, and applies
/// the strict-offload gate.
fn deliver_audit(
    common: &cli::CommonArgs,
    audit: &audit::PlacementAudit,
) -> Result<(), Box<dyn Error>> {
    if let Some(path) = &common.report_json {
        fs::write(path, audit.to_json())
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
        eprintln!("wrote placement report {}", path.display());
    }
    if common.strict_offload
        && let Some(failure) = audit.strict_offload_failure()
    {
        return Err(failure.into());
    }
    if common.strict_precision
        && let Some(failure) = audit.strict_precision_failure()
    {
        return Err(failure.into());
    }
    if common.strict_layout
        && let Some(failure) = audit.strict_layout_failure()
    {
        return Err(failure.into());
    }
    Ok(())
}

/// The dispatches as the pin left them, read before locations are stripped
/// so each names its ONNX nodes. `audit` and `compile` both read them right
/// after the pin: later stops have no `flow.dispatch` left.
fn placed_dispatches(invocation: &Invocation) -> Result<Vec<sections::Dispatch>, Box<dyn Error>> {
    // `rocket.sections` has done its job once every matcher has run; take it
    // off so it rides no further.
    let dispatches = invocation.edit_module(|api, module| {
        sections::remove_sections(api, module);
        sections::remove_no_npu(api, module);
        quantize::remove_decisions(api, module);
        numerics::remove_numerics(api, module);
        numerics::remove_quantize_sections(api, module);
        sections::read_dispatches(api, module)
    })?;
    if env::var_os("ROCKET_DEBUG_DISPATCHES").is_some() {
        for d in &dispatches {
            eprintln!(
                "DISPATCH {} {} {:?} body={:?}",
                d.device, d.entry_point, d.nodes, d.body_nodes
            );
        }
    }
    Ok(dispatches)
}

/// `--npu` alone: every dispatch the pin put on the CPU is one the set has
/// no device for.
fn refuse_unplaced(
    dispatches: &[sections::Dispatch],
    resolved: &devices::Resolved,
) -> Result<(), Box<dyn Error>> {
    if !resolved.set.npu_only() {
        return Ok(());
    }
    let unclaimed: Vec<&sections::Dispatch> = dispatches
        .iter()
        .filter(|d| d.device == resolved.common.cpu_device_name)
        .collect();
    if unclaimed.is_empty() {
        return Ok(());
    }
    Err(devices::npu_only_failure(&unclaimed).into())
}

/// `--place`: writes the per-node devices onto the module for the spec's
/// matcher predicates, and the canonical placement's hash into the build
/// record.
fn apply_placement(
    invocation: &Invocation,
    common: &cli::CommonArgs,
    graph: &placement::Graph,
    resolution: &placement::Resolution,
) -> Result<(), Box<dyn Error>> {
    let map = sections::sections(graph, resolution);
    let mut canonical = String::new();
    for (node, rule) in graph.nodes.iter().zip(&resolution.placed_by) {
        if let Some(r) = rule {
            let rule = &resolution.rules[*r];
            canonical.push_str(&format!(
                "{}\t{}\t{}\n",
                node.name,
                rule.device.name(),
                rule.numerics.as_deref().unwrap_or("-")
            ));
        }
    }
    let mut record = identity::BuildRecord::default();
    record.push("placement", identity::sha256_text(&canonical));
    let floats = numerics::float_nodes(graph, resolution);
    let dequantize = numerics::dequantizes(graph, resolution);
    let scope = quantize_scope(common, graph, resolution);
    let removed = invocation.edit_module(|api, module| {
        sections::write_sections(api, module, &map);
        identity::set_module_identity(api, module, &common.module_name, &record);
        if dequantize {
            numerics::write_numerics(api, module, &section_numerics(graph, resolution, &scope));
            numerics::remove_internal_pairs(api, module, &floats)
        } else {
            0
        }
    })?;
    if dequantize {
        eprintln!(
            "--place: {} node(s) of this QDQ model run in float by rule; {removed} \
             QuantizeLinear -> DequantizeLinear pair(s) inside those sections removed, and the \
             QDQ rewrites leave them float",
            floats.len()
        );
    }
    Ok(())
}

/// The int8 sections `--quantize-ranges` quantizes when `--place` makes them
/// less than the whole model (`numerics::QuantizeScope`).
fn quantize_scope(
    common: &cli::CommonArgs,
    graph: &placement::Graph,
    resolution: &placement::Resolution,
) -> Option<numerics::QuantizeScope> {
    common.quantize.quantize_ranges.as_ref()?;
    numerics::QuantizeScope::of(graph, resolution)
}

/// `rocket.numerics`: the float rules' nodes, and with int8 sections every
/// node outside them, so the QDQ rewrites leave all of them float.
fn section_numerics(
    graph: &placement::Graph,
    resolution: &placement::Resolution,
    scope: &Option<numerics::QuantizeScope>,
) -> BTreeMap<String, String> {
    let mut nodes = scope
        .as_ref()
        .map(|s| s.float_outside(graph, resolution))
        .unwrap_or_default();
    nodes.extend(numerics::float_nodes(graph, resolution));
    nodes
}

/// Puts the int8 sections on the module right after parsing: the
/// `rocket-quantize` pass runs at input conversion, which a shape set's
/// `abi` stop runs before `apply_placement` does.
fn apply_quantize_sections(
    invocation: &Invocation,
    common: &cli::CommonArgs,
    graph: &placement::Graph,
    resolution: &placement::Resolution,
) -> Result<(), Box<dyn Error>> {
    let scope = quantize_scope(common, graph, resolution);
    let Some(sections) = &scope else {
        return Ok(());
    };
    let numerics = section_numerics(graph, resolution, &scope);
    invocation.edit_module(|api, module| {
        sections.write(api, module);
        numerics::write_numerics(api, module, &numerics);
    })?;
    let mut devices: BTreeMap<&str, usize> = BTreeMap::new();
    for device in sections.nodes.values() {
        *devices.entry(device.as_str()).or_default() += 1;
    }
    eprintln!(
        "--place: --quantize-ranges quantizes {} of {} node(s), in int8 sections ({}); the \
         other {} stay float",
        sections.nodes.len(),
        graph.nodes.len(),
        devices
            .iter()
            .map(|(d, n)| format!("{n} {d}"))
            .collect::<Vec<_>>()
            .join(", "),
        graph.nodes.len() - sections.nodes.len()
    );
    Ok(())
}

/// `--strict`: every node on its first-choice device (`sections::strict_failure`).
/// It reads node names, so a module without them is a failure of its own
/// rather than a silent pass.
fn strict_failure(
    common: &cli::CommonArgs,
    graph: &placement::Graph,
    resolution: Option<&placement::Resolution>,
    outcomes: &[sections::Outcome],
    npu_in_set: bool,
    record: &decisions::DecisionRecord,
) -> Option<String> {
    if !common.strict {
        return None;
    }
    if npu_in_set && graph.nodes.iter().all(|node| node.name.is_empty()) {
        return Some(
            "--strict checks every ONNX node, and this module carries no node names: import \
             it with tools/import_onnx.py, which keeps them (--strict-offload checks \
             convolution and matmul candidates without names)"
                .to_string(),
        );
    }
    sections::strict_failure(
        graph,
        resolution,
        outcomes,
        &common.rocket_device_name,
        npu_in_set,
        record,
    )
}

/// `--strict-offload` and `--no-offload` ask for opposite things; letting
/// both through would make the baseline arm fail on purpose.
/// `--quantize-*` options name what `--quantize-ranges` quantizes, so they
/// are refused without it rather than silently ignored.
fn check_quantize_flags(common: &cli::CommonArgs) -> Result<(), Box<dyn Error>> {
    quantize::validate(&common.quantize)?;
    Ok(())
}

fn check_offload_flags(common: &cli::CommonArgs) -> Result<(), Box<dyn Error>> {
    if common.no_offload && common.strict_offload {
        return Err(
            "--strict-offload and --no-offload are contradictory: the baseline arm \
                    exists to keep every candidate on the CPU"
                .into(),
        );
    }
    Ok(())
}

fn run_compile(args: &cli::CompileArgs) -> Result<(), Box<dyn Error>> {
    let mut resolved = devices::resolve(&args.common)?;
    check_offload_flags(&resolved.common)?;
    check_quantize_flags(&resolved.common)?;
    identity::validate_module_name(&resolved.common.module_name)?;
    quantize::settle_matmul(&mut resolved.common)?;
    let calibration = quantize::PendingCalibration::plan(&mut resolved.common, Some(&args.output))?;
    let lib_path = resolve_lib_path(resolved.common.iree_compiler_lib.as_deref())?;
    let lib_identity = identity::library_identity(&lib_path)?;
    resolved.common.int8_data_tiling = cpu_target::check_library(
        resolved.common.int8_data_tiling,
        &resolved.common.llvmcpu_target_triple,
        lib_identity.int8_data_tiling,
    )?;
    resolved.common.float_data_tiling = cpu_target::check_float_library(
        resolved.common.float_data_tiling,
        &resolved.common.llvmcpu_target_triple,
        lib_identity.float_data_tiling(),
    )?;
    let common = &resolved.common;
    let transform_spec = resolve_transform_spec(common, lib_identity.no_npu_marker)?;
    announce_no_npu(common, &lib_identity, transform_spec.path());
    check_spec_device_names(common, transform_spec.path())?;
    check_spec_reads_placement(common, transform_spec.path(), common.no_offload)?;
    let library = unsafe { Library::load(&lib_path) }?;

    let flags = compile_flags(common, transform_spec.path());
    library.setup_global_cl(&flags);
    // After the global command line (it can be set only once per process)
    // and before the build record, which hashes the ranges it writes.
    if let Some(calibration) = &calibration {
        calibration.run(&library)?;
    }
    let calibration_summary = quantize::announce_calibration(&common.quantize);
    let record = build_record(
        common,
        &library,
        &lib_identity,
        transform_spec.path(),
        &flags,
    )?;
    let session = Session::create(&library);

    let source = Source::open_file(&session, &common.input)?;
    let invocation = Invocation::create(&session);
    invocation.enable_console_diagnostics();
    let graphs = parse_with_identity(&invocation, &source, common, &record, common.no_offload)?;
    let graph = &graphs.graph;
    let rules = resolve_placement(common, graph, resolved.set)?;
    if let Some(resolution) = &rules {
        apply_quantize_sections(&invocation, common, graph, resolution)?;
    }
    install_shape_set(&invocation, common)?;
    if let Some(resolution) = &rules {
        apply_placement(&invocation, common, graph, resolution)?;
    }
    // Only when something will read it: capturing the decision record costs
    // an extra full-module IR dump, and a plain compile has no use for one.
    let (mut record, quantized) = if needs_placement_pass(common) {
        capture_decisions(&library, &invocation)?
    } else {
        Default::default()
    };
    assign_sections(&invocation, common)?;
    if let Some(resolution) = &rules {
        record.mark_placed(&sections::placed_off_npu(graph, resolution));
    }
    precision::mark_requested(&mut record, graph, &quantized, &common.quantize);
    let layout =
        pin_unclaimed_dispatches(&library, &invocation, common, needs_placement_pass(common))?;
    let dispatches = placed_dispatches(&invocation)?;
    refuse_unplaced(&dispatches, &resolved)?;
    let outcomes = sections::outcomes(
        &graphs,
        &dispatches,
        &sections::Devices::of(common, resolved.set),
    );
    if let Some(resolution) = &rules {
        sections::check(
            graph,
            resolution,
            &outcomes,
            &common.rocket_device_name,
            &record,
        )?;
        for outcome in &outcomes {
            eprint!("{}", outcome.render_boundaries());
        }
    }
    if let Some(failure) = strict_failure(
        common,
        graph,
        rules.as_ref(),
        &outcomes,
        resolved.set.npu,
        &record,
    ) {
        return Err(failure.into());
    }
    // After every record that reports a location has been read (decisions at
    // preprocessing, layout at flow), and before codegen copies locations
    // into the source map and each CPU executable's DWARF.
    let stripped = invocation.edit_module(identity::strip_file_locations)?;
    eprintln!(
        "locations: {} file position(s) removed across {} op(s) and {} block argument(s)",
        stripped.rewritten, stripped.operations, stripped.arguments
    );
    if needs_placement_pass(common) {
        let placement = capture_placement(&library, &invocation, None)?;
        if common.no_offload {
            assert_nothing_offloaded(&placement)?;
        }
        let mut audit = audit::PlacementAudit::new(record, layout, placement);
        audit.quantize = quantized;
        audit.quantize.calibration = calibration_summary;
        deliver_audit(common, &audit)?;
    }
    invocation.set_compile_to_phase("end");
    invocation.run_pipeline(Pipeline::Std)?;

    let output = Output::open_file(&library, &args.output)?;
    invocation.output_vm_bytecode(&output)?;
    output.keep();

    println!("wrote {}", args.output.display());
    Ok(())
}

fn run_audit(args: &cli::AuditArgs) -> Result<(), Box<dyn Error>> {
    let mut resolved = devices::resolve(&args.common)?;
    check_offload_flags(&resolved.common)?;
    check_quantize_flags(&resolved.common)?;
    identity::validate_module_name(&resolved.common.module_name)?;
    quantize::settle_matmul(&mut resolved.common)?;
    let calibration = quantize::PendingCalibration::plan(&mut resolved.common, None)?;
    let lib_path = resolve_lib_path(resolved.common.iree_compiler_lib.as_deref())?;
    let lib_identity = identity::library_identity(&lib_path)?;
    resolved.common.int8_data_tiling = cpu_target::check_library(
        resolved.common.int8_data_tiling,
        &resolved.common.llvmcpu_target_triple,
        lib_identity.int8_data_tiling,
    )?;
    resolved.common.float_data_tiling = cpu_target::check_float_library(
        resolved.common.float_data_tiling,
        &resolved.common.llvmcpu_target_triple,
        lib_identity.float_data_tiling(),
    )?;
    let common = &resolved.common;
    let transform_spec = resolve_transform_spec(common, lib_identity.no_npu_marker)?;
    announce_no_npu(common, &lib_identity, transform_spec.path());
    check_spec_device_names(common, transform_spec.path())?;
    check_spec_reads_placement(common, transform_spec.path(), common.no_offload)?;
    let library = unsafe { Library::load(&lib_path) }?;

    let flags = compile_flags(common, transform_spec.path());
    library.setup_global_cl(&flags);
    // After the global command line (it can be set only once per process)
    // and before the build record, which hashes the ranges it writes.
    if let Some(calibration) = &calibration {
        calibration.run(&library)?;
    }
    let calibration_summary = quantize::announce_calibration(&common.quantize);
    let record = build_record(
        common,
        &library,
        &lib_identity,
        transform_spec.path(),
        &flags,
    )?;
    let session = Session::create(&library);

    let source = Source::open_file(&session, &common.input)?;
    let invocation = Invocation::create(&session);
    invocation.enable_console_diagnostics();
    // Same name and record as `compile`, so `--emit-ir` shows the executables
    // a compile would build; the audit keeps file locations, since it prints
    // them and writes no module.
    let graphs = parse_with_identity(&invocation, &source, common, &record, common.no_offload)?;
    let graph = &graphs.graph;
    let rules = resolve_placement(common, graph, resolved.set)?;
    if let Some(resolution) = &rules {
        apply_quantize_sections(&invocation, common, graph, resolution)?;
    }
    install_shape_set(&invocation, common)?;
    if let Some(resolution) = &rules {
        apply_placement(&invocation, common, graph, resolution)?;
    }
    // Read at the phase that wrote it, before anything downstream can drop
    // it; see DECISIONS_PHASE.
    let (mut record, quantized) = capture_decisions(&library, &invocation)?;
    precision::mark_requested(&mut record, graph, &quantized, &common.quantize);
    assign_sections(&invocation, common)?;
    if let Some(resolution) = &rules {
        record.mark_placed(&sections::placed_off_npu(graph, resolution));
    }
    // Same staging as `compile`, so the report describes the placement a
    // .vmfb from this input would actually get.
    let layout = pin_unclaimed_dispatches(&library, &invocation, common, true)?;
    let dispatches = placed_dispatches(&invocation)?;
    let placement = capture_placement(&library, &invocation, args.emit_ir.as_deref())?;

    // The refusals wait until the report is out: for `--npu` and `--place`
    // the report is half of the answer.
    let outcomes = sections::outcomes(
        &graphs,
        &dispatches,
        &sections::Devices::of(common, resolved.set),
    );
    let checked = rules.as_ref().map(|resolution| {
        sections::check(
            graph,
            resolution,
            &outcomes,
            &common.rocket_device_name,
            &record,
        )
    });
    let strict = strict_failure(
        common,
        graph,
        rules.as_ref(),
        &outcomes,
        resolved.set.npu,
        &record,
    );
    let quantized_nodes = quantized.nodes.clone();
    let mut audit = audit::PlacementAudit::new(record, layout, placement);
    audit.quantize = quantized;
    audit.quantize.calibration = calibration_summary;
    if let Some(resolution) = &rules {
        print!("{}", resolution.render(graph, &outcomes, &quantized_nodes));
        for outcome in &outcomes {
            print!("{}", outcome.render_boundaries());
        }
        audit.node_placement_json = Some(resolution.to_json(graph, &outcomes, &quantized_nodes));
    }
    print!("{audit}");
    refuse_unplaced(&dispatches, &resolved)?;
    if let Some(Err(problems)) = checked {
        return Err(problems.into());
    }
    if let Some(failure) = strict {
        return Err(failure.into());
    }
    deliver_audit(common, &audit)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn common_args(rocket: &str, cpu: &str, triple: &str) -> cli::CommonArgs {
        cli::CommonArgs {
            iree_compiler_lib: None,
            input: PathBuf::from("model.mlir"),
            npu: false,
            cpu: false,
            gpu: false,
            place: Vec::new(),
            strict: false,
            transform_spec: None,
            no_offload: false,
            elementwise: false,
            batch_matmul: false,
            strict_offload: false,
            strict_precision: false,
            strict_layout: false,
            no_pack_weights: false,
            report_json: None,
            rocket_device_name: rocket.to_string(),
            cpu_device_name: cpu.to_string(),
            cpu_device_backend: "local".to_string(),
            llvmcpu_target_cpu: "generic".to_string(),
            llvmcpu_target_cpu_features: cpu_target::AUTO_FEATURES.to_string(),
            int8_data_tiling: cpu_target::Int8DataTiling::Auto,
            float_data_tiling: cpu_target::FloatDataTiling::Auto,
            llvmcpu_target_triple: triple.to_string(),
            module_name: identity::DEFAULT_MODULE_NAME.to_string(),
            iree_flags: Vec::new(),
            gpu_section_device: None,
            quantize: cli::QuantizeArgs::default(),
        }
    }

    #[test]
    fn an_explicit_library_beats_the_environment_and_the_package() {
        let picked = pick_lib_path(
            Some(Path::new("/flag/lib.so")),
            Some(PathBuf::from("/env/lib.so")),
            Some(PathBuf::from("/pkg/lib.so")),
        )
        .unwrap();
        assert_eq!(picked, PathBuf::from("/flag/lib.so"));

        let picked = pick_lib_path(
            None,
            Some(PathBuf::from("/env/lib.so")),
            Some(PathBuf::from("/pkg/lib.so")),
        )
        .unwrap();
        assert_eq!(picked, PathBuf::from("/env/lib.so"));
    }

    /// The unpacked nightly tarball has no environment set up at all.
    #[test]
    fn the_packaged_library_is_the_last_resort() {
        let picked = pick_lib_path(None, None, Some(PathBuf::from("/pkg/lib.so"))).unwrap();
        assert_eq!(picked, PathBuf::from("/pkg/lib.so"));

        // `IREE_COMPILER_LIB=` (set but empty) is not a choice.
        let picked = pick_lib_path(
            None,
            Some(PathBuf::new()),
            Some(PathBuf::from("/pkg/lib.so")),
        )
        .unwrap();
        assert_eq!(picked, PathBuf::from("/pkg/lib.so"));

        let err = pick_lib_path(None, None, None).expect_err("nothing to load");
        assert!(err.to_string().contains("IREE_COMPILER_LIB"), "{err}");
    }

    /// `bin/rocket-compiler` finds `lib/` and `share/` as siblings of `bin/`.
    #[test]
    fn packaged_paths_are_relative_to_the_bin_directory() {
        let exe = Path::new("/opt/iree-compile-x86_64/bin/rocket-compiler");
        let lib = packaged_path(exe, PACKAGED_LIB).unwrap();
        let spec = packaged_path(exe, PACKAGED_SPEC).unwrap();
        let normalize = |p: PathBuf| {
            let mut out = PathBuf::new();
            for c in p.components() {
                match c {
                    std::path::Component::ParentDir => {
                        out.pop();
                    }
                    other => out.push(other),
                }
            }
            out
        };
        assert_eq!(
            normalize(lib),
            PathBuf::from("/opt/iree-compile-x86_64/lib/libIREECompiler.so")
        );
        assert_eq!(
            normalize(spec),
            PathBuf::from(
                "/opt/iree-compile-x86_64/share/rocket/rocket_conv2d_transform_spec.mlir"
            )
        );
    }

    /// A configured install directory counts only when the file is really
    /// there; otherwise the lookup falls through to the tarball layout.
    #[test]
    fn an_install_directory_is_used_only_when_it_holds_the_file() {
        let dir = env::temp_dir().join(format!("rocket-compiler-installed-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dir_str = dir.to_str().unwrap();

        assert_eq!(installed(Some(dir_str), LIB_NAME), None);
        assert_eq!(installed(None, LIB_NAME), None);

        fs::write(dir.join(LIB_NAME), b"").unwrap();
        assert_eq!(installed(Some(dir_str), LIB_NAME), Some(dir.join(LIB_NAME)));

        fs::remove_dir_all(&dir).unwrap();
    }

    /// A test binary is not in a package, so the default must still be the
    /// checked-in spec -- the other tests here read it.
    #[test]
    fn outside_a_package_the_source_spec_is_the_default() {
        assert_eq!(
            default_transform_spec_path(),
            source_tree_transform_spec_path()
        );
        assert!(default_transform_spec_path().is_file());
    }

    #[test]
    fn passthrough_iree_flags_come_last() {
        let spec = PathBuf::from("spec.mlir");
        let mut args = common_args("rocket_device", "cpu_device", "aarch64-linux-gnu");
        args.iree_flags = vec![
            "--iree-llvmcpu-link-embedded=false".to_string(),
            "--iree-llvmcpu-debug-symbols=true".to_string(),
        ];
        let flags = compile_flags(&args, &spec);
        assert_eq!(
            &flags[flags.len() - 2..],
            args.iree_flags.as_slice(),
            "{flags:?}"
        );
    }

    /// The baseline arm exists to keep everything on the CPU; asking it to
    /// also insist everything reached the NPU would fail every time.
    #[test]
    fn strict_offload_and_no_offload_are_rejected_together() {
        let mut args = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        args.strict_offload = true;
        check_offload_flags(&args).expect("strict offload alone is fine");
        args.no_offload = true;
        let err = check_offload_flags(&args).expect_err("the pair must be rejected");
        assert!(err.to_string().contains("contradictory"), "{err}");
    }

    /// The extra `executable-targets` stop is only taken when something will
    /// read what it produces; a plain compile must not pay for it.
    #[test]
    fn a_plain_compile_takes_no_report_detour() {
        let mut args = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        assert!(!needs_placement_pass(&args));
        args.report_json = Some(PathBuf::from("report.json"));
        assert!(needs_placement_pass(&args));
    }

    /// The default is the board's triple, not the host's: the same command
    /// must build the same module on any machine.
    #[test]
    fn the_target_triple_defaults_to_the_board_and_host_is_opt_in() {
        let spec = PathBuf::from("spec.mlir");
        let flags = compile_flags(
            &common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE),
            &spec,
        );
        assert!(
            flags.contains(&"--iree-llvmcpu-target-triple=aarch64-linux-gnu".to_string()),
            "{flags:?}"
        );

        let flags = compile_flags(
            &common_args("rocket_device", "cpu_device", cli::HOST_TARGET_TRIPLE),
            &spec,
        );
        assert!(
            !flags
                .iter()
                .any(|f| f.starts_with("--iree-llvmcpu-target-triple")),
            "{flags:?}"
        );
    }

    /// The board build gets `+dotprod`, the int8 attention data tiling
    /// (qdq-bert-profile.md, "Lever 1, measured") and the float projections'
    /// (`cpu_target`'s module comment); a host build gets none of them, and
    /// each can be turned off.
    #[test]
    fn the_board_build_data_tiles_int8_attention_and_float_matmuls_with_dotprod() {
        let spec = PathBuf::from("spec.mlir");
        let has = |flags: &[String], prefix: &str| flags.iter().any(|f| f.starts_with(prefix));
        let board = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        let flags = compile_flags(&board, &spec);
        assert!(
            flags.contains(&"--iree-llvmcpu-target-cpu-features=+dotprod".to_string()),
            "{flags:?}"
        );
        for flag in [
            "--iree-dispatch-creation-data-tiling=true",
            "--iree-dispatch-creation-experimental-data-tiling-kinds=integer-batch,float-matmul",
        ] {
            assert!(flags.contains(&flag.to_string()), "{flag} not in {flags:?}");
        }

        // Float off keeps patch 0005's filters, as before float tiling existed.
        let mut int8_only = board.clone();
        int8_only.float_data_tiling = cpu_target::FloatDataTiling::Off;
        let flags = compile_flags(&int8_only, &spec);
        for flag in [
            "--iree-dispatch-creation-data-tiling=true",
            "--iree-dispatch-creation-experimental-data-tiling-integer-only=true",
            "--iree-dispatch-creation-experimental-data-tiling-batch-only=true",
        ] {
            assert!(flags.contains(&flag.to_string()), "{flag} not in {flags:?}");
        }
        assert!(!has(
            &flags,
            "--iree-dispatch-creation-experimental-data-tiling-kinds"
        ));

        let host = common_args("rocket_device", "cpu_device", cli::HOST_TARGET_TRIPLE);
        let flags = compile_flags(&host, &spec);
        assert!(
            !has(&flags, "--iree-llvmcpu-target-cpu-features"),
            "{flags:?}"
        );
        assert!(!has(&flags, "--iree-dispatch-creation"), "{flags:?}");

        let mut off = board.clone();
        off.llvmcpu_target_cpu_features = String::new();
        off.int8_data_tiling = cpu_target::Int8DataTiling::Off;
        off.float_data_tiling = cpu_target::FloatDataTiling::Off;
        let flags = compile_flags(&off, &spec);
        assert!(
            !has(&flags, "--iree-llvmcpu-target-cpu-features"),
            "{flags:?}"
        );
        assert!(!has(&flags, "--iree-dispatch-creation"), "{flags:?}");

        // Nothing llvm-cpu for a Vulkan CPU-side device.
        let mut vulkan = board;
        vulkan.cpu_device_backend = "vulkan".to_string();
        let flags = compile_flags(&vulkan, &spec);
        assert!(
            !has(&flags, "--iree-llvmcpu-target-cpu-features"),
            "{flags:?}"
        );
        assert!(!has(&flags, "--iree-dispatch-creation"), "{flags:?}");
    }

    /// A path in the record would put the path back into the module's bytes.
    #[test]
    fn the_recorded_flags_carry_no_paths() {
        let spec = PathBuf::from("/tmp/rocket-compiler-no-offload-1234.mlir");
        let mut args = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        args.iree_flags = vec![
            "--iree-llvmcpu-embedded-linker-path=/opt/iree/bin/iree-lld".to_string(),
            "--iree-opt-level=O2".to_string(),
        ];
        let recorded = recorded_flags(&compile_flags(&args, &spec)).join(" ");
        assert!(!recorded.contains("/tmp"), "{recorded}");
        assert!(!recorded.contains("/opt"), "{recorded}");
        assert!(!recorded.contains("transform-spec"), "{recorded}");
        assert!(
            recorded.contains("--iree-llvmcpu-embedded-linker-path=<path>"),
            "{recorded}"
        );
        assert!(recorded.ends_with("--iree-opt-level=O2"), "{recorded}");
        assert!(
            recorded.contains("--iree-llvmcpu-target-triple=aarch64-linux-gnu"),
            "{recorded}"
        );
    }

    #[test]
    fn the_ranges_file_is_recorded_by_hash_not_path() {
        let dir = std::env::temp_dir().join(format!("rocket-ranges-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let ranges = dir.join("ranges.json");
        fs::write(&ranges, "{}").unwrap();
        let mut args = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        args.quantize.quantize_ranges = Some(ranges.clone());
        args.quantize.quantize_classifier = true;
        let flags = compile_flags(&args, Path::new("spec.mlir"));
        assert!(flags.iter().any(|f| f.starts_with(quantize::RANGES_FLAG)));
        let recorded = recorded_flags(&flags).join(" ");
        assert!(!recorded.contains(&*dir.to_string_lossy()), "{recorded}");
        assert!(
            recorded
                .contains("--iree-rocket-quantize-ranges=<path> --iree-rocket-quantize-classifier"),
            "{recorded}"
        );
        // Without the flag nothing quantize-related reaches IREE.
        let plain = compile_flags(
            &common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE),
            Path::new("spec.mlir"),
        );
        assert!(!plain.iter().any(|f| f.contains("quantize")), "{plain:?}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn driver_passes_name_the_weight_packer_only_when_it_runs() {
        let mut args = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        assert_eq!(
            driver_passes(&args),
            "rocket-pin-unclaimed-dispatches,rocket-assign-layout,rocket-pack-weights"
        );
        args.no_pack_weights = true;
        assert_eq!(
            driver_passes(&args),
            "rocket-pin-unclaimed-dispatches,rocket-assign-layout"
        );
    }

    #[test]
    fn device_symbols_come_from_affinity_and_topology_attributes() {
        let spec = r#"
            %0 = transform.param.constant #hal.device.affinity<@rocket_device> -> !transform.any_param
            %1 = transform.param.constant #hal.device.topology<links = [
                (@rocket_device -> @cpu_device = {unified_memory = true}),
                (@cpu_device -> @rocket_device = {unified_memory = true})
              ]> -> !transform.any_param
        "#;
        let symbols = spec_device_symbols(spec);
        assert_eq!(
            symbols.into_iter().collect::<Vec<_>>(),
            vec!["cpu_device", "rocket_device"]
        );
    }

    #[test]
    fn topology_arrow_does_not_end_the_attribute_body() {
        // The `>` in `->` closes nothing; stopping there would hide every
        // device named after the first link's arrow.
        let spec = "#hal.device.topology<links = [(@a -> @b = {}), (@c -> @d = {})]>";
        let symbols = spec_device_symbols(spec);
        assert_eq!(
            symbols.into_iter().collect::<Vec<_>>(),
            vec!["a", "b", "c", "d"]
        );
    }

    #[test]
    fn symbols_outside_device_attributes_are_ignored() {
        let spec = r#"
            %r = flow.dispatch @rocket_executable::@entry::@rocket_conv2d(%x)
                {stream.affinity = #hal.device.affinity<@rocket_device>} : (tensor<1xf16>) -> tensor<1xf32>
        "#;
        let symbols = spec_device_symbols(spec);
        assert_eq!(
            symbols.into_iter().collect::<Vec<_>>(),
            vec!["rocket_device"]
        );
    }

    #[test]
    fn checked_in_spec_matches_the_default_device_names() {
        let spec = default_transform_spec_path();
        let args = common_args("rocket_device", "cpu_device", cli::DEFAULT_TARGET_TRIPLE);
        check_spec_device_names(&args, &spec).expect("defaults must match the shipped spec");
    }

    #[test]
    fn a_spec_naming_an_uncreated_device_is_rejected_rather_than_left_to_segfault() {
        // The *shipped* spec, read as if no rename had been applied to it --
        // which is what a `--transform-spec` carrying a third device name
        // looks like to this check. A rename the CLI asked for is rewritten
        // into the spec copy before this runs (see `device_renames`), so it
        // is the uncreated name, not the rename, that has to fail.
        let spec = default_transform_spec_path();

        // `--cpu-device-name` is the dangerous one: the spec refers to
        // @cpu_device only from attributes, which are not symbol-verified.
        let err = check_spec_device_names(
            &common_args("rocket_device", "local", cli::DEFAULT_TARGET_TRIPLE),
            &spec,
        )
        .expect_err("a device the invocation will not create must be rejected");
        let message = err.to_string();
        assert!(message.contains("@cpu_device"), "{message}");
        assert!(!message.contains("@rocket_device,"), "{message}");

        let err = check_spec_device_names(
            &common_args("npu", "cpu_device", cli::DEFAULT_TARGET_TRIPLE),
            &spec,
        )
        .expect_err("the same, for the Rocket device");
        assert!(err.to_string().contains("@rocket_device"), "{err}");
    }
}
