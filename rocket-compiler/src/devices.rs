//! The device set: `--npu`, `--cpu` and `--gpu` (agent-docs/device-placement-design.md,
//! "The CLI" and Phase 1).
//!
//! Phase 1 adds no placement mechanism. Each allowed device set is spelled
//! with flags that already existed, and resolves to exactly the arguments
//! that flag form would have given, so the two spellings build the same
//! bytes:
//!
//! | device set | today's form |
//! |---|---|
//! | none given, or `--npu --cpu` | (the default) |
//! | `--cpu` | `--no-offload` |
//! | `--gpu` | `--no-offload --cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3` |
//! | `--npu` | (none) the default pipeline, then a refusal naming every dispatch left for a CPU |
//!
//! The other sets are refused by contract 3, the runtime table below, which
//! names what each one is missing. A row flips only when a board gate passes.
//!
//! A set never leaves a device it did not ask for in the module. `--cpu` can
//! be byte-identical to `--no-offload` and still keep that promise because
//! IREE drops a device nothing is placed on: a `--no-offload` module has no
//! `rocket` reference left and runs with `--device=local-task` alone.

use std::ffi::c_void;

use crate::{
    cli::CommonArgs,
    compiler::mlir::{MlirApi, MlirAttribute, MlirLocation, MlirOperation, MlirStringRef},
};

/// The Vulkan target the GPU profile fixes: the Mali-G610 is a Valhall
/// (G710-family) part (agent-docs/vulkan-panvk-spike.md).
pub const GPU_VULKAN_TARGET: &str = "valhall3";

/// What a `--gpu` module calls its device, as the spike's GPU arm does.
pub const GPU_DEVICE_NAME: &str = "gpu_device";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceSet {
    pub npu: bool,
    pub cpu: bool,
    pub gpu: bool,
}

impl DeviceSet {
    /// The set the flags ask for; `None` when no device flag was given.
    pub fn from_flags(common: &CommonArgs) -> Option<Self> {
        let set = DeviceSet {
            npu: common.npu,
            cpu: common.cpu,
            gpu: common.gpu,
        };
        (set != DeviceSet::default()).then_some(set)
    }

    /// `--npu --cpu`, which is what no device flag means.
    pub const DEFAULT: DeviceSet = DeviceSet {
        npu: true,
        cpu: true,
        gpu: false,
    };

    pub fn npu_only(self) -> bool {
        self == DeviceSet {
            npu: true,
            cpu: false,
            gpu: false,
        }
    }

    /// `--npu --cpu`, spelled the way the flags are.
    pub fn spelling(self) -> String {
        let mut flags = Vec::new();
        if self.npu {
            flags.push("--npu");
        }
        if self.gpu {
            flags.push("--gpu");
        }
        if self.cpu {
            flags.push("--cpu");
        }
        flags.join(" ")
    }

    /// Contract 3: whether one module may hold this set, and if not, what is
    /// missing. Kept as one match so a row is changed in one place, when its
    /// board gate passes.
    pub fn runtime_contract(self) -> Result<(), String> {
        let missing = match (self.npu, self.gpu, self.cpu) {
            (true, false, true) | (false, false, true) | (true, false, false) => return Ok(()),
            (false, true, false) => return Ok(()),
            (false, true, true) => {
                "a GPU and the CPU in one module has no board gate yet. The CPU maps \
                 host-visible memory, so it probably works, but nothing has measured it \
                 (contract 3, 'gpu + cpu')"
            }
            (true, true, _) => {
                "the NPU and the GPU cannot share a module: IREE allocates a buffer that \
                 crosses between them from one device's allocator, and the Rocket HAL \
                 segfaults on a Vulkan buffer while Vulkan refuses a Rocket one \
                 (vulkan-panvk-spike.md section 6). It needs the Rocket HAL to type-check \
                 and stage foreign bindings (contract 3, 'npu + gpu')"
            }
            (false, false, false) => unreachable!("an empty set is the default set"),
        };
        Err(format!(
            "device set `{}` is not supported: {missing}",
            self.spelling()
        ))
    }
}

/// The arguments the rest of the CLI runs with, and the set they came from.
pub struct Resolved {
    pub common: CommonArgs,
    pub set: DeviceSet,
}

/// Turns a device set into the flag form it stands for, after checking it
/// against contract 3 and against the older flags it replaces.
pub fn resolve(args: &CommonArgs) -> Result<Resolved, String> {
    let mut common = args.clone();
    let Some(set) = DeviceSet::from_flags(args) else {
        return Ok(Resolved {
            common,
            set: DeviceSet::DEFAULT,
        });
    };
    // One spelling at a time: `--cpu --no-offload` would be harmless, but
    // `--npu --cpu --no-offload` or `--npu --cpu-device-backend=vulkan` say two
    // different things, and silently preferring one of them is how a
    // baseline stops being a baseline.
    let mut older = Vec::new();
    if args.no_offload {
        older.push("--no-offload".to_string());
    }
    if args.cpu_device_backend != "local" {
        older.push(format!("--cpu-device-backend={}", args.cpu_device_backend));
    }
    if !older.is_empty() {
        return Err(format!(
            "{} and {} are two spellings of a device set; give one. `--cpu` is \
             `--no-offload`, and `--gpu` is `--no-offload --cpu-device-backend=vulkan`.",
            set.spelling(),
            older.join(" ")
        ));
    }
    set.runtime_contract()?;

    if set
        == (DeviceSet {
            npu: false,
            cpu: true,
            gpu: false,
        })
    {
        common.no_offload = true;
    } else if set
        == (DeviceSet {
            npu: false,
            cpu: false,
            gpu: true,
        })
    {
        common.no_offload = true;
        common.cpu_device_backend = "vulkan".to_string();
        if args.cpu_device_name == crate::spec::SPEC_CPU_DEVICE {
            common.cpu_device_name = GPU_DEVICE_NAME.to_string();
        }
        // Last among the pass-through flags, which is where the old form
        // writes it (the spike's commands, tools/mixed_device_gate.py), so the
        // recorded flags come out in the same order. A target the user passes
        // through themselves is theirs to choose.
        if !args
            .iree_flags
            .iter()
            .any(|flag| flag.starts_with("--iree-vulkan-target="))
        {
            common
                .iree_flags
                .push(format!("--iree-vulkan-target={GPU_VULKAN_TARGET}"));
        }
    }
    // `--npu --cpu` and `--npu` compile exactly like the default; `--npu`
    // adds a refusal after placement (`unclaimed_dispatches`).
    Ok(Resolved { common, set })
}

/// A dispatch that `--npu` has nowhere to put.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unclaimed {
    /// The dispatch's entry point, as IREE named it.
    pub entry_point: String,
    /// The ONNX nodes (or file positions, for an input without names) the
    /// dispatch's location says it came from.
    pub nodes: Vec<String>,
}

/// Every `flow.dispatch` the pin placed on `cpu_device`, with the nodes in
/// its location. Runs right after the pin, before locations are stripped.
pub fn unclaimed_dispatches(
    api: &MlirApi,
    module: MlirOperation,
    cpu_device: &str,
) -> Vec<Unclaimed> {
    struct Walk<'a> {
        api: &'a MlirApi,
        wanted: String,
        found: Vec<Unclaimed>,
    }

    unsafe extern "C" fn callback(op: MlirOperation, user_data: *mut c_void) -> u32 {
        let walk = unsafe { &mut *user_data.cast::<Walk<'_>>() };
        let api = walk.api;
        let name =
            unsafe { (api.mlirIdentifierStr)((api.mlirOperationGetName)(op)).to_owned_string() };
        if name == "flow.dispatch" {
            let affinity = unsafe {
                (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("stream.affinity"))
            };
            if !affinity.is_null() && print_attribute(api, affinity) == walk.wanted {
                let entry = unsafe {
                    (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new("entry_points"))
                };
                let entry_point = if entry.is_null() {
                    "?".to_string()
                } else {
                    // `[@executable::@export]`: the export alone names it.
                    let printed = print_attribute(api, entry);
                    let inner = printed.trim_matches(|c| c == '[' || c == ']');
                    inner.rsplit("::").next().unwrap_or(inner).to_string()
                };
                let mut nodes = Vec::new();
                location_names(
                    api,
                    unsafe { (api.mlirOperationGetLocation)(op) },
                    &mut nodes,
                );
                walk.found.push(Unclaimed { entry_point, nodes });
            }
        }
        crate::compiler::mlir::WALK_ADVANCE
    }

    let mut walk = Walk {
        api,
        wanted: format!("#hal.device.affinity<@{cpu_device}>"),
        found: Vec::new(),
    };
    unsafe {
        (api.mlirOperationWalk)(
            module,
            callback,
            (&mut walk as *mut Walk<'_>).cast(),
            crate::compiler::mlir::WALK_PRE_ORDER,
        )
    };
    walk.found
}

fn print_attribute(api: &MlirApi, attr: MlirAttribute) -> String {
    unsafe extern "C" fn append(piece: MlirStringRef<'static>, user_data: *mut c_void) {
        let out = unsafe { &mut *user_data.cast::<String>() };
        out.push_str(&unsafe { piece.to_owned_string() });
    }
    let mut out = String::new();
    unsafe { (api.mlirAttributePrint)(attr, append, (&mut out as *mut String).cast()) };
    out
}

/// The names a location carries, in order and without repeats: each
/// `NameLoc`'s name, each fused member's, a call site's callee; a file
/// position as `file:line:col` when there is no name around it.
fn location_names(api: &MlirApi, loc: MlirLocation, out: &mut Vec<String>) {
    let mut push = |name: String| {
        if !name.is_empty() && !out.contains(&name) {
            out.push(name);
        }
    };
    unsafe {
        if (api.mlirLocationIsAName)(loc) {
            push((api.mlirIdentifierStr)((api.mlirLocationNameGetName)(loc)).to_owned_string());
        } else if (api.mlirLocationIsAFused)(loc) {
            let count = (api.mlirLocationFusedGetNumLocations)(loc) as usize;
            let mut members = vec![MlirLocation::null(); count];
            (api.mlirLocationFusedGetLocations)(loc, members.as_mut_ptr());
            for member in members {
                location_names(api, member, out);
            }
        } else if (api.mlirLocationIsACallSite)(loc) {
            location_names(api, (api.mlirLocationCallSiteGetCallee)(loc), out);
        } else if (api.mlirLocationIsAFileLineColRange)(loc) {
            let file = (api.mlirIdentifierStr)((api.mlirLocationFileLineColRangeGetFilename)(loc))
                .to_owned_string();
            push(format!(
                "{file}:{}:{}",
                (api.mlirLocationFileLineColRangeGetStartLine)(loc),
                (api.mlirLocationFileLineColRangeGetStartColumn)(loc)
            ));
        }
    }
}

/// The `--npu` refusal: every dispatch left for a CPU and the nodes in it.
pub fn npu_only_failure(unclaimed: &[Unclaimed]) -> String {
    let mut text = format!(
        "--npu: {} dispatch(es) have no device in this set; the NPU does not run them \
         and no CPU was asked for. Add --cpu to place them there.\n",
        unclaimed.len()
    );
    for dispatch in unclaimed {
        let nodes = if dispatch.nodes.is_empty() {
            "no location".to_string()
        } else {
            dispatch.nodes.join(", ")
        };
        text.push_str(&format!("  {}: {}\n", dispatch.entry_point, nodes));
    }
    text.pop();
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn set(npu: bool, gpu: bool, cpu: bool) -> DeviceSet {
        DeviceSet { npu, gpu, cpu }
    }

    #[test]
    fn contract_three_allows_exactly_the_measured_sets() {
        for allowed in [
            set(true, false, true),
            set(false, false, true),
            set(false, true, false),
            set(true, false, false),
        ] {
            allowed
                .runtime_contract()
                .unwrap_or_else(|e| panic!("{allowed:?}: {e}"));
        }
        let err = set(false, true, true).runtime_contract().unwrap_err();
        assert!(
            err.contains("`--gpu --cpu`") && err.contains("board gate"),
            "{err}"
        );
        for crashes in [set(true, true, false), set(true, true, true)] {
            let err = crashes.runtime_contract().unwrap_err();
            assert!(err.contains("segfaults"), "{err}");
        }
    }

    fn parse(extra: &[&str]) -> CommonArgs {
        use clap::Parser;
        let mut argv = vec![
            "rocket-compiler",
            "compile",
            "--input",
            "m.mlir",
            "--output",
            "m.vmfb",
        ];
        argv.extend_from_slice(extra);
        match crate::cli::Cli::try_parse_from(argv).unwrap().command {
            crate::cli::Command::Compile(args) => args.common,
            crate::cli::Command::Audit(_) => unreachable!(),
        }
    }

    /// Each set resolves to the very arguments its old spelling parses to;
    /// that is what makes the two build the same bytes.
    #[test]
    fn each_set_resolves_to_its_old_spelling() {
        let same = |new: &[&str], old: &[&str]| {
            let new = resolve(&parse(new)).unwrap().common;
            let old = resolve(&parse(old)).unwrap().common;
            assert_eq!(new.no_offload, old.no_offload);
            assert_eq!(new.cpu_device_backend, old.cpu_device_backend);
            assert_eq!(new.cpu_device_name, old.cpu_device_name);
            assert_eq!(new.rocket_device_name, old.rocket_device_name);
            assert_eq!(new.iree_flags, old.iree_flags);
        };
        same(&["--npu", "--cpu"], &[]);
        same(&["--cpu"], &["--no-offload"]);
        same(
            &["--gpu", "--iree-flag=--iree-opt-level=O2"],
            &[
                "--no-offload",
                "--cpu-device-backend=vulkan",
                "--cpu-device-name=gpu_device",
                "--iree-flag=--iree-opt-level=O2",
                "--iree-flag=--iree-vulkan-target=valhall3",
            ],
        );
    }

    #[test]
    fn a_vulkan_target_passed_through_is_kept() {
        let common = resolve(&parse(&[
            "--gpu",
            "--iree-flag=--iree-vulkan-target=valhall4",
        ]))
        .unwrap()
        .common;
        assert_eq!(common.iree_flags, vec!["--iree-vulkan-target=valhall4"]);
    }

    #[test]
    fn a_set_and_an_old_spelling_together_are_refused() {
        let err = resolve(&parse(&["--npu", "--cpu", "--no-offload"]))
            .err()
            .unwrap();
        assert!(err.contains("two spellings"), "{err}");
        let err = resolve(&parse(&["--cpu", "--cpu-device-backend=vulkan"]))
            .err()
            .unwrap();
        assert!(err.contains("--cpu-device-backend=vulkan"), "{err}");
        // The old spellings on their own still work.
        assert!(resolve(&parse(&["--no-offload"])).is_ok());
    }

    #[test]
    fn npu_alone_compiles_like_the_default_and_is_marked() {
        let resolved = resolve(&parse(&["--npu"])).unwrap();
        assert!(resolved.set.npu_only());
        assert!(!resolved.common.no_offload);
        assert!(!resolve(&parse(&[])).unwrap().set.npu_only());
    }

    #[test]
    fn spelling_follows_flag_order() {
        assert_eq!(DeviceSet::DEFAULT.spelling(), "--npu --cpu");
        assert_eq!(set(true, true, true).spelling(), "--npu --gpu --cpu");
    }

    #[test]
    fn the_npu_refusal_names_every_dispatch_and_its_nodes() {
        let text = npu_only_failure(&[
            Unclaimed {
                entry_point: "@main$async_dispatch_3_softmax_10xf32".to_string(),
                nodes: vec!["/head/Softmax".to_string()],
            },
            Unclaimed {
                entry_point: "@d".to_string(),
                nodes: vec![],
            },
        ]);
        assert!(text.starts_with("--npu: 2 dispatch(es)"), "{text}");
        assert!(text.contains("softmax_10xf32: /head/Softmax"), "{text}");
        assert!(text.ends_with("@d: no location"), "{text}");
    }
}
