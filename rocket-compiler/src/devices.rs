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
//! | `--npu --gpu` | `--cpu-device-backend=vulkan --cpu-device-name=gpu_device --iree-flag=--iree-vulkan-target=valhall3` |
//! | `--gpu --cpu` | `--no-offload --iree-flag=--iree-vulkan-target=valhall3`, plus a third target device, `gpu_device=vulkan` (Phase 4) |
//! | `--npu --gpu --cpu` | the default, plus `gpu_device=vulkan` and `--iree-flag=--iree-vulkan-target=valhall3` (Phase 4) |
//!
//! `--gpu --cpu` is the one set with no older spelling: the GPU is a section
//! device beside the CPU fallback, so the module has two devices off the NPU.
//! Only the nodes a `--place 'gpu ...'` rule names run on the GPU;
//! `rocket-assign-sections` puts transfers on their boundaries and links the
//! two devices, and the pin puts their dispatches on `@gpu_device`.
//!
//! The other sets are refused by contract 3, the runtime table below, which
//! names what each one is missing. A row flips only when a board gate passes.
//!
//! A set never leaves a device it did not ask for in the module. `--cpu` can
//! be byte-identical to `--no-offload` and still keep that promise because
//! IREE drops a device nothing is placed on: a `--no-offload` module has no
//! `rocket` reference left and runs with `--device=local-task` alone.

use crate::{options::CommonArgs, sections::Dispatch};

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
        match (self.npu, self.gpu, self.cpu) {
            (true, false, true) | (false, false, true) | (true, false, false) => Ok(()),
            (false, true, false) => Ok(()),
            // Phase 4: the Rocket HAL stages the Vulkan buffers IREE hands it
            // (tools/mixed_device_gate.py, both cases, on the board).
            (true, true, false) => Ok(()),
            // Phase 4: GPU sections beside the CPU, once patch 0001 flushes
            // local-task's mappings and patch 0004 has local-task take Vulkan
            // buffers (tools/gpu_cpu_section_gate.py, on the board).
            (false, true, true) => Ok(()),
            // Phase 4: all three (the same gate's NPU arms).
            (true, true, true) => Ok(()),
            (false, false, false) => unreachable!("an empty set is the default set"),
        }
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
    } else if set.gpu && set.cpu {
        // `--gpu --cpu`: the CPU stays the fallback, and the GPU is a third
        // target device that only sections reach.
        common.no_offload = !set.npu;
        common.gpu_section_device = Some(GPU_DEVICE_NAME.to_string());
        push_vulkan_target(&mut common, args);
    } else if set.gpu && !set.cpu {
        // `--gpu`, and `--npu --gpu`: what the NPU does not take goes to the
        // GPU, as it would go to the CPU in the default set.
        common.no_offload = !set.npu;
        common.cpu_device_backend = "vulkan".to_string();
        if args.cpu_device_name == crate::spec::SPEC_CPU_DEVICE {
            common.cpu_device_name = GPU_DEVICE_NAME.to_string();
        }
        push_vulkan_target(&mut common, args);
    }
    // `--npu --cpu` and `--npu` compile exactly like the default; `--npu`
    // adds a refusal after placement (`unclaimed_dispatches`).
    Ok(Resolved { common, set })
}

/// The GPU profile's Vulkan target, last among the pass-through flags, which
/// is where the old form writes it (the spike's commands,
/// tools/mixed_device_gate.py), so the recorded flags come out in the same
/// order. A target the user passes through themselves is theirs to choose.
fn push_vulkan_target(common: &mut CommonArgs, args: &CommonArgs) {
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

/// The `--npu` refusal: every dispatch left for a CPU and the nodes in it.
pub fn npu_only_failure(unclaimed: &[&Dispatch]) -> String {
    let mut text = format!(
        "--npu: {} dispatch(es) have no device in this set; the NPU does not run them \
         and no CPU was asked for. Add --cpu to place them there.\n",
        unclaimed.len()
    );
    for dispatch in unclaimed {
        text.push_str(&format!(
            "  {}: {}\n",
            dispatch.entry_point,
            dispatch.describe()
        ));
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
            set(true, true, false),
            set(false, true, true),
            set(true, true, true),
        ] {
            allowed
                .runtime_contract()
                .unwrap_or_else(|e| panic!("{allowed:?}: {e}"));
        }
    }

    /// The options `extra` spells, over the defaults: the device flags and
    /// the old spellings these tests compare them with.
    fn parse(extra: &[&str]) -> CommonArgs {
        let mut common = crate::tests::common_args(
            "rocket_device",
            "cpu_device",
            crate::options::DEFAULT_TARGET_TRIPLE,
        );
        for arg in extra {
            let (name, value) = arg.split_once('=').unwrap_or((arg, ""));
            match name {
                "--npu" => common.npu = true,
                "--cpu" => common.cpu = true,
                "--gpu" => common.gpu = true,
                "--no-offload" => common.no_offload = true,
                "--cpu-device-backend" => common.cpu_device_backend = value.to_string(),
                "--cpu-device-name" => common.cpu_device_name = value.to_string(),
                "--iree-flag" => common.iree_flags.push(value.to_string()),
                other => panic!("parse: {other} is not one this test spells"),
            }
        }
        common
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
        // The mixed-device gate's `mixed` arm.
        same(
            &["--npu", "--gpu"],
            &[
                "--cpu-device-backend=vulkan",
                "--cpu-device-name=gpu_device",
                "--iree-flag=--iree-vulkan-target=valhall3",
            ],
        );
    }

    /// `--gpu --cpu` has no older spelling: the CPU arm's flags, the GPU as a
    /// section device, and the Vulkan target.
    #[test]
    fn gpu_and_cpu_keep_the_cpu_as_fallback() {
        let common = resolve(&parse(&["--gpu", "--cpu"])).unwrap().common;
        assert!(common.no_offload);
        assert_eq!(common.cpu_device_backend, "local");
        assert_eq!(common.cpu_device_name, crate::spec::SPEC_CPU_DEVICE);
        assert_eq!(common.gpu_section_device.as_deref(), Some(GPU_DEVICE_NAME));
        assert_eq!(common.iree_flags, vec!["--iree-vulkan-target=valhall3"]);
        for alone in [&["--gpu"][..], &["--npu", "--gpu"], &["--cpu"], &[]] {
            assert_eq!(
                resolve(&parse(alone)).unwrap().common.gpu_section_device,
                None
            );
        }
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
        let named = Dispatch {
            device: "cpu_device".to_string(),
            entry_point: "@main$async_dispatch_3_softmax_10xf32".to_string(),
            executable: String::new(),
            nodes: vec!["/head/Softmax".to_string()],
            body_nodes: vec![],
            positions: vec![],
            function: String::new(),
        };
        let bare = Dispatch {
            device: "cpu_device".to_string(),
            entry_point: "@d".to_string(),
            executable: String::new(),
            nodes: vec![],
            body_nodes: vec![],
            positions: vec![],
            function: String::new(),
        };
        let text = npu_only_failure(&[&named, &bare]);
        assert!(text.starts_with("--npu: 2 dispatch(es)"), "{text}");
        assert!(text.contains("softmax_10xf32: /head/Softmax"), "{text}");
        assert!(text.ends_with("@d: no location"), "{text}");
    }
}
