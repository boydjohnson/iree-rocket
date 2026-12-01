//! `iree_hal_device_vtable_t`. `create` opens `/dev/accel/accel0` and
//! wires up the sub-objects (allocator, proactor-from-pool, the NPU worker
//! pool); `queue_execute` is the real dispatch path: it queues the command
//! buffer to a worker (`pool.rs`), which waits on `wait_semaphore_list`,
//! pulls the regcmd program `command_buffer::dispatch` recorded, writes it
//! to a GEM buffer, `SUBMIT`s, blocks in `PREP_BO`, then signals
//! `signal_semaphore_list` -- the synchronous pattern from
//! `local_sync/sync_device.c` that this crate's research phase identified
//! as the right model for a driver whose only completion signal is a
//! blocking ioctl rather than a native timeline/fence primitive, moved off
//! the caller's thread.

use std::{
    os::fd::AsRawFd,
    sync::Mutex,
    time::{Duration, Instant},
};

use crate::{
    bindings::{
        iree_allocator_t, iree_const_byte_span_t, iree_device_size_t, iree_hal_alloca_flags_t,
        iree_hal_allocator_t, iree_hal_buffer_binding_table_t, iree_hal_buffer_params_t,
        iree_hal_buffer_ref_list_t, iree_hal_buffer_t, iree_hal_channel_params_t,
        iree_hal_channel_provider_t, iree_hal_channel_t, iree_hal_command_buffer_mode_t,
        iree_hal_command_buffer_t, iree_hal_command_category_t, iree_hal_copy_flags_t,
        iree_hal_dealloca_flags_t, iree_hal_device_capabilities_t, iree_hal_device_create_params_t,
        iree_hal_device_external_capture_options_t, iree_hal_device_profiling_options_t,
        iree_hal_device_t, iree_hal_device_topology_info_t, iree_hal_device_vtable_t,
        iree_hal_dispatch_config_t, iree_hal_dispatch_flags_t, iree_hal_event_flags_t,
        iree_hal_event_t, iree_hal_executable_cache_t, iree_hal_executable_function_t,
        iree_hal_executable_t, iree_hal_execute_flags_t, iree_hal_external_file_flags_t,
        iree_hal_file_t, iree_hal_fill_flags_t, iree_hal_host_call_context_t,
        iree_hal_host_call_flag_bits_e_IREE_HAL_HOST_CALL_FLAG_NON_BLOCKING,
        iree_hal_host_call_flags_t, iree_hal_host_call_t, iree_hal_memory_access_t,
        iree_hal_pool_t, iree_hal_queue_affinity_t, iree_hal_queue_pool_backend_t,
        iree_hal_read_flags_t, iree_hal_resource_t,
        iree_hal_semaphore_compatibility_bits_t_IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL,
        iree_hal_semaphore_compatibility_t, iree_hal_semaphore_flags_t, iree_hal_semaphore_list_t,
        iree_hal_semaphore_t, iree_hal_topology_edge_t, iree_hal_update_flags_t,
        iree_hal_write_flags_t, iree_host_size_t, iree_io_file_handle_t,
        iree_status_code_e_IREE_STATUS_DEADLINE_EXCEEDED, iree_status_code_e_IREE_STATUS_DEFERRED,
        iree_status_code_e_IREE_STATUS_INTERNAL, iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT,
        iree_status_code_e_IREE_STATUS_UNAVAILABLE, iree_status_t, iree_string_view_t,
        iree_timeout_t, iree_timeout_type_e_IREE_TIMEOUT_ABSOLUTE,
    },
    buffer::RocketBuffer,
    status,
};
use iree_rocket_hal::rocket::{
    api::{DRM_IOCTL_BASE, drm_version},
    device as rocket_device,
    tensor_layout::{
        compact_atomic_output, compact_atomic_output_rect, compact_tiled_accumulator_output,
    },
};

const DEVICE_PATH: &str = "/dev/accel/accel0";
const DISPATCH_COMPLETION_TIMEOUT_NS: u64 = 10_000_000_000;

/// Wall time above which a completed dispatch is treated as a job the
/// kernel's watchdog killed, and the result refused.
///
/// `PREP_BO` is not a completion check. It waits on the output BO's
/// `dma_resv` fence, and when the RK3588 watchdog gives up on a hung NPU
/// job it resets the core and signals that fence **with an error** -- which
/// is still signalled. So the ioctl returns success, `DISPATCH_COMPLETION_
/// TIMEOUT_NS` is never approached, and the caller receives an output
/// buffer the DPU wrote part of, or none of, with nothing to distinguish it
/// from a real result. Before this check, a hung job during a real
/// inference silently produced wrong logits.
///
/// A wall clock is the only thing that separates the two, and it separates
/// them by two orders of magnitude. The watchdog fires at the driver's
/// 500 ms `JOB_TIMEOUT_MS` plus a scheduler tick. Healthy dispatches,
/// measured on planck 2026-09-03:
///
/// ```text
///   3.13 ms   slowest of MobileNetV2 fp16's 54 real dispatches
///   58.5 ms   slowest in this repo's hardware ladders (226x226, 28 tiles)
///   ~500 ms   a job the watchdog killed
/// ```
///
/// The floor is higher than the test harness's 150 ms because production
/// shapes are less bounded than a ladder's, and because the costs are
/// asymmetric: too low turns a slow-but-correct dispatch into a spurious
/// inference failure, too high lets a killed job return wrong results. At
/// 250 ms it keeps an 80x margin over real model dispatches and 4x over
/// the worst ladder shape, and still lands at half the watchdog.
///
/// Verified free of false positives over 12 consecutive `iree-run-module`
/// runs of `mnv2.fp16.vmfb`. Re-check the margin on a new model with
/// `ROCKET_DISPATCH_TIMES=1` rather than assuming it carried over.
const HUNG_JOB_DISPATCH_FLOOR: Duration = Duration::from_millis(250);

/// Whether to print every dispatch's wall time (`ROCKET_DISPATCH_TIMES=1`).
///
/// The margin under [`HUNG_JOB_DISPATCH_FLOOR`] is only as good as the
/// shapes it was measured against, and a real model's are not this repo's
/// ladders. This is how to check the margin on a new model rather than
/// trust it, and it is read once because a per-dispatch `getenv` would sit
/// in the inference loop.
fn dispatch_times_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ROCKET_DISPATCH_TIMES").is_ok_and(|value| value != "0"))
}

/// Whether to dwell before *every* dispatch, not just the one transition
/// [`needs_depthwise_to_dense_quiescence`] covers (`ROCKET_QUIESCE_ALL=1`).
///
/// A falsification probe for "the hardware needs longer to settle between
/// dispatches of different kinds". Used to rule that out as the cause of the
/// `Int8Accumulator` -> `Fp16` hang (ISSUES.md C8): forcing the dwell
/// everywhere changed nothing, while costing a measurable ~1.2 ms per
/// dispatch, which is how the knob was confirmed live rather than assumed.
fn quiesce_all_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ROCKET_QUIESCE_ALL").is_ok_and(|value| value != "0"))
}

/// Whether to dwell [`DEPTHWISE_TO_DENSE_QUIESCENCE`] between a depthwise
/// completion and the next dense submit (`ROCKET_QUIESCE_DEPTHWISE=1`).
/// **Off by default since 2026-11-24**; the knob stays to put the old
/// behaviour back for a bisect.
///
/// The dwell guarded "a dense job after a depthwise one intermittently writes
/// only its first 16 channels". No failure rate was ever recorded, and the
/// report predates ISSUES.md C8's fix, whose root cause (BRDMA fetching on a
/// path with no consumer) produced the same family of symptom.
///
/// **What removed it** was `depthwise_to_dense_transition_campaign` in
/// iree-rocket-hal/tests/dpu_mode_multicore_hw.rs, on `orangepi` (Armbian
/// 7.3.5 rocket + the PPU, 600 MHz and reset patches): 10000 rounds of each
/// of three depthwise -> dense pairs (MobileNetV2's original 3x3 s2 pair,
/// and ConvNeXt-T's 7x7 depthwise -> pwconv1 at stages 1 and 3), each run two
/// ways -- two jobs with the dense SUBMIT issued the instant the depthwise
/// PREP_BO returns, and one job whose dense tasks the kernel's IRQ thread
/// starts microseconds after the depthwise task retires, tighter than any
/// path through this driver. Every depthwise and dense output was checked
/// exactly; the depthwise one from a copy taken right at its fence, so an
/// early fence would show as an unwritten tail.
///
/// ```text
///   60000 transitions, 0 wrong outputs, 0 NPU timeouts
///     500 ConvNeXt-T fp16 inferences without the dwell (18 transitions
///         each, 9000 in all), every output bit-identical to a dwell-on one
/// ```
///
/// With the earlier campaigns (~2020 transitions, 2026-09-05 and -10) that is
/// ~71000 without a failure: the rule of three bounds the rate at ~0.004%
/// per transition, against the ~0.15% the dwell was kept for. Whether a conv
/// can retire on a PPU bit (agent-docs/open-questions.md 1.1.2) is still not
/// known; the campaign says only that no transition this driver makes shows
/// the hazard.
///
/// It cost ConvNeXt-T fp16 ~9 ms of 103 and the fp16 MobileNetV2 depthwise
/// arm 17 ms per inference (`quiesce` in `ROCKET_PROFILE`).
fn depthwise_quiesce_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("ROCKET_QUIESCE_DEPTHWISE").is_ok_and(|value| value != "0"))
}

/// Whether to leak every per-tile regcmd BO rather than closing it
/// (`ROCKET_LEAK_REGCMD=1`).
///
/// The other falsification probe for C8: a leaked BO's GEM handle and IOVA are
/// never recycled, so if a dispatch hangs because it references memory some
/// later allocation reclaimed, leaking makes the hang go away. It did not.
/// Diagnostic only -- this leaks for the life of the process.
fn leak_regcmd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ROCKET_LEAK_REGCMD").is_ok_and(|value| value != "0"))
}

/// Whether to print the set of registers each dispatch programs
/// (`ROCKET_DUMP_REGSET=1`).
///
/// Answers "does the shorter program leave something the longer one set?"
/// without reading either emitter: diff the printed sets. For C8 both the fp16
/// and the int8-accumulator program turned out to write exactly the same 126
/// registers, which is what moved the search off the regcmd entirely.
fn dump_regset_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ROCKET_DUMP_REGSET").is_ok_and(|value| value != "0"))
}

/// `ROCKET_PRE_POOL_DWELL_MS=<n>`: sleep before every non-DPU (pooling) job.
/// ISSUES C16 diagnostic -- a dwell past the cores' autosuspend delay lets a
/// poisoned core power-cycle, which is what cleared C8's per-core state.
fn pre_pool_dwell() -> Option<Duration> {
    static DWELL: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *DWELL.get_or_init(|| {
        std::env::var("ROCKET_PRE_POOL_DWELL_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .map(Duration::from_millis)
    })
}

/// Completed-interrupt counts per NPU core, from `/proc/interrupts`, in core
/// order. Read only under `ROCKET_DISPATCH_TIMES`.
fn npu_irq_counts() -> Vec<u64> {
    std::fs::read_to_string("/proc/interrupts")
        .unwrap_or_default()
        .lines()
        .filter(|line| line.contains(".npu"))
        .map(|line| {
            line.split_whitespace()
                .skip(1)
                .take_while(|field| field.chars().all(|c| c.is_ascii_digit()))
                .filter_map(|field| field.parse::<u64>().ok())
                .sum()
        })
        .collect()
}

/// Which cores raised interrupts between two readings, e.g. `c0` or
/// `c0+c1`; `?` when none did (a job the watchdog killed raises none).
fn cores_between(before: &[u64], after: &[u64]) -> String {
    let cores: Vec<String> = before
        .iter()
        .zip(after)
        .enumerate()
        .filter(|(_, (b, a))| a > b)
        .map(|(core, _)| format!("c{core}"))
        .collect();
    if cores.is_empty() {
        "?".to_string()
    } else {
        cores.join("+")
    }
}

/// Whether to submit every tile as its own single-task job, as this driver
/// did before ISSUES C4 was retested (`ROCKET_JOB_PER_TILE=1`). For an A/B
/// against the default of one multi-task job per file, and for bisecting a
/// failure that might be the kernel's task-to-task transition.
fn job_per_tile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ROCKET_JOB_PER_TILE").is_ok_and(|value| value != "0"))
}

/// Partitions a dispatch's task indices into the jobs to submit: one job per
/// file, holding that file's tasks in their original order, with files in
/// order of first appearance. `job_per_tile` gives every task its own job.
///
/// Order within a file is the only order that matters: a job's tasks run in
/// sequence on one core, and a task may read what an earlier one wrote (the
/// epilogue-add EW task reads the conv tiles' output). Across files nothing
/// can depend on anything, because a job may only name its own file's BOs.
fn submit_groups(
    targets: &[crate::command_buffer::TaskTarget],
    job_per_tile: bool,
) -> Vec<Vec<usize>> {
    if job_per_tile {
        return (0..targets.len()).map(|task| vec![task]).collect();
    }
    let mut groups: Vec<(std::os::fd::RawFd, Vec<usize>)> = Vec::new();
    for (task, target) in targets.iter().enumerate() {
        match groups.iter_mut().find(|(fd, _)| *fd == target.fd) {
            Some((_, tasks)) => tasks.push(task),
            None => groups.push((target.fd, vec![task])),
        }
    }
    groups.into_iter().map(|(_, tasks)| tasks).collect()
}

/// Short label for a dispatch's precision, for the diagnostic prints above.
fn precision_label(precision: Option<iree_rocket_hal::rocket::conv::Precision>) -> &'static str {
    use iree_rocket_hal::rocket::conv::Precision;
    match precision {
        Some(Precision::Fp16) => "fp16",
        Some(Precision::Int8Accumulator(_)) => "int8acc",
        Some(_) => "other",
        None => "none",
    }
}

/// FNV-1a over every task's program words.
///
/// Two executions with the same hash ran the same program, which is what
/// separates "the emitter produced something different this time" from "the
/// device was left in a different state". C8 is the latter: the hash is
/// identical across the execution that works and the one that hangs.
fn program_hash(tasks: &[Vec<iree_rocket_hal::rocket::builders::RegCmd>]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for task in tasks {
        for cmd in task {
            for byte in cmd.0.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

// nr=0x00 is generic DRM_IOCTL_VERSION, not rocket-specific -- see
// rkt-test.rs's identical use of this pattern.
nix::ioctl_readwrite!(drm_get_version, DRM_IOCTL_BASE, 0x00, drm_version);

const EXPECTED_DRIVER_NAME: &[u8] = b"rocket";

/// `/dev/accel/accel0` is a generic DRM accel-subsystem path -- nothing
/// guarantees the node at that path is actually bound to the mainline
/// `rocket` driver rather than some other accelerator's DRM node (e.g. an
/// Intel NPU's `intel_vpu` driver on a dev laptop, which registers under
/// the exact same `/dev/accel/accel0` path). Opening it always succeeds
/// either way, so `std::fs::File::open` alone can't tell them apart --
/// only a DRM_IOCTL_VERSION round-trip (same identification strategy
/// librknnrt.so itself uses to find "rknpu" among `/dev/dri/cardN`, see
/// NOTES.md) can. Sending our rocket-specific ioctls to an unrelated
/// driver's ioctl handler is exactly what caused CTS's buffer/
/// command_buffer suites to abort the whole test process on such hosts
/// (`iree_rocket_hal::rocket::device::Buffer::new`'s `.expect(...)` on an
/// unexpected ioctl failure) instead of the intended, gracefully-skipped
/// UNAVAILABLE outcome.
fn is_rocket_device(file: &std::fs::File) -> bool {
    let fd = file.as_raw_fd();
    let mut version = drm_version {
        version_major: 0,
        version_minor: 0,
        version_patchlevel: 0,
        name_len: 0,
        name: std::ptr::null_mut(),
        date_len: 0,
        date: std::ptr::null_mut(),
        desc_len: 0,
        desc: std::ptr::null_mut(),
    };
    if unsafe { drm_get_version(fd, &mut version) }.is_err() {
        return false;
    }
    let mut name_buf = vec![0u8; version.name_len as usize];
    version.name = name_buf.as_mut_ptr() as *mut std::os::raw::c_char;
    if unsafe { drm_get_version(fd, &mut version) }.is_err() {
        return false;
    }
    name_buf.truncate(version.name_len as usize);
    name_buf == EXPECTED_DRIVER_NAME
}

/// What every `iree_hal_device_t*` this driver hands out actually points
/// to. Opaque base type, `resource` at offset 0.
#[repr(C)]
pub struct RocketDevice {
    pub resource: iree_hal_resource_t,
    pub host_allocator: iree_allocator_t,
    pub identifier: Vec<u8>,
    pub file: std::fs::File,
    pub device_allocator: *mut iree_hal_allocator_t,
    pub proactor_pool: *mut crate::bindings::iree_async_proactor_pool_t,
    pub proactor: *mut crate::bindings::iree_async_proactor_t,
    /// Zeroed (not part of a topology) until `assign_topology_info` is
    /// called by `iree_hal_device_group_builder_finalize` -- mirrors
    /// iree-null-driver-reference/device.c's `topology_info` field. Does
    /// NOT retain/register with `topology_info.frontier.tracker` (unlike
    /// the null driver) -- frontier_tracker.h isn't in this crate's
    /// bindgen allowlist (see build.rs) and nothing exercised by this
    /// driver today needs cross-device causal tracking. Revisit if/when
    /// multi-device topologies or real frontier-based sync matter.
    pub topology_info: crate::bindings::iree_hal_device_topology_info_t,
    /// When the last depthwise job on any context completed -- the one
    /// hardware transition that needs a dwell, see `DEPTHWISE_TO_DENSE_QUIESCENCE`.
    /// Device-global on purpose: userspace cannot see which core a context's
    /// job landed on (MULTICORE.md §5.6).
    dpu_hazard: Mutex<DpuHazard>,
    /// The NPU worker threads every `queue_execute` hands its command buffer
    /// to. Context 0 is a dup of `file`; see `pool.rs`.
    pool: crate::pool::WorkerPool,
    /// The slab provider and notification explicit `iree_hal_pool_t`s are
    /// built from, created by the first `query_queue_pool_backend`.
    pool_backend: Mutex<Option<crate::pool_backend::PoolBackend>>,
}

// The dwell once kept between a depthwise completion and the next dense
// submit, against a report that the dense job then intermittently wrote only
// its first 16 channels. Opt-in now (`ROCKET_QUIESCE_DEPTHWISE=1`): see
// `depthwise_quiesce_enabled` for the campaign that retired it.
const DEPTHWISE_TO_DENSE_QUIESCENCE: Duration = Duration::from_millis(1);

#[derive(Default)]
struct DpuHazard {
    last_depthwise_done: Option<Instant>,
}

/// How long a dense submit at `now` must still wait so that a full
/// `DEPTHWISE_TO_DENSE_QUIESCENCE` has passed since the last depthwise
/// completion. `None` when there is nothing to wait for. With several
/// contexts this is conservative -- the hazard is per DPU and the
/// depthwise may have run on another core -- and at one context it is the
/// old rule minus the part of the dwell that compaction already spent.
fn depthwise_to_dense_dwell(
    last_depthwise_done: Option<Instant>,
    next: Option<crate::command_buffer::DpuMode>,
    now: Instant,
) -> Option<Duration> {
    if next != Some(crate::command_buffer::DpuMode::Dense) {
        return None;
    }
    let done = last_depthwise_done?;
    let remaining =
        DEPTHWISE_TO_DENSE_QUIESCENCE.saturating_sub(now.saturating_duration_since(done));
    (!remaining.is_zero()).then_some(remaining)
}

unsafe fn cast(device: *mut iree_hal_device_t) -> *mut RocketDevice {
    device as *mut RocketDevice
}

/// Every `queue_*` op below is synchronous (this driver's only completion
/// signals are blocking ioctls, see module doc comment), so "queue order"
/// is enforced simply: block on every wait semaphore before doing any
/// work, then signal (or, on failure, fail) the signal list after. Shared
/// by the NPU worker (`pool.rs`, on behalf of `queue_execute`) and every
/// `queue_alloca`/`queue_dealloca`/`queue_fill`/`queue_update`/
/// `queue_copy`/`queue_host_call` below.
pub(crate) unsafe fn wait_all(list: iree_hal_semaphore_list_t) -> iree_status_t {
    let infinite = iree_timeout_t {
        type_: iree_timeout_type_e_IREE_TIMEOUT_ABSOLUTE,
        nanos: i64::MAX, // IREE_TIME_INFINITE_FUTURE
    };
    unsafe {
        for i in 0..list.count as isize {
            let sem = *list.semaphores.offset(i);
            let value = *list.payload_values.offset(i);
            let st = crate::bindings::iree_hal_semaphore_wait(sem, value, infinite, 0);
            if !st.is_null() {
                return st;
            }
        }
    }
    status::ok()
}

pub(crate) unsafe fn signal_all(list: iree_hal_semaphore_list_t) -> iree_status_t {
    unsafe { crate::bindings::iree_hal_semaphore_list_signal(list, std::ptr::null()) }
}

pub(crate) unsafe fn fail_all(list: iree_hal_semaphore_list_t, failure: iree_status_t) {
    // A failed semaphore keeps only the status code: whoever waits on it --
    // `hal.fence.await`, another device's queue -- reports a bare
    // `FAILED_PRECONDITION` with no file, line or message. The message is
    // printed here, once, because nothing downstream of this can.
    eprintln!("rocket: queue operation failed: {}", unsafe {
        status::describe(failure)
    });
    unsafe { crate::bindings::iree_hal_semaphore_list_fail(list, failure) }
}

/// Wraps a `!Send` value (almost always a raw pointer into IREE's C
/// object graph) so it can move into a thread spawned by
/// `run_after_wait`. Sound here because every value this wraps is either
/// a refcounted HAL object retained before crossing the thread boundary
/// (see the `iree_hal_*_retain` calls at each `run_after_wait` call site)
/// or plain data with no aliasing concerns (byte buffers, small
/// `Copy` structs) that has already been deep-copied out of caller-owned
/// memory.
struct AssertSend<T>(T);
unsafe impl<T> Send for AssertSend<T> {}

impl<T> AssertSend<T> {
    /// Deliberately a method, not a `.0` field access: Rust's 2021+
    /// disjoint-closure-capture rules see straight through a bare `.0`
    /// projection and capture just the inner (non-`Send`) field instead of
    /// the whole `AssertSend<T>` wrapper, silently defeating the `unsafe
    /// impl Send` above. A method call is opaque to that analysis and
    /// forces capture of the whole wrapper.
    fn into_inner(self) -> T {
        self.0
    }
}

/// Deep, retained copy of an `iree_hal_semaphore_list_t`. The original's
/// `semaphores`/`payload_values` arrays are typically stack-allocated in
/// the caller's own frame (e.g. CTS's `SemaphoreList` test helper) and
/// don't outlive the call that handed them to a `queue_*` vtable function
/// -- fine for `run_after_wait`'s synchronous fast path (same call, same
/// frame), fatal for its deferred path, whose background thread runs
/// after the call -- and the caller's frame -- may already have returned.
/// Retains every semaphore on construction and releases them on drop, so
/// the semaphore objects themselves also survive independent of whatever
/// the caller does with its own references in the meantime.
pub(crate) struct OwnedSemaphoreList {
    semaphores: Vec<*mut iree_hal_semaphore_t>,
    payload_values: Vec<u64>,
}

unsafe impl Send for OwnedSemaphoreList {}

impl OwnedSemaphoreList {
    pub(crate) unsafe fn new(list: iree_hal_semaphore_list_t) -> Self {
        // std::slice::from_raw_parts requires a non-null, aligned pointer
        // even for a zero-length slice -- an empty semaphore list (a
        // legitimate, common case: not every queue_* call needs to signal
        // or wait on anything) is typically {count: 0, semaphores: NULL,
        // payload_values: NULL}, which would be UB to hand to it directly.
        if list.count == 0 {
            return Self {
                semaphores: Vec::new(),
                payload_values: Vec::new(),
            };
        }
        let semaphores: Vec<*mut iree_hal_semaphore_t> =
            unsafe { std::slice::from_raw_parts(list.semaphores, list.count).to_vec() };
        let payload_values: Vec<u64> =
            unsafe { std::slice::from_raw_parts(list.payload_values, list.count).to_vec() };
        for &sem in &semaphores {
            unsafe { crate::bindings::iree_hal_semaphore_retain(sem) };
        }
        Self {
            semaphores,
            payload_values,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.semaphores.is_empty()
    }

    pub(crate) fn as_list(&mut self) -> iree_hal_semaphore_list_t {
        iree_hal_semaphore_list_t {
            count: self.semaphores.len() as iree_host_size_t,
            semaphores: self.semaphores.as_mut_ptr(),
            payload_values: self.payload_values.as_mut_ptr(),
        }
    }
}

/// What a `queue_dealloca` waits on before its buffer's memory is free: its
/// wait list (`buffer_cache.rs`). A `queue_alloca` handed that memory
/// earlier waits on it too.
pub(crate) type Frontier = OwnedSemaphoreList;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FrontierState {
    Reached,
    Pending,
    /// A semaphore failed: the waiting dealloca never runs.
    Failed,
}

impl OwnedSemaphoreList {
    /// Whether every semaphore has reached its value.
    pub(crate) fn state(&self) -> FrontierState {
        let mut state = FrontierState::Reached;
        for (&semaphore, &value) in self.semaphores.iter().zip(&self.payload_values) {
            let mut current = 0u64;
            let st = unsafe { crate::bindings::iree_hal_semaphore_query(semaphore, &mut current) };
            if !st.is_null() {
                unsafe { crate::bindings::iree_status_ignore(st) };
                return FrontierState::Failed;
            }
            if current & crate::bindings::IREE_HAL_SEMAPHORE_FAILURE_VALUE_STATUS_BIT as u64 != 0 {
                return FrontierState::Failed;
            }
            if current < value {
                state = FrontierState::Pending;
            }
        }
        state
    }

    /// Adds `other`'s semaphores to this list, taking over its references.
    pub(crate) fn absorb(&mut self, mut other: OwnedSemaphoreList) {
        self.semaphores.append(&mut other.semaphores);
        self.payload_values.append(&mut other.payload_values);
    }
}

impl Drop for OwnedSemaphoreList {
    fn drop(&mut self) {
        for &sem in &self.semaphores {
            unsafe { crate::bindings::iree_hal_semaphore_release(sem) };
        }
    }
}

/// Real IREE queue semantics: a `queue_*` call enqueues work against the
/// device queue and returns immediately -- it must not block the calling
/// thread on its own `wait_list`. CTS's `QueueAllocaTest.
/// AllocaWithWaitSemaphores` is a direct test of this: it signals its
/// wait semaphore from the SAME thread only *after* the `queue_alloca`
/// call returns, so a driver that blocks inside the call deadlocks. This
/// driver has no real async executor, so "enqueue and return" is
/// approximated with a detached `std::thread` per deferred call when the
/// wait isn't already satisfied -- not efficient, but correct, and every
/// `queue_*` op here is cheap enough (a host memcpy or a blocking ioctl)
/// that thread-per-call overhead doesn't matter for a test-focused
/// driver.
///
/// When `wait_list` is already satisfied, runs `work` synchronously right
/// now instead of spawning anything -- the common case (empty/already-
/// signaled waits), and on failure returns the error directly rather than
/// routing it through `signal_list`, preserving the exact behavior every
/// already-passing test depends on. `work` receives the signal list to
/// use (either the original, in the synchronous case, or an owned/
/// retained copy that outlives the deferred call) for callers that need
/// to hand it to something else (e.g. `queue_host_call`'s callback
/// context) rather than just signaling it themselves.
unsafe fn run_after_wait(
    wait_list: iree_hal_semaphore_list_t,
    signal_list: iree_hal_semaphore_list_t,
    work: impl FnOnce(iree_hal_semaphore_list_t) -> iree_status_t + Send + 'static,
) -> iree_status_t {
    if unsafe { crate::bindings::iree_hal_semaphore_list_poll(wait_list) } {
        let st = work(signal_list);
        if !st.is_null() {
            return st;
        }
        return unsafe { signal_all(signal_list) };
    }

    let mut owned_wait = unsafe { OwnedSemaphoreList::new(wait_list) };
    let mut owned_signal = unsafe { OwnedSemaphoreList::new(signal_list) };
    std::thread::spawn(move || {
        let st = unsafe { wait_all(owned_wait.as_list()) };
        if !st.is_null() {
            unsafe { fail_all(owned_signal.as_list(), st) };
            return;
        }
        let st = work(owned_signal.as_list());
        if !st.is_null() {
            unsafe { fail_all(owned_signal.as_list(), st) };
            return;
        }
        unsafe { signal_all(owned_signal.as_list()) };
    });
    status::ok()
}

/// Mirrors `iree_hal_null_device_create()`. `identifier` is borrowed only
/// for the duration of this call (copied into the device's own storage).
///
/// # Safety
///
/// `create_params` must be a valid, non-null pointer to an initialized
/// `iree_hal_device_create_params_t`, and `out_device` a valid, non-null
/// pointer to write the result into.
pub unsafe fn create(
    identifier: &[u8],
    create_params: *const iree_hal_device_create_params_t,
    host_allocator: iree_allocator_t,
    out_device: *mut *mut iree_hal_device_t,
) -> iree_status_t {
    if create_params.is_null() {
        return status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT);
    }
    let proactor_pool = unsafe { (*create_params).proactor_pool };
    if proactor_pool.is_null() {
        // Real requirement, not a relaxation this driver invented -- see
        // module doc comment / iree-null-driver-reference/device.c's own
        // IREE_ASSERT_ARGUMENT(create_params->proactor_pool).
        return status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT);
    }

    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE_PATH)
    {
        Ok(f) => f,
        Err(_) => return status::from_code(iree_status_code_e_IREE_STATUS_UNAVAILABLE),
    };
    if !is_rocket_device(&file) {
        return status::from_code(iree_status_code_e_IREE_STATUS_UNAVAILABLE);
    }
    let allocator_file = match file.try_clone() {
        Ok(f) => f,
        Err(_) => return status::from_code(iree_status_code_e_IREE_STATUS_UNAVAILABLE),
    };

    unsafe {
        crate::bindings::iree_async_proactor_pool_retain(proactor_pool);
    }
    let mut proactor: *mut crate::bindings::iree_async_proactor_t = std::ptr::null_mut();
    let proactor_status =
        unsafe { crate::bindings::iree_async_proactor_pool_get(proactor_pool, 0, &mut proactor) };
    if !proactor_status.is_null() {
        unsafe {
            crate::bindings::iree_async_proactor_pool_release(proactor_pool);
        }
        return proactor_status;
    }

    // Context 0 of the worker pool: the same DRM file as every IREE buffer,
    // so a job on it may name any of them. A dup shares the GEM handle table
    // and the scheduler entity; it is the same file, not a second core.
    // Contexts 1..N are fresh opens -- their own entity, their own core --
    // and see only the scratch their command buffers create on them.
    let mut contexts = Vec::new();
    for id in 0..crate::pool::requested_contexts() {
        let context_file = if id == 0 {
            file.try_clone().ok()
        } else {
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(DEVICE_PATH)
                .ok()
                .filter(is_rocket_device)
        };
        let Some(context_file) = context_file else {
            return status::from_code(iree_status_code_e_IREE_STATUS_UNAVAILABLE);
        };
        contexts.push(std::sync::Arc::new(crate::pool::NpuContext {
            id,
            file: context_file,
        }));
    }
    crate::weight_cache::set_contexts(contexts.len());
    crate::scratch_pool::set_contexts(contexts.len());
    let pool = crate::pool::WorkerPool::new(contexts, crate::pool::requested_placement());

    let device_allocator = crate::allocator::create(allocator_file, host_allocator);

    let device = Box::new(RocketDevice {
        resource: iree_hal_resource_t {
            ref_count: 1,
            vtable: &VTABLE as *const _ as *const std::ffi::c_void,
        },
        host_allocator,
        identifier: identifier.to_vec(),
        file,
        device_allocator,
        proactor_pool,
        proactor,
        topology_info: unsafe { std::mem::zeroed() },
        dpu_hazard: Mutex::new(DpuHazard::default()),
        pool,
        pool_backend: Mutex::new(None),
    });
    let device_ptr = Box::into_raw(device) as *mut iree_hal_device_t;
    // Chicken-and-egg: the allocator needs to know its owning device (see
    // RocketAllocator::device's doc comment) but is itself one of the
    // fields used to construct RocketDevice above, so the device's final
    // pointer doesn't exist until just now.
    unsafe { crate::allocator::set_device(device_allocator, device_ptr) };
    unsafe {
        *out_device = device_ptr;
    }
    status::ok()
}

unsafe extern "C" fn destroy(device: *mut iree_hal_device_t) {
    // Drain the worker pool first: a unit still queued holds a retained
    // command buffer and may still be on the hardware, and its phases belong
    // in the profile below.
    unsafe { (*cast(device)).pool.shutdown() };
    // Pooled scratch holds BOs on every context's file; close them while
    // those files are still open.
    crate::scratch_pool::clear();
    // The natural end of an inference run, and the point at which
    // `ROCKET_PROFILE`'s tables are worth printing. `report` is idempotent
    // and also runs from an `atexit` hook, for the hosts that never destroy
    // their device.
    crate::profile::report();
    // Cached packings hold a copy of this device's DRM fd -- see
    // `weight_cache::clear`.
    crate::weight_cache::clear();
    unsafe {
        let d = &*cast(device);
        // Pools hold their own references; this drops the device's, while
        // the proactor the notification was created on is still alive.
        drop(d.pool_backend.lock().unwrap().take());
        crate::bindings::iree_hal_allocator_release(d.device_allocator);
        crate::bindings::iree_async_proactor_pool_release(d.proactor_pool);
        drop(Box::from_raw(cast(device)));
    }
}

unsafe extern "C" fn id(device: *mut iree_hal_device_t) -> iree_string_view_t {
    let d = unsafe { &*cast(device) };
    iree_string_view_t {
        data: d.identifier.as_ptr() as *const std::os::raw::c_char,
        size: d.identifier.len(),
    }
}

unsafe extern "C" fn host_allocator(device: *mut iree_hal_device_t) -> iree_allocator_t {
    unsafe { (*cast(device)).host_allocator }
}

unsafe extern "C" fn device_allocator(device: *mut iree_hal_device_t) -> *mut iree_hal_allocator_t {
    // Not retained -- matches iree-null-driver-reference/device.c's own
    // iree_hal_null_device_allocator (caller borrows it).
    unsafe { (*cast(device)).device_allocator }
}

void_stub!(replace_device_allocator(
    device: *mut iree_hal_device_t,
    new_allocator: *mut iree_hal_allocator_t,
));

void_stub!(replace_channel_provider(
    device: *mut iree_hal_device_t,
    new_provider: *mut iree_hal_channel_provider_t,
));

status_stub!(trim(device: *mut iree_hal_device_t) -> iree_status_t);

/// Real device-configuration query support, unlike most of this file's
/// other `status_stub!`s -- this one is load-bearing at compiled-module
/// load time, not just an optional capability probe. A compiled `.vmfb`
/// targeting `#hal.device.target<"rocket", [#hal.executable.target<
/// "rocket", "rocket-flatbuffer-v1">]>` embeds a compiler-generated device-
/// selection initializer (`TargetDevice::buildDeviceTargetMatch`'s
/// default implementation, `DeviceTargetAttr::buildDeviceIDAndExecutable
/// FormatsMatch`, compiler/src/iree/compiler/Dialect/HAL/IR/HALAttrs.cpp)
/// that queries EXACTLY two categories on whatever device `--device=`
/// already created, before ever executing anything: `"hal.device.id"`
/// (must glob-match this device's own identifier, "rocket") and
/// `"hal.executable.format"` (must match at least one of the compiled
/// module's executable target format strings). Leaving this as the
/// original always-`UNIMPLEMENTED` stub meant EVERY compiled module ever
/// silently failed device selection with a generic "HAL device not found
/// or unavailable" error, no matter how correct the rest of the pipeline
/// was -- found the hard way, on real hardware, compiling the first real
/// program through the new `rocket` IREE compiler plugin (a separate
/// sibling repo). None of this project's own hand-driven CTS tests
/// (`cts/conv_dispatch_test.cc`/`pooling_dispatch_test.cc`) ever exercise
/// this path -- they call `iree_hal_executable_cache_create`/
/// `iree_hal_command_buffer_dispatch` directly, bypassing the compiled-
/// module device-selection initializer entirely.
///
/// Modeled on `iree-null-driver-reference/device.c`'s
/// `iree_hal_null_device_query_i64` (same category names, same "return
/// NOT_FOUND for anything unrecognized" convention) -- this driver's
/// identifier is always the fixed literal `b"rocket"` (`driver.rs`'s
/// `DRIVER_NAME`). The FlatBuffer format is the compiler/runtime contract;
/// the manual format remains advertised temporarily for legacy CTS inputs.
unsafe extern "C" fn query_i64(
    device: *mut iree_hal_device_t,
    category: iree_string_view_t,
    key: iree_string_view_t,
    out_value: *mut i64,
) -> iree_status_t {
    let d = unsafe { &*cast(device) };
    let category = unsafe { std::slice::from_raw_parts(category.data as *const u8, category.size) };
    let key = unsafe { std::slice::from_raw_parts(key.data as *const u8, key.size) };

    unsafe {
        *out_value = 0;
    }

    if category == b"hal.device.id" {
        unsafe {
            *out_value = if key == d.identifier.as_slice() { 1 } else { 0 };
        }
        return status::ok();
    }
    if category == b"hal.executable.format" {
        unsafe {
            *out_value = if key == b"rocket-flatbuffer-v1" || key == b"rocket-conv2d-v1" {
                1
            } else {
                0
            };
        }
        return status::ok();
    }

    status::from_code(crate::bindings::iree_status_code_e_IREE_STATUS_NOT_FOUND)
}

#[allow(unused_variables)]
unsafe extern "C" fn query_capabilities(
    device: *mut iree_hal_device_t,
    out_capabilities: *mut iree_hal_device_capabilities_t,
) -> iree_status_t {
    // Zeroed = no special hardware capabilities declared yet -- mirrors
    // iree-null-driver-reference/device.c's query_capabilities exactly.
    // Enough for iree_hal_device_group_builder_finalize() to build a
    // single-device topology (numa_node=0, no import/export types) without
    // UNIMPLEMENTED bubbling up and leaving the CTS's cached device_group
    // half-built.
    unsafe {
        *out_capabilities = std::mem::zeroed();
    }
    status::ok()
}

unsafe extern "C" fn topology_info(
    device: *mut iree_hal_device_t,
) -> *const iree_hal_device_topology_info_t {
    let d = unsafe { &*cast(device) };
    &d.topology_info
}

#[allow(unused_variables)]
unsafe extern "C" fn refine_topology_edge(
    src_device: *mut iree_hal_device_t,
    dst_device: *mut iree_hal_device_t,
    edge: *mut iree_hal_topology_edge_t,
) -> iree_status_t {
    // Only called for same-driver device pairs; rocket has no multi-device
    // interconnect knowledge to contribute yet, so the capability-derived
    // edge stands as-is -- matches iree-null-driver-reference exactly.
    status::ok()
}

unsafe extern "C" fn assign_topology_info(
    device: *mut iree_hal_device_t,
    topology_info: *const iree_hal_device_topology_info_t,
) -> iree_status_t {
    let d = unsafe { &mut *cast(device) };
    d.topology_info = if topology_info.is_null() {
        unsafe { std::mem::zeroed() }
    } else {
        unsafe { std::ptr::read(topology_info) }
    };
    status::ok()
}

status_stub!(create_channel(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    params: iree_hal_channel_params_t,
    out_channel: *mut *mut iree_hal_channel_t,
) -> iree_status_t);

#[allow(unused_variables)]
unsafe extern "C" fn create_command_buffer(
    device: *mut iree_hal_device_t,
    mode: iree_hal_command_buffer_mode_t,
    command_categories: iree_hal_command_category_t,
    queue_affinity: iree_hal_queue_affinity_t,
    binding_capacity: iree_host_size_t,
    out_command_buffer: *mut *mut iree_hal_command_buffer_t,
) -> iree_status_t {
    let d = unsafe { &*cast(device) };
    // Placement, MULTICORE.md §5.4 (a): the context chosen here is the file
    // this command buffer's scratch lives on and the worker it will run on.
    let home = d.pool.place();
    let siblings = d.pool.siblings(home.id);
    unsafe {
        *out_command_buffer = crate::command_buffer::create(
            d.device_allocator,
            home,
            siblings,
            mode,
            command_categories,
            queue_affinity,
            binding_capacity,
        );
    }
    status::ok()
}

#[allow(unused_variables)]
unsafe extern "C" fn create_event(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    flags: iree_hal_event_flags_t,
    out_event: *mut *mut iree_hal_event_t,
) -> iree_status_t {
    let d = unsafe { &*cast(device) };
    unsafe { crate::event::create(queue_affinity, flags, d.host_allocator, out_event) }
}

#[allow(unused_variables)]
unsafe extern "C" fn create_executable_cache(
    device: *mut iree_hal_device_t,
    identifier: iree_string_view_t,
    out_executable_cache: *mut *mut iree_hal_executable_cache_t,
) -> iree_status_t {
    unsafe {
        *out_executable_cache = crate::executable_cache::create();
    }
    status::ok()
}

#[allow(unused_variables)]
unsafe extern "C" fn import_file(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    access: iree_hal_memory_access_t,
    handle: *mut iree_io_file_handle_t,
    flags: iree_hal_external_file_flags_t,
    out_file: *mut *mut iree_hal_file_t,
) -> iree_status_t {
    let d = unsafe { &*cast(device) };
    unsafe { crate::file::import(access, handle, d.host_allocator, out_file) }
}

#[allow(unused_variables)]
unsafe extern "C" fn create_semaphore(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    initial_value: u64,
    flags: iree_hal_semaphore_flags_t,
    out_semaphore: *mut *mut iree_hal_semaphore_t,
) -> iree_status_t {
    let d = unsafe { &*cast(device) };
    unsafe {
        *out_semaphore = crate::semaphore::create(d.proactor, initial_value, d.host_allocator);
    }
    status::ok()
}

#[allow(unused_variables)]
unsafe extern "C" fn query_semaphore_compatibility(
    device: *mut iree_hal_device_t,
    semaphore: *mut iree_hal_semaphore_t,
) -> iree_hal_semaphore_compatibility_t {
    // Every wait this driver does is a host wait through the semaphore's
    // own vtable (`wait_all`, `iree_hal_semaphore_list_poll`), so another
    // driver's semaphore -- the Vulkan one an NPU + GPU module waits on --
    // works as well as ours, and full compatibility is the truth.
    iree_hal_semaphore_compatibility_bits_t_IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL
}

/// The backend explicit pools are built from (`pool_backend.rs`). The device
/// has one queue, bit 0; an affinity naming none of it is a queue that does
/// not exist, which callers detect by this `INVALID_ARGUMENT`.
unsafe extern "C" fn query_queue_pool_backend(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    out_backend: *mut iree_hal_queue_pool_backend_t,
) -> iree_status_t {
    if queue_affinity & 1 == 0 {
        return status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT);
    }
    let d = unsafe { &*cast(device) };
    let mut backend = d.pool_backend.lock().unwrap();
    if backend.is_none() {
        match unsafe { crate::pool_backend::PoolBackend::create(d.device_allocator, d.proactor) } {
            Ok(created) => *backend = Some(created),
            Err(st) => return st,
        }
    }
    let backend = backend.as_ref().unwrap();
    unsafe {
        *out_backend = iree_hal_queue_pool_backend_t {
            slab_provider: backend.slab_provider,
            notification: backend.notification,
            // Every reservation is released with a null death frontier
            // (`pool_backend.rs`), so there is no epoch to ask about.
            epoch_query: crate::bindings::iree_hal_pool_epoch_query_t {
                fn_: None,
                user_data: std::ptr::null_mut(),
            },
        };
    }
    status::ok()
}

#[allow(unused_variables)]
unsafe extern "C" fn queue_alloca(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    pool: *mut iree_hal_pool_t,
    params: iree_hal_buffer_params_t,
    allocation_size: iree_device_size_t,
    flags: iree_hal_alloca_flags_t,
    out_buffer: *mut *mut iree_hal_buffer_t,
) -> iree_status_t {
    let d = unsafe { &*cast(device) };
    if !pool.is_null() && allocation_size != 0 {
        // From the caller's pool (`pool_backend.rs`). The storage may come
        // later than this call when the pool is exhausted; the signal waits
        // for both it and wait_semaphore_list. A zero-byte request has
        // nothing to reserve and takes the direct path below.
        let mut params = params;
        if params.queue_affinity == 0 {
            params.queue_affinity = 1;
        }
        let mut owned_wait = unsafe { OwnedSemaphoreList::new(wait_semaphore_list) };
        let mut owned_signal = unsafe { OwnedSemaphoreList::new(signal_semaphore_list) };
        return unsafe {
            crate::pool_backend::alloca(
                device,
                d.device_allocator,
                pool,
                params,
                allocation_size,
                out_buffer,
                move |_buffer, committed| {
                    if !committed.is_null() {
                        fail_all(owned_signal.as_list(), committed);
                        return status::ok();
                    }
                    run_after_wait(owned_wait.as_list(), owned_signal.as_list(), |_sig| {
                        status::ok()
                    })
                },
            )
        };
    }
    // The real allocation has no data dependency on wait_semaphore_list
    // (nothing has read/written through the new buffer yet), so unlike
    // every other queue_* op here it's safe -- and necessary -- to do
    // eagerly: *out_buffer must be valid the instant this call returns
    // (CTS's QueueAllocaTest.AllocaWithWaitSemaphores checks this
    // immediately, before it ever signals the wait), matching real IREE
    // queue-submission semantics where the call enqueues and returns
    // without blocking on its own wait list. Only the signal is deferred.
    //
    // The allocation may be one a `queue_dealloca` has given back whose
    // work has not run yet (`buffer_cache.rs`): then it is ours once that
    // dealloca's frontier is reached, so the signal waits for it as well.
    // Everything that uses the buffer waits on the signal.
    let (st, frontier) = unsafe {
        crate::allocator::allocate_behind_frontier(|| {
            crate::bindings::iree_hal_allocator_allocate_buffer(
                d.device_allocator,
                params,
                allocation_size,
                out_buffer,
            )
        })
    };
    if !st.is_null() {
        return st;
    }
    if crate::buffer_cache::trace_on() {
        crate::buffer_cache::trace(format_args!(
            "alloca ptr={:p} size={allocation_size} h={}",
            unsafe { *out_buffer },
            unsafe { crate::buffer::trace_handle(*out_buffer) }
        ));
    }
    let Some(frontier) = frontier else {
        return unsafe {
            run_after_wait(wait_semaphore_list, signal_semaphore_list, |_sig| {
                status::ok()
            })
        };
    };
    let mut waits = unsafe { OwnedSemaphoreList::new(wait_semaphore_list) };
    waits.absorb(frontier);
    unsafe { run_after_wait(waits.as_list(), signal_semaphore_list, |_sig| status::ok()) }
}

#[allow(unused_variables)]
unsafe extern "C" fn queue_dealloca(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    buffer: *mut iree_hal_buffer_t,
    flags: iree_hal_dealloca_flags_t,
) -> iree_status_t {
    unsafe { crate::bindings::iree_hal_buffer_retain(buffer) };
    if crate::buffer_cache::trace_on() {
        crate::buffer_cache::trace(format_args!("dealloca-issue ptr={buffer:p}"));
    }
    // The memory goes back to the cache now, in the order the program frees
    // it, not when the waits below are reached: a `queue_alloca` issued
    // after this one may take it, and waits for these waits itself. Freed
    // when they are reached instead, a call's transients are given back as
    // fast as the device runs and taken as fast as the host issues, and the
    // further the host runs ahead the more allocations of one size are out
    // at once (ISSUES.md P17).
    unsafe { crate::buffer::give_back_ordered(buffer, wait_semaphore_list) };
    let buffer = AssertSend(buffer);
    unsafe {
        run_after_wait(wait_semaphore_list, signal_semaphore_list, move |_sig| {
            let buffer = buffer.into_inner();
            if crate::buffer_cache::trace_on() {
                crate::buffer_cache::trace(format_args!("dealloca-run ptr={buffer:p}"));
            }
            // Logical only -- see RocketBuffer::deallocated's doc comment.
            // The caller retains its own reference and is still
            // responsible for eventually releasing `buffer`; this only
            // makes further queue ops against it correctly fail.
            crate::buffer::mark_deallocated(buffer);
            // A pooled buffer's bytes go back to its pool now, not at
            // destroy: the caller may hold the buffer long after, and a
            // queue_alloca parked on the exhausted pool is waiting for them.
            // Every op that used them is done -- they were all in this
            // dealloca's wait list.
            crate::pool_backend::release_reservation(buffer);
            crate::bindings::iree_hal_buffer_release(buffer);
            status::ok()
        })
    }
}

// queue_fill/queue_update/queue_copy: the device-level (non-command-buffer)
// counterparts of command_buffer.rs's fill_buffer/update_buffer/copy_buffer.
// Real IREE callers use these directly for standalone transfers outside a
// recorded command buffer -- e.g. the CTS test harness's own
// CreateDeviceBufferWithData helper uses queue_update, not the command-
// buffer op, for uploads above the command-buffer inline-payload size.
// Since these are also host-mapped-memory operations (see buffer.rs), wait
// (via run_after_wait, deferred if not already satisfied) then apply then
// signal, same as every other queue_* op here.
#[allow(unused_variables)]
unsafe extern "C" fn queue_fill(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    target_buffer: *mut iree_hal_buffer_t,
    target_offset: iree_device_size_t,
    length: iree_device_size_t,
    pattern: *const std::ffi::c_void,
    pattern_length: iree_host_size_t,
    flags: iree_hal_fill_flags_t,
) -> iree_status_t {
    if pattern_length > 8 {
        return status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT);
    }
    // pattern may point to the caller's stack (a local variable, in every
    // CTS test that hits this) -- copy it now since a deferred call (see
    // run_after_wait) runs after the caller's frame may already be gone.
    let mut pattern_buf = [0u8; 8];
    unsafe {
        std::ptr::copy_nonoverlapping(
            pattern as *const u8,
            pattern_buf.as_mut_ptr(),
            pattern_length,
        );
    }
    unsafe { crate::bindings::iree_hal_buffer_retain(target_buffer) };
    let target_buffer = AssertSend(target_buffer);
    unsafe {
        run_after_wait(wait_semaphore_list, signal_semaphore_list, move |_sig| {
            let target_buffer = target_buffer.into_inner();
            let st = if crate::buffer::is_deallocated(target_buffer) {
                status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT)
            } else {
                match crate::buffer::host_view(target_buffer, target_offset) {
                    Ok((buffer, offset)) => crate::bindings::iree_hal_buffer_map_fill(
                        buffer,
                        offset,
                        length,
                        pattern_buf.as_ptr() as *const std::ffi::c_void,
                        pattern_length,
                    ),
                    Err(st) => st,
                }
            };
            crate::bindings::iree_hal_buffer_release(target_buffer);
            st
        })
    }
}

#[allow(unused_variables)]
unsafe extern "C" fn queue_update(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    source_buffer: *const std::ffi::c_void,
    source_offset: iree_host_size_t,
    target_buffer: *mut iree_hal_buffer_t,
    target_offset: iree_device_size_t,
    length: iree_device_size_t,
    flags: iree_hal_update_flags_t,
) -> iree_status_t {
    // source_buffer may point to the caller's stack/heap memory that
    // won't survive past this call if deferred -- copy it now, same
    // reasoning as queue_fill's pattern copy.
    let mut source = vec![0u8; length];
    unsafe {
        let src = (source_buffer as *const u8).add(source_offset);
        std::ptr::copy_nonoverlapping(src, source.as_mut_ptr(), length);
    }
    unsafe { crate::bindings::iree_hal_buffer_retain(target_buffer) };
    let target_buffer = AssertSend(target_buffer);
    unsafe {
        run_after_wait(wait_semaphore_list, signal_semaphore_list, move |_sig| {
            let target_buffer = target_buffer.into_inner();
            let st = if crate::buffer::is_deallocated(target_buffer) {
                status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT)
            } else {
                match crate::buffer::host_view(target_buffer, target_offset) {
                    Ok((buffer, offset)) => crate::bindings::iree_hal_buffer_map_write(
                        buffer,
                        offset,
                        source.as_ptr() as *const std::ffi::c_void,
                        length,
                    ),
                    Err(st) => st,
                }
            };
            crate::bindings::iree_hal_buffer_release(target_buffer);
            st
        })
    }
}

#[allow(unused_variables)]
unsafe extern "C" fn queue_copy(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    source_buffer: *mut iree_hal_buffer_t,
    source_offset: iree_device_size_t,
    target_buffer: *mut iree_hal_buffer_t,
    target_offset: iree_device_size_t,
    length: iree_device_size_t,
    flags: iree_hal_copy_flags_t,
) -> iree_status_t {
    unsafe {
        crate::bindings::iree_hal_buffer_retain(source_buffer);
        crate::bindings::iree_hal_buffer_retain(target_buffer);
    }
    let source_buffer = AssertSend(source_buffer);
    let target_buffer = AssertSend(target_buffer);
    unsafe {
        run_after_wait(wait_semaphore_list, signal_semaphore_list, move |_sig| {
            let source_buffer = source_buffer.into_inner();
            let target_buffer = target_buffer.into_inner();
            let st = if crate::buffer::is_deallocated(source_buffer)
                || crate::buffer::is_deallocated(target_buffer)
            {
                status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT)
            } else {
                match (
                    crate::buffer::host_view(source_buffer, source_offset),
                    crate::buffer::host_view(target_buffer, target_offset),
                ) {
                    (Ok((source, source_at)), Ok((target, target_at))) => {
                        crate::bindings::iree_hal_buffer_map_copy(
                            source, source_at, target, target_at, length,
                        )
                    }
                    (Err(st), _) | (_, Err(st)) => st,
                }
            };
            crate::bindings::iree_hal_buffer_release(source_buffer);
            crate::bindings::iree_hal_buffer_release(target_buffer);
            st
        })
    }
}

// Delegate to IREE's own iree_hal_file_read/write -- generic wrappers that
// dispatch to file.rs's read/write vtable slots, which do the real
// host-memcpy work via iree_hal_buffer_map_write/_read. Same deferred
// wait-then-work-then-signal pattern (via run_after_wait) as every other
// queue_* op here; both the file and the buffer are refcounted HAL
// objects (not raw caller memory), so retaining them for the deferred
// call's duration is enough -- no byte-level copy needed like queue_fill/
// queue_update's pattern/source_buffer.
#[allow(unused_variables)]
unsafe extern "C" fn queue_read(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    source_file: *mut iree_hal_file_t,
    source_offset: u64,
    target_buffer: *mut iree_hal_buffer_t,
    target_offset: iree_device_size_t,
    length: iree_device_size_t,
    flags: iree_hal_read_flags_t,
) -> iree_status_t {
    unsafe {
        crate::bindings::iree_hal_file_retain(source_file);
        crate::bindings::iree_hal_buffer_retain(target_buffer);
    }
    let source_file = AssertSend(source_file);
    let target_buffer = AssertSend(target_buffer);
    unsafe {
        run_after_wait(wait_semaphore_list, signal_semaphore_list, move |_sig| {
            let source_file = source_file.into_inner();
            let target_buffer = target_buffer.into_inner();
            let st = crate::bindings::iree_hal_file_read(
                source_file,
                source_offset,
                target_buffer,
                target_offset,
                length,
            );
            crate::bindings::iree_hal_file_release(source_file);
            crate::bindings::iree_hal_buffer_release(target_buffer);
            st
        })
    }
}

#[allow(unused_variables)]
unsafe extern "C" fn queue_write(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    source_buffer: *mut iree_hal_buffer_t,
    source_offset: iree_device_size_t,
    target_file: *mut iree_hal_file_t,
    target_offset: u64,
    length: iree_device_size_t,
    flags: iree_hal_write_flags_t,
) -> iree_status_t {
    unsafe {
        crate::bindings::iree_hal_buffer_retain(source_buffer);
        crate::bindings::iree_hal_file_retain(target_file);
    }
    let source_buffer = AssertSend(source_buffer);
    let target_file = AssertSend(target_file);
    unsafe {
        run_after_wait(wait_semaphore_list, signal_semaphore_list, move |_sig| {
            let source_buffer = source_buffer.into_inner();
            let target_file = target_file.into_inner();
            let st = crate::bindings::iree_hal_file_write(
                target_file,
                target_offset,
                source_buffer,
                source_offset,
                length,
            );
            crate::bindings::iree_hal_buffer_release(source_buffer);
            crate::bindings::iree_hal_file_release(target_file);
            st
        })
    }
}

// A callback may return IREE_STATUS_DEFERRED: it has cloned the context's
// signal_semaphore_list and will signal it itself, so this driver leaves the
// list alone. Neither mode may block on wait_semaphore_list itself (see
// run_after_wait's doc comment) -- deferred here too, when the wait isn't
// already satisfied. On the deferred path the list the callback sees is this
// driver's owned copy, whose semaphores stay retained until the callback
// returns; a DEFERRED callback must retain what it keeps, as CTS's does.
#[allow(unused_variables)]
unsafe extern "C" fn queue_host_call(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    call: iree_hal_host_call_t,
    args: *const u64,
    flags: iree_hal_host_call_flags_t,
) -> iree_status_t {
    // args always points to exactly 4 values (iree_hal_device_queue_
    // host_call's own public signature is `const uint64_t args[4]`) and,
    // like every per-call payload here, may point to the caller's stack --
    // copy it now since a deferred call (see run_after_wait) runs after
    // the caller's frame may already be gone.
    let mut args_buf = [0u64; 4];
    unsafe { std::ptr::copy_nonoverlapping(args, args_buf.as_mut_ptr(), 4) };
    let device = AssertSend(device);
    let user_data = AssertSend(call.user_data);

    let non_blocking =
        flags & (iree_hal_host_call_flag_bits_e_IREE_HAL_HOST_CALL_FLAG_NON_BLOCKING as u64) != 0;
    if non_blocking {
        // "The signal semaphores ... will be signaled immediately after the
        // queue has issued the call ... any error returned is ignored."
        // Also omitted from the callback's own context (per
        // iree_hal_host_call_context_t::signal_semaphore_list's doc
        // comment) -- an empty list, not the real one, so the callback
        // can't (successfully) signal them itself and double up with the
        // signal below. This is "signal, then call" (not run_after_wait's
        // "work, then signal on success" ordering), so it's handled
        // directly rather than through that helper.
        let f = call.fn_.map(AssertSend);
        let signal_then_call = move |sig: iree_hal_semaphore_list_t| {
            let sig_status = unsafe { signal_all(sig) };
            if let Some(f) = f {
                let mut context = iree_hal_host_call_context_t {
                    device: device.into_inner(),
                    queue_affinity,
                    signal_semaphore_list: iree_hal_semaphore_list_t {
                        count: 0,
                        semaphores: std::ptr::null_mut(),
                        payload_values: std::ptr::null_mut(),
                    },
                };
                let _ = unsafe {
                    (f.into_inner())(user_data.into_inner(), args_buf.as_ptr(), &mut context)
                };
            }
            sig_status
        };
        if unsafe { crate::bindings::iree_hal_semaphore_list_poll(wait_semaphore_list) } {
            return signal_then_call(signal_semaphore_list);
        }
        let mut owned_wait = unsafe { OwnedSemaphoreList::new(wait_semaphore_list) };
        let mut owned_signal = unsafe { OwnedSemaphoreList::new(signal_semaphore_list) };
        std::thread::spawn(move || {
            let st = unsafe { wait_all(owned_wait.as_list()) };
            if !st.is_null() {
                unsafe { fail_all(owned_signal.as_list(), st) };
                return;
            }
            signal_then_call(owned_signal.as_list());
        });
        return status::ok();
    }

    let Some(f) = call.fn_ else {
        return status::from_code(iree_status_code_e_IREE_STATUS_INVALID_ARGUMENT);
    };
    let f = AssertSend(f);
    // Not routed through run_after_wait: its fast path returns a failed
    // `work()` directly as the caller's own return status, which is right
    // for e.g. queue_fill (a validation failure is a synchronous
    // rejection) but wrong here -- queue_host_call's own documented
    // contract is "if the call succeeds and returns OK the semaphores
    // will be signaled and otherwise they will be failed": the callback's
    // result is ALWAYS routed through fail_all/signal_all, and this
    // function ALWAYS returns OK once past the `call.fn_` precondition
    // check above, on both the fast and deferred paths alike. Getting
    // this wrong (returning the callback's error directly on the fast
    // path) surfaced as CTS's QueueHostCallTest.CallbackReturnsError
    // seeing the raw PERMISSION_DENIED as queue_host_call's own return
    // value, then hanging forever waiting on a signal_semaphore_list that
    // never got signaled or failed.
    let invoke_and_report = move |sig: iree_hal_semaphore_list_t| -> iree_status_t {
        let mut context = iree_hal_host_call_context_t {
            device: device.into_inner(),
            queue_affinity,
            signal_semaphore_list: sig,
        };
        let result =
            unsafe { (f.into_inner())(user_data.into_inner(), args_buf.as_ptr(), &mut context) };
        if result.is_null() {
            unsafe { signal_all(sig) }
        } else if status::code(result) == iree_status_code_e_IREE_STATUS_DEFERRED {
            // An asynchronous callback: it has taken (retained) the signal
            // list from its context and signals it itself, later. Ours is
            // done -- signaling or failing here would race it.
            unsafe { crate::bindings::iree_status_free(result) };
            status::ok()
        } else {
            unsafe { fail_all(sig, result) };
            status::ok()
        }
    };
    if unsafe { crate::bindings::iree_hal_semaphore_list_poll(wait_semaphore_list) } {
        return invoke_and_report(signal_semaphore_list);
    }
    let mut owned_wait = unsafe { OwnedSemaphoreList::new(wait_semaphore_list) };
    let mut owned_signal = unsafe { OwnedSemaphoreList::new(signal_semaphore_list) };
    std::thread::spawn(move || {
        let st = unsafe { wait_all(owned_wait.as_list()) };
        if !st.is_null() {
            unsafe { fail_all(owned_signal.as_list(), st) };
            return;
        }
        invoke_and_report(owned_signal.as_list());
    });
    status::ok()
}

status_stub!(queue_dispatch(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    executable: *mut iree_hal_executable_t,
    function: iree_hal_executable_function_t,
    config: iree_hal_dispatch_config_t,
    constants: iree_const_byte_span_t,
    bindings: iree_hal_buffer_ref_list_t,
    flags: iree_hal_dispatch_flags_t,
) -> iree_status_t);

#[allow(unused_variables)]
#[cfg(test)]
// `as_chunks` would need every `bytes.try_into()` below re-typed for
// marginal benefit on these numeric decode paths; not worth the churn.
#[allow(clippy::chunks_exact_to_as_chunks)]
mod device_tests {
    use super::{DEPTHWISE_TO_DENSE_QUIESCENCE, depthwise_to_dense_dwell, submit_groups};
    use crate::command_buffer::{DpuMode, TaskTarget};
    use iree_rocket_hal::rocket::{
        conv::AccumulatorOutputTile,
        tensor_layout::{compact_atomic_output, compact_tiled_accumulator_output},
    };
    use std::time::{Duration, Instant};

    fn target(fd: i32) -> TaskTarget {
        TaskTarget {
            fd,
            context: fd as usize,
            in_bo_handles: Vec::new(),
            out_bo_handles: Vec::new(),
        }
    }

    #[test]
    fn one_job_per_file_keeps_each_files_task_order() {
        // An unfanned dispatch is one job of every tile, in order.
        assert_eq!(
            submit_groups(&[target(3), target(3), target(3)], false),
            [vec![0, 1, 2]]
        );
        // Fanned out round-robin: one job per file, files in first-seen order,
        // each file's tasks in their original order.
        let fanned = [
            target(3),
            target(7),
            target(9),
            target(3),
            target(7),
            target(3),
        ];
        assert_eq!(
            submit_groups(&fanned, false),
            [vec![0, 3, 5], vec![1, 4], vec![2]]
        );
        // The A/B escape hatch: every task its own job.
        assert_eq!(
            submit_groups(&fanned[..3], true),
            [vec![0], vec![1], vec![2]]
        );
    }

    #[test]
    fn dwells_only_for_a_dense_submit_within_the_window_of_a_depthwise_completion() {
        let now = Instant::now();
        let just_done = Some(now - Duration::from_micros(200));
        // Dense right after depthwise: the remainder of the window.
        let dwell = depthwise_to_dense_dwell(just_done, Some(DpuMode::Dense), now).unwrap();
        assert!(dwell <= DEPTHWISE_TO_DENSE_QUIESCENCE - Duration::from_micros(199));
        assert!(dwell >= DEPTHWISE_TO_DENSE_QUIESCENCE - Duration::from_micros(201));
        // Long enough ago: nothing left to wait for.
        let long_ago = Some(now - Duration::from_millis(5));
        assert_eq!(
            depthwise_to_dense_dwell(long_ago, Some(DpuMode::Dense), now),
            None
        );
        // No depthwise ever completed.
        assert_eq!(
            depthwise_to_dense_dwell(None, Some(DpuMode::Dense), now),
            None
        );
        // Only a dense submit is at risk.
        assert_eq!(
            depthwise_to_dense_dwell(just_done, Some(DpuMode::Depthwise), now),
            None
        );
        assert_eq!(depthwise_to_dense_dwell(just_done, None, now), None);
    }

    #[test]
    fn compacts_16_byte_slots_into_dense_output() {
        const PIXELS: usize = 4;
        const BPP: usize = 2;
        let mut scratch = vec![0xAAu8; PIXELS * 16];
        for i in 0..PIXELS {
            scratch[i * 16] = i as u8;
            scratch[i * 16 + 1] = 0x10 + i as u8;
        }
        let mut dst = vec![0u8; PIXELS * BPP];
        let written = compact_atomic_output(&scratch, PIXELS, PIXELS, BPP, 16, &mut dst);
        assert_eq!(written, PIXELS * BPP);
        assert_eq!(dst, vec![0x00, 0x10, 0x01, 0x11, 0x02, 0x12, 0x03, 0x13]);
    }

    #[test]
    fn interleaves_multiple_channel_surfaces() {
        const PIXELS: usize = 2;
        const BPP: usize = 20;
        let mut scratch = vec![0xAAu8; PIXELS * 2 * 16];
        scratch[0..16].copy_from_slice(&[0; 16]);
        scratch[16..32].copy_from_slice(&[1; 16]);
        scratch[32..48].copy_from_slice(&[2; 16]);
        scratch[48..64].copy_from_slice(&[3; 16]);

        let mut dst = vec![0u8; PIXELS * BPP];
        let written = compact_atomic_output(&scratch, PIXELS, PIXELS, BPP, 16, &mut dst);
        assert_eq!(written, PIXELS * BPP);
        assert_eq!(&dst[0..16], &[0; 16]);
        assert_eq!(&dst[16..20], &[2; 4]);
        assert_eq!(&dst[20..36], &[1; 16]);
        assert_eq!(&dst[36..40], &[3; 4]);
    }

    #[test]
    fn compacts_int32_accumulator_blocks_into_dense_nhwc() {
        const PIXELS: usize = 2;
        const CHANNELS: usize = 8;
        const BPP: usize = CHANNELS * size_of::<i32>();
        const ACCUMULATOR_BLOCK_BYTES: usize = 32 * size_of::<i32>();
        let mut scratch = vec![0u8; PIXELS * ACCUMULATOR_BLOCK_BYTES];
        for pixel in 0..PIXELS {
            for channel in 0..CHANNELS {
                let offset = pixel * ACCUMULATOR_BLOCK_BYTES + channel * size_of::<i32>();
                let value = -((pixel * CHANNELS + channel + 1) as i32);
                scratch[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }

        let mut dst = vec![0u8; PIXELS * BPP];
        let written = compact_atomic_output(
            &scratch,
            PIXELS,
            PIXELS,
            BPP,
            ACCUMULATOR_BLOCK_BYTES,
            &mut dst,
        );
        assert_eq!(written, dst.len());
        for (index, bytes) in dst.chunks_exact(4).enumerate() {
            assert_eq!(
                i32::from_le_bytes(bytes.try_into().unwrap()),
                -(index as i32 + 1)
            );
        }
    }

    #[test]
    fn accumulator_compaction_discards_programmed_parity_channels() {
        const PIXELS: usize = 2;
        const BLOCK_BYTES: usize = 32 * size_of::<i32>();
        const LOGICAL_BYTES_PER_PIXEL: usize = BLOCK_BYTES;

        // Programmed Cout=64 has two surfaces. Logical Cout=32 exposes only
        // the first; the second is the zero-coefficient parity surface.
        let mut scratch = vec![0xeeu8; PIXELS * 2 * BLOCK_BYTES];
        scratch[..PIXELS * BLOCK_BYTES].fill(0x5a);
        let tile = AccumulatorOutputTile {
            scratch_offset: 0,
            scratch_bytes: scratch.len(),
            output_row: 0,
            output_column: 0,
            output_rows: 1,
            output_columns: PIXELS,
        };
        let mut dst = vec![0u8; PIXELS * LOGICAL_BYTES_PER_PIXEL];

        let written = compact_tiled_accumulator_output(
            &scratch,
            &[tile],
            PIXELS,
            LOGICAL_BYTES_PER_PIXEL,
            BLOCK_BYTES,
            &mut dst,
        );

        assert_eq!(written, dst.len());
        assert!(dst.iter().all(|&byte| byte == 0x5a));
    }

    #[test]
    fn compacts_independently_staged_accumulator_tiles() {
        const WIDTH: usize = 4;
        const HEIGHT: usize = 2;
        const CHANNELS: usize = 32;
        const BPP: usize = CHANNELS * size_of::<i32>();
        const BLOCK_BYTES: usize = BPP;
        let tiles = [
            AccumulatorOutputTile {
                scratch_offset: 0,
                scratch_bytes: HEIGHT * 2 * BLOCK_BYTES,
                output_row: 0,
                output_column: 0,
                output_rows: HEIGHT,
                output_columns: 2,
            },
            AccumulatorOutputTile {
                scratch_offset: HEIGHT * 2 * BLOCK_BYTES,
                scratch_bytes: HEIGHT * 2 * BLOCK_BYTES,
                output_row: 0,
                output_column: 2,
                output_rows: HEIGHT,
                output_columns: 2,
            },
        ];
        let mut scratch = vec![0u8; WIDTH * HEIGHT * BPP];
        for tile in &tiles {
            for row in 0..tile.output_rows {
                for column in 0..tile.output_columns {
                    let local_pixel = row * tile.output_columns + column;
                    let output_pixel =
                        (tile.output_row + row) * WIDTH + tile.output_column + column;
                    for channel in 0..CHANNELS {
                        let value = (output_pixel * CHANNELS + channel) as i32;
                        let offset = tile.scratch_offset
                            + local_pixel * BLOCK_BYTES
                            + channel * size_of::<i32>();
                        scratch[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }

        let mut dst = vec![0u8; WIDTH * HEIGHT * BPP];
        let written =
            compact_tiled_accumulator_output(&scratch, &tiles, WIDTH, BPP, BLOCK_BYTES, &mut dst);
        assert_eq!(written, dst.len());
        for (index, bytes) in dst.chunks_exact(4).enumerate() {
            assert_eq!(i32::from_le_bytes(bytes.try_into().unwrap()), index as i32);
        }
    }

    #[test]
    fn tiled_compaction_stops_at_the_declared_scratch_range() {
        const BLOCK_BYTES: usize = 128;
        let tile = AccumulatorOutputTile {
            scratch_offset: 0,
            // Two pixels and two channel blocks require 512 bytes. Deliberately
            // expose only the first block of each pixel's tile-local surface.
            scratch_bytes: 2 * BLOCK_BYTES,
            output_row: 0,
            output_column: 0,
            output_rows: 1,
            output_columns: 2,
        };
        let scratch = vec![0x5au8; 4 * BLOCK_BYTES];
        let mut dst = vec![0xa5u8; 4 * BLOCK_BYTES];

        let written = compact_tiled_accumulator_output(
            &scratch,
            &[tile],
            2,
            2 * BLOCK_BYTES,
            BLOCK_BYTES,
            &mut dst,
        );

        assert_eq!(written, BLOCK_BYTES);
        assert!(dst[..BLOCK_BYTES].iter().all(|&byte| byte == 0x5a));
        assert!(dst[BLOCK_BYTES..].iter().all(|&byte| byte == 0xa5));
    }

    #[test]
    fn stops_short_when_dst_too_small() {
        let scratch = vec![0u8; 64];
        let mut dst = vec![0u8; 2];
        let written = compact_atomic_output(&scratch, 4, 4, 2, 16, &mut dst);
        assert_eq!(written, 2);
    }

    #[test]
    fn stops_short_when_scratch_too_small() {
        let scratch = vec![0u8; 16];
        let mut dst = vec![0u8; 8];
        let written = compact_atomic_output(&scratch, 4, 4, 2, 16, &mut dst);
        assert_eq!(written, 2);
    }

    #[test]
    fn compacts_fc_row_zero_with_physical_height_padding() {
        const LOGICAL_PIXELS: usize = 2;
        const PHYSICAL_PIXELS: usize = LOGICAL_PIXELS * 4;
        const BPP: usize = 20;
        let mut scratch = vec![0xAAu8; PHYSICAL_PIXELS * 2 * 16];
        scratch[0..16].copy_from_slice(&[1; 16]);
        scratch[16..32].copy_from_slice(&[2; 16]);
        let second_surface = PHYSICAL_PIXELS * 16;
        scratch[second_surface..second_surface + 16].copy_from_slice(&[3; 16]);
        scratch[second_surface + 16..second_surface + 32].copy_from_slice(&[4; 16]);

        let mut dst = vec![0u8; LOGICAL_PIXELS * BPP];
        let written =
            compact_atomic_output(&scratch, PHYSICAL_PIXELS, LOGICAL_PIXELS, BPP, 16, &mut dst);
        assert_eq!(written, LOGICAL_PIXELS * BPP);
        assert_eq!(&dst[0..16], &[1; 16]);
        assert_eq!(&dst[16..20], &[3; 4]);
        assert_eq!(&dst[20..36], &[2; 16]);
        assert_eq!(&dst[36..40], &[4; 4]);
    }
}

unsafe extern "C" fn queue_execute(
    device: *mut iree_hal_device_t,
    _queue_affinity: iree_hal_queue_affinity_t,
    wait_semaphore_list: iree_hal_semaphore_list_t,
    signal_semaphore_list: iree_hal_semaphore_list_t,
    command_buffer: *mut iree_hal_command_buffer_t,
    _binding_table: iree_hal_buffer_binding_table_t,
    _flags: iree_hal_execute_flags_t,
) -> iree_status_t {
    // `command_buffer` may legitimately be NULL: `iree_hal_device_queue_
    // barrier()` (device.c) calls `iree_hal_device_queue_execute(..., NULL,
    // ...)` directly as a pure sync point with no actual work -- e.g.
    // `iree_hal_device_queue_dealloca()` takes this path for any buffer
    // whose placement isn't flagged ASYNCHRONOUS (true for every buffer
    // this driver hands out, since allocator::allocate_buffer never sets
    // that flag), which is how CTS's `TransientBufferTest.
    // DeallocateTransient` ends up calling straight into `queue_execute`
    // with no command buffer at all -- segfaulted here (null-deref inside
    // apply_ops) before this check existed.
    if !command_buffer.is_null() {
        unsafe { crate::bindings::iree_hal_command_buffer_retain(command_buffer) };
    }
    // Enqueued, never run here: the worker that owns the NPU context waits
    // on `wait_semaphore_list`, runs everything below in submission order
    // and signals `signal_semaphore_list` -- see `pool.rs`. An error inside
    // reaches IREE as a failed signal semaphore, the way any asynchronous
    // queue reports one.
    let pool = unsafe { &(*cast(device)).pool };
    // A bare barrier (no command buffer) has no scratch anywhere; worker 0
    // is as good as any, since its ordering is entirely its semaphores'.
    let context_id = if command_buffer.is_null() {
        0
    } else {
        unsafe { crate::command_buffer::context_id(command_buffer) }
    };
    let device = AssertSend(device);
    let command_buffer = AssertSend(command_buffer);
    unsafe {
        pool.enqueue_on(
            context_id,
            wait_semaphore_list,
            signal_semaphore_list,
            move |ctx| {
                let device = device.into_inner();
                let command_buffer = command_buffer.into_inner();
                let d = &*cast(device);

                // Replay every recorded fill/update/copy (host-side, no
                // hardware involved) and pull out every recorded `dispatch`'s
                // regcmd, in call order. A non-null command buffer with no
                // recorded `dispatch` (e.g. CTS's EventTest -- just
                // signal_event/reset_event, nothing to actually run on the
                // NPU) is likewise a legitimate empty job, not an error: skip
                // straight to signaling. Matches the coarse per-command-buffer
                // sync granularity documented in event.rs -- there's
                // genuinely nothing to submit to hardware.
                // Time the whole callback, and the gap since the previous one
                // returned -- see profile.rs. `Outside` is the only measure of
                // how much of an inference is not this driver at all, which is
                // the first thing to know before optimizing anything inside it.
                crate::profile::mark_outside_start();
                let execute_timer = crate::profile::start();
                let mut cursor = 0usize;
                let result = 'result: {
                    // Each recorded dispatch is submitted and fenced on its own,
                    // in call order: its tiles go in as one multi-task job per
                    // file (see below), and the next dispatch is not submitted
                    // until this one's fences have signalled and its output is
                    // compacted. Each dispatch reloads its own weights/CBUF
                    // state, so no state needs to survive between them.
                    //
                    // And each is *prepared* in call order too: the next
                    // dispatch's operands are packed only after this one has
                    // compacted, because the next one may read what this one
                    // wrote (`apply_ops_until_dispatch`). Packing every
                    // dispatch up front handed a chained dispatch an
                    // all-zero input -- ISSUES.md C13.
                    loop {
                        let job = if command_buffer.is_null() {
                            None
                        } else {
                            match crate::command_buffer::apply_ops_until_dispatch(
                                command_buffer,
                                &mut cursor,
                            ) {
                                Ok(job) => job,
                                Err(st) => break 'result st,
                            }
                        };
                        let Some(job) = job else { break };
                        if job.regcmd_tasks.is_empty() {
                            continue;
                        }
                        // The dwell is computed under the lock and slept outside
                        // it, so a context dwelling never holds up another's
                        // submit. Any context's depthwise completion counts.
                        let dwell = if quiesce_all_enabled() {
                            Some(DEPTHWISE_TO_DENSE_QUIESCENCE)
                        } else if !depthwise_quiesce_enabled() {
                            None
                        } else {
                            let hazard = d
                                .dpu_hazard
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            depthwise_to_dense_dwell(
                                hazard.last_depthwise_done,
                                job.dpu_mode,
                                Instant::now(),
                            )
                        };
                        if let Some(dwell) = dwell {
                            let timer = crate::profile::start();
                            std::thread::sleep(dwell);
                            crate::profile::stop(
                                timer,
                                crate::profile::Phase::Quiesce,
                                job.profile_label,
                                0,
                            );
                        }
                        let regcmd_tasks = job.regcmd_tasks;
                        if regcmd_tasks.iter().any(Vec::is_empty) {
                            break 'result status::from_code(
                                iree_status_code_e_IREE_STATUS_INTERNAL,
                            );
                        }

                        // Allocate every split before submission so all command
                        // buffers remain alive until the dispatch is complete.
                        // One regcmd BO per task, on the file the task runs on:
                        // a fanned-out tile's program names that context's
                        // replica buffers and must itself live there.
                        let regcmd_timer = crate::profile::start();
                        let mut cmd_bufs = Vec::with_capacity(regcmd_tasks.len());
                        for (regcmd, target) in regcmd_tasks.iter().zip(&job.task_targets) {
                            let cmd_bytes = regcmd.len() * std::mem::size_of::<u64>();
                            let cmd_len = cmd_bytes.next_multiple_of(4096);
                            cmd_bufs.push(crate::scratch_pool::ScratchBuffer::new(
                                target.fd,
                                cmd_len,
                                std::os::fd::BorrowedFd::borrow_raw(target.fd),
                            ));
                        }

                        // The registers this dispatch's first task programs, as
                        // `domain:offset=value` triples -- see `dump_regset_enabled`.
                        // Values matter as much as coverage: against
                        // ../rocket-userspace's `gen_conv2d_task` the *set* this
                        // repo writes is identical, so a divergence can only be a
                        // value.
                        if dump_regset_enabled()
                            && let Some(first) = regcmd_tasks.first()
                        {
                            let mut regs: Vec<String> = first
                                .iter()
                                .map(|c| {
                                    format!(
                                        "{}:{:#06x}={:#010x}",
                                        (c.0 >> 48) & 0xff,
                                        (c.0 & 0xffff) as u16,
                                        ((c.0 >> 16) & 0xffff_ffff) as u32,
                                    )
                                })
                                .collect();
                            regs.sort();
                            regs.dedup();
                            // The PC trailer is order-sensitive and would be
                            // destroyed by the sort above, so print the tail
                            // verbatim: it carries the enable mask that says which
                            // hardware blocks participate in this job.
                            let tail: Vec<String> = first
                                .iter()
                                .rev()
                                .take(8)
                                .rev()
                                .map(|c| {
                                    format!(
                                        "{:#04x}:{:#06x}={:#010x}",
                                        (c.0 >> 48) & 0xff,
                                        (c.0 & 0xffff) as u16,
                                        ((c.0 >> 16) & 0xffff_ffff) as u32,
                                    )
                                })
                                .collect();
                            eprintln!(
                                "rocket: trailer prec={} {}",
                                precision_label(job.precision_tag),
                                tail.join(" ")
                            );
                            eprintln!(
                                "rocket: regset prec={} n={} {}",
                                precision_label(job.precision_tag),
                                regs.len(),
                                regs.join(",")
                            );
                        }

                        let mut task_descriptors = Vec::with_capacity(regcmd_tasks.len());
                        for ((regcmd, cmd_buf), target) in
                            regcmd_tasks.iter().zip(&cmd_bufs).zip(&job.task_targets)
                        {
                            let cmd_slice = std::slice::from_raw_parts_mut(
                                cmd_buf.host_ptr as *mut u64,
                                regcmd.len(),
                            );
                            for (i, c) in regcmd.iter().enumerate() {
                                cmd_slice[i] = c.0;
                            }
                            if rocket_device::fini_bo(target.fd, cmd_buf.handle).is_err() {
                                break 'result status::from_code(
                                    iree_status_code_e_IREE_STATUS_UNAVAILABLE,
                                );
                            }
                            task_descriptors.push((cmd_buf.dma_address, regcmd.len() as u32));
                        }
                        crate::profile::stop(
                            regcmd_timer,
                            crate::profile::Phase::Regcmd,
                            job.profile_label,
                            regcmd_tasks
                                .iter()
                                .map(|task| task.len() * std::mem::size_of::<u64>())
                                .sum(),
                        );

                        // Real input/output GEM handles from the command
                        // buffer's recorded dispatch (command_buffer.rs's
                        // `RecordedOp::Dispatch`), same convention this crate's
                        // hand-rolled hardware tests already validate against
                        // real hardware: the regcmd buffer's own
                        // handle plus every buffer the dispatch reads go in
                        // in_bo_handles, everything it writes goes in
                        // out_bo_handles. Without these the kernel driver's
                        // implicit fencing has no way to know the job touches
                        // those buffers at all -- SUBMIT/PREP_BO would still
                        // round-trip (proving the ioctl plumbing works) but
                        // give no real completion/dependency guarantee for the
                        // tensors themselves.
                        // Deduplicated: a real compiled program can pack
                        // multiple bindings (e.g. input+weights) into one
                        // combined transient buffer at different offsets, so
                        // the same GEM handle can legitimately appear more than
                        // once in job.in_bo_handles -- untested against the
                        // kernel driver's fence/dependency tracking before now
                        // (every prior hand-driven test used one dedicated
                        // buffer per binding), so dedupe defensively rather
                        // than assume DRM_ROCKET_SUBMIT tolerates duplicates.
                        //
                        // A dispatch's tiles on one file go in as the tasks of
                        // ONE drm_rocket_job: the kernel runs them in order on
                        // one core, kicking each from the previous one's
                        // completion IRQ, with one scheduler job and one fence
                        // for the lot. ISSUES C4: this used to be written off
                        // ("task 0 completes correctly, but every later split
                        // leaves its output rows untouched"), and is measured
                        // exact on 7.3.5 -- every conv oracle matrix in one-job
                        // mode. `ROCKET_JOB_PER_TILE=1` restores one job per
                        // tile for an A/B. Each tile reloads its weights, so no
                        // CBUF state has to survive between tasks either way.
                        //
                        // Fanned-out tiles live on other files, and a job may
                        // only name BOs created on its own file, so there is one
                        // job per file. Every job is submitted before any is
                        // waited for, which is what puts a fanned-out dispatch's
                        // tiles on several cores at once.
                        // Diagnostics for ISSUES C16: an optional dwell before a
                        // non-DPU (pooling) job, and which core each job's
                        // completion IRQ landed on.
                        if job.dpu_mode.is_none() && let Some(dwell) = pre_pool_dwell() {
                            std::thread::sleep(dwell);
                        }
                        let irqs_before = dispatch_times_enabled().then(npu_irq_counts);
                        let started = Instant::now();
                        let groups = submit_groups(&job.task_targets, job_per_tile_enabled());
                        let mut group_submitted = Vec::with_capacity(groups.len());
                        for group in &groups {
                            let target = &job.task_targets[group[0]];
                            let mut in_handles = Vec::with_capacity(group.len() + 4);
                            let mut out_handles = Vec::with_capacity(1);
                            for &task in group {
                                in_handles.push(cmd_bufs[task].handle);
                            }
                            for &task in group {
                                let task_target = &job.task_targets[task];
                                for &h in &task_target.in_bo_handles {
                                    if !in_handles.contains(&h) {
                                        in_handles.push(h);
                                    }
                                }
                                for &h in &task_target.out_bo_handles {
                                    if !out_handles.contains(&h) {
                                        out_handles.push(h);
                                    }
                                }
                            }
                            let tasks: Vec<(u32, u32)> =
                                group.iter().map(|&task| task_descriptors[task]).collect();
                            let submit_timer = crate::profile::start();
                            if rocket_device::submit_tasks(
                                target.fd,
                                &tasks,
                                &in_handles,
                                &out_handles,
                            )
                            .is_err()
                            {
                                break 'result status::from_code(
                                    iree_status_code_e_IREE_STATUS_UNAVAILABLE,
                                );
                            }
                            group_submitted.push((target.fd, target.context, out_handles, Instant::now()));
                            crate::profile::stop(
                                submit_timer,
                                crate::profile::Phase::Submit,
                                job.profile_label,
                                0,
                            );
                        }

                        // PREP_BO waits on DMA_RESV_USAGE_WRITE fences for the
                        // specific output handle, on the file that owns it. Each
                        // job's interval from its submit to its wait returning
                        // is what the profile's overlap line is built from.
                        let wait_timer = crate::profile::start();
                        for (fd, context, out_handles, submitted) in &group_submitted {
                            for &out_handle in out_handles {
                                if rocket_device::prep_bo(
                                    *fd,
                                    out_handle,
                                    DISPATCH_COMPLETION_TIMEOUT_NS,
                                )
                                .is_err()
                                {
                                    break 'result status::from_code(
                                        iree_status_code_e_IREE_STATUS_UNAVAILABLE,
                                    );
                                }
                            }
                            crate::profile::record_wait(*context, *submitted, Instant::now());
                        }
                        crate::profile::stop(
                            wait_timer,
                            crate::profile::Phase::Wait,
                            job.profile_label,
                            0,
                        );

                        {
                            // The dispatch is now "complete" as far as its fences
                            // are concerned. Whether it actually ran is a separate
                            // question, and only the clock can answer it; see
                            // `HUNG_JOB_DISPATCH_FLOOR`. Refusing the result is
                            // the point -- returning it would be indistinguishable
                            // from a correct inference. The floor is per dispatch
                            // now that its tasks are batched: a killed task still
                            // costs the whole watchdog timeout, so it still lands
                            // past the floor.
                            let elapsed = started.elapsed();
                            if dispatch_times_enabled() {
                                eprintln!(
                                    "rocket: dispatch {:.2} ms  ctx={} task_ctx={:?} prec={} mode={:?} \
                                     tasks={} jobs={} cores={} prog={:#018x} regcmd_iova={:?} in={:?} out={:?}",
                                    elapsed.as_secs_f64() * 1e3,
                                    ctx.id,
                                    job.task_targets
                                        .iter()
                                        .map(|target| target.context)
                                        .collect::<Vec<_>>(),
                                    precision_label(job.precision_tag),
                                    job.dpu_mode,
                                    regcmd_tasks.len(),
                                    groups.len(),
                                    irqs_before
                                        .as_deref()
                                        .map(|before| cores_between(before, &npu_irq_counts()))
                                        .unwrap_or_default(),
                                    program_hash(regcmd_tasks),
                                    cmd_bufs
                                        .iter()
                                        .map(|b| format!("{:#x}", b.dma_address))
                                        .collect::<Vec<_>>(),
                                    job.in_bo_handles,
                                    job.out_bo_handles,
                                );
                            }
                            if elapsed >= HUNG_JOB_DISPATCH_FLOOR {
                                eprintln!(
                                    "rocket: NPU dispatch took {:.0} ms, at or past the {:.0} ms \
                                 hung-job floor. The kernel watchdog kills a hung job and \
                                 signals its fence with an error, which PREP_BO reports as \
                                 success, so this output buffer is probably partly unwritten \
                                 and is being refused rather than returned. Check \
                                 `dmesg | grep -i npu` for `NPU job timed out`.",
                                    elapsed.as_secs_f64() * 1e3,
                                    HUNG_JOB_DISPATCH_FLOOR.as_secs_f64() * 1e3,
                                );
                                break 'result status::from_code(
                                    iree_status_code_e_IREE_STATUS_DEADLINE_EXCEEDED,
                                );
                            }
                        }

                        // `PREP_BO` above confirmed that every split completed;
                        // only now does a depthwise job start the clock a later
                        // dense submit must respect. Pooling is not a DPU mode
                        // and intentionally leaves the hazard state intact.
                        if job.dpu_mode == Some(crate::command_buffer::DpuMode::Depthwise) {
                            d.dpu_hazard
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                                .last_depthwise_done = Some(Instant::now());
                        }

                        // Conv2d only (see `command_buffer::OutputCompaction`'s
                        // doc comment): the hardware write above landed in a
                        // driver-private scratch buffer, atomic-slot-strided,
                        // not the real IREE-visible output buffer. Compact it
                        // into the real buffer now that prep_bo above confirmed
                        // the write is complete and host-visible.
                        if let Some(oc) = &job.output_compaction {
                            let compact_timer = crate::profile::start();
                            let expected_bytes = oc.output_pixel_count * oc.bytes_per_pixel;
                            if expected_bytes as u64 > oc.output_length as u64 {
                                break 'result status::from_code(
                                    iree_status_code_e_IREE_STATUS_INTERNAL,
                                );
                            }
                            // A channel-split matmul fanned out (P11): each
                            // sibling wrote its own slices' channels. Bring
                            // them home first, so the compaction below reads
                            // one scratch whichever core ran a job.
                            for run in &oc.slice_gather {
                                if run.scratch_offset + run.bytes > oc.scratch_length {
                                    break 'result status::from_code(
                                        iree_status_code_e_IREE_STATUS_INTERNAL,
                                    );
                                }
                                std::ptr::copy_nonoverlapping(
                                    (run.source as *const u8).add(run.source_offset),
                                    oc.scratch_ptr.add(run.scratch_offset),
                                    run.bytes,
                                );
                            }
                            // The gather is a CPU write into a buffer the
                            // NPU writes: clean it now, or its dirty lines
                            // stay in the cache after the scratch goes back
                            // to the pool. The next dispatch that takes it
                            // as an output is not synced before submit (an
                            // output never is), so a line evicted while the
                            // NPU writes lands on top of the NPU's bytes --
                            // silently, and only when the eviction happens
                            // to fall in that window (ISSUES.md C20).
                            if !oc.slice_gather.is_empty()
                                && rocket_device::fini_bo(ctx.file.as_raw_fd(), oc.scratch_handle)
                                    .is_err()
                            {
                                break 'result status::from_code(
                                    iree_status_code_e_IREE_STATUS_INTERNAL,
                                );
                            }
                            let scratch =
                                std::slice::from_raw_parts(oc.scratch_ptr, oc.scratch_length);
                            let out_rb = &*(oc.output_buffer as *const RocketBuffer);
                            let dst = std::slice::from_raw_parts_mut(
                                out_rb.host_ptr.add(oc.output_offset),
                                expected_bytes,
                            );
                            let written = if oc.row_major {
                                // The DPU wrote the dense layout itself; only
                                // whole rows move. Fanned out, each tile's
                                // rows come from its context's scratch, at
                                // the same offsets as in the home scratch.
                                let row_bytes = oc.bytes_per_pixel;
                                if oc.tile_rects.is_empty() {
                                    dst.copy_from_slice(&scratch[..expected_bytes]);
                                } else {
                                    for (tile, &context) in
                                        oc.tile_rects.iter().zip(&oc.tile_context)
                                    {
                                        let source: &[u8] = if context == 0 {
                                            scratch
                                        } else {
                                            let (ptr, len) = oc.replica_scratch[context - 1];
                                            std::slice::from_raw_parts(ptr as *const u8, len)
                                        };
                                        let rows = tile.row * row_bytes
                                            ..(tile.row + tile.rows) * row_bytes;
                                        dst[rows.clone()].copy_from_slice(&source[rows]);
                                    }
                                }
                                expected_bytes
                            } else if !oc.tile_rects.is_empty() {
                                // Fanned out: every tile's rows come from the
                                // scratch of the context that ran it. The
                                // replicas share the home scratch's layout, so
                                // a tile's offsets are the same in each.
                                let mut written = 0;
                                for (tile, &context) in oc.tile_rects.iter().zip(&oc.tile_context) {
                                    let source: &[u8] = if context == 0 {
                                        scratch
                                    } else {
                                        let (ptr, len) = oc.replica_scratch[context - 1];
                                        std::slice::from_raw_parts(ptr as *const u8, len)
                                    };
                                    written += if let Some(tiles) = &oc.source_tiles {
                                        compact_tiled_accumulator_output(
                                            source,
                                            &tiles[tile.index..tile.index + 1],
                                            oc.output_width,
                                            oc.bytes_per_pixel,
                                            oc.source_block_bytes,
                                            dst,
                                        )
                                    } else {
                                        compact_atomic_output_rect(
                                            source,
                                            oc.source_pixel_count,
                                            oc.output_width,
                                            tile.row,
                                            tile.rows,
                                            tile.column,
                                            tile.columns,
                                            oc.bytes_per_pixel,
                                            oc.source_block_bytes,
                                            dst,
                                        )
                                    };
                                }
                                written
                            } else if let Some(tiles) = &oc.source_tiles {
                                compact_tiled_accumulator_output(
                                    scratch,
                                    tiles,
                                    oc.output_width,
                                    oc.bytes_per_pixel,
                                    oc.source_block_bytes,
                                    dst,
                                )
                            } else {
                                compact_atomic_output(
                                    scratch,
                                    oc.source_pixel_count,
                                    oc.output_pixel_count,
                                    oc.bytes_per_pixel,
                                    oc.source_block_bytes,
                                    dst,
                                )
                            };
                            if written != expected_bytes {
                                break 'result status::from_code(
                                    iree_status_code_e_IREE_STATUS_INTERNAL,
                                );
                            }
                            // The one write to an IREE buffer that does not go
                            // through a mapping, so the one the packed-coefficient
                            // cache's generation has to be told about explicitly.
                            crate::buffer::note_write(oc.output_buffer);
                            crate::profile::stop(
                                compact_timer,
                                crate::profile::Phase::Compact,
                                job.profile_label,
                                written,
                            );
                        }

                        // Diagnostic only -- see `leak_regcmd_enabled`.
                        if leak_regcmd_enabled() {
                            std::mem::forget(std::mem::take(&mut cmd_bufs));
                        }
                    }
                    status::ok()
                };
                crate::profile::stop(
                    execute_timer,
                    crate::profile::Phase::Execute,
                    crate::profile::NO_OP,
                    0,
                );
                crate::profile::mark_outside_end();
                if !command_buffer.is_null() {
                    // An execution that stopped early still holds the
                    // scratch of the dispatch it stopped at (ISSUES.md P16).
                    crate::command_buffer::release_scratch(command_buffer);
                    crate::bindings::iree_hal_command_buffer_release(command_buffer);
                }
                result
            },
        )
    }
}

status_stub!(queue_flush(
    device: *mut iree_hal_device_t,
    queue_affinity: iree_hal_queue_affinity_t,
) -> iree_status_t);

status_stub!(profiling_begin(
    device: *mut iree_hal_device_t,
    options: *const iree_hal_device_profiling_options_t,
) -> iree_status_t);

status_stub!(profiling_flush(device: *mut iree_hal_device_t) -> iree_status_t);
status_stub!(profiling_end(device: *mut iree_hal_device_t) -> iree_status_t);

status_stub!(external_capture_begin(
    device: *mut iree_hal_device_t,
    options: *const iree_hal_device_external_capture_options_t,
) -> iree_status_t);

status_stub!(external_capture_end(device: *mut iree_hal_device_t) -> iree_status_t);

pub static VTABLE: iree_hal_device_vtable_t = iree_hal_device_vtable_t {
    destroy: Some(destroy),
    id: Some(id),
    host_allocator: Some(host_allocator),
    device_allocator: Some(device_allocator),
    replace_device_allocator: Some(replace_device_allocator),
    replace_channel_provider: Some(replace_channel_provider),
    trim: Some(trim),
    query_i64: Some(query_i64),
    query_capabilities: Some(query_capabilities),
    topology_info: Some(topology_info),
    refine_topology_edge: Some(refine_topology_edge),
    assign_topology_info: Some(assign_topology_info),
    create_channel: Some(create_channel),
    create_command_buffer: Some(create_command_buffer),
    create_event: Some(create_event),
    create_executable_cache: Some(create_executable_cache),
    import_file: Some(import_file),
    create_semaphore: Some(create_semaphore),
    query_semaphore_compatibility: Some(query_semaphore_compatibility),
    query_queue_pool_backend: Some(query_queue_pool_backend),
    queue_alloca: Some(queue_alloca),
    queue_dealloca: Some(queue_dealloca),
    queue_fill: Some(queue_fill),
    queue_update: Some(queue_update),
    queue_copy: Some(queue_copy),
    queue_read: Some(queue_read),
    queue_write: Some(queue_write),
    queue_host_call: Some(queue_host_call),
    queue_dispatch: Some(queue_dispatch),
    queue_execute: Some(queue_execute),
    queue_flush: Some(queue_flush),
    profiling_begin: Some(profiling_begin),
    profiling_flush: Some(profiling_flush),
    profiling_end: Some(profiling_end),
    external_capture_begin: Some(external_capture_begin),
    external_capture_end: Some(external_capture_end),
};
