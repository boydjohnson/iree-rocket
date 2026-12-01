//! The NPU worker pool: `queue_execute` enqueues, a worker runs.
//!
//! MULTICORE.md §5.2-5.3, milestone M0. Before this, `queue_execute` ran a
//! command buffer on whichever thread called it (or on a detached thread
//! spawned per call when its wait semaphores were still pending), and every
//! such thread then serialised on the device-wide DPU-mode mutex. Now every
//! NPU command buffer becomes a [`Unit`] handed to one of N long-lived
//! worker threads, each owning one [`NpuContext`] -- one `open()` of
//! `/dev/accel/accel0`, one DRM scheduler entity, one in-order queue that
//! occupies at most one NPU core at a time.
//!
//! Context 0 is a dup of the file every IREE buffer lives on, so a job on it
//! may name any of them. Contexts `1..N` (M1) are fresh `open()`s: a job on
//! one may only name BOs created on it, so every command buffer recorded
//! against such a context stages the few bindings the hardware would read
//! directly into its own scratch (`command_buffer::stage_direct`) and packs
//! its coefficients on it (`weight_cache`, keyed per context). The host is
//! the only fence IREE ever sees, so nothing cross-file is needed.
//!
//! Placement happens at command-buffer creation (`device::create_command_
//! buffer`, MULTICORE.md §5.4 assignment (a)): the context chosen then is
//! the file the command buffer's scratch is allocated on and the worker its
//! unit goes to. `queue_execute` returns as soon as its unit is queued; the
//! worker does the semaphore wait, the host layout work and the hardware
//! submission on one thread, pinned once for its life.
//!
//! Ordering. A worker runs its units strictly in the order they were
//! enqueued, waiting on each unit's semaphores before starting it. That is
//! safe because IREE only ever makes a queue submission wait on semaphores
//! signalled by earlier submissions or by other queues/the host -- a
//! submission that waited on a later one on the same queue would deadlock
//! any in-order hardware queue too. With one placement, in-order per worker
//! is therefore exactly today's semantics minus the thread churn.
//!
//! ```text
//! ROCKET_NPU_CORES=auto   one per NPU core (counted under
//!                         /sys/bus/platform/devices/*.npu; 3 on RK3588).
//!                         The default since 2026-11-30 ([`parse_contexts`]).
//! ROCKET_NPU_CORES=N      worker contexts, 1..=8. N above the core count
//!                         is allowed: a fourth queue on three cores fills
//!                         each core's submit bubble (§9). 1 is the old
//!                         default.
//! ROCKET_PLACEMENT=home   every command buffer on context 0; the siblings
//!                         run only fanned-out work. The default.
//! ROCKET_PLACEMENT=round-robin
//!                         command buffers to contexts in turn (M1).
//! ```

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::Instant,
};

use crate::{
    bindings::{iree_hal_semaphore_list_t, iree_status_t},
    device::{OwnedSemaphoreList, fail_all, signal_all, wait_all},
    status,
};

/// One DRM file and its identity: MULTICORE.md §5.2. Shared between the
/// worker that submits on it and the command buffers recorded against it
/// (which allocate their scratch on it at record time). Scratch and regcmd
/// pools arrive with M2.
pub struct NpuContext {
    /// `0` is the context whose file the device allocator also uses, so
    /// every IREE buffer is visible to it. Contexts `1..N` are fresh
    /// `open()`s and see only what was created on them.
    pub id: usize,
    pub file: std::fs::File,
}

/// How many contexts a pool may have: `ROCKET_NPU_CORES` is capped here and
/// the profiler's per-context columns are sized by it.
pub const MAX_CONTEXTS: usize = 8;

/// Which worker a unit goes to. A trait so a kernel-side core hint
/// (MULTICORE.md §7) slots in as a third implementation.
pub trait Placement: Send + Sync {
    fn place(&self, workers: usize) -> usize;

    /// How many workers this policy sends units to: `workers` when it
    /// spreads command buffers, 1 when only context 0 ever gets one. Sizes
    /// the CPU pinning ([`WorkerPool::new`]).
    fn busy_workers(&self, workers: usize) -> usize {
        workers
    }
}

/// Units go to workers in turn (M1; `ROCKET_PLACEMENT=round-robin`). With
/// one worker it is the same as [`Home`].
pub struct RoundRobin {
    next: AtomicUsize,
}

impl RoundRobin {
    pub fn new() -> RoundRobin {
        RoundRobin {
            next: AtomicUsize::new(0),
        }
    }
}

impl Default for RoundRobin {
    fn default() -> Self {
        Self::new()
    }
}

impl Placement for RoundRobin {
    fn place(&self, workers: usize) -> usize {
        self.next.fetch_add(1, Ordering::Relaxed) % workers
    }
}

/// Every unit goes to context 0, and the sibling contexts only run the
/// tasks a dispatch fans out to them. The default ([`parse_placement`]).
///
/// A command buffer placed on a sibling stages every directly bound
/// operand into that sibling's scratch (`command_buffer::stage_direct`),
/// and since compile-time packing (COMPILER_ROADMAP 6.3) that includes each
/// dispatch's whole coefficient binding, every dispatch. Placement itself
/// buys no overlap: IREE orders a device's command buffers on one timeline
/// (MULTICORE.md §11). Fan-out is what puts work on several cores at once,
/// and it runs from whichever context the command buffer is on.
pub struct Home;

impl Placement for Home {
    fn place(&self, _workers: usize) -> usize {
        0
    }

    fn busy_workers(&self, _workers: usize) -> usize {
        1
    }
}

/// Which [`Placement`] a `ROCKET_PLACEMENT` value names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementKind {
    /// [`Home`], the default.
    Home,
    /// [`RoundRobin`], M1's behaviour and the default until 2026-11-30.
    RoundRobin,
}

/// Parses a `ROCKET_PLACEMENT` value; `None` (unset) is [`Home`].
///
/// `home` is the default at every context count. On eight models at N = 3,
/// round robin was never faster than home beyond noise, and was up to 8.3x
/// slower (Qwen3 decode), because a sibling `stage_direct`s each dispatch's
/// compiled coefficients every dispatch (ISSUES.md P11, "home is the default
/// placement at N > 1"). With one context the two are the same. `round-robin` (or `rr`) keeps M1's policy
/// for an A/B.
pub fn parse_placement(value: Option<&str>) -> PlacementKind {
    match value {
        None | Some("home") => PlacementKind::Home,
        Some("round-robin" | "rr") => PlacementKind::RoundRobin,
        Some(other) => {
            eprintln!(
                "rocket: ROCKET_PLACEMENT={other:?} is not `home` or `round-robin`; using home"
            );
            PlacementKind::Home
        }
    }
}

/// The placement `ROCKET_PLACEMENT` names; see [`parse_placement`].
pub fn requested_placement() -> Box<dyn Placement> {
    match parse_placement(std::env::var("ROCKET_PLACEMENT").ok().as_deref()) {
        PlacementKind::Home => Box::new(Home),
        PlacementKind::RoundRobin => Box::new(RoundRobin::new()),
    }
}

/// One queued piece of work: wait for `wait`, run `work` on the worker's
/// context, then signal (or fail) `signal`.
struct Unit {
    wait: OwnedSemaphoreList,
    signal: OwnedSemaphoreList,
    work: Box<dyn FnOnce(&NpuContext) -> iree_status_t + Send>,
    enqueued: Instant,
}

struct Worker {
    context: Arc<NpuContext>,
    sender: Mutex<Option<mpsc::Sender<Unit>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

pub struct WorkerPool {
    workers: Vec<Worker>,
    placement: Box<dyn Placement>,
}

/// Reads `ROCKET_NPU_CORES`; see [`parse_contexts`].
pub fn requested_contexts() -> usize {
    parse_contexts(
        std::env::var("ROCKET_NPU_CORES").ok().as_deref(),
        npu_core_count(),
    )
}

/// How many contexts a `ROCKET_NPU_CORES` value asks for on a platform with
/// `cores` NPU cores. Unset is `auto`: one context per core, at least one
/// (3 on RK3588). An explicit `1..=8` wins; anything else warns and uses
/// `auto`.
///
/// `auto` has been the default since 2026-11-30 (ISSUES.md P1). With
/// `home` placement a sibling context costs an `open()` (microseconds) and
/// an idle pinned worker until a dispatch fans out to it, and only then
/// memory: its windows of the split matmuls (bounded by the weight cache
/// budget) and its replica scratch. Of eight models, the four that fan out
/// were 1.03-1.80x faster at three contexts and paid 0.23-1.0 GB of
/// device memory and 57-417 ms more on the first call; the four that do
/// not were level and paid nothing measurable. The CTS and the conv,
/// pooling and matmul gates are byte-identical at 1 and 3.
/// `ROCKET_NPU_CORES=1` restores the old default.
pub fn parse_contexts(value: Option<&str>, cores: usize) -> usize {
    let auto = cores.clamp(1, MAX_CONTEXTS);
    match value {
        None | Some("auto") => auto,
        Some(value) => match value.parse::<usize>() {
            Ok(n) if (1..=MAX_CONTEXTS).contains(&n) => n,
            _ => {
                eprintln!(
                    "rocket: ROCKET_NPU_CORES={value:?} is not 1..={MAX_CONTEXTS} or `auto`; \
                     using auto ({auto})"
                );
                auto
            }
        },
    }
}

/// The NPU cores the platform has, counted the only way mainline `rocket`
/// exposes: one `*.npu` platform device per core (3 on RK3588, 2 on RK3576,
/// 1 on RK3568). The kernel does not export `num_cores`.
pub fn npu_core_count() -> usize {
    std::fs::read_dir("/sys/bus/platform/devices")
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|entry| entry.file_name().to_string_lossy().ends_with(".npu"))
                .count()
        })
        .unwrap_or(0)
}

impl WorkerPool {
    /// Spawns one worker per context. Each worker pins itself once, for its
    /// whole life (`cpu_affinity::pin_worker`): to the big cluster when it
    /// is the only one that runs units, to its own big core when others do.
    ///
    /// Under [`Home`] only worker 0 runs units -- a fanned-out dispatch's
    /// sibling jobs are submitted on the siblings' files by worker 0 itself
    /// -- so worker 0 floats like a lone worker. Pinned to one core, it
    /// shared cpu4 with an IREE CPU worker it could no longer move away
    /// from: MobileNetV2 QDQ, which never fans out, averaged 8.91 ms at
    /// three contexts against 8.09 at one, and 8.06 with every worker
    /// floating (8 interleaved rounds each, 600 MHz). With only worker 0
    /// floating: 8.12 against 8.27 at one context and 8.70 pinned (20
    /// rounds each, 1000 MHz; 2026-11-30, ISSUES.md P1).
    pub fn new(contexts: Vec<Arc<NpuContext>>, placement: Box<dyn Placement>) -> WorkerPool {
        assert!(
            !contexts.is_empty() && contexts.len() <= MAX_CONTEXTS,
            "a worker pool needs 1..={MAX_CONTEXTS} contexts"
        );
        let count = contexts.len();
        let busy = placement.busy_workers(count);
        let workers = contexts
            .into_iter()
            .enumerate()
            .map(|(index, context)| {
                let (sender, receiver) = mpsc::channel::<Unit>();
                let worker_context = Arc::clone(&context);
                let handle = std::thread::Builder::new()
                    .name(format!("rocket-npu-{}", context.id))
                    .spawn(move || {
                        // A worker that runs no units keeps the pinning it
                        // had, so the siblings stay off each other's cores.
                        let pin_among = if index < busy { busy } else { count };
                        worker_main(worker_context, index, pin_among, receiver)
                    })
                    .expect("spawn rocket NPU worker");
                Worker {
                    context,
                    sender: Mutex::new(Some(sender)),
                    handle: Mutex::new(Some(handle)),
                }
            })
            .collect();
        WorkerPool { workers, placement }
    }

    pub fn contexts(&self) -> usize {
        self.workers.len()
    }

    pub fn context(&self, id: usize) -> &Arc<NpuContext> {
        &self.workers[id].context
    }

    /// The context the next command buffer should be recorded against.
    pub fn place(&self) -> Arc<NpuContext> {
        Arc::clone(&self.workers[self.placement.place(self.workers.len())].context)
    }

    /// Every context but `home`, starting after it and wrapping, so the
    /// tiles a command buffer fans out (`command_buffer::Replica`) land on
    /// different first choices for different homes.
    pub fn siblings(&self, home: usize) -> Vec<Arc<NpuContext>> {
        let count = self.workers.len();
        (1..count)
            .map(|step| Arc::clone(&self.workers[(home + step) % count].context))
            .collect()
    }

    /// Queues `work` behind everything already queued on context `context`'s
    /// worker -- the context the command buffer was recorded against, since
    /// its scratch lives on that file. Returns immediately; the outcome
    /// reaches IREE through `signal_list` (signalled on success, failed with
    /// the status on error).
    ///
    /// # Safety
    ///
    /// The semaphore lists must be valid for the duration of this call; they
    /// are copied and retained before it returns. `work` runs on another
    /// thread, so everything it captures must be safe to use there.
    pub unsafe fn enqueue_on(
        &self,
        context: usize,
        wait_list: iree_hal_semaphore_list_t,
        signal_list: iree_hal_semaphore_list_t,
        work: impl FnOnce(&NpuContext) -> iree_status_t + Send + 'static,
    ) -> iree_status_t {
        let unit = Unit {
            wait: unsafe { OwnedSemaphoreList::new(wait_list) },
            signal: unsafe { OwnedSemaphoreList::new(signal_list) },
            work: Box::new(work),
            enqueued: Instant::now(),
        };
        let index = context.min(self.workers.len() - 1);
        let sender = self.workers[index]
            .sender
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // std's `SendError<Unit>` carries the whole rejected `Unit` back;
        // the payload is discarded immediately below, never stored or
        // propagated, and the type isn't ours to box.
        #[allow(clippy::result_large_err)]
        match sender.as_ref().map(|sender| sender.send(unit)) {
            Some(Ok(())) => status::ok(),
            // The worker is gone: the pool is shutting down, or the worker
            // panicked. Either way nothing will ever signal this unit.
            _ => status::from_code(crate::bindings::iree_status_code_e_IREE_STATUS_UNAVAILABLE),
        }
    }

    /// Lets every worker drain its queue and exit. Idempotent; `Drop` calls
    /// it too, but `device::destroy` wants the drain to happen before the
    /// profiler prints and before the device's other resources go away.
    pub fn shutdown(&self) {
        for worker in &self.workers {
            drop(
                worker
                    .sender
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take(),
            );
        }
        for worker in &self.workers {
            let handle = worker
                .handle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(handle) = handle {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_main(
    context: Arc<NpuContext>,
    index: usize,
    workers: usize,
    receiver: mpsc::Receiver<Unit>,
) {
    // Held for the thread's life: the worker never wakes from `PREP_BO`
    // onto an A55, and with company never onto a sibling's core
    // (`cpu_affinity`, and MULTICORE.md §5.3).
    let _pinned = crate::cpu_affinity::pin_worker(index, workers);
    while let Ok(mut unit) = receiver.recv() {
        crate::profile::record(
            crate::profile::Phase::Queue,
            crate::profile::NO_OP,
            unit.enqueued.elapsed(),
            0,
        );
        let st = unsafe { wait_all(unit.wait.as_list()) };
        if !st.is_null() {
            unsafe { fail_all(unit.signal.as_list(), st) };
            continue;
        }
        // A panic would end this worker, and with it every later unit on
        // its context: report it on the unit's semaphores instead.
        let work = unit.work;
        let st = status::catch(|| work(&context));
        if st.is_null() {
            unsafe { signal_all(unit.signal.as_list()) };
        } else if unit.signal.is_empty() {
            // Nothing to route the failure through; the caller has already
            // returned. Say so rather than lose it.
            // Statuses in this crate are bare codes (`status.rs`), so there
            // is nothing to free, only something to say.
            eprintln!(
                "rocket: NPU unit on context {} failed (status code {}) with no signal \
                 semaphore to report it on",
                context.id,
                st as usize & 0x1f
            );
        } else {
            unsafe { fail_all(unit.signal.as_list(), st) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_robin_cycles_through_workers() {
        let placement = RoundRobin::new();
        let placed: Vec<usize> = (0..7).map(|_| placement.place(3)).collect();
        assert_eq!(placed, vec![0, 1, 2, 0, 1, 2, 0]);
    }

    #[test]
    fn a_single_worker_is_always_chosen() {
        let placement = RoundRobin::new();
        assert!((0..5).all(|_| placement.place(1) == 0));
    }

    #[test]
    fn home_placement_never_leaves_context_zero() {
        assert!((0..5).all(|_| Home.place(3) == 0));
    }

    #[test]
    fn only_home_keeps_its_one_busy_worker_unpinned() {
        assert_eq!(Home.busy_workers(3), 1);
        assert_eq!(RoundRobin::new().busy_workers(3), 3);
        assert_eq!(RoundRobin::new().busy_workers(1), 1);
    }

    #[test]
    fn contexts_default_to_one_per_core_and_an_explicit_count_wins() {
        assert_eq!(parse_contexts(None, 3), 3);
        assert_eq!(parse_contexts(Some("auto"), 3), 3);
        assert_eq!(parse_contexts(None, 2), 2);
        // No `*.npu` devices found: still one context.
        assert_eq!(parse_contexts(None, 0), 1);
        assert_eq!(parse_contexts(None, 12), MAX_CONTEXTS);
        assert_eq!(parse_contexts(Some("1"), 3), 1);
        assert_eq!(parse_contexts(Some("4"), 3), 4);
        assert_eq!(parse_contexts(Some("0"), 3), 3);
        assert_eq!(parse_contexts(Some("9"), 3), 3);
        assert_eq!(parse_contexts(Some("bogus"), 3), 3);
    }

    #[test]
    fn placement_defaults_to_home_and_round_robin_is_opt_in() {
        assert_eq!(parse_placement(None), PlacementKind::Home);
        assert_eq!(parse_placement(Some("home")), PlacementKind::Home);
        assert_eq!(
            parse_placement(Some("round-robin")),
            PlacementKind::RoundRobin
        );
        assert_eq!(parse_placement(Some("rr")), PlacementKind::RoundRobin);
        assert_eq!(parse_placement(Some("bogus")), PlacementKind::Home);
    }
}
