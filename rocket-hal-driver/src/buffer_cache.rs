//! Reuses the GEM objects behind IREE's own buffers.
//!
//! A compiled program allocates its transients through `queue_alloca` and
//! frees them through `queue_dealloca` on every invocation: ResNet50-224
//! int8 makes 85 allocations a run, ~20 MB. Each is a `CREATE_BO` (shmem
//! pages plus an IOMMU map), an `mmap`, a page fault per 4 KiB page on
//! first touch, and on the way out a `munmap` and a `GEM_CLOSE` whose
//! page release and DMA unmap cost ~0.8 us per KiB -- 2.4 ms for a 3 MB
//! tensor. Measured on the board that is ~15 ms of `CREATE_BO` and ~20 ms
//! of free per inference, on the host's critical path.
//!
//! [`BufferCache`] keeps a freed allocation's GEM object, mapping and
//! IOVA on a free list keyed on its page-rounded size, and hands it to the
//! next allocation of exactly that size. A static-shape program repeats
//! its allocation sizes every invocation, so after the first the whole
//! transient set is reused. Sizes are not rounded to classes as in
//! [`crate::scratch_pool`]: a cache sync (`fini_bo`) walks every page a
//! GEM object has, and IREE buffers are synced far more than scratch.
//!
//! **Given back in program order** (ISSUES.md P17). `queue_dealloca` hands
//! its buffer's GEM object back when it is *issued*, with its wait list as a
//! *frontier*: the allocation is free once every semaphore on it is
//! reached. Only `queue_alloca` may take an entry whose frontier is still
//! pending, and it adds the frontier to its own waits, so its signal, which
//! everything using the new buffer waits on, comes after the last use of
//! the old one. This is IREE's own death-frontier contract for pools.
//! Every other allocation, and `trim`, sees only entries that are free now.
//!
//! The reason is how many allocations of one size are out at once. IREE
//! issues a call's allocas and deallocas well ahead of the device. Given
//! back when its waits are reached, a transient is freed as fast as the
//! device runs and allocated as fast as the host issues, so the set grows
//! with how far the host runs ahead. That distance is shortest on a
//! function's first call, when every dispatch is planned, so later calls
//! kept allocating: QDQ BERT-base 128 needed 35 transients on call 1 and
//! 48 by call 3. In issue order, the program's own order, it needs 6 on
//! every call.
//!
//! Nothing a buffer held in its previous life is visible through IREE:
//! IREE makes no zero-fill promise for a device allocation (programs emit
//! their own fills), the packed-weight cache forgets a buffer in
//! `buffer::destroy`, constant-sync state lives on the new
//! `RocketBuffer`, and every NPU job's output is `prep_bo`-synced for the
//! CPU after the job whatever buffer it is. Stale CPU cache lines from a
//! previous life are therefore covered by the same syncs as within one.
//!
//! The cache belongs to one allocator and its DRM file. It is shared with
//! every buffer through an `Arc`, so a buffer freed after its allocator is
//! gone finds the cache closed and frees its GEM object directly, as
//! before.
//!
//! ```text
//! ROCKET_BUFFER_CACHE=0      allocate and free every IREE buffer, as before
//! ROCKET_BUFFER_CACHE_MB=N   bytes the free lists may hold, default 256
//! ROCKET_BUFFER_ORDERED=0    give allocations back at the buffer's destroy
//! ROCKET_BUFFER_TRACE=1      log every take, give, alloca, dealloca, destroy
//! ```

use std::{collections::HashMap, os::fd::RawFd, sync::Mutex};

use iree_rocket_hal::rocket::device;

use crate::device::{Frontier, FrontierState};

/// A free GEM allocation, and the dealloca it came from if that may still
/// be waiting: the allocation is free once `frontier` is reached.
/// `device::Buffer` carries a raw host pointer and so is `!Send`; an idle
/// one is touched by no thread until it is handed out again, so moving it
/// between threads through the cache is sound.
struct Idle {
    buffer: device::Buffer,
    frontier: Option<Frontier>,
}

unsafe impl Send for Idle {}

impl Idle {
    /// Whether the allocation is free now. Forgets a reached frontier, so
    /// it is polled at most until it is reached.
    fn settle(&mut self) -> bool {
        match self.frontier.as_ref().map(Frontier::state) {
            None => true,
            Some(FrontierState::Reached) => {
                self.frontier = None;
                true
            }
            Some(FrontierState::Pending | FrontierState::Failed) => false,
        }
    }

    /// Whether `queue_alloca` may take it behind its frontier. A failed
    /// frontier never frees the allocation: the work it waits on may still
    /// hold it, and an alloca behind it would only inherit the failure.
    fn orderable(&self) -> bool {
        self.frontier
            .as_ref()
            .is_some_and(|frontier| frontier.state() == FrontierState::Pending)
    }
}

#[derive(Default)]
struct Inner {
    free: HashMap<usize, Vec<Idle>>,
    bytes: usize,
    closed: bool,
}

pub struct BufferCache {
    fd: RawFd,
    budget: usize,
    ordered: bool,
    inner: Mutex<Inner>,
    /// Bytes handed out by [`BufferCache::take`] and not yet given back:
    /// the IOVA IREE's own buffers hold on this file.
    live: std::sync::atomic::AtomicUsize,
}

fn budget_from_env() -> usize {
    if std::env::var("ROCKET_BUFFER_CACHE").is_ok_and(|value| value == "0") {
        return 0;
    }
    std::env::var("ROCKET_BUFFER_CACHE_MB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(256)
        .saturating_mul(1024 * 1024)
}

/// The size a request is allocated at: whole pages, at least one. A GEM
/// object is whole pages anyway; mapping all of them lets `mapped_bytes`
/// and `munmap` describe the same range.
pub fn page_size_of(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(4096)
}

/// `ROCKET_BUFFER_TRACE=1`: one stderr line per take, give, `queue_alloca`,
/// `queue_dealloca` and buffer destroy, on a microsecond clock, for
/// counting how many allocations of a size are out at once.
pub fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ROCKET_BUFFER_TRACE").is_ok_and(|value| value == "1"))
}

/// One `ROCKET_BUFFER_TRACE` line.
pub fn trace(what: std::fmt::Arguments) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let t = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros();
    eprintln!("bt {t} {what}");
}

static REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALLOCATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reuses and fresh allocations so far over every cache, for the
/// `ROCKET_PROFILE` report.
pub fn stats() -> (u64, u64) {
    (
        REUSED.load(std::sync::atomic::Ordering::Relaxed),
        ALLOCATED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

impl BufferCache {
    /// A cache for allocations on `fd`, which must stay open until
    /// [`BufferCache::close`].
    pub fn new(fd: RawFd) -> Self {
        let budget = budget_from_env();
        Self {
            fd,
            budget,
            ordered: budget > 0
                && !std::env::var("ROCKET_BUFFER_ORDERED").is_ok_and(|value| value == "0"),
            inner: Mutex::new(Inner::default()),
            live: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether `queue_dealloca` gives allocations back when it is issued
    /// ([`BufferCache::give_ordered`]) rather than at the buffer's destroy.
    pub fn ordered(&self) -> bool {
        self.ordered
    }

    /// An allocation of [`page_size_of`]`(bytes)`: a freed one of exactly
    /// that size when there is one, a new GEM object otherwise.
    ///
    /// With `behind_frontier` (only `queue_alloca`, whose signal can wait),
    /// the freed one may still be waiting on the dealloca that gave it back,
    /// and then comes with that dealloca's frontier, which the caller must
    /// reach before anything uses the allocation. A free one is preferred.
    ///
    /// # Safety
    ///
    /// `file` must be the open Rocket DRM file this cache was made for.
    pub(crate) unsafe fn take(
        &self,
        bytes: usize,
        file: impl std::os::fd::AsFd,
        behind_frontier: bool,
    ) -> Result<(device::Buffer, Option<Frontier>), device::BoError> {
        let size = page_size_of(bytes);
        if let Some(Idle { buffer, frontier }) = self.take_idle(size, behind_frontier) {
            if trace_on() {
                let how = if frontier.is_some() {
                    "ordered"
                } else {
                    "reuse"
                };
                trace(format_args!("take {how} size={size} h={}", buffer.handle));
            }
            REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.live
                .fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            return Ok((buffer, frontier));
        }
        let buffer = match unsafe { device::Buffer::try_new(self.fd, size, &file) } {
            Ok(buffer) => buffer,
            Err(error) if self.budget > 0 => {
                // Idle allocations hold IOVA too. Give them all back and
                // try once more before reporting the window exhausted.
                self.trim();
                unsafe { device::Buffer::try_new(self.fd, size, &file) }.map_err(|_| error)?
            }
            Err(error) => return Err(error),
        };
        ALLOCATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if trace_on() {
            trace(format_args!("take fresh size={size} h={}", buffer.handle));
        }
        self.live
            .fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        Ok((buffer, None))
    }

    /// The newest free entry of `size`, or with `behind_frontier` and none
    /// free, the oldest still waiting (the likeliest to be reached first).
    ///
    /// Frontiers are polled with the lock dropped: a semaphore may belong to
    /// another device, whose query this cache must not hold its lock across.
    /// A `take` racing this one sees no entries of `size` meanwhile and
    /// allocates, which costs a GEM object, never correctness.
    fn take_idle(&self, size: usize, behind_frontier: bool) -> Option<Idle> {
        if self.budget == 0 {
            return None;
        }
        let mut list = {
            let mut inner = self.lock();
            let list = inner.free.remove(&size)?;
            inner.bytes -= size * list.len();
            list
        };
        let pick = list.iter_mut().rposition(Idle::settle).or_else(|| {
            behind_frontier
                .then(|| list.iter().position(Idle::orderable))
                .flatten()
        });
        let taken = pick.map(|index| list.remove(index));
        if !list.is_empty() {
            let mut inner = self.lock();
            inner.bytes += size * list.len();
            // A `give` meanwhile went to a new list; these are older.
            let merged = inner.free.entry(size).or_default();
            list.append(merged);
            *merged = list;
        }
        taken
    }

    /// Bytes of IREE buffers currently handed out, and bytes idle on the
    /// free lists. Their sum is the IOVA this cache's buffers hold.
    pub fn usage(&self) -> (usize, usize) {
        (
            self.live.load(std::sync::atomic::Ordering::Relaxed),
            self.lock().bytes,
        )
    }

    /// Frees every idle allocation that is free, keeping the cache open.
    /// One still behind its dealloca's frontier stays: work not yet run may
    /// name its handle.
    pub fn trim(&self) {
        let idle = {
            let mut inner = self.lock();
            std::mem::take(&mut inner.free)
        };
        let mut kept: HashMap<usize, Vec<Idle>> = HashMap::new();
        for (size, list) in idle {
            for mut entry in list {
                if entry.settle() {
                    unsafe { release(self.fd, &entry.buffer) };
                } else {
                    kept.entry(size).or_default().push(entry);
                }
            }
        }
        let mut inner = self.lock();
        for (size, mut list) in kept {
            let merged = inner.free.entry(size).or_default();
            list.append(merged);
            *merged = list;
        }
        inner.bytes = inner
            .free
            .iter()
            .map(|(size, list)| size * list.len())
            .sum();
    }

    /// Returns an allocation [`BufferCache::take`] handed out: onto the
    /// free list while the cache is open and under budget, freed otherwise.
    ///
    /// # Safety
    ///
    /// `buffer` must have come from this cache's `take`, and nothing may
    /// use its mapping or handle afterwards.
    pub unsafe fn give(&self, buffer: device::Buffer) {
        if let Err((buffer, _)) = unsafe { self.give_ordered(buffer, None) } {
            self.live
                .fetch_sub(buffer.size, std::sync::atomic::Ordering::Relaxed);
            unsafe { release(self.fd, &buffer) };
        }
    }

    /// Returns an allocation from `queue_dealloca`, before the work it
    /// waits on has run: the allocation is free once `frontier` is reached,
    /// and only a `take` that can wait for it gets it before then. Hands
    /// both back when the cache is closed or full, for the buffer to keep
    /// its allocation until its destroy.
    ///
    /// # Safety
    ///
    /// `buffer` must have come from this cache's `take`, and nothing may
    /// use its mapping or handle except work `frontier` waits on.
    pub(crate) unsafe fn give_ordered(
        &self,
        buffer: device::Buffer,
        frontier: Option<Frontier>,
    ) -> Result<(), (device::Buffer, Option<Frontier>)> {
        let mut inner = self.lock();
        if inner.closed || inner.bytes + buffer.size > self.budget {
            return Err((buffer, frontier));
        }
        if trace_on() {
            let how = if frontier.is_some() {
                "ordered"
            } else {
                "free"
            };
            trace(format_args!(
                "give {how} size={} h={}",
                buffer.size, buffer.handle
            ));
        }
        self.live
            .fetch_sub(buffer.size, std::sync::atomic::Ordering::Relaxed);
        inner.bytes += buffer.size;
        inner
            .free
            .entry(buffer.size)
            .or_default()
            .push(Idle { buffer, frontier });
        Ok(())
    }

    /// Frees every idle allocation and stops keeping new ones, from the
    /// allocator's `destroy` while its file is still open. By then the
    /// device has no work left, so frontiers are not waited for.
    pub fn close(&self) {
        let idle = {
            let mut inner = self.lock();
            inner.closed = true;
            inner.bytes = 0;
            std::mem::take(&mut inner.free)
        };
        for entry in idle.into_values().flatten() {
            unsafe { release(self.fd, &entry.buffer) };
        }
    }
}

/// Drops both references to a GEM object: the mapping and the handle.
unsafe fn release(fd: RawFd, buffer: &device::Buffer) {
    let _ = unsafe { device::unmap_bo(buffer) };
    let _ = unsafe { device::close_bo(fd, buffer.handle) };
}

#[cfg(test)]
mod tests {
    use super::page_size_of;

    #[test]
    fn sizes_are_whole_pages_and_never_shrink() {
        assert_eq!(page_size_of(0), 4096);
        assert_eq!(page_size_of(4), 4096);
        assert_eq!(page_size_of(4096), 4096);
        assert_eq!(page_size_of(4097), 8192);
        assert_eq!(page_size_of(158_700), 159_744);
    }
}
