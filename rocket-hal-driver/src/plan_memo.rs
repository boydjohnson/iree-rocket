//! Per-executable memo of the planning a dispatch repeats every time it is
//! recorded (P14 lever 6).
//!
//! IREE re-records its command buffers every inference, and `dispatch`
//! rebuilt every site's plan each time: `resolve_shape`'s trial plan, the
//! row-major or tiled `ConvPlan`, and the register programs `programs()`
//! emits. Measured on the A76 for QDQ BERT's projections that is 3.5 to
//! 5.7 us of a 23 to 38 us `record` call (`agent-docs/qdq-bert-profile.md`,
//! "Lever 6, measured"). All of it is a pure function of the executable and
//! the dispatch's push constants -- the runtime dimensions, the runtime
//! quantization and the layout word -- so it is kept here, keyed by those
//! constant bytes, and only the per-dispatch part runs: copying the
//! programs and binding their four base addresses (`relocate`).
//!
//! The memo lives in the executable, so it dies with it: nothing is keyed
//! on an address that could be reused. A runtime-shape change is a
//! different push-constant word and so a different entry. So is every site
//! that shares the executable with its own runtime quantization: QDQ BERT's
//! one `768 -> 768` executable serves 48 sites, each with its own output
//! scale. The memo therefore holds every word it has seen, up to
//! [`CAPACITY`], and starts over when that fills (a runtime shape that
//! never repeats would otherwise grow it without bound).
//!
//! What it does not hold is anything that depends on a buffer: scratch
//! allocation, chaining, fan-out and replica placement, and the relocated
//! programs all stay per dispatch.
//!
//! ```text
//! ROCKET_PLAN_MEMO=0   plan every dispatch, as before
//! ```

use std::{
    any::Any,
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// Distinct push-constant words kept per executable.
pub const CAPACITY: usize = 1024;

type Entries = HashMap<Box<[u8]>, Arc<dyn Any + Send + Sync>>;

#[derive(Default)]
pub struct PlanMemo {
    entries: Mutex<Entries>,
}

static HITS: AtomicU64 = AtomicU64::new(0);
static BUILT: AtomicU64 = AtomicU64::new(0);

/// Whether sites are memoized (`ROCKET_PLAN_MEMO=0` plans every dispatch).
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ROCKET_PLAN_MEMO").map_or(true, |value| value != "0"))
}

/// Hits and builds, for the `ROCKET_PROFILE` report.
pub fn stats() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), BUILT.load(Ordering::Relaxed))
}

impl PlanMemo {
    /// The site planned for `constants`, building it with `build` on a miss.
    ///
    /// `build` runs outside the lock, so two threads recording the same
    /// site at once may both build it; the results are equal and either
    /// may be kept. An error is returned and not memoized.
    pub fn get_or_build<T: Any + Send + Sync, E>(
        &self,
        constants: &[u8],
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        if !enabled() {
            return build().map(Arc::new);
        }
        if let Some(site) = self.find(constants) {
            HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(site);
        }
        let site = Arc::new(build()?);
        BUILT.fetch_add(1, Ordering::Relaxed);
        let mut entries = self.lock();
        if entries.len() >= CAPACITY {
            entries.clear();
        }
        entries.insert(
            constants.into(),
            Arc::clone(&site) as Arc<dyn Any + Send + Sync>,
        );
        Ok(site)
    }

    fn find<T: Any + Send + Sync>(&self, constants: &[u8]) -> Option<Arc<T>> {
        let site = Arc::clone(self.lock().get(constants)?);
        site.downcast::<T>().ok()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Entries> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_is_built_once_per_push_constant_word() {
        let memo = PlanMemo::default();
        let mut builds = 0;
        let mut get = |constants: &[u8], value: u32| {
            memo.get_or_build::<u32, ()>(constants, || {
                builds += 1;
                Ok(value)
            })
            .unwrap()
        };
        assert_eq!(*get(&[1, 0, 0, 0], 10), 10);
        // Same constants: the memo answers, whatever `build` would say.
        assert_eq!(*get(&[1, 0, 0, 0], 99), 10);
        // A runtime-shape change is a different word, so a different site.
        assert_eq!(*get(&[2, 0, 0, 0], 20), 20);
        assert_eq!(*get(&[], 30), 30);
        drop(get);
        assert_eq!(builds, 3);
    }

    #[test]
    fn errors_are_not_memoized() {
        let memo = PlanMemo::default();
        assert!(memo.get_or_build::<u32, &str>(&[7], || Err("no")).is_err());
        assert_eq!(*memo.get_or_build::<u32, &str>(&[7], || Ok(7)).unwrap(), 7);
    }

    #[test]
    fn every_site_is_kept_until_capacity_then_the_memo_starts_over() {
        let memo = PlanMemo::default();
        let word = |index: usize| (index as u32).to_ne_bytes();
        for index in 0..CAPACITY {
            memo.get_or_build::<usize, ()>(&word(index), || Ok(index))
                .unwrap();
        }
        assert_eq!(memo.len(), CAPACITY);
        // All still answered from the memo.
        assert_eq!(
            *memo
                .get_or_build::<usize, ()>(&word(0), || Ok(usize::MAX))
                .unwrap(),
            0
        );
        // One more word starts over: everything else is planned again.
        memo.get_or_build::<usize, ()>(&word(CAPACITY), || Ok(CAPACITY))
            .unwrap();
        assert_eq!(memo.len(), 1);
        assert_eq!(
            *memo
                .get_or_build::<usize, ()>(&word(0), || Ok(usize::MAX))
                .unwrap(),
            usize::MAX
        );
    }
}
