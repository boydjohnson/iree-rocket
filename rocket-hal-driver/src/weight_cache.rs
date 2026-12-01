//! Cross-inference cache for packed convolution coefficients.
//!
//! IREE's conv ABI hands this driver a logical HWCF filter; the CNA reads a
//! blocked coefficient stream (output-block, input-group, X, Y, output-lane,
//! input-lane). `command_buffer::apply_ops` bridges the two with
//! `pack_hwcf_to_rocket_weights` and friends -- per dispatch, per inference.
//! Profiling MobileNetV2 fp16 (`ROCKET_PROFILE=1`, ISSUES.md P6) put that at
//! 99 ms of a 321 ms run, a third of all host time, for data that never
//! changes: a `.vmfb`'s filters are constants written once at module load.
//!
//! Two things have shrunk that 99 ms since, and neither removes this cache:
//! COMPILER_ROADMAP.md 6.3 hoists a *constant* filter's packing to compile
//! time (a hoisted `.vmfb` reaches the packer not at all, and prints no
//! `pack.weights` phase), and the packer itself is 5-10x faster as of
//! 2026-11-24 (`rocket_core::weights`' strided arm) -- 4.0-4.1x measured in
//! situ, where each filter is packed once out of pages nothing has touched
//! yet rather than in a loop. What is left for this
//! cache is a filter the hoist cannot reach -- one that is not a constant,
//! or whose dimensions are not -- on the second inference onward.
//!
//! This caches the packed GEM buffer so the transform runs once per
//! (weight binding, geometry) rather than once per dispatch. There is no
//! within-inference reuse to be had -- MobileNetV2's 36 weight-bearing
//! dispatches all have different filters -- so the whole win is from the
//! second inference onward, which is what a benchmark loop or a served model
//! actually does.
//!
//! # Why a hit is safe
//!
//! A packed buffer is only reusable if the bytes it was packed from have not
//! changed. Three things establish that, and all three must hold:
//!
//! 1. **The source buffer is the same object.** The key carries the
//!    `iree_hal_buffer_t*`, and [`forget`] drops every entry for a buffer
//!    from `buffer::destroy`, so a recycled allocation at the same address
//!    cannot inherit the previous occupant's entry.
//! 2. **Nothing has written it since.** `buffer::RocketBuffer` carries a
//!    generation counter bumped on every write this driver can observe, and
//!    an entry is only a hit at the generation it was packed at. Every host
//!    write to an IREE buffer funnels through `buffer::unmap_range` with
//!    write access -- `iree_hal_buffer_map_fill`/`_write`/`_copy` are what
//!    the command-buffer ops, the `queue_*` ops and `iree_hal_file_read` all
//!    reduce to -- and the one device-side write that does not (a dispatch's
//!    output compaction, which writes `host_ptr` directly) bumps it
//!    explicitly. Those two sites are the complete set; adding a third way to
//!    write a buffer means adding a bump with it.
//! 3. **Nothing is about to write it before this dispatch runs.** A hit is
//!    refused if any operation already recorded on the same command buffer
//!    targets the weight binding -- exactly the case deferred packing exists
//!    for (see `WeightPacking`'s doc comment). The generation check cannot
//!    catch this one on its own, because the recorded write has not been
//!    applied yet at the point the dispatch is recorded.
//!
//! What that does *not* cover is another thread writing the weight binding
//! between this dispatch being recorded and being submitted, with no HAL
//! barrier between them. That program is already racy against the deferred
//! packing this replaces (it would pack a torn mixture); the cache turns it
//! into reading the older bytes instead.
//!
//! ```text
//! ROCKET_WEIGHT_CACHE=0        disable; pack every dispatch, as before
//! ROCKET_WEIGHT_CACHE=verify   pack anyway on a hit and compare, loudly
//! ROCKET_WEIGHT_CACHE_MB=N     cache byte budget, default 256 MiB plus
//!                              512 MiB per sibling context; with siblings
//!                              also the cap on their coefficient windows
//!                              ([`resident_or_room`])
//! ```

use std::{
    collections::{HashMap, HashSet},
    ops::Deref,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use iree_rocket_hal::rocket::device::OwnedBuffer;

use crate::bindings::iree_hal_buffer_t;

/// A packed-coefficient GEM allocation shared between the cache and every
/// command buffer that points a regcmd at it.
///
/// `OwnedBuffer` holds a raw host mapping and so is neither `Send` nor
/// `Sync`. Sharing one is sound here because it is written exactly once --
/// by the `apply_ops` that packed it, before [`publish`] makes it reachable
/// -- and is read-only for the rest of its life, by other threads' regcmds
/// and by the NPU. The allocation itself outlives every reference: the
/// `Arc` is what closes the GEM handle.
pub struct SharedBuffer(OwnedBuffer);

// SAFETY: see the type's doc comment -- immutable after publication, and the
// underlying GEM handle/mapping is valid for as long as any `Arc` is.
unsafe impl Send for SharedBuffer {}
unsafe impl Sync for SharedBuffer {}

impl SharedBuffer {
    pub fn new(buffer: OwnedBuffer) -> Arc<SharedBuffer> {
        Arc::new(SharedBuffer(buffer))
    }
}

impl Deref for SharedBuffer {
    type Target = OwnedBuffer;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Everything about a dispatch that changes the packed bytes.
///
/// Two dispatches sharing a weight binding but differing in any of these
/// pack differently, so they are distinct entries rather than a collision.
/// `scratch_length` is derived from the rest, and is carried so a mismatch
/// shows up as a miss rather than as a buffer of the wrong size.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Geometry {
    pub filter_height: usize,
    pub filter_width: usize,
    pub input_channels: usize,
    pub output_channels: usize,
    pub programmed_output_channels: usize,
    pub element_size: usize,
    pub depthwise: bool,
    pub padded_channels: usize,
    pub weight_zero_point: Option<i8>,
    pub scratch_length: usize,
}

/// Identifies the packed form of one weight binding.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    /// The source `iree_hal_buffer_t*`, as an address. Never dereferenced
    /// through the key -- `forget` keeps it from outliving the buffer.
    pub buffer: usize,
    pub offset: u64,
    pub length: u64,
    pub geometry: Geometry,
    /// The NPU context (DRM file) the packing was allocated on. A job may
    /// only name BOs created on its own file, so a packing is only a hit
    /// for command buffers on the same context; [`lookup_other_context`]
    /// finds one to copy from instead of re-packing (MULTICORE.md §5.5).
    pub context: usize,
    /// `Some((start, bytes))` for a context that holds only that byte range
    /// of the packed stream: a channel-split matmul's slices fanned out over
    /// the cores (P11), each context resident with its own slices' bytes.
    /// `None` is the whole packing.
    pub window: Option<(u64, u64)>,
}

struct Entry {
    generation: u64,
    buffer: Arc<SharedBuffer>,
    bytes: usize,
}

/// One IREE binding a packed bias block reads: the buffer's address, the
/// byte offset and the length. See [`Key::buffer`] for why an address is a
/// safe key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Source {
    pub buffer: usize,
    pub offset: u64,
    pub length: u64,
}

/// Everything besides the source bytes that a packed bias block depends on:
/// the arguments of `pack_fp16_bias_to_rocket` and
/// `pack_int8_bias_to_bs_per_channel`. The scales are compared by bit
/// pattern, so two dispatches whose quantization differs in any bit are
/// different entries.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BiasGeometry {
    pub output_channels: usize,
    pub padded_output_channels: usize,
    pub int8: bool,
    pub input_scale_bits: u32,
    pub weights_scale_bits: u32,
    pub weight_zero_point: i8,
    pub scratch_length: usize,
}

/// Identifies the packed bias block of one dispatch site: the fp16 bias
/// widened to BRDMA's 32-bit operands, or the int8 BS plane with its
/// per-channel multiplier and shift lanes (P14 lever 6).
///
/// The block is a pure function of the bias binding, the per-channel scale
/// binding (int8 with `Conv2DDef.per_channel_scale` only) and
/// [`BiasGeometry`], so those, the context it was allocated on and the byte
/// window a sibling context holds are the whole key. Both bindings'
/// generations must match for a hit, and [`forget`] drops the entry when
/// either buffer is destroyed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BiasKey {
    pub bias: Source,
    pub scales: Option<Source>,
    pub geometry: BiasGeometry,
    /// As [`Key::context`]: a job may only name BOs from its own file.
    pub context: usize,
    /// As [`Key::window`]: `Some((start, bytes))` for a sibling context of a
    /// channel-split matmul (P11) that holds only its slices' BS entries.
    pub window: Option<(u64, u64)>,
}

/// The write counters of a bias entry's two source bindings: the bias, and
/// the per-channel scales (0 when there are none).
pub type BiasGenerations = (u64, u64);

struct BiasEntry<V> {
    generations: BiasGenerations,
    value: V,
    bytes: usize,
}

/// What a [`BiasMap`] lookup found.
#[derive(Debug, PartialEq, Eq)]
enum BiasFound<V> {
    Hit(V),
    /// An entry packed from older bytes: dropped, and its bytes returned.
    Stale(usize),
    Absent,
}

/// The bias entries and their three invalidation rules, apart from the GEM
/// buffers they hold so the rules can be tested on the host: a hit needs
/// the same key and both source generations, and destroying either source
/// buffer drops the entry.
struct BiasMap<V> {
    entries: HashMap<BiasKey, BiasEntry<V>>,
}

impl<V> Default for BiasMap<V> {
    fn default() -> Self {
        BiasMap {
            entries: HashMap::new(),
        }
    }
}

impl<V: Clone> BiasMap<V> {
    fn lookup(&mut self, key: &BiasKey, generations: BiasGenerations) -> BiasFound<V> {
        match self.entries.get(key) {
            Some(entry) if entry.generations == generations => BiasFound::Hit(entry.value.clone()),
            // A source was rewritten since: drop the entry rather than leave
            // a permanently-missing one holding its bytes.
            Some(_) => BiasFound::Stale(self.entries.remove(key).map_or(0, |entry| entry.bytes)),
            None => BiasFound::Absent,
        }
    }

    fn insert(&mut self, key: BiasKey, generations: BiasGenerations, value: V, bytes: usize) {
        self.entries.insert(
            key,
            BiasEntry {
                generations,
                value,
                bytes,
            },
        );
    }

    fn remove(&mut self, key: &BiasKey) -> usize {
        self.entries.remove(key).map_or(0, |entry| entry.bytes)
    }

    /// Drops every entry packed from the buffer at `address`, returning the
    /// bytes freed.
    fn forget(&mut self, address: usize) -> usize {
        let mut freed = 0;
        self.entries.retain(|key, entry| {
            if key.bias.buffer == address || key.scales.is_some_and(|s| s.buffer == address) {
                freed += entry.bytes;
                false
            } else {
                true
            }
        });
        freed
    }
}

#[derive(Default)]
struct BiasStats {
    hits: u64,
    misses_absent: u64,
    misses_stale: u64,
    recorded_writers: u64,
}

#[derive(Default)]
struct Cache {
    entries: HashMap<Key, Entry>,
    /// Packed bias blocks, under the same lock, budget and `forget` as the
    /// coefficients: both are constants packed once and read by the NPU
    /// from then on.
    bias_entries: BiasMap<Arc<SharedBuffer>>,
    /// Every buffer address an entry of either map was packed from (a
    /// superset: an entry dropped as stale leaves its address behind until
    /// `forget`). `forget` runs on every IREE buffer destroy, and nearly
    /// all of those are transients no entry reads; this lets them return
    /// without scanning both maps.
    sources: HashSet<usize>,
    bias: BiasStats,
    bytes: usize,
    /// Admitted but not yet published ([`Reservations`]).
    reserved: Reservations,
    /// High-water mark. `bytes` is near zero by the time the report runs --
    /// every entry is keyed on an IREE buffer, and those are destroyed (and
    /// so forgotten) before the device is -- so the live figure says nothing
    /// about how much the cache actually held.
    peak_bytes: usize,
    hits: u64,
    /// No entry for this key at all -- a first sight, or an entry `forget`
    /// dropped because the source buffer was destroyed.
    misses_absent: u64,
    /// An entry existed but was packed at an older generation, so something
    /// wrote the weight binding since. Separated from `misses_absent`
    /// because they mean opposite things: a binding that is stale every
    /// inference is being rewritten every inference, which is a cost above
    /// this driver, not a cache that is failing to do its job.
    misses_stale: u64,
    refused_recorded_writer: u64,
    refused_budget: u64,
    /// Misses on one context served by copying another context's packing.
    copied: u64,
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: std::sync::OnceLock<Mutex<Cache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

fn lock() -> std::sync::MutexGuard<'static, Cache> {
    cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn setting() -> &'static str {
    static SETTING: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SETTING.get_or_init(|| std::env::var("ROCKET_WEIGHT_CACHE").unwrap_or_default())
}

/// Whether packed coefficients are reused at all (`ROCKET_WEIGHT_CACHE=0`
/// restores the pack-every-dispatch behaviour, for A/B measurement and as an
/// escape hatch).
pub fn enabled() -> bool {
    setting() != "0"
}

/// Whether a hit should still pack, into a private buffer, and compare
/// (`ROCKET_WEIGHT_CACHE=verify`).
///
/// The comparison is against the buffer the regcmd actually points at, so it
/// checks the thing that matters: a missed generation bump, a key that does
/// not separate two genuinely different packings, or a stale entry all show
/// up here as a byte mismatch instead of as quietly wrong logits.
pub fn verifying() -> bool {
    setting() == "verify"
}

/// How many NPU contexts share the cache, from `device::create`. Each
/// context needs its own copy of every packing, so the default budget
/// scales with it; `ROCKET_WEIGHT_CACHE_MB` overrides the total.
///
/// 256 MiB for the home context, as at one context, and 512 MiB for each
/// sibling: a sibling holds its windows of every channel-split matmul (P11),
/// which for an LLM decode step is two thirds of the model's projections
/// spread over two siblings -- 750 MiB for Qwen3-0.6B, head included,
/// against the 768 MiB that 256 per context allowed.
pub fn set_contexts(contexts: usize) {
    CONTEXTS.store(contexts.max(1), Ordering::Relaxed);
}

static CONTEXTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

fn budget_bytes() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("ROCKET_WEIGHT_CACHE_MB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(256 + 512 * (CONTEXTS.load(Ordering::Relaxed) - 1))
            .saturating_mul(1024 * 1024)
    })
}

/// The packed buffer for `key`, if one was packed at `generation`.
pub fn lookup(key: &Key, generation: u64) -> Option<Arc<SharedBuffer>> {
    if !enabled() {
        return None;
    }
    let mut cache = lock();
    match cache.entries.get(key) {
        Some(entry) if entry.generation == generation => {
            let buffer = Arc::clone(&entry.buffer);
            cache.hits += 1;
            Some(buffer)
        }
        Some(_) => {
            // The source has been rewritten since. Drop the entry rather
            // than leave a permanently-missing one holding its bytes.
            if let Some(entry) = cache.entries.remove(key) {
                cache.bytes = cache.bytes.saturating_sub(entry.bytes);
            }
            cache.misses_stale += 1;
            None
        }
        None => {
            cache.misses_absent += 1;
            None
        }
    }
}

/// The same packing on any other context, if one was packed at
/// `generation`: the source for a byte copy onto `key.context`'s file,
/// which is cheaper than packing again. Counted separately from hits.
pub fn lookup_other_context(key: &Key, generation: u64) -> Option<Arc<SharedBuffer>> {
    if !enabled() {
        return None;
    }
    let mut cache = lock();
    let found = (0..crate::pool::MAX_CONTEXTS)
        .filter(|&context| context != key.context)
        .find_map(|context| {
            let other = Key { context, ..*key };
            cache
                .entries
                .get(&other)
                .filter(|entry| entry.generation == generation)
                .map(|entry| Arc::clone(&entry.buffer))
        });
    if found.is_some() {
        cache.copied += 1;
    }
    found
}

/// Whether every `(key, bytes)` is either resident at `generation` or could
/// be published alongside the others without passing the budget; when it
/// can, the missing ones are reserved until [`publish`] makes them resident.
///
/// A sibling's window of a fanned-out matmul that the budget refuses is
/// copied every dispatch instead, which costs more than the fan-out saves,
/// so the driver's optional channel splits ask first (P11).
///
/// The reservation is what makes the budget a cap rather than a race. A
/// window is published only after its dispatch runs, so without it every
/// split recorded before the first execute was checked against the same
/// free room. Measured on Qwen3-0.6B decode at three contexts with
/// `ROCKET_WEIGHT_CACHE_MB=512` (ISSUES.md P1, 2026-11-30): all of them were
/// admitted, 39 windows were then refused at publish and re-copied on every
/// call, and five calls averaged 361 ms against 185 at a budget that fit.
pub fn resident_or_room(keys: &[(Key, usize)], generation: u64) -> bool {
    if !enabled() {
        return false;
    }
    let mut cache = lock();
    let cache = &mut *cache;
    let entries = &cache.entries;
    cache.reserved.admit(
        keys,
        |key| {
            entries
                .get(key)
                .is_some_and(|entry| entry.generation == generation)
        },
        cache.bytes,
        budget_bytes(),
    )
}

/// Records a dispatch whose own command buffer already has a recorded write
/// to its weight binding, so no cached packing could be used for it.
pub fn note_recorded_writer() {
    if !enabled() {
        return;
    }
    lock().refused_recorded_writer += 1;
}

/// Makes a freshly packed buffer reusable. Called after the packing that
/// filled it has completed, never before.
pub fn publish(key: Key, generation: u64, buffer: Arc<SharedBuffer>, bytes: usize) {
    if !enabled() {
        return;
    }
    let mut cache = lock();
    let previous = cache.entries.remove(&key);
    if let Some(previous) = previous {
        cache.bytes = cache.bytes.saturating_sub(previous.bytes);
    }
    // This key's own reservation, if [`resident_or_room`] made one, becomes
    // resident bytes; everyone else's stays promised.
    cache.reserved.release(&key);
    if cache
        .bytes
        .saturating_add(cache.reserved.bytes)
        .saturating_add(bytes)
        > budget_bytes()
    {
        cache.refused_budget += 1;
        return;
    }
    cache.bytes += bytes;
    cache.peak_bytes = cache.peak_bytes.max(cache.bytes);
    cache.sources.insert(key.buffer);
    cache.entries.insert(
        key,
        Entry {
            generation,
            buffer,
            bytes,
        },
    );
}

fn bias_setting() -> &'static str {
    static SETTING: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SETTING.get_or_init(|| std::env::var("ROCKET_BIAS_CACHE").unwrap_or_default())
}

/// Whether packed bias blocks are reused (`ROCKET_BIAS_CACHE=0` packs one
/// per dispatch into pooled scratch, as before P14 lever 6).
pub fn bias_enabled() -> bool {
    bias_setting() != "0"
}

/// Whether a bias hit still packs, into a private buffer, and compares
/// (`ROCKET_BIAS_CACHE=verify`), as [`verifying`] does for coefficients.
pub fn bias_verifying() -> bool {
    bias_setting() == "verify"
}

/// The packed bias block for `key`, if one was packed from bindings at
/// `generations`.
pub fn lookup_bias(key: &BiasKey, generations: BiasGenerations) -> Option<Arc<SharedBuffer>> {
    if !bias_enabled() {
        return None;
    }
    let mut cache = lock();
    match cache.bias_entries.lookup(key, generations) {
        BiasFound::Hit(buffer) => {
            cache.bias.hits += 1;
            Some(buffer)
        }
        BiasFound::Stale(freed) => {
            cache.bytes = cache.bytes.saturating_sub(freed);
            cache.bias.misses_stale += 1;
            None
        }
        BiasFound::Absent => {
            cache.bias.misses_absent += 1;
            None
        }
    }
}

/// Records a dispatch whose command buffer already writes its bias or scale
/// binding, so it packs into scratch and caches nothing.
pub fn note_bias_recorded_writer() {
    if !bias_enabled() {
        return;
    }
    lock().bias.recorded_writers += 1;
}

/// Makes a freshly packed bias block reusable. As [`publish`]: called only
/// once the packing has completed and been flushed for the device.
pub fn publish_bias(
    key: BiasKey,
    generations: BiasGenerations,
    buffer: Arc<SharedBuffer>,
    bytes: usize,
) {
    if !bias_enabled() {
        return;
    }
    let mut cache = lock();
    let replaced = cache.bias_entries.remove(&key);
    cache.bytes = cache.bytes.saturating_sub(replaced);
    // Room reserved for sibling windows is not the bias block's to take.
    if cache
        .bytes
        .saturating_add(cache.reserved.bytes)
        .saturating_add(bytes)
        > budget_bytes()
    {
        cache.refused_budget += 1;
        return;
    }
    cache.bytes += bytes;
    cache.peak_bytes = cache.peak_bytes.max(cache.bytes);
    cache.sources.insert(key.bias.buffer);
    if let Some(scales) = key.scales {
        cache.sources.insert(scales.buffer);
    }
    cache.bias_entries.insert(key, generations, buffer, bytes);
}

/// Drops every entry keyed on `buffer`, from `buffer::destroy`.
///
/// Without this a later allocation landing on the same address would inherit
/// the dead buffer's entries -- the classic ABA, and the reason the key can
/// be a bare address at all. A bias entry goes when either of its two
/// source bindings does.
pub fn forget(buffer: *mut iree_hal_buffer_t) {
    if !enabled() && !bias_enabled() {
        return;
    }
    let address = buffer as usize;
    let mut cache = lock();
    cache.reserved.forget(address);
    if !cache.sources.remove(&address) {
        return;
    }
    let mut freed = 0;
    cache.entries.retain(|key, entry| {
        if key.buffer == address {
            freed += entry.bytes;
            false
        } else {
            true
        }
    });
    freed += cache.bias_entries.forget(address);
    cache.bytes = cache.bytes.saturating_sub(freed);
}

/// Drops every entry, from `device::destroy`.
///
/// A cached allocation holds a `RawFd` copy of the device's DRM file, so it
/// must not outlive the device. In practice `forget` has already emptied the
/// cache by then -- every entry is keyed on an IREE buffer, and those are
/// released before the device is -- but nothing in the HAL contract promises
/// that ordering to this module, so do not rely on it.
pub fn clear() {
    let mut cache = lock();
    cache.entries.clear();
    cache.bias_entries = BiasMap::default();
    cache.sources.clear();
    cache.bytes = 0;
    cache.reserved = Reservations::default();
}

/// Bytes [`resident_or_room`] admitted for sibling windows that nobody has
/// published yet. They count against the budget like resident bytes, so a
/// command buffer recording several splits cannot spend the same free room
/// twice. A reservation ends when its key is published (it becomes resident
/// bytes) or its source buffer is destroyed ([`forget`]). One whose dispatch
/// never runs stays until then: it can only make the budget stricter.
#[derive(Default)]
struct Reservations {
    keys: HashMap<Key, usize>,
    bytes: usize,
}

impl Reservations {
    /// Whether every `(key, bytes)` that is neither resident nor already
    /// reserved fits beside `resident_bytes` and the existing reservations
    /// within `budget`; if so, reserves them.
    fn admit(
        &mut self,
        keys: &[(Key, usize)],
        resident: impl Fn(&Key) -> bool,
        resident_bytes: usize,
        budget: usize,
    ) -> bool {
        let mut missing: Vec<(Key, usize)> = Vec::new();
        for &(key, bytes) in keys {
            if !resident(&key)
                && !self.keys.contains_key(&key)
                && !missing.iter().any(|(other, _)| *other == key)
            {
                missing.push((key, bytes));
            }
        }
        if missing.is_empty() {
            return true;
        }
        let wanted: usize = missing.iter().map(|&(_, bytes)| bytes).sum();
        if resident_bytes
            .saturating_add(self.bytes)
            .saturating_add(wanted)
            > budget
        {
            return false;
        }
        for (key, bytes) in missing {
            self.keys.insert(key, bytes);
            self.bytes += bytes;
        }
        true
    }

    /// Ends `key`'s reservation, if it has one.
    fn release(&mut self, key: &Key) {
        if let Some(bytes) = self.keys.remove(key) {
            self.bytes -= bytes;
        }
    }

    /// Ends every reservation of a window of `address`'s packing.
    fn forget(&mut self, address: usize) {
        // Every IREE buffer destroy lands here; nearly always nothing is
        // reserved.
        if self.keys.is_empty() {
            return;
        }
        let mut freed = 0;
        self.keys.retain(|key, bytes| {
            if key.buffer == address {
                freed += *bytes;
                false
            } else {
                true
            }
        });
        self.bytes -= freed;
    }
}

/// Hits, misses, refusals and peak resident bytes, for the `ROCKET_PROFILE`
/// report.
pub fn stats() -> Stats {
    let cache = lock();
    Stats {
        hits: cache.hits,
        misses_absent: cache.misses_absent,
        misses_stale: cache.misses_stale,
        recorded_writers: cache.refused_recorded_writer,
        over_budget: cache.refused_budget,
        peak_bytes: cache.peak_bytes,
        copied: cache.copied,
        bias_hits: cache.bias.hits,
        bias_misses_absent: cache.bias.misses_absent,
        bias_misses_stale: cache.bias.misses_stale,
        bias_recorded_writers: cache.bias.recorded_writers,
    }
}

/// What [`stats`] reports.
pub struct Stats {
    pub hits: u64,
    pub misses_absent: u64,
    pub misses_stale: u64,
    pub recorded_writers: u64,
    pub over_budget: u64,
    pub peak_bytes: usize,
    pub copied: u64,
    pub bias_hits: u64,
    pub bias_misses_absent: u64,
    pub bias_misses_stale: u64,
    pub bias_recorded_writers: u64,
}

/// Monotonic write counter for one IREE buffer.
///
/// Lives here rather than on `RocketBuffer` alone so the ordering rules stay
/// with the reasoning that depends on them: [`bump`] is release, [`current`]
/// is acquire, so a reader that sees generation N also sees every byte
/// written before the bump that produced it.
#[derive(Default)]
pub struct Generation(AtomicU64);

impl Generation {
    pub fn current(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub fn bump(&self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> Geometry {
        Geometry {
            filter_height: 1,
            filter_width: 1,
            input_channels: 32,
            output_channels: 64,
            programmed_output_channels: 64,
            element_size: 2,
            depthwise: false,
            padded_channels: 0,
            weight_zero_point: None,
            scratch_length: 4096,
        }
    }

    #[test]
    fn geometry_separates_otherwise_identical_bindings() {
        let base = Key {
            buffer: 0x1000,
            offset: 0,
            length: 4096,
            geometry: geometry(),
            context: 0,
            window: None,
        };
        let mut depthwise = base;
        depthwise.geometry.depthwise = true;
        assert_ne!(base, depthwise);

        let mut padded = base;
        padded.geometry.programmed_output_channels = 96;
        assert_ne!(base, padded);

        let mut quantized = base;
        quantized.geometry.weight_zero_point = Some(0);
        assert_ne!(base, quantized);

        let mut window = base;
        window.window = Some((0, 2048));
        assert_ne!(base, window);
    }

    fn bias_key(bias: usize, scales: Option<usize>) -> BiasKey {
        let source = |buffer| Source {
            buffer,
            offset: 64,
            length: 3072,
        };
        BiasKey {
            bias: source(bias),
            scales: scales.map(source),
            geometry: BiasGeometry {
                output_channels: 768,
                padded_output_channels: 768,
                int8: true,
                input_scale_bits: 0.02f32.to_bits(),
                weights_scale_bits: 0.01f32.to_bits(),
                weight_zero_point: 0,
                scratch_length: 12288,
            },
            context: 0,
            window: None,
        }
    }

    // P14 lever 6: a packed bias block is reused only while neither of the
    // bindings it was packed from has been written, and only by a dispatch
    // whose every packing argument matches.
    #[test]
    fn a_bias_block_is_invalidated_by_a_write_to_either_source() {
        let mut map = BiasMap::<u32>::default();
        let key = bias_key(0x1000, Some(0x2000));
        assert_eq!(map.lookup(&key, (0, 0)), BiasFound::Absent);
        map.insert(key, (0, 0), 7, 100);
        assert_eq!(map.lookup(&key, (0, 0)), BiasFound::Hit(7));
        // The per-channel scales were rewritten: stale, dropped, bytes back.
        assert_eq!(map.lookup(&key, (0, 1)), BiasFound::Stale(100));
        assert_eq!(map.lookup(&key, (0, 0)), BiasFound::Absent);
        // Likewise the bias itself.
        map.insert(key, (0, 0), 7, 100);
        assert_eq!(map.lookup(&key, (1, 0)), BiasFound::Stale(100));
    }

    #[test]
    fn a_different_constant_or_shape_is_a_different_bias_block() {
        let mut map = BiasMap::<u32>::default();
        let key = bias_key(0x1000, Some(0x2000));
        map.insert(key, (0, 0), 1, 100);
        let mut variants = Vec::new();
        // Another constant: a different bias or scale binding, or offset.
        variants.push(bias_key(0x3000, Some(0x2000)));
        variants.push(bias_key(0x1000, Some(0x4000)));
        variants.push(bias_key(0x1000, None));
        let mut moved = key;
        moved.bias.offset += 4;
        variants.push(moved);
        // Another shape or quantization: channels, padding, scales.
        for change in 0..5 {
            let mut changed = key;
            match change {
                0 => changed.geometry.output_channels = 3072,
                1 => changed.geometry.padded_output_channels = 784,
                2 => changed.geometry.input_scale_bits = 0.03f32.to_bits(),
                3 => changed.geometry.weights_scale_bits = 0.03f32.to_bits(),
                _ => changed.geometry.weight_zero_point = 1,
            }
            variants.push(changed);
        }
        // Another context's file, or a sibling's window of the block.
        variants.push(BiasKey { context: 1, ..key });
        variants.push(BiasKey {
            window: Some((0, 4096)),
            ..key
        });
        for variant in variants {
            assert_ne!(variant, key);
            assert_eq!(
                map.lookup(&variant, (0, 0)),
                BiasFound::Absent,
                "{variant:?}"
            );
        }
        assert_eq!(map.lookup(&key, (0, 0)), BiasFound::Hit(1));
    }

    #[test]
    fn destroying_either_source_forgets_the_bias_block() {
        let mut map = BiasMap::<u32>::default();
        let (bias, scales, other) = (0x1000, 0x2000, 0x5000);
        map.insert(bias_key(bias, Some(scales)), (0, 0), 1, 100);
        map.insert(bias_key(other, None), (0, 0), 2, 10);
        assert_eq!(map.forget(scales), 100);
        assert_eq!(
            map.lookup(&bias_key(bias, Some(scales)), (0, 0)),
            BiasFound::Absent
        );
        assert_eq!(
            map.lookup(&bias_key(other, None), (0, 0)),
            BiasFound::Hit(2)
        );
        map.insert(bias_key(bias, Some(scales)), (0, 0), 1, 100);
        assert_eq!(map.forget(bias), 100);
        assert_eq!(map.forget(bias), 0);
    }

    fn window(buffer: usize, context: usize, start: u64) -> Key {
        Key {
            buffer,
            offset: 0,
            length: 1 << 30,
            geometry: geometry(),
            context,
            window: Some((start, 300)),
        }
    }

    // ISSUES.md P1, 2026-11-30: splits recorded before any window is
    // published must not all be admitted against the same free room.
    #[test]
    fn admitted_windows_hold_their_room_until_published() {
        let mut reserved = Reservations::default();
        let nothing_resident = |_: &Key| false;
        let first = [(window(0x1000, 1, 0), 300), (window(0x1000, 2, 300), 300)];
        let second = [(window(0x2000, 1, 0), 300), (window(0x2000, 2, 300), 300)];
        assert!(reserved.admit(&first, nothing_resident, 0, 1000));
        assert_eq!(reserved.bytes, 600);
        // Before the change this asked only 0 + 600 <= 1000 and said yes.
        assert!(!reserved.admit(&second, nothing_resident, 0, 1000));
        assert_eq!(reserved.bytes, 600);
        // The same split recorded again (the next command buffer) is
        // already reserved, so it costs nothing more.
        assert!(reserved.admit(&first, nothing_resident, 0, 1000));
        assert_eq!(reserved.bytes, 600);
        // Publishing turns a reservation into resident bytes.
        reserved.release(&first[0].0);
        reserved.release(&first[1].0);
        assert_eq!(reserved.bytes, 0);
        let first_resident = |key: &Key| key.buffer == 0x1000;
        assert!(reserved.admit(&first, first_resident, 600, 1000));
        assert!(!reserved.admit(&second, first_resident, 600, 1000));
    }

    // A plan whose windows are already resident or reserved is admitted even
    // if something unreserved has since pushed the cache past its budget:
    // asking again must not take its fan-out away.
    #[test]
    fn nothing_missing_is_always_admitted() {
        let mut reserved = Reservations::default();
        let first = [(window(0x1000, 1, 0), 300)];
        assert!(reserved.admit(&first, |_| false, 0, 300));
        assert!(reserved.admit(&first, |_| false, 900, 300));
        assert!(reserved.admit(&first, |_| true, 900, 300));
    }

    #[test]
    fn a_destroyed_source_releases_its_reservations() {
        let mut reserved = Reservations::default();
        let nothing_resident = |_: &Key| false;
        let a = [(window(0x1000, 1, 0), 300)];
        let b = [(window(0x2000, 1, 0), 300)];
        let c = [(window(0x3000, 1, 0), 300)];
        assert!(reserved.admit(&a, nothing_resident, 0, 600));
        assert!(reserved.admit(&b, nothing_resident, 0, 600));
        assert!(!reserved.admit(&c, nothing_resident, 0, 600));
        reserved.forget(0x1000);
        assert_eq!(reserved.bytes, 300);
        reserved.forget(0x1000);
        assert_eq!(reserved.bytes, 300);
        assert!(reserved.admit(&c, nothing_resident, 0, 600));
    }

    #[test]
    fn a_write_invalidates_the_generation() {
        let generation = Generation::default();
        assert_eq!(generation.current(), 0);
        generation.bump();
        assert_eq!(generation.current(), 1);
    }
}
