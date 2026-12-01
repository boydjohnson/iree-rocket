//! Scratch that a dispatch is given when its command buffer executes, not
//! when it is recorded (ISSUES.md P16).
//!
//! A dispatch's driver-private scratch -- its packed input, its output cube,
//! a staged copy of a binding, every sibling context's replica of them --
//! used to be taken from [`crate::scratch_pool`] while IREE recorded the
//! command buffer, with its DMA address baked into the register program,
//! and given back when IREE destroyed the command buffer. On a function's
//! first call recording is slow and the NPU worker keeps up, so few
//! command buffers' scratch is live at once. From the second call on IREE
//! records a whole inference while the NPU runs its first dispatch, every
//! dispatch's scratch is live at once, and a pool sized by call 1 grows on
//! call 2 (and, on three cores, for several calls after).
//!
//! So recording takes no buffer. Inside a recording scope (`record`),
//! [`Scratch::new`] hands out a *slot*: a stand-in buffer whose DMA address,
//! GEM handle and host pointer are placeholders no real buffer can have --
//!
//! - DMA addresses in `[IOVA_BASE, 2^32)`, the top 1 GiB of the 4 GiB IOVA
//!   window every Rocket DRM file has. `drm_mm` places buffers bottom-up,
//!   and `iree_rocket_hal::rocket::device::bo_high_water` says whether any
//!   real buffer has ever reached it; if one has, recording stops deferring
//!   and takes real buffers as before.
//! - GEM handles from `HANDLE_BASE`; the kernel hands out the lowest free
//!   handle, and the same high-water mark guards it.
//! - host pointers into a `PROT_NONE` reservation, so nothing that touches
//!   a slot's bytes before execution can go unnoticed: it faults.
//!
//! Every recorded field that carries one of those values is resolved when
//! the dispatch executes. The register program is the one place the DMA
//! address goes, and only through the address registers (`ADDRESS_REGISTERS`):
//! when a dispatch has been recorded, [`SlotTable::scan`] finds each one
//! holding a placeholder and keeps it as a patch, which `apply_ops` rewrites
//! in place with the real address once the slot has a buffer. Handles and
//! host pointers are resolved where `apply_ops` uses them
//! ([`SlotTable::handle`], [`SlotTable::ptr`]).
//!
//! A slot gets its buffer when the dispatch that recorded it executes, and
//! gives it back once the last dispatch that names it has completed -- its
//! own, or a later one on the same command buffer that reads its output
//! cube in place (`chainable_cube`). So the live set is one dispatch's
//! scratch plus whatever cubes are still to be read, whatever IREE records
//! ahead, and call 1 needs as much as every call after it.
//!
//! ```text
//! ROCKET_DEFERRED_SCRATCH=0   take scratch at record time, as before
//! ```

use std::{
    cell::RefCell,
    collections::HashMap,
    ops::Deref,
    os::fd::{AsFd, RawFd},
    sync::{Arc, Mutex, OnceLock},
};

use iree_rocket_hal::rocket::{
    builders::{
        RegCmd, RegisterMeta,
        cna::{CnaDcompAddr0, CnaFeatureDataAddr},
        dpu::DpuDstBaseAddr,
        dpu_rdma::{DpuRdmaBnBaseAddr, DpuRdmaBsBaseAddr, DpuRdmaEwBaseAddr, DpuRdmaSrcBaseAddr},
        ppu::PpuDstBaseAddr,
        ppu_rdma::PpuRdmaSrcBaseAddr,
    },
    device::{Buffer, bo_high_water},
};

use crate::scratch_pool::{ScratchBuffer, class_of};

/// The first placeholder DMA address: the top quarter of the 32-bit IOVA
/// window.
const IOVA_BASE: u32 = 0xC000_0000;
/// How many placeholder bytes one command buffer may hand out.
const WINDOW_BYTES: usize = 1 << 30;
/// Left unused after every slot, so an address one past a slot's end -- or
/// a little further, as a reduced output extent can program -- still names
/// that slot and not the next one.
const SLOT_GAP: usize = 64 * 1024;
/// The first placeholder GEM handle.
const HANDLE_BASE: u32 = 0x4000_0000;

/// Every register that holds a DMA address of a dispatch's operands, matched
/// by register offset (`RegCmd` bits 0..16), which is unique across the NPU's
/// blocks. `PC_BASE_ADDRESS` and `PC_TASK_DMA_BASE_ADDR` are the regcmd
/// buffer's own, set at submit time; `DPU_DATA_CUBE_NOTCH_ADDR` is a stride.
const ADDRESS_REGISTERS: [u32; 9] = [
    CnaFeatureDataAddr::OFFSET,
    CnaDcompAddr0::OFFSET,
    DpuDstBaseAddr::OFFSET,
    DpuRdmaSrcBaseAddr::OFFSET,
    DpuRdmaBsBaseAddr::OFFSET,
    DpuRdmaBnBaseAddr::OFFSET,
    DpuRdmaEwBaseAddr::OFFSET,
    PpuDstBaseAddr::OFFSET,
    PpuRdmaSrcBaseAddr::OFFSET,
];

fn env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("ROCKET_DEFERRED_SCRATCH").map_or(true, |value| value != "0"))
}

/// The `PROT_NONE` reservation placeholder host pointers point into, or
/// `None` if it could not be made (then nothing is deferred).
fn reservation() -> Option<usize> {
    static BASE: OnceLock<Option<usize>> = OnceLock::new();
    *BASE.get_or_init(|| {
        use nix::sys::mman::{MapFlags, ProtFlags, mmap_anonymous};
        // SAFETY: a fresh anonymous mapping that nothing else refers to,
        // inaccessible and never unmapped: a placeholder dereferenced by
        // mistake faults instead of reading or writing someone's memory.
        unsafe {
            mmap_anonymous(
                None,
                std::num::NonZeroUsize::new(WINDOW_BYTES).expect("nonzero"),
                ProtFlags::PROT_NONE,
                MapFlags::MAP_PRIVATE | MapFlags::MAP_NORESERVE,
            )
        }
        .ok()
        .map(|base| base.as_ptr() as usize)
    })
}

/// Whether no real buffer has reached the placeholder ranges.
fn ranges_clear() -> bool {
    let (iova_end, handle) = bo_high_water();
    iova_end <= IOVA_BASE as u64 && handle < HANDLE_BASE
}

/// Whether a recording on this thread may defer a buffer now.
fn may_defer() -> bool {
    env_enabled() && reservation().is_some() && ranges_clear()
}

/// One deferred buffer of a command buffer.
struct Slot {
    fd: RawFd,
    /// What the recording asked for; the buffer it is given is this size's
    /// pool class, as it always was.
    bytes: usize,
    /// Offset of the slot's placeholder DMA address and host pointer from
    /// the start of their ranges.
    offset: usize,
    /// The op that recorded it, and the last op that names it.
    first_use: usize,
    last_use: usize,
    real: Option<ScratchBuffer>,
}

/// A register-program word that names a slot: `regcmd_tasks[task][index]`
/// is that slot's DMA address plus `offset`.
#[derive(Clone, Copy)]
struct Patch {
    task: u32,
    index: u32,
    slot: u32,
    offset: u32,
}

/// What one recorded dispatch needs at execution: the slots it recorded,
/// the slots of earlier dispatches it reads, and its address patches.
#[derive(Default)]
struct OpScratch {
    /// Set when the scan failed: the op must not run.
    poisoned: bool,
    own: std::ops::Range<u32>,
    borrowed: Vec<u32>,
    patches: Vec<Patch>,
}

/// A command buffer's slots, shared between its recording (through the
/// thread-local scope) and its executions.
#[derive(Default)]
pub struct SlotTable {
    slots: Vec<Slot>,
    next_offset: usize,
    ops: HashMap<usize, OpScratch>,
    /// Slots that currently hold a buffer.
    live: Vec<u32>,
}

/// Why a placeholder could not be resolved. Every case is an internal
/// error: a field this module does not know carries a placeholder, or a
/// slot was released before its last reader.
#[derive(Debug)]
pub struct Unresolved(pub &'static str);

pub type Shared = Arc<Mutex<SlotTable>>;

/// A pooled scratch buffer, or a slot standing in for one until the
/// command buffer executes. Either way it dereferences to a [`Buffer`]
/// whose address, handle and pointer the recording uses as it always did.
pub enum Scratch {
    Real(ScratchBuffer),
    Deferred { placeholder: Buffer },
}

impl Deref for Scratch {
    type Target = Buffer;

    fn deref(&self) -> &Buffer {
        match self {
            Scratch::Real(buffer) => buffer,
            Scratch::Deferred { placeholder } => placeholder,
        }
    }
}

struct Recording {
    table: Shared,
    op: usize,
}

thread_local! {
    static RECORDING: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

impl Scratch {
    /// A buffer of at least `bytes` on `fd`: a slot when a recording scope
    /// is active on this thread and the placeholder ranges are clear, a
    /// pooled buffer otherwise. Same contract as [`ScratchBuffer::new`].
    ///
    /// # Safety
    ///
    /// `fd` must be an open Rocket DRM file and `file` the same file, open
    /// for as long as the command buffer recording it.
    pub unsafe fn new(fd: RawFd, bytes: usize, file: impl AsFd) -> Scratch {
        let deferred = RECORDING.with(|recording| {
            let recording = recording.borrow();
            let recording = recording.as_ref()?;
            if !may_defer() {
                return None;
            }
            let mut table = recording
                .table
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            table.defer(fd, bytes, recording.op)
        });
        match deferred {
            Some(placeholder) => Scratch::Deferred { placeholder },
            None => Scratch::Real(unsafe { ScratchBuffer::new(fd, bytes, file) }),
        }
    }
}

/// Runs `record` -- one `dispatch` being recorded as op `op` of the command
/// buffer `table` belongs to -- with deferral on for this thread.
pub fn record<R>(table: &Shared, op: usize, record: impl FnOnce() -> R) -> R {
    struct Restore(Option<Recording>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            RECORDING.with(|recording| *recording.borrow_mut() = previous);
        }
    }
    let previous = RECORDING.with(|recording| {
        recording.borrow_mut().replace(Recording {
            table: Arc::clone(table),
            op,
        })
    });
    let _restore = Restore(previous);
    record()
}

impl SlotTable {
    fn defer(&mut self, fd: RawFd, bytes: usize, op: usize) -> Option<Buffer> {
        let class = class_of(bytes);
        let offset = self.next_offset;
        let end = offset.checked_add(class)?.checked_add(SLOT_GAP)?;
        if end > WINDOW_BYTES {
            return None;
        }
        let id = u32::try_from(self.slots.len()).ok()?;
        let handle = HANDLE_BASE.checked_add(id)?;
        let host_ptr = (reservation()? + offset) as *mut u8;
        self.next_offset = end;
        self.slots.push(Slot {
            fd,
            bytes,
            offset,
            first_use: op,
            last_use: op,
            real: None,
        });
        Some(Buffer {
            handle,
            dma_address: IOVA_BASE + offset as u32,
            size: class,
            host_ptr,
        })
    }

    /// The slot whose placeholder range (gap included) holds `offset`.
    fn slot_at(&self, offset: usize) -> Option<u32> {
        if offset >= self.next_offset {
            return None;
        }
        let index = self
            .slots
            .partition_point(|slot| slot.offset <= offset)
            .checked_sub(1)?;
        Some(index as u32)
    }

    fn slot_of_handle(&self, handle: u32) -> Option<u32> {
        let id = handle.checked_sub(HANDLE_BASE)?;
        ((id as usize) < self.slots.len()).then_some(id)
    }

    fn slot_of_ptr(&self, ptr: usize) -> Option<(u32, usize)> {
        let offset = ptr.checked_sub(reservation()?)?;
        if offset >= WINDOW_BYTES {
            return None;
        }
        let id = self.slot_at(offset)?;
        Some((id, offset - self.slots[id as usize].offset))
    }

    /// Called once `dispatch` has recorded op `op` with slots
    /// `first_slot..` and these register programs: finds every address
    /// register holding a placeholder, and every slot of an earlier op this
    /// one names (a chained cube), whose life it extends to `op`.
    ///
    /// `handles` are every GEM handle the op's jobs list, `host_ptrs` every
    /// host pointer its replicas copy from. Fails if a placeholder-range
    /// address names no slot, or if a real buffer has reached the ranges
    /// since this op's slots were made, when a real address could pass for
    /// a placeholder.
    pub fn scan(
        &mut self,
        op: usize,
        first_slot: usize,
        regcmd_tasks: &[Vec<RegCmd>],
        handles: impl IntoIterator<Item = u32>,
        host_ptrs: impl IntoIterator<Item = usize>,
    ) -> Result<(), Unresolved> {
        let result = self.scan_op(op, first_slot, regcmd_tasks, handles, host_ptrs);
        if result.is_err() {
            self.ops.insert(
                op,
                OpScratch {
                    poisoned: true,
                    ..OpScratch::default()
                },
            );
        }
        result
    }

    fn scan_op(
        &mut self,
        op: usize,
        first_slot: usize,
        regcmd_tasks: &[Vec<RegCmd>],
        handles: impl IntoIterator<Item = u32>,
        host_ptrs: impl IntoIterator<Item = usize>,
    ) -> Result<(), Unresolved> {
        let own = first_slot as u32..self.slots.len() as u32;
        let any_slot = !self.slots.is_empty();
        if !any_slot {
            return Ok(());
        }
        if !ranges_clear() {
            return Err(Unresolved(
                "a real buffer reached the placeholder IOVA or handle range while a dispatch \
                 with deferred scratch was being recorded",
            ));
        }
        let mut patches = Vec::new();
        let mut borrowed = Vec::new();
        let mut note = |table: &mut SlotTable, id: u32| {
            if !own.contains(&id) && !borrowed.contains(&id) {
                borrowed.push(id);
            }
            let slot = &mut table.slots[id as usize];
            slot.last_use = slot.last_use.max(op);
        };
        for (task, program) in regcmd_tasks.iter().enumerate() {
            for (index, command) in program.iter().enumerate() {
                let register = (command.0 & 0xffff) as u32;
                if !ADDRESS_REGISTERS.contains(&register) {
                    continue;
                }
                let value = (command.0 >> 16) as u32;
                let Some(offset) = value.checked_sub(IOVA_BASE) else {
                    continue;
                };
                let Some(id) = self.slot_at(offset as usize) else {
                    return Err(Unresolved(
                        "an address register holds a placeholder-range address that names no slot",
                    ));
                };
                note(self, id);
                patches.push(Patch {
                    task: task as u32,
                    index: index as u32,
                    slot: id,
                    offset: offset - self.slots[id as usize].offset as u32,
                });
            }
        }
        for handle in handles {
            if let Some(id) = self.slot_of_handle(handle) {
                note(self, id);
            }
        }
        for ptr in host_ptrs {
            if let Some((id, _)) = self.slot_of_ptr(ptr) {
                note(self, id);
            }
        }
        if own.is_empty() && borrowed.is_empty() {
            return Ok(());
        }
        self.ops.insert(
            op,
            OpScratch {
                poisoned: false,
                own,
                borrowed,
                patches,
            },
        );
        Ok(())
    }

    /// Gives op `op`'s slots their buffers and writes their real addresses
    /// into its register programs. A slot an earlier op recorded must
    /// still hold the buffer that op wrote.
    ///
    /// # Safety
    ///
    /// Every slot's file must still be open.
    pub unsafe fn materialize(
        &mut self,
        op: usize,
        regcmd_tasks: &mut [Vec<RegCmd>],
    ) -> Result<(), Unresolved> {
        let SlotTable {
            slots, ops, live, ..
        } = self;
        let Some(scratch) = ops.get(&op) else {
            return Ok(());
        };
        if scratch.poisoned {
            return Err(Unresolved(
                "this dispatch's scratch could not be scanned when recorded",
            ));
        }
        for id in scratch.own.clone() {
            let slot = &mut slots[id as usize];
            if slot.real.is_none() {
                let fd = slot.fd;
                slot.real = Some(unsafe {
                    ScratchBuffer::new(fd, slot.bytes, std::os::fd::BorrowedFd::borrow_raw(fd))
                });
                live.push(id);
            }
        }
        for &id in &scratch.borrowed {
            if slots[id as usize].real.is_none() {
                return Err(Unresolved(
                    "a dispatch reads a slot that no longer holds its producer's buffer",
                ));
            }
        }
        for patch in &scratch.patches {
            let real = slots[patch.slot as usize]
                .real
                .as_ref()
                .ok_or(Unresolved("a patched slot holds no buffer"))?;
            let address = real
                .dma_address
                .checked_add(patch.offset)
                .ok_or(Unresolved("a patched address overflows u32"))?;
            let command = regcmd_tasks
                .get_mut(patch.task as usize)
                .and_then(|program| program.get_mut(patch.index as usize))
                .ok_or(Unresolved("a patch names no register-program word"))?;
            command.0 = (command.0 & !(0xffff_ffffu64 << 16)) | ((address as u64) << 16);
        }
        Ok(())
    }

    /// Gives back every slot no op from `next_op` on names: called before
    /// op `next_op` is prepared, when every op before it has completed.
    pub fn release_before(&mut self, next_op: usize) {
        let slots = &mut self.slots;
        self.live.retain(|&id| {
            let slot = &mut slots[id as usize];
            if slot.last_use < next_op {
                slot.real = None;
                false
            } else {
                true
            }
        });
    }

    /// Gives back every slot: the command buffer's execution has ended.
    pub fn release_all(&mut self) {
        self.release_before(usize::MAX);
    }

    /// `handle`, or the real handle of the slot it stands in for.
    pub fn handle(&self, handle: u32) -> Result<u32, Unresolved> {
        match self.slot_of_handle(handle) {
            None => Ok(handle),
            Some(id) => self.slots[id as usize]
                .real
                .as_ref()
                .map(|real| real.handle)
                .ok_or(Unresolved("a placeholder handle's slot holds no buffer")),
        }
    }

    /// `ptr`, or the real host pointer it stands in for.
    pub fn ptr(&self, ptr: *mut u8) -> Result<*mut u8, Unresolved> {
        self.addr(ptr as usize).map(|resolved| resolved as *mut u8)
    }

    /// [`SlotTable::ptr`] for a pointer kept as an address.
    pub fn addr(&self, ptr: usize) -> Result<usize, Unresolved> {
        match self.slot_of_ptr(ptr) {
            None => Ok(ptr),
            Some((id, offset)) => self.slots[id as usize]
                .real
                .as_ref()
                .map(|real| real.host_ptr as usize + offset)
                .ok_or(Unresolved("a placeholder pointer's slot holds no buffer")),
        }
    }

    /// How many slots this command buffer has recorded.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(register: u32, value: u32) -> RegCmd {
        RegCmd::new(0x10, register, value)
    }

    #[test]
    fn address_registers_are_distinct_offsets() {
        let mut offsets = ADDRESS_REGISTERS.to_vec();
        offsets.sort_unstable();
        offsets.dedup();
        assert_eq!(offsets.len(), ADDRESS_REGISTERS.len());
    }

    #[test]
    fn placeholders_name_their_slots_and_patches_keep_offsets() {
        let Some(base) = reservation() else { return };
        let mut table = SlotTable::default();
        let a = table.defer(3, 5000, 0).unwrap();
        let b = table.defer(3, 300 * 1024, 0).unwrap();
        assert_eq!(a.size, 8 * 1024);
        assert_eq!(a.dma_address, IOVA_BASE);
        assert_eq!(
            b.dma_address as usize,
            IOVA_BASE as usize + 8 * 1024 + SLOT_GAP
        );
        assert_eq!(a.host_ptr as usize, base);
        assert_eq!(a.handle, HANDLE_BASE);
        assert_eq!(b.handle, HANDLE_BASE + 1);
        // One past a's end is still a's, not b's.
        assert_eq!(table.slot_at(8 * 1024), Some(0));
        assert_eq!(table.slot_at(8 * 1024 + SLOT_GAP), Some(1));
        assert_eq!(table.slot_of_ptr(b.host_ptr as usize + 16), Some((1, 16)));
        assert_eq!(table.slot_of_handle(7), None);
        assert_eq!(table.slot_of_ptr(0x1000), None);

        // Op 0 recorded both; its program writes b + 0x40 to the DPU
        // output and a real address to the weights.
        let programs = vec![vec![
            command(DpuDstBaseAddr::OFFSET, b.dma_address + 0x40),
            command(CnaDcompAddr0::OFFSET, 0x1000),
            // A non-address register with a placeholder-looking value.
            command(0x4030, IOVA_BASE),
        ]];
        if !ranges_clear() {
            return;
        }
        table.scan(0, 0, &programs, [], []).unwrap();
        let scratch = &table.ops[&0];
        assert_eq!(scratch.own, 0..2);
        assert_eq!(scratch.patches.len(), 1);
        assert_eq!(scratch.patches[0].slot, 1);
        assert_eq!(scratch.patches[0].offset, 0x40);

        // Op 2 chains b's cube through its handle; b now lives to op 2.
        let c = table.defer(3, 4096, 2).unwrap();
        let programs = vec![vec![command(CnaFeatureDataAddr::OFFSET, b.dma_address)]];
        table
            .scan(2, 2, &programs, [b.handle, c.handle], [])
            .unwrap();
        assert_eq!(table.ops[&2].borrowed, vec![1]);
        assert_eq!(table.slots[0].last_use, 0);
        assert_eq!(table.slots[1].last_use, 2);
        assert_eq!(table.slots[2].last_use, 2);
    }

    #[test]
    fn an_address_past_every_slot_is_refused() {
        if reservation().is_none() || !ranges_clear() {
            return;
        }
        let mut table = SlotTable::default();
        table.defer(3, 4096, 0).unwrap();
        let programs = vec![vec![command(
            PpuDstBaseAddr::OFFSET,
            IOVA_BASE + (4096 + SLOT_GAP) as u32,
        )]];
        assert!(table.scan(0, 0, &programs, [], []).is_err());
    }

    #[test]
    fn the_window_falls_back_when_full() {
        if reservation().is_none() {
            return;
        }
        let mut table = SlotTable::default();
        let big = WINDOW_BYTES / 2;
        assert!(table.defer(3, big, 0).is_some());
        assert!(table.defer(3, big, 0).is_none());
    }
}
