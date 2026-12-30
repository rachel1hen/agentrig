//! PVH E820 memory map parser, zero-syscall Kernel Heap (`#[global_allocator]`),
//! and contiguous 64-byte-aligned Tensor Arena claiming >98% of VM RAM.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

const PVH_MAGIC: u32 = 0x336E_C578;
const HVM_MEMMAP_TYPE_RAM: u32 = 1;
const MAX_MAPPED_PHYS: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB mapped in boot.rs
const HEAP_SIZE: usize = 32 * 1024 * 1024; // 32 MiB kernel heap (always < 4 GiB for Virtqueues)

extern "C" {
    static __kernel_start: u8;
    static __kernel_end: u8;
}

#[repr(C)]
struct HvmStartInfo {
    magic: u32,
    version: u32,
    flags: u32,
    nr_modules: u32,
    modlist_paddr: u64,
    cmdline_paddr: u64,
    rsdp_paddr: u64,
    memmap_paddr: u64,
    memmap_entries: u32,
    reserved: u32,
}

#[repr(C)]
struct HvmMemmapEntry {
    addr: u64,
    size: u64,
    entry_type: u32,
    reserved: u32,
}

pub struct BumpHeap {
    start: AtomicUsize,
    end: AtomicUsize,
    next: AtomicUsize,
}

impl BumpHeap {
    const fn empty() -> Self {
        Self {
            start: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
        }
    }

    fn init(&self, start: usize, size: usize) {
        self.start.store(start, Ordering::SeqCst);
        self.end.store(start + size, Ordering::SeqCst);
        self.next.store(start, Ordering::SeqCst);
    }

    pub fn used_bytes(&self) -> usize {
        self.next.load(Ordering::Relaxed).saturating_sub(self.start.load(Ordering::Relaxed))
    }
}

// SAFETY: `alloc` hands out aligned, non-overlapping ranges by atomically advancing `next`, and memory is never reused.
unsafe impl GlobalAlloc for BumpHeap {
    /// # Safety
    /// `layout` must have non-zero size, as `GlobalAlloc` requires.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let align = layout.align().max(16);
        let size = layout.size();
        let end = self.end.load(Ordering::Relaxed);
        loop {
            let cur = self.next.load(Ordering::Relaxed);
            let aligned = (cur + align - 1) & !(align - 1);
            let next = match aligned.checked_add(size) {
                Some(n) if n <= end => n,
                _ => return core::ptr::null_mut(),
            };
            if self.next.compare_exchange(cur, next, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
                return aligned as *mut u8;
            }
        }
    }

    /// # Safety
    /// No requirement: this allocator never frees, so the call does nothing.
    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
        // Unikernel single-job lifetime: heap allocations are small metadata & scratch buffers;
        // tensor payloads live directly in the static TensorArena with zero churn.
    }
}

#[global_allocator]
pub static KERNEL_HEAP: BumpHeap = BumpHeap::empty();

pub struct TensorArena {
    base: usize,
    size: usize,
    offset: usize,
}

impl TensorArena {
    pub fn total_bytes(&self) -> usize { self.size }
    pub fn used_bytes(&self) -> usize { self.offset }

    pub fn alloc_slice(&mut self, len: usize, align: usize) -> Result<&'static mut [u8], &'static str> {
        let a = align.max(64);
        let start = (self.base + self.offset + a - 1) & !(a - 1);
        let end = start.checked_add(len).ok_or("arena overflow")?;
        if end > self.base + self.size {
            return Err("tensor arena out of memory");
        }
        self.offset = end - self.base;
        // SAFETY: `start..end` was just checked to lie inside the arena, and `offset` moves past it so no other slice overlaps.
        Ok(unsafe { core::slice::from_raw_parts_mut(start as *mut u8, len) })
    }
}

pub struct MemoryReport {
    pub kernel_bytes: usize,
    pub total_ram_bytes: u64,
    #[allow(dead_code)]
    pub heap_base: usize,
    pub heap_bytes: usize,
    pub arena: TensorArena,
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

pub fn init(start_info_phys: u64) -> MemoryReport {
    let kstart = core::ptr::addr_of!(__kernel_start) as u64;
    let kend = core::ptr::addr_of!(__kernel_end) as u64;
    let kernel_bytes = (kend - kstart) as usize;

    // Place 32 MiB kernel heap safely above kernel end (aligned to 2 MiB, always < 4 GiB)
    let heap_base = align_up(kend + 0x20_0000, 0x20_0000);
    let heap_end = heap_base + HEAP_SIZE as u64;

    let mut total_ram: u64 = 0;
    let mut best_arena_base: u64 = heap_end;
    let mut best_arena_size: u64 = 64 * 1024 * 1024; // conservative fallback if no E820

    if start_info_phys != 0 && start_info_phys < MAX_MAPPED_PHYS {
        // SAFETY: the address is non-zero and inside the mapped range; the PVH boot protocol places the start info there, and its magic is checked before use.
        let info = unsafe { &*(start_info_phys as *const HvmStartInfo) };
        if info.magic == PVH_MAGIC && info.version >= 1 && info.memmap_paddr != 0 && info.memmap_entries > 0 {
            // SAFETY: the magic and version were checked, so the loader guarantees `memmap_entries` valid entries at this address. That the table lies in mapped memory is trusted, not checked.
            let entries = unsafe {
                core::slice::from_raw_parts(
                    info.memmap_paddr as *const HvmMemmapEntry,
                    (info.memmap_entries as usize).min(128),
                )
            };
            best_arena_size = 0;
            for e in entries {
                if e.entry_type != HVM_MEMMAP_TYPE_RAM || e.size == 0 {
                    continue;
                }
                let r_start = e.addr;
                let r_end = e.addr.saturating_add(e.size).min(MAX_MAPPED_PHYS);
                if r_end <= r_start {
                    continue;
                }
                total_ram = total_ram.saturating_add(r_end - r_start);

                // Carve candidate arena region excluding anything below heap_end
                let cand_start = align_up(r_start.max(heap_end), 4096);
                if r_end > cand_start {
                    let cand_size = r_end - cand_start;
                    if cand_size > best_arena_size {
                        best_arena_base = cand_start;
                        best_arena_size = cand_size;
                    }
                }
            }
        }
    }

    if total_ram == 0 {
        total_ram = heap_end + best_arena_size;
    }

    KERNEL_HEAP.init(heap_base as usize, HEAP_SIZE);

    MemoryReport {
        kernel_bytes,
        total_ram_bytes: total_ram,
        heap_base: heap_base as usize,
        heap_bytes: HEAP_SIZE,
        arena: TensorArena {
            base: best_arena_base as usize,
            size: best_arena_size as usize,
            offset: 0,
        },
    }
}
