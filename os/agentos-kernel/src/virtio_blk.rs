//! Bare-metal PCI bus scanner & Legacy VirtIO-Blk driver (Vendor 0x1AF4, Device 0x1001).
//!
//! Performs zero-OS-overhead DMA block reads directly from the attached raw
//! disk image into the AgentOS Tensor Arena using a single page-aligned Virtqueue.

use alloc::alloc::{alloc_zeroed, Layout};
use core::sync::atomic::{fence, Ordering};
use crate::arch::{inb, inl, inw, outb, outl, outw};

const PCI_CFG_ADDR: u16 = 0xCF8;
const PCI_CFG_DATA: u16 = 0xCFC;
const VIRTIO_VENDOR: u16 = 0x1AF4;
const VIRTIO_BLK_LEGACY: u16 = 0x1001;

// Legacy VirtIO PCI I/O register offsets
const REG_DEV_FEATURES: u16 = 0x00;
const REG_DRV_FEATURES: u16 = 0x04;
const REG_QUEUE_PFN: u16 = 0x08;
const REG_QUEUE_SIZE: u16 = 0x0C;
const REG_QUEUE_SEL: u16 = 0x0E;
const REG_QUEUE_NOTIFY: u16 = 0x10;
const REG_DEV_STATUS: u16 = 0x12;
const REG_ISR_STATUS: u16 = 0x13;
const REG_CAPACITY_LO: u16 = 0x14;
const REG_CAPACITY_HI: u16 = 0x18;

const STATUS_ACK: u8 = 1;
const STATUS_DRIVER: u8 = 2;
const STATUS_DRIVER_OK: u8 = 4;

const VRING_DESC_F_NEXT: u16 = 1;
const VRING_DESC_F_WRITE: u16 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct VirtqDesc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

#[repr(C)]
struct VirtioBlkReqHdr {
    req_type: u32, // 0 = VIRTIO_BLK_T_IN (read)
    reserved: u32,
    sector: u64,
}

/// # Safety
/// Caller must run in ring 0 with no concurrent PCI configuration access (address and data ports are a pair).
unsafe fn pci_read32(bus: u8, slot: u8, func: u8, offset: u8) -> u32 {
    let addr: u32 = (1 << 31)
        | ((bus as u32) << 16)
        | ((slot as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    outl(PCI_CFG_ADDR, addr);
    inl(PCI_CFG_DATA)
}

/// # Safety
/// As `pci_read32`; `val` must also be valid for that register, since it can enable device DMA.
unsafe fn pci_write32(bus: u8, slot: u8, func: u8, offset: u8, val: u32) {
    let addr: u32 = (1 << 31)
        | ((bus as u32) << 16)
        | ((slot as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    outl(PCI_CFG_ADDR, addr);
    outl(PCI_CFG_DATA, val);
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

pub struct VirtioBlk {
    io_base: u16,
    qsize: u16,
    desc_ptr: *mut VirtqDesc,
    avail_ptr: *mut u16,
    used_ptr: *mut u8,
    req_hdr: *mut VirtioBlkReqHdr,
    status_byte: *mut u8,
    avail_idx: u16,
    last_used_idx: u16,
    pub capacity_sectors: u64,
}

impl VirtioBlk {
    pub fn probe() -> Result<Self, &'static str> {
        let mut found: Option<(u8, u8, u8)> = None;
        'scan: for bus in 0u8..8 {
            for slot in 0u8..32 {
                // SAFETY: ring 0, single CPU; reading a PCI id has no side effect.
                let id = unsafe { pci_read32(bus, slot, 0, 0x00) };
                let vendor = (id & 0xFFFF) as u16;
                let device = (id >> 16) as u16;
                if vendor == VIRTIO_VENDOR && device == VIRTIO_BLK_LEGACY {
                    found = Some((bus, slot, 0));
                    break 'scan;
                }
            }
        }
        let (bus, slot, func) = found.ok_or("virtio-blk PCI device (1af4:1001) not found")?;

        // SAFETY: ring 0, single CPU, and the device was identified above as legacy virtio-blk; queue memory is owned by this driver.
        unsafe {
            // Enable I/O space (bit 0) and Bus Master DMA (bit 2)
            let cmd = pci_read32(bus, slot, func, 0x04);
            pci_write32(bus, slot, func, 0x04, cmd | 0x05);

            let bar0 = pci_read32(bus, slot, func, 0x10);
            if (bar0 & 1) == 0 {
                return Err("virtio-blk BAR0 is not I/O port space (use disable-modern=on)");
            }
            let io_base = (bar0 & !0x3) as u16;

            // Reset -> ACK -> DRIVER
            outb(io_base + REG_DEV_STATUS, 0);
            outb(io_base + REG_DEV_STATUS, STATUS_ACK);
            outb(io_base + REG_DEV_STATUS, STATUS_ACK | STATUS_DRIVER);

            let _dev_feat = inl(io_base + REG_DEV_FEATURES);
            outl(io_base + REG_DRV_FEATURES, 0); // minimal baseline features

            // Select queue 0 and query its ring size
            outw(io_base + REG_QUEUE_SEL, 0);
            let qsize = inw(io_base + REG_QUEUE_SIZE);
            if qsize < 4 {
                return Err("virtio-blk queue size too small");
            }

            // Legacy Virtqueue layout (page-aligned 4096 bytes)
            let qs = qsize as usize;
            let desc_bytes = qs * 16;
            let avail_bytes = 6 + 2 * qs;
            let used_offset = align_up(desc_bytes + avail_bytes, 4096);
            let used_bytes = 6 + 8 * qs;
            let total_bytes = align_up(used_offset + used_bytes, 4096);

            let q_mem = alloc_zeroed(Layout::from_size_align(total_bytes, 4096).unwrap());
            if q_mem.is_null() {
                return Err("failed to allocate page-aligned virtqueue");
            }
            let pfn = (q_mem as u64) >> 12;
            outl(io_base + REG_QUEUE_PFN, pfn as u32);

            let cap_lo = inl(io_base + REG_CAPACITY_LO) as u64;
            let cap_hi = inl(io_base + REG_CAPACITY_HI) as u64;
            let capacity_sectors = cap_lo | (cap_hi << 32);

            // Set DRIVER_OK
            outb(io_base + REG_DEV_STATUS, STATUS_ACK | STATUS_DRIVER | STATUS_DRIVER_OK);

            // Allocate DMA request header + status byte in low kernel heap
            let req_hdr = alloc_zeroed(Layout::from_size_align(64, 64).unwrap()) as *mut VirtioBlkReqHdr;
            let status_byte = alloc_zeroed(Layout::from_size_align(64, 64).unwrap());

            Ok(Self {
                io_base,
                qsize,
                desc_ptr: q_mem as *mut VirtqDesc,
                avail_ptr: q_mem.add(desc_bytes) as *mut u16,
                used_ptr: q_mem.add(used_offset),
                req_hdr,
                status_byte,
                avail_idx: 0,
                last_used_idx: 0,
                capacity_sectors,
            })
        }
    }

    /// Read `buf.len()` bytes (must be a multiple of 512) starting at `start_sector` via DMA.
    pub fn read_sectors(&mut self, start_sector: u64, buf: &mut [u8]) -> Result<(), &'static str> {
        if buf.len() % 512 != 0 {
            return Err("read_sectors buffer must be 512-byte aligned length");
        }
        // Chunk reads in 64 KiB (128 sectors) DMA transfers for clean latency & safety
        const MAX_CHUNK: usize = 65_536;
        let mut done = 0usize;
        while done < buf.len() {
            let chunk_len = (buf.len() - done).min(MAX_CHUNK);
            let sector = start_sector + (done / 512) as u64;
            self.read_chunk(sector, &mut buf[done..done + chunk_len])?;
            done += chunk_len;
        }
        Ok(())
    }

    fn read_chunk(&mut self, sector: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        // SAFETY: the queue pointers were set up by `probe`, and `&mut self` means one request is in flight at a time.
        unsafe {
            (*self.req_hdr).req_type = 0; // VIRTIO_BLK_T_IN
            (*self.req_hdr).reserved = 0;
            (*self.req_hdr).sector = sector;
            *self.status_byte = 0xFF;

            // Descriptor 0: request header (device-readable)
            *self.desc_ptr.add(0) = VirtqDesc {
                addr: self.req_hdr as u64,
                len: core::mem::size_of::<VirtioBlkReqHdr>() as u32,
                flags: VRING_DESC_F_NEXT,
                next: 1,
            };
            // Descriptor 1: destination DMA buffer in Tensor Arena (device-writable)
            *self.desc_ptr.add(1) = VirtqDesc {
                addr: dst.as_mut_ptr() as u64,
                len: dst.len() as u32,
                flags: VRING_DESC_F_NEXT | VRING_DESC_F_WRITE,
                next: 2,
            };
            // Descriptor 2: 1-byte completion status (device-writable)
            *self.desc_ptr.add(2) = VirtqDesc {
                addr: self.status_byte as u64,
                len: 1,
                flags: VRING_DESC_F_WRITE,
                next: 0,
            };

            let ring_slot = (self.avail_idx % self.qsize) as usize;
            // avail ring layout: flags (u16), idx (u16), ring[0..] (u16)
            core::ptr::write_volatile(self.avail_ptr.add(2 + ring_slot), 0u16);
            fence(Ordering::SeqCst);
            self.avail_idx = self.avail_idx.wrapping_add(1);
            core::ptr::write_volatile(self.avail_ptr.add(1), self.avail_idx);
            fence(Ordering::SeqCst);

            // Ring doorbell for queue 0
            outw(self.io_base + REG_QUEUE_NOTIFY, 0);

            // Poll used.idx (used ring layout: flags u16, idx u16, ...)
            let used_idx_ptr = self.used_ptr.add(2) as *const u16;
            let mut spins: u64 = 0;
            while core::ptr::read_volatile(used_idx_ptr) == self.last_used_idx {
                spins += 1;
                if spins > 500_000_000 {
                    return Err("virtio-blk DMA timeout");
                }
                core::hint::spin_loop();
            }
            fence(Ordering::SeqCst);
            self.last_used_idx = self.last_used_idx.wrapping_add(1);
            let _isr = inb(self.io_base + REG_ISR_STATUS);

            if core::ptr::read_volatile(self.status_byte) != 0 {
                return Err("virtio-blk device reported I/O error");
            }
        }
        Ok(())
    }
}
