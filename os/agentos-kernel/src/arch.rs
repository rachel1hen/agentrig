//! x86_64 low-level hardware primitives: port I/O, IDT exceptions, SIMD/AVX2 unlock,
//! PIT-calibrated RDTSC timer, and QEMU `isa-debug-exit`.

use core::arch::{asm, x86_64::__cpuid_count};
use agentos_ai::quant::SimdCaps;

// ---------------------------------------------------------------------------
// Port I/O
// ---------------------------------------------------------------------------

/// # Safety
/// Caller must run in ring 0 and know that accessing `port` has no memory-unsafe side effect.
#[inline]
pub unsafe fn outb(port: u16, val: u8) {
    asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
}

/// # Safety
/// Caller must run in ring 0 and know that accessing `port` has no memory-unsafe side effect.
#[inline]
pub unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
    val
}

/// # Safety
/// Caller must run in ring 0 and know that accessing `port` has no memory-unsafe side effect.
#[inline]
pub unsafe fn outw(port: u16, val: u16) {
    asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags));
}

/// # Safety
/// Caller must run in ring 0 and know that accessing `port` has no memory-unsafe side effect.
#[inline]
pub unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags));
    val
}

/// # Safety
/// Caller must run in ring 0 and know that accessing `port` has no memory-unsafe side effect.
#[inline]
pub unsafe fn outl(port: u16, val: u32) {
    asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
}

/// # Safety
/// Caller must run in ring 0 and know that accessing `port` has no memory-unsafe side effect.
#[inline]
pub unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags));
    val
}

/// Cleanly exit QEMU via `-device isa-debug-exit,iobase=0xf4,iosize=0x04`.
/// QEMU exits with status `(code << 1) | 1`:
///   `0x10` -> exit code 33 (PASS)
///   `0x11` -> exit code 35 (FAIL)
pub fn qemu_exit(code: u32) -> ! {
    // SAFETY: ring 0; 0xF4 is the QEMU debug-exit port, and `cli; hlt` never returns to Rust code.
    unsafe {
        outl(0xF4, code);
        loop {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

// ---------------------------------------------------------------------------
// 64-bit Interrupt Descriptor Table (clean exception diagnostics)
// ---------------------------------------------------------------------------

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    off_lo: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    off_mid: u16,
    off_hi: u32,
    zero: u32,
}

impl IdtEntry {
    const fn missing() -> Self {
        Self { off_lo: 0, selector: 0, ist: 0, type_attr: 0, off_mid: 0, off_hi: 0, zero: 0 }
    }

    fn set_handler(&mut self, addr: u64) {
        self.off_lo = addr as u16;
        self.selector = 0x08; // 64-bit kernel code segment
        self.ist = 0;
        self.type_attr = 0x8E; // Present | DPL=0 | Interrupt Gate
        self.off_mid = (addr >> 16) as u16;
        self.off_hi = (addr >> 32) as u32;
        self.zero = 0;
    }
}

#[repr(C, packed)]
struct IdtDesc {
    limit: u16,
    base: u64,
}

static mut IDT: [IdtEntry; 32] = [IdtEntry::missing(); 32];

macro_rules! exc_stub {
    ($name:ident, $vec:expr, $label:expr) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            core::arch::naked_asm!(
                "mov rdi, {vec}",
                "mov rsi, [rsp]",       // RIP (or error code for err-code vectors)
                "mov rdx, [rsp + 8]",
                "call {report}",
                vec = const $vec,
                report = sym exception_abort,
            );
        }
    };
}

extern "C" fn exception_abort(vec: u64, w0: u64, w1: u64) -> ! {
    let cr2: u64;
    // SAFETY: reading CR2 in ring 0 only copies the fault address.
    unsafe { asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack)); }
    crate::serial_println!(
        "{{\"event\":\"exception\",\"vector\":{},\"w0\":\"0x{:x}\",\"w1\":\"0x{:x}\",\"cr2\":\"0x{:x}\"}}",
        vec, w0, w1, cr2
    );
    qemu_exit(0x11);
}

exc_stub!(exc_de, 0, "#DE");
exc_stub!(exc_ud, 6, "#UD");
exc_stub!(exc_nm, 7, "#NM");
exc_stub!(exc_df, 8, "#DF");
exc_stub!(exc_gp, 13, "#GP");
exc_stub!(exc_pf, 14, "#PF");
exc_stub!(exc_generic, 255, "#EXC");

pub fn init_idt() {
    // SAFETY: runs once at boot with interrupts off on a single CPU, so nothing else touches the static IDT; every index is < 32, inside the table.
    unsafe {
        let idt_ptr = core::ptr::addr_of_mut!(IDT) as *mut IdtEntry;
        for i in 0..32 {
            (*idt_ptr.add(i)).set_handler(exc_generic as *const () as u64);
        }
        (*idt_ptr.add(0)).set_handler(exc_de as *const () as u64);
        (*idt_ptr.add(6)).set_handler(exc_ud as *const () as u64);
        (*idt_ptr.add(7)).set_handler(exc_nm as *const () as u64);
        (*idt_ptr.add(8)).set_handler(exc_df as *const () as u64);
        (*idt_ptr.add(13)).set_handler(exc_gp as *const () as u64);
        (*idt_ptr.add(14)).set_handler(exc_pf as *const () as u64);

        let desc = IdtDesc {
            limit: (core::mem::size_of::<[IdtEntry; 32]>() - 1) as u16,
            base: core::ptr::addr_of!(IDT) as u64,
        };
        asm!("lidt [{}]", in(reg) &desc, options(readonly, nostack, preserves_flags));
    }
}

// ---------------------------------------------------------------------------
// SIMD / AVX2 / FMA Hardware Activation
// ---------------------------------------------------------------------------

pub fn enable_simd() -> SimdCaps {
    let leaf1 = __cpuid_count(1, 0);
    let leaf7 = __cpuid_count(7, 0);

    let sse2 = (leaf1.edx & (1 << 26)) != 0;
    let xsave = (leaf1.ecx & (1 << 26)) != 0;
    let avx_hw = (leaf1.ecx & (1 << 28)) != 0;
    let fma_hw = (leaf1.ecx & (1 << 12)) != 0;
    let avx2_hw = (leaf7.ebx & (1 << 5)) != 0;

    // SAFETY: ring 0; only the FPU/SSE/AVX enable bits change, and AVX state only after CPUID reports it.
    unsafe {
        // Clear CR0.EM (bit 2) & CR0.TS (bit 3), set CR0.MP (bit 1)
        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 &= !((1 << 2) | (1 << 3));
        cr0 |= 1 << 1;
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        // Set CR4.OSFXSR (bit 9) | CR4.OSXMMEXCPT (bit 10)
        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 10);
        if xsave && avx_hw {
            cr4 |= 1 << 18; // CR4.OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        if xsave && avx_hw {
            // Enable XCR0 bits: x87 (0) | SSE (1) | AVX (2)
            let mut eax: u32;
            let mut edx: u32;
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") eax,
                out("edx") edx,
                options(nomem, nostack, preserves_flags)
            );
            eax |= 0x7;
            asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") eax,
                in("edx") edx,
                options(nomem, nostack, preserves_flags)
            );
        }
    }

    let avx = xsave && avx_hw;
    SimdCaps {
        sse2,
        avx,
        avx2: avx && avx2_hw,
        fma: avx && fma_hw,
    }
}

// ---------------------------------------------------------------------------
// Cycle-accurate RDTSC Timer calibrated via legacy PIT Channel 2
// ---------------------------------------------------------------------------

static mut TSC_KHZ: u64 = 2_000_000; // safe default (2 GHz)

#[inline]
pub fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: `rdtsc` reads a counter and touches no memory.
    unsafe {
        asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

pub fn calibrate_tsc_khz() -> u64 {
    // 10 ms gate on PIT channel 2 (1,193,182 Hz / 100 = 11,932 ticks)
    const PIT_TICKS_10MS: u16 = 11_932;
    // SAFETY: ring 0; ports 0x61, 0x42 and 0x43 are the PC speaker gate and PIT channel 2, which nothing else uses.
    let ticks = unsafe {
        // Gate channel 2, disable speaker
        let p61 = (inb(0x61) & 0xFD) | 0x01;
        outb(0x61, p61);
        // Channel 2, lobyte/hibyte, mode 0 (one-shot)
        outb(0x43, 0xB0);
        outb(0x42, (PIT_TICKS_10MS & 0xFF) as u8);
        outb(0x42, (PIT_TICKS_10MS >> 8) as u8);

        let t0 = rdtsc();
        // Wait until bit 5 of port 0x61 (PIT OUT2) goes high
        let mut guard: u32 = 0;
        while (inb(0x61) & 0x20) == 0 && guard < 10_000_000 {
            guard += 1;
            core::hint::spin_loop();
        }
        let t1 = rdtsc();
        t1.saturating_sub(t0)
    };
    let khz = (ticks / 10).max(100_000); // floor 100 MHz sanity guard
    // SAFETY: single CPU, written during boot before any reader runs.
    unsafe { TSC_KHZ = khz; }
    khz
}

pub fn ticks_to_us(delta: u64) -> u64 {
    // SAFETY: single CPU, and the only write happens during boot.
    let khz = unsafe { TSC_KHZ };
    (delta.saturating_mul(1000)) / khz.max(1)
}
