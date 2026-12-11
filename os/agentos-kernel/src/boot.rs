//! PVH 32-bit protected-mode entry -> 2 MiB huge-page identity mapping (16 GiB) -> 64-bit Long Mode.

use core::arch::global_asm;

// XEN_ELFNOTE_PHYS32_ENTRY (type = 18) tells QEMU `-kernel` to boot this ELF64
// binary directly in 32-bit protected mode at `_start32` with `ebx = hvm_start_info`.
global_asm!(
    r#"
.section .note.Xen, "a", @note
.align 4
    .long 4                 // namesz ("Xen\0")
    .long 4                 // descsz (u32 entry phys addr)
    .long 18                // XEN_ELFNOTE_PHYS32_ENTRY
    .asciz "Xen"
    .align 4
    .long _start32

.section .text.boot, "ax"
.code32
.global _start32
_start32:
    cli
    // Preserve PVH hvm_start_info physical pointer (ebx) in esi across setup
    mov esi, ebx

    // Clear BSS (__bss_start .. __bss_end)
    mov edi, offset __bss_start
    mov ecx, offset __bss_end
    sub ecx, edi
    shr ecx, 2
    xor eax, eax
    rep stosd

    // Build 4-level identity page tables covering 0 .. 16 GiB using 2 MiB huge pages:
    //   PML4[0] = PDPT | 0x03 (Present | Writable)
    mov eax, offset boot_pdpt
    or eax, 0x03
    mov dword ptr [boot_pml4], eax
    mov dword ptr [boot_pml4 + 4], 0

    //   PDPT[i] = PD[i] | 0x03 for i = 0..16
    xor ecx, ecx
.Lfill_pdpt:
    mov eax, ecx
    shl eax, 12             // i * 4096
    add eax, offset boot_pds
    or eax, 0x03
    mov dword ptr [boot_pdpt + ecx * 8], eax
    mov dword ptr [boot_pdpt + ecx * 8 + 4], 0
    inc ecx
    cmp ecx, 16
    jl .Lfill_pdpt

    //   Fill 16 * 512 = 8192 2 MiB huge-page entries (0x0 .. 16 GiB)
    xor ecx, ecx
.Lfill_pd:
    // phys_addr = ecx * 2 MiB = (ecx << 21)
    mov eax, ecx
    shl eax, 21
    mov edx, ecx
    shr edx, 11             // upper 32 bits of (ecx << 21)
    or eax, 0x83            // Present | Writable | PageSize (2 MiB)
    mov dword ptr [boot_pds + ecx * 8], eax
    mov dword ptr [boot_pds + ecx * 8 + 4], edx
    inc ecx
    cmp ecx, 8192
    jl .Lfill_pd

    // Load CR3 with PML4
    mov eax, offset boot_pml4
    mov cr3, eax

    // Enable PAE (CR4.PAE = bit 5)
    mov eax, cr4
    or eax, (1 << 5)
    mov cr4, eax

    // Enable Long Mode (IA32_EFER.LME = bit 8)
    mov ecx, 0xC0000080
    rdmsr
    or eax, (1 << 8)
    wrmsr

    // Enable Paging (CR0.PG = bit 31) and Protection (CR0.PE = bit 0)
    mov eax, cr0
    or eax, 0x80000001
    mov cr0, eax

    // Load 64-bit GDT and far-return into 64-bit Long Mode
    lgdt [boot_gdt_desc]
    mov eax, offset _start64
    push 0x08
    push eax
    retf

.code64
.global _start64
_start64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax

    // Set 64 KiB aligned kernel stack
    lea rsp, [rip + boot_stack_top]
    and rsp, -16
    cld

    // Pass preserved PVH hvm_start_info pointer in rdi (System V arg 0)
    mov edi, esi
    call kernel_main

.Lhalt_forever:
    cli
    hlt
    jmp .Lhalt_forever

.section .rodata
.align 16
boot_gdt:
    .quad 0x0000000000000000    // 0x00 null
    .quad 0x00AF9A000000FFFF    // 0x08 64-bit kernel code (L=1, P=1, DPL=0)
    .quad 0x00CF92000000FFFF    // 0x10 64-bit kernel data (P=1, W=1, DPL=0)
boot_gdt_end:

boot_gdt_desc:
    .word boot_gdt_end - boot_gdt - 1
    .quad boot_gdt

.section .bss
.align 4096
boot_pml4:
    .skip 4096
.align 4096
boot_pdpt:
    .skip 4096
.align 4096
boot_pds:
    .skip 4096 * 16             // 16 PD tables = 16 GiB of 2 MiB huge pages
.align 16
boot_stack_bottom:
    .skip 65536                 // 64 KiB kernel stack
boot_stack_top:
"#
);
