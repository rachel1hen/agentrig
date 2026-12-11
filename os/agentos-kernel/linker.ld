ENTRY(_start32)

PHDRS {
    boot PT_LOAD FLAGS(5);  /* R + X */
    ro   PT_LOAD FLAGS(4);  /* R */
    data PT_LOAD FLAGS(6);  /* R + W */
    note PT_NOTE FLAGS(4);  /* PVH XEN_ELFNOTE_PHYS32_ENTRY */
}

SECTIONS {
    . = 1M;
    __kernel_start = .;

    .text : ALIGN(4K) {
        KEEP(*(.text.boot))
        *(.text .text.*)
    } :boot

    .note.Xen : ALIGN(4) {
        KEEP(*(.note.Xen))
    } :ro :note

    .rodata : ALIGN(4K) {
        *(.rodata .rodata.*)
    } :ro

    .data : ALIGN(4K) {
        *(.data .data.*)
    } :data

    .bss : ALIGN(4K) {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4K);
        __bss_end = .;
    } :data

    . = ALIGN(4K);
    __kernel_end = .;

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment*)
        *(.note.gnu.*)
    }
}
