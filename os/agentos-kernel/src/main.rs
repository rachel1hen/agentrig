//! AgentOS — From-scratch pure-Rust `no_std` x86_64 bare-metal AI unikernel.

#![no_std]
#![no_main]

extern crate alloc;

mod arch;
mod boot;
mod memory;
mod serial;
mod virtio_blk;

use alloc::vec::Vec;
use core::panic::PanicInfo;

use agentos_ai::gguf::GgufModel;
use agentos_ai::quant::{dot_f32, dot_f32_scalar, SimdCaps};
use agentos_ai::transformer::Transformer;
use agentos_ai::volume::{crc32, VolumeHeader, WorkloadMode, VOLUME_HEADER_SIZE};

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    serial_println!("{{\"event\":\"panic\",\"message\":\"{}\"}}", info);
    arch::qemu_exit(0x11);
}

fn verify_simd_hardware(caps: SimdCaps) -> Result<f32, &'static str> {
    let mut a = [0.0f32; 64];
    let mut b = [0.0f32; 64];
    for i in 0..64 {
        a[i] = ((i as f32) - 31.5) * 0.125;
        b[i] = ((63 - i) as f32) * 0.0625;
    }
    let expected = dot_f32_scalar(&a, &b);
    let actual = dot_f32(&a, &b, caps);
    let diff = (expected - actual).abs();
    if !actual.is_finite() || diff > 1e-3 {
        return Err("SIMD dot-product verification mismatch");
    }
    Ok(actual)
}

#[no_mangle]
pub extern "C" fn kernel_main(start_info_phys: u64) -> ! {
    let t_boot0 = arch::rdtsc();
    serial::init();
    serial_println!();
    arch::init_idt();
    let tsc_khz = arch::calibrate_tsc_khz();
    let caps = arch::enable_simd();

    let boot_us = arch::ticks_to_us(arch::rdtsc().saturating_sub(t_boot0));
    serial_println!(
        "{{\"event\":\"boot\",\"os\":\"AgentOS\",\"version\":\"0.1.0\",\"arch\":\"x86_64-none\",\"tsc_khz\":{},\"boot_us\":{}}}",
        tsc_khz, boot_us
    );

    let simd_val = match verify_simd_hardware(caps) {
        Ok(v) => v,
        Err(e) => {
            serial_println!("{{\"event\":\"error\",\"stage\":\"simd\",\"error\":\"{}\"}}", e);
            arch::qemu_exit(0x11);
        }
    };
    serial_println!(
        "{{\"event\":\"cpu\",\"simd_tier\":\"{}\",\"sse2\":{},\"avx\":{},\"avx2\":{},\"fma\":{},\"dot_check\":{:.4}}}",
        caps.tier_name(), caps.sse2, caps.avx, caps.avx2, caps.fma, simd_val
    );

    let mut mem = memory::init(start_info_phys);
    serial_println!(
        "{{\"event\":\"memory\",\"kernel_kib\":{},\"total_ram_mib\":{},\"heap_mib\":{},\"tensor_arena_mib\":{}}}",
        mem.kernel_bytes / 1024,
        mem.total_ram_bytes / (1024 * 1024),
        mem.heap_bytes / (1024 * 1024),
        mem.arena.total_bytes() / (1024 * 1024),
    );

    // Probe VirtIO-Blk and DMA-read the AGENTOS1 raw volume straight into the Tensor Arena
    let mut blk = match virtio_blk::VirtioBlk::probe() {
        Ok(b) => b,
        Err(e) => {
            serial_println!("{{\"event\":\"error\",\"stage\":\"virtio\",\"error\":\"{}\"}}", e);
            arch::qemu_exit(0x11);
        }
    };

    let mut hdr_buf = [0u8; VOLUME_HEADER_SIZE];
    if let Err(e) = blk.read_sectors(0, &mut hdr_buf) {
        serial_println!("{{\"event\":\"error\",\"stage\":\"volume_header\",\"error\":\"{}\"}}", e);
        arch::qemu_exit(0x11);
    }
    let hdr = match VolumeHeader::parse(&hdr_buf) {
        Ok(h) => h,
        Err(e) => {
            serial_println!("{{\"event\":\"error\",\"stage\":\"volume_parse\",\"error\":\"{}\"}}", e);
            arch::qemu_exit(0x11);
        }
    };

    let payload_len = hdr.payload_len as usize;
    let padded_len = (payload_len + 511) & !511;
    let payload_buf = match mem.arena.alloc_slice(padded_len.max(512), 64) {
        Ok(s) => s,
        Err(e) => {
            serial_println!("{{\"event\":\"error\",\"stage\":\"arena_alloc\",\"error\":\"{}\"}}", e);
            arch::qemu_exit(0x11);
        }
    };

    let t_io0 = arch::rdtsc();
    if payload_len > 0 {
        if let Err(e) = blk.read_sectors((VOLUME_HEADER_SIZE / 512) as u64, &mut payload_buf[..padded_len]) {
            serial_println!("{{\"event\":\"error\",\"stage\":\"virtio_read\",\"error\":\"{}\"}}", e);
            arch::qemu_exit(0x11);
        }
    }
    let io_us = arch::ticks_to_us(arch::rdtsc().saturating_sub(t_io0)).max(1);
    let payload = &payload_buf[..payload_len];
    let got_crc = crc32(payload);
    if got_crc != hdr.payload_crc32 {
        serial_println!(
            "{{\"event\":\"error\",\"stage\":\"crc32\",\"want\":\"0x{:08x}\",\"got\":\"0x{:08x}\"}}",
            hdr.payload_crc32, got_crc
        );
        arch::qemu_exit(0x11);
    }

    let io_mbps = ((payload_len as u64) * 1_000_000) / (io_us * 1024 * 1024).max(1);
    serial_println!(
        "{{\"event\":\"virtio\",\"capacity_mib\":{},\"mode\":\"{}\",\"payload_bytes\":{},\"crc32_ok\":true,\"read_us\":{},\"read_mbps\":{}}}",
        (blk.capacity_sectors * 512) / (1024 * 1024),
        hdr.mode.as_str(),
        payload_len,
        io_us,
        io_mbps,
    );

    // Execute requested bare-metal AI workload
    match hdr.mode {
        WorkloadMode::SelfTest | WorkloadMode::GgufInfer => {
            let gguf = match GgufModel::parse(payload) {
                Ok(g) => g,
                Err(e) => {
                    serial_println!("{{\"event\":\"error\",\"stage\":\"gguf_parse\",\"error\":\"{}\"}}", e);
                    arch::qemu_exit(0x11);
                }
            };
            let mut tr = match Transformer::from_gguf(&gguf, 256) {
                Ok(t) => t,
                Err(e) => {
                    serial_println!("{{\"event\":\"error\",\"stage\":\"transformer_init\",\"error\":\"{}\"}}", e);
                    arch::qemu_exit(0x11);
                }
            };
            serial_println!(
                "{{\"event\":\"gguf\",\"version\":{},\"arch\":\"{}\",\"tensors\":{},\"dim\":{},\"hidden\":{},\"layers\":{},\"heads\":{},\"kv_heads\":{},\"vocab\":{}}}",
                gguf.version,
                gguf.arch(),
                gguf.tensors.len(),
                tr.cfg.dim,
                tr.cfg.hidden_dim,
                tr.cfg.n_layers,
                tr.cfg.n_heads,
                tr.cfg.n_kv_heads,
                tr.cfg.vocab_size,
            );

            let max_tokens = (hdr.max_tokens as usize).clamp(1, tr.cfg.max_seq_len.min(64));
            let mut tok = if hdr.prompt_len > 0 {
                (hdr.prompt_bytes()[0] as usize) % tr.cfg.vocab_size
            } else {
                1 % tr.cfg.vocab_size
            };
            let mut generated: Vec<usize> = Vec::with_capacity(max_tokens);

            let t_inf0 = arch::rdtsc();
            for pos in 0..max_tokens {
                match tr.forward_token(tok, pos, caps) {
                    Ok(next) => {
                        generated.push(next);
                        tok = next;
                    }
                    Err(e) => {
                        serial_println!("{{\"event\":\"error\",\"stage\":\"infer\",\"pos\":{},\"error\":\"{}\"}}", pos, e);
                        arch::qemu_exit(0x11);
                    }
                }
            }
            let inf_us = arch::ticks_to_us(arch::rdtsc().saturating_sub(t_inf0)).max(1);
            let tok_per_sec = ((max_tokens as f64) * 1_000_000.0) / (inf_us as f64);

            // Emit compact token ID array
            serial_print!(
                "{{\"event\":\"infer\",\"tokens_generated\":{},\"infer_us\":{},\"tok_per_sec\":{:.2},\"token_ids\":[",
                generated.len(), inf_us, tok_per_sec
            );
            for (i, id) in generated.iter().enumerate() {
                if i > 0 { serial_print!(","); }
                serial_print!("{}", id);
            }
            serial_println!("]}}");
        }
        WorkloadMode::SimdBench => {
            let n = 4096usize;
            let mut va = alloc::vec![0.0f32; n];
            let mut vb = alloc::vec![0.0f32; n];
            for i in 0..n {
                va[i] = ((i % 97) as f32) * 0.01;
                vb[i] = (((i * 7) % 89) as f32) * 0.01;
            }
            let iters = 20_000usize;
            let t0 = arch::rdtsc();
            let mut acc = 0.0f32;
            for _ in 0..iters {
                acc += dot_f32(&va, &vb, caps);
            }
            let us = arch::ticks_to_us(arch::rdtsc().saturating_sub(t0)).max(1);
            let flops = (iters as f64) * (n as f64) * 2.0;
            let gflops = flops / ((us as f64) * 1000.0);
            serial_println!(
                "{{\"event\":\"bench\",\"iters\":{},\"vec_len\":{},\"elapsed_us\":{},\"gflops\":{:.3},\"checksum\":{:.2}}}",
                iters, n, us, gflops, acc
            );
        }
    }

    let total_us = arch::ticks_to_us(arch::rdtsc().saturating_sub(t_boot0));
    serial_println!(
        "{{\"event\":\"done\",\"status\":\"pass\",\"heap_used_kib\":{},\"arena_used_kib\":{},\"total_us\":{}}}",
        memory::KERNEL_HEAP.used_bytes() / 1024,
        mem.arena.used_bytes() / 1024,
        total_us,
    );
    arch::qemu_exit(0x10);
}
