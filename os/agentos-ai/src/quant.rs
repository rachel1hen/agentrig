//! Bare-metal quantized tensor dot products & matrix-vector kernels.
//!
//! Early boot code on `x86_64-unknown-none` compiles without SSE/AVX so it can
//! never fault before `CR0`/`CR4`/`XCR0` are configured. Once the kernel unlocks
//! SIMD via `arch::enable_simd()`, `SimdCaps` dispatches hot inner loops to
//! AVX2+FMA (256-bit), SSE2 (128-bit), or portable scalar f32.

use crate::gguf::GgmlType;

#[derive(Debug, Clone, Copy, Default)]
pub struct SimdCaps {
    pub sse2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
}

impl SimdCaps {
    pub fn tier_name(self) -> &'static str {
        if self.avx2 && self.fma {
            "avx2+fma"
        } else if self.sse2 {
            "sse2"
        } else {
            "scalar"
        }
    }
}

/// Bit-exact IEEE-754 binary16 (half precision) to f32 conversion (`no_std`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let frac = (h as u32) & 0x03FF;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normalized f32
            let mut f = frac;
            let mut e: i32 = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Encode f32 to IEEE-754 binary16 (round-to-nearest-even) for tests & fixtures.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - unbiased + 13);
        return sign | (mant as u16);
    }
    let rounded = (frac + 0x1000) >> 13;
    if rounded == 0x0400 {
        sign | (((unbiased + 1) as u16) << 10)
    } else {
        sign | ((unbiased as u16) << 10) | (rounded as u16)
    }
}

/// Scalar f32 dot product.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Hardware 256-bit AVX2 + FMA dot product via direct inline assembly.
/// Compiles cleanly on `x86_64-unknown-none` (soft-float) without requiring
/// `#[target_feature]` on LLVM's soft-float ABI; caller must verify `caps.avx2 && caps.fma`.
///
/// # Safety
/// The CPU must support AVX2 and FMA with their register state enabled. Reads stay within the shorter slice.
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut lanes = [0.0f32; 8];
    if chunks > 0 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let cnt = chunks;
        core::arch::asm!(
            "vxorps ymm0, ymm0, ymm0",
            "2:",
            "vmovups ymm1, [{pa}]",
            "vmovups ymm2, [{pb}]",
            "vfmadd231ps ymm0, ymm1, ymm2",
            "add {pa}, 32",
            "add {pb}, 32",
            "dec {cnt}",
            "jnz 2b",
            "vmovups [{out}], ymm0",
            "vzeroupper",
            pa = inout(reg) pa => _,
            pb = inout(reg) pb => _,
            cnt = inout(reg) cnt => _,
            out = in(reg) lanes.as_mut_ptr(),
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            options(nostack),
        );
    }
    let mut total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    let mut i = chunks * 8;
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

/// Hardware 128-bit SSE2 dot product via direct inline assembly.
///
/// # Safety
/// The CPU must support SSE2. Reads stay within the shorter slice.
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f32_sse2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let chunks = n / 4;
    let mut lanes = [0.0f32; 4];
    if chunks > 0 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let cnt = chunks;
        core::arch::asm!(
            "xorps xmm0, xmm0",
            "2:",
            "movups xmm1, [{pa}]",
            "movups xmm2, [{pb}]",
            "mulps xmm1, xmm2",
            "addps xmm0, xmm1",
            "add {pa}, 16",
            "add {pb}, 16",
            "dec {cnt}",
            "jnz 2b",
            "movups [{out}], xmm0",
            pa = inout(reg) pa => _,
            pb = inout(reg) pb => _,
            cnt = inout(reg) cnt => _,
            out = in(reg) lanes.as_mut_ptr(),
            out("xmm0") _,
            out("xmm1") _,
            out("xmm2") _,
            options(nostack),
        );
    }
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    let mut i = chunks * 4;
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32], caps: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if caps.avx2 && caps.fma {
            // SAFETY: `caps` reports AVX2 and FMA as usable.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
        if caps.sse2 {
            // SAFETY: `caps` reports SSE2 as usable.
            return unsafe { dot_f32_sse2(a, b) };
        }
    }
    let _ = caps;
    dot_f32_scalar(a, b)
}

/// Q8_0 block (34 bytes = 2-byte f16 scale + 32 x i8) dot product against f32 vector.
pub fn dot_q8_0_f32(row_bytes: &[u8], x: &[f32], caps: SimdCaps) -> f32 {
    let n_blocks = x.len() / 32;
    let mut total = 0.0f32;
    let mut tmp = [0.0f32; 32];
    for b in 0..n_blocks {
        let blk = &row_bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for k in 0..32 {
            tmp[k] = (blk[2 + k] as i8) as f32;
        }
        total += d * dot_f32(&tmp, &x[b * 32..(b + 1) * 32], caps);
    }
    total
}

/// Q4_0 block (18 bytes = 2-byte f16 scale + 16-byte packed nibbles) dot product against f32 vector.
/// GGML Q4_0 nibble layout: low nibble of byte j -> index j (0..16), high nibble -> index j + 16 (16..32).
pub fn dot_q4_0_f32(row_bytes: &[u8], x: &[f32], caps: SimdCaps) -> f32 {
    let n_blocks = x.len() / 32;
    let mut total = 0.0f32;
    let mut tmp = [0.0f32; 32];
    for b in 0..n_blocks {
        let blk = &row_bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..16 {
            let byte = blk[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            tmp[j] = lo as f32;
            tmp[j + 16] = hi as f32;
        }
        total += d * dot_f32(&tmp, &x[b * 32..(b + 1) * 32], caps);
    }
    total
}

/// Dequantize one row of length `cols` from F32, F16, Q8_0, or Q4_0 into `out`.
pub fn dequant_row(bytes: &[u8], ggml_type: GgmlType, row_idx: usize, cols: usize, out: &mut [f32]) -> Result<(), &'static str> {
    let b_el = ggml_type.block_elems();
    let b_sz = ggml_type.block_bytes();
    let row_bytes = (cols / b_el) * b_sz;
    let start = row_idx.checked_mul(row_bytes).ok_or("row offset overflow")?;
    let end = start.checked_add(row_bytes).ok_or("row end overflow")?;
    if end > bytes.len() || out.len() < cols {
        return Err("dequant_row out of bounds");
    }
    let slice = &bytes[start..end];
    match ggml_type {
        GgmlType::F32 => {
            for i in 0..cols {
                out[i] = f32::from_le_bytes(slice[i * 4..(i + 1) * 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for i in 0..cols {
                out[i] = f16_to_f32(u16::from_le_bytes([slice[i * 2], slice[i * 2 + 1]]));
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..(cols / 32) {
                let blk = &slice[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for k in 0..32 {
                    out[b * 32 + k] = d * ((blk[2 + k] as i8) as f32);
                }
            }
        }
        GgmlType::Q4_0 => {
            for b in 0..(cols / 32) {
                let blk = &slice[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    out[b * 32 + j] = d * (((byte & 0x0F) as i32 - 8) as f32);
                    out[b * 32 + j + 16] = d * (((byte >> 4) as i32 - 8) as f32);
                }
            }
        }
        _ => return Err("unsupported quantization format for dequant_row"),
    }
    Ok(())
}

/// Matrix-vector multiply: `out[r] = dot(W[r, :], x)` for `W` shape `[rows, cols]`.
pub fn matvec(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    caps: SimdCaps,
) -> Result<(), &'static str> {
    let b_el = ggml_type.block_elems();
    let b_sz = ggml_type.block_bytes();
    if cols % b_el != 0 || x.len() < cols || out.len() < rows {
        return Err("matvec dimension mismatch");
    }
    let row_stride = (cols / b_el) * b_sz;
    if rows.saturating_mul(row_stride) > w_bytes.len() {
        return Err("matvec weight buffer too small");
    }
    match ggml_type {
        GgmlType::F32 => {
            // Read unaligned-safe slices in chunks
            let mut row_tmp = [0.0f32; 64];
            for r in 0..rows {
                let rbytes = &w_bytes[r * row_stride..(r + 1) * row_stride];
                let mut acc = 0.0f32;
                let mut c = 0;
                while c < cols {
                    let n = (cols - c).min(64);
                    for i in 0..n {
                        let off = (c + i) * 4;
                        row_tmp[i] = f32::from_le_bytes([
                            rbytes[off], rbytes[off + 1], rbytes[off + 2], rbytes[off + 3],
                        ]);
                    }
                    acc += dot_f32(&row_tmp[..n], &x[c..c + n], caps);
                    c += n;
                }
                out[r] = acc;
            }
        }
        GgmlType::Q8_0 => {
            for r in 0..rows {
                let rbytes = &w_bytes[r * row_stride..(r + 1) * row_stride];
                out[r] = dot_q8_0_f32(rbytes, &x[..cols], caps);
            }
        }
        GgmlType::Q4_0 => {
            for r in 0..rows {
                let rbytes = &w_bytes[r * row_stride..(r + 1) * row_stride];
                out[r] = dot_q4_0_f32(rbytes, &x[..cols], caps);
            }
        }
        _ => return Err("unsupported quantization type in matvec"),
    }
    Ok(())
}
