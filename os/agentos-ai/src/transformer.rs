//! Pure `no_std` Llama/Qwen-architecture quantized transformer inference engine.
//!
//! Operates zero-copy on a parsed `GgufModel` sitting in the bare-metal Tensor
//! Arena, with zero OS syscalls and zero `libm` dependency.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufModel};
use crate::quant::{dequant_row, dot_f32, matvec, SimdCaps};

// ---------------------------------------------------------------------------
// Portable no_std transcendental math (accurate to ~1e-5 for NN activations)
// ---------------------------------------------------------------------------

#[inline]
pub fn sqrtf(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Fast Quake-style initial guess followed by 3 Newton-Raphson iterations
    let mut y = f32::from_bits(0x1FBD_1DF5 + (x.to_bits() >> 1));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

#[inline]
pub fn expf(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0);
    // Range reduction: exp(x) = 2^k * exp(r), |r| <= ln(2)/2
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2: f32 = 0.6931471805599453;
    let kf = if x >= 0.0 { (x * INV_LN2 + 0.5) as i32 } else { (x * INV_LN2 - 0.5) as i32 };
    let r = x - (kf as f32) * LN2;
    // Degree-5 minimax / Taylor polynomial on [-0.35, 0.35]
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let pow2 = f32::from_bits(((kf + 127).clamp(1, 254) as u32) << 23);
    p * pow2
}

#[inline]
pub fn powf_pos(base: f32, exp: f32) -> f32 {
    // base > 0: base^exp = exp(exp * ln(base))
    if base <= 0.0 {
        return 0.0;
    }
    expf(exp * lnf(base))
}

#[inline]
fn lnf(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // m in [1, 2)
    // y = (m - 1) / (m + 1) => ln(m) = 2 * (y + y^3/3 + y^5/5 + y^7/7)
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (0.33333334 + y2 * (0.2 + y2 * 0.14285715)));
    (e as f32) * 0.6931471805599453 + ln_m
}

#[inline]
pub fn sincosf(mut x: f32) -> (f32, f32) {
    const TWO_PI: f32 = 6.283185307179586;
    const PI: f32 = 3.141592653589793;
    const HALF_PI: f32 = 1.5707963267948966;
    // Reduce to [-PI, PI]
    let k = (x / TWO_PI) as i32;
    x -= (k as f32) * TWO_PI;
    if x > PI { x -= TWO_PI; }
    if x < -PI { x += TWO_PI; }
    // Fold into [-PI/2, PI/2] for sin/cos accuracy
    let cos_sign = if x > HALF_PI {
        x = PI - x;
        -1.0f32
    } else if x < -HALF_PI {
        x = -PI - x;
        -1.0f32
    } else {
        1.0f32
    };
    let x2 = x * x;
    let s = x * (1.0 + x2 * (-0.16666667 + x2 * (0.008333334 + x2 * -0.0001984127)));
    let c = cos_sign * (1.0 + x2 * (-0.5 + x2 * (0.041666668 + x2 * -0.0013888889)));
    (s, c)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + expf(-x))
}

// ---------------------------------------------------------------------------
// Model configuration & weight references
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

#[derive(Clone, Copy)]
struct WeightRef<'a> {
    bytes: &'a [u8],
    ty: GgmlType,
}

struct LayerWeights<'a> {
    attn_norm: WeightRef<'a>,
    wq: WeightRef<'a>,
    wk: WeightRef<'a>,
    wv: WeightRef<'a>,
    wo: WeightRef<'a>,
    ffn_norm: WeightRef<'a>,
    w_gate: WeightRef<'a>,
    w_up: WeightRef<'a>,
    w_down: WeightRef<'a>,
}

pub struct Transformer<'a> {
    pub cfg: ModelConfig,
    token_embd: WeightRef<'a>,
    output_norm: WeightRef<'a>,
    output_head: WeightRef<'a>,
    layers: Vec<LayerWeights<'a>>,
    // Pre-allocated scratch + KV cache (zero allocations during token generation!)
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    logits: Vec<f32>,
    key_cache: Vec<f32>,
    val_cache: Vec<f32>,
    norm_w: Vec<f32>,
}

fn find_weight<'a>(gguf: &GgufModel<'a>, name: &str) -> Result<WeightRef<'a>, &'static str> {
    let info = gguf.tensor_info(name).ok_or("missing required transformer tensor in GGUF")?;
    let bytes = gguf.tensor_bytes(info)?;
    Ok(WeightRef { bytes, ty: info.ggml_type })
}

impl<'a> Transformer<'a> {
    pub fn from_gguf(gguf: &GgufModel<'a>, max_seq_cap: usize) -> Result<Self, &'static str> {
        let arch = gguf.arch();
        let meta_u32 = |suffix: &str| -> Option<usize> {
            let k1 = format!("{}.{}", arch, suffix);
            gguf.meta(&k1)
                .or_else(|| gguf.meta(&format!("llama.{}", suffix)))
                .and_then(|v| v.as_u32())
                .map(|v| v as usize)
        };
        let meta_f32 = |suffix: &str| -> Option<f32> {
            let k1 = format!("{}.{}", arch, suffix);
            gguf.meta(&k1)
                .or_else(|| gguf.meta(&format!("llama.{}", suffix)))
                .and_then(|v| v.as_f32())
        };

        let dim = meta_u32("embedding_length").ok_or("missing embedding_length")?;
        let hidden_dim = meta_u32("feed_forward_length").ok_or("missing feed_forward_length")?;
        let n_layers = meta_u32("block_count").ok_or("missing block_count")?;
        let n_heads = meta_u32("attention.head_count").ok_or("missing attention.head_count")?;
        let n_kv_heads = meta_u32("attention.head_count_kv").unwrap_or(n_heads);
        // The file is untrusted input: every value used as a divisor or an allocation size is
        // checked here, so a malformed header is an Err and never a panic.
        if dim == 0 || hidden_dim == 0 || n_layers == 0 {
            return Err("embedding_length, feed_forward_length and block_count must be non-zero");
        }
        if n_heads == 0 || dim % n_heads != 0 {
            return Err("attention.head_count must be non-zero and divide embedding_length");
        }
        if n_kv_heads == 0 || n_kv_heads > n_heads || n_heads % n_kv_heads != 0 {
            return Err("attention.head_count_kv must be non-zero and divide attention.head_count");
        }
        let head_dim = dim / n_heads;
        if head_dim % 2 != 0 {
            return Err("head dimension must be even for rotary position embedding");
        }
        let ctx = meta_u32("context_length").unwrap_or(256).min(max_seq_cap);
        if ctx == 0 {
            return Err("context_length must be non-zero");
        }
        let rms_eps = meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = meta_f32("rope.freq_base").unwrap_or(10_000.0);

        let embd_info = gguf.tensor_info("token_embd.weight").ok_or("missing token_embd.weight")?;
        let vocab_size = if embd_info.dims.len() >= 2 {
            embd_info.dims[1] as usize
        } else {
            gguf.vocab().map(|v| v.len()).ok_or("cannot determine vocab_size")?
        };

        // This engine applies no bias terms. A model that ships attention or feed-forward
        // biases would run and give wrong logits, so refuse it instead.
        for suffix in ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias", "ffn_up.bias", "ffn_down.bias"] {
            if gguf.tensor_info(&format!("blk.0.{}", suffix)).is_some() {
                return Err("model has bias tensors, which this engine does not apply");
            }
        }

        let token_embd = find_weight(gguf, "token_embd.weight")?;
        let output_norm = find_weight(gguf, "output_norm.weight")?;
        let output_head = find_weight(gguf, "output.weight").unwrap_or(token_embd);

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(LayerWeights {
                attn_norm: find_weight(gguf, &format!("blk.{}.attn_norm.weight", l))?,
                wq: find_weight(gguf, &format!("blk.{}.attn_q.weight", l))?,
                wk: find_weight(gguf, &format!("blk.{}.attn_k.weight", l))?,
                wv: find_weight(gguf, &format!("blk.{}.attn_v.weight", l))?,
                wo: find_weight(gguf, &format!("blk.{}.attn_output.weight", l))?,
                ffn_norm: find_weight(gguf, &format!("blk.{}.ffn_norm.weight", l))?,
                w_gate: find_weight(gguf, &format!("blk.{}.ffn_gate.weight", l))?,
                w_up: find_weight(gguf, &format!("blk.{}.ffn_up.weight", l))?,
                w_down: find_weight(gguf, &format!("blk.{}.ffn_down.weight", l))?,
            });
        }

        let kv_dim = n_kv_heads * head_dim;
        if vocab_size == 0 {
            return Err("vocabulary size must be non-zero");
        }
        // Buffer sizes come from header values; refuse sizes that overflow instead of wrapping.
        let cache_len = n_layers
            .checked_mul(ctx)
            .and_then(|v| v.checked_mul(kv_dim))
            .ok_or("KV cache size overflows")?;
        let att_len = n_heads.checked_mul(ctx).ok_or("attention buffer size overflows")?;
        let cfg = ModelConfig {
            dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim,
            vocab_size, max_seq_len: ctx, rms_eps, rope_theta,
        };

        Ok(Self {
            x: vec![0.0; dim],
            xb: vec![0.0; dim],
            xb2: vec![0.0; dim],
            q: vec![0.0; dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; att_len],
            hb: vec![0.0; hidden_dim],
            hb2: vec![0.0; hidden_dim],
            logits: vec![0.0; vocab_size],
            key_cache: vec![0.0; cache_len],
            val_cache: vec![0.0; cache_len],
            norm_w: vec![0.0; dim],
            cfg,
            token_embd,
            output_norm,
            output_head,
            layers,
        })
    }

    fn rmsnorm(out: &mut [f32], x: &[f32], weight: WeightRef<'a>, norm_buf: &mut [f32], eps: f32, caps: SimdCaps) -> Result<(), &'static str> {
        let n = x.len();
        dequant_row(weight.bytes, weight.ty, 0, n, norm_buf)?;
        let ss = dot_f32(x, x, caps) / (n as f32);
        let inv = 1.0 / sqrtf(ss + eps);
        for i in 0..n {
            out[i] = x[i] * inv * norm_buf[i];
        }
        Ok(())
    }

    /// Run one autoregressive forward step for `(token, pos)` and return next argmax token id.
    pub fn forward_token(&mut self, token: usize, pos: usize, caps: SimdCaps) -> Result<usize, &'static str> {
        let c = &self.cfg;
        if token >= c.vocab_size || pos >= c.max_seq_len {
            return Err("token or position out of bounds");
        }
        let dim = c.dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let kv_mul = c.n_heads / c.n_kv_heads;

        dequant_row(self.token_embd.bytes, self.token_embd.ty, token, dim, &mut self.x)?;

        for l in 0..c.n_layers {
            let lw = &self.layers[l];
            Self::rmsnorm(&mut self.xb, &self.x, lw.attn_norm, &mut self.norm_w, c.rms_eps, caps)?;

            matvec(lw.wq.bytes, lw.wq.ty, dim, dim, &self.xb, &mut self.q, caps)?;
            matvec(lw.wk.bytes, lw.wk.ty, kv_dim, dim, &self.xb, &mut self.k, caps)?;
            matvec(lw.wv.bytes, lw.wv.ty, kv_dim, dim, &self.xb, &mut self.v, caps)?;

            // Rotary positional embeddings (RoPE)
            for h in 0..c.n_heads {
                let base = h * c.head_dim;
                let mut i = 0;
                while i + 1 < c.head_dim {
                    let freq = 1.0 / powf_pos(c.rope_theta, (i as f32) / (c.head_dim as f32));
                    let (sin_v, cos_v) = sincosf((pos as f32) * freq);
                    let q0 = self.q[base + i];
                    let q1 = self.q[base + i + 1];
                    self.q[base + i] = q0 * cos_v - q1 * sin_v;
                    self.q[base + i + 1] = q0 * sin_v + q1 * cos_v;
                    if h < c.n_kv_heads {
                        let k0 = self.k[base + i];
                        let k1 = self.k[base + i + 1];
                        self.k[base + i] = k0 * cos_v - k1 * sin_v;
                        self.k[base + i + 1] = k0 * sin_v + k1 * cos_v;
                    }
                    i += 2;
                }
            }

            // Store K, V into static KV cache
            let loff = l * c.max_seq_len * kv_dim;
            let cache_off = loff + pos * kv_dim;
            self.key_cache[cache_off..cache_off + kv_dim].copy_from_slice(&self.k);
            self.val_cache[cache_off..cache_off + kv_dim].copy_from_slice(&self.v);

            // Multi-head / GQA attention
            let inv_sqrt_hd = 1.0 / sqrtf(c.head_dim as f32);
            for h in 0..c.n_heads {
                let qh = &self.q[h * c.head_dim..(h + 1) * c.head_dim];
                let att_h = &mut self.att[h * c.max_seq_len..(h + 1) * c.max_seq_len];
                let kv_h = h / kv_mul;
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let k_off = loff + t * kv_dim + kv_h * c.head_dim;
                    let kh = &self.key_cache[k_off..k_off + c.head_dim];
                    let s = dot_f32(qh, kh, caps) * inv_sqrt_hd;
                    att_h[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum = 0.0f32;
                for t in 0..=pos {
                    let e = expf(att_h[t] - max_s);
                    att_h[t] = e;
                    sum += e;
                }
                let inv_sum = 1.0 / sum;
                let xb_h = &mut self.xb[h * c.head_dim..(h + 1) * c.head_dim];
                for v in xb_h.iter_mut() { *v = 0.0; }
                for t in 0..=pos {
                    let a = att_h[t] * inv_sum;
                    let v_off = loff + t * kv_dim + kv_h * c.head_dim;
                    let vh = &self.val_cache[v_off..v_off + c.head_dim];
                    for d in 0..c.head_dim {
                        xb_h[d] += a * vh[d];
                    }
                }
            }

            // Output projection + residual
            matvec(lw.wo.bytes, lw.wo.ty, dim, dim, &self.xb, &mut self.xb2, caps)?;
            for i in 0..dim { self.x[i] += self.xb2[i]; }

            // SwiGLU FFN + residual
            Self::rmsnorm(&mut self.xb, &self.x, lw.ffn_norm, &mut self.norm_w, c.rms_eps, caps)?;
            matvec(lw.w_gate.bytes, lw.w_gate.ty, c.hidden_dim, dim, &self.xb, &mut self.hb, caps)?;
            matvec(lw.w_up.bytes, lw.w_up.ty, c.hidden_dim, dim, &self.xb, &mut self.hb2, caps)?;
            for i in 0..c.hidden_dim {
                self.hb[i] = silu(self.hb[i]) * self.hb2[i];
            }
            matvec(lw.w_down.bytes, lw.w_down.ty, dim, c.hidden_dim, &self.hb, &mut self.xb, caps)?;
            for i in 0..dim { self.x[i] += self.xb[i]; }
        }

        Self::rmsnorm(&mut self.xb, &self.x, self.output_norm, &mut self.norm_w, c.rms_eps, caps)?;
        matvec(self.output_head.bytes, self.output_head.ty, c.vocab_size, dim, &self.xb, &mut self.logits, caps)?;

        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        Ok(best_id)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dot_f32_scalar, dot_q4_0_f32, dot_q8_0_f32, f32_to_f16};
    use crate::volume::{crc32, VolumeHeader, WorkloadMode, VOLUME_HEADER_SIZE, VOLUME_MAGIC};

    fn quantize_q8_0(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in vals.chunks_exact(32) {
            let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for &v in chunk {
                let q = (v / d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    fn quantize_q4_0(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in vals.chunks_exact(32) {
            let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 7.0 } else { 1.0 };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for j in 0..16 {
                let lo = ((chunk[j] / d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let hi = ((chunk[j + 16] / d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                out.push((lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
        out
    }

    fn build_tiny_gguf(dim: usize, hidden: usize, vocab: usize, n_layers: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };

        // Tensor definitions
        let mut tdefs: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        let make_weights = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 37 + seed * 13) % 97) as f32 - 48.0) * 0.015).collect()
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut o = Vec::with_capacity(v.len() * 4);
            for &x in v { o.extend_from_slice(&x.to_le_bytes()); }
            o
        };

        tdefs.push(("token_embd.weight".into(), vec![dim as u64, vocab as u64], GgmlType::Q8_0, quantize_q8_0(&make_weights(vocab * dim, 1))));
        tdefs.push(("output_norm.weight".into(), vec![dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; dim])));
        tdefs.push(("output.weight".into(), vec![dim as u64, vocab as u64], GgmlType::Q4_0, quantize_q4_0(&make_weights(vocab * dim, 2))));
        for l in 0..n_layers {
            tdefs.push((format!("blk.{}.attn_norm.weight", l), vec![dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; dim])));
            tdefs.push((format!("blk.{}.attn_q.weight", l), vec![dim as u64, dim as u64], GgmlType::Q4_0, quantize_q4_0(&make_weights(dim * dim, 3 + l))));
            tdefs.push((format!("blk.{}.attn_k.weight", l), vec![dim as u64, dim as u64], GgmlType::Q4_0, quantize_q4_0(&make_weights(dim * dim, 4 + l))));
            tdefs.push((format!("blk.{}.attn_v.weight", l), vec![dim as u64, dim as u64], GgmlType::Q4_0, quantize_q4_0(&make_weights(dim * dim, 5 + l))));
            tdefs.push((format!("blk.{}.attn_output.weight", l), vec![dim as u64, dim as u64], GgmlType::Q8_0, quantize_q8_0(&make_weights(dim * dim, 6 + l))));
            tdefs.push((format!("blk.{}.ffn_norm.weight", l), vec![dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; dim])));
            tdefs.push((format!("blk.{}.ffn_gate.weight", l), vec![dim as u64, hidden as u64], GgmlType::Q4_0, quantize_q4_0(&make_weights(hidden * dim, 7 + l))));
            tdefs.push((format!("blk.{}.ffn_up.weight", l), vec![dim as u64, hidden as u64], GgmlType::Q4_0, quantize_q4_0(&make_weights(hidden * dim, 8 + l))));
            tdefs.push((format!("blk.{}.ffn_down.weight", l), vec![hidden as u64, dim as u64], GgmlType::Q8_0, quantize_q8_0(&make_weights(dim * hidden, 9 + l))));
        }

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tdefs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&7u64.to_le_bytes()); // 7 KV entries
        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "llama.embedding_length", dim as u32);
        push_kv_u32(&mut buf, "llama.feed_forward_length", hidden as u32);
        push_kv_u32(&mut buf, "llama.block_count", n_layers as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count", 2);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", 2);
        push_kv_u32(&mut buf, "llama.context_length", 32);

        let mut data = Vec::new();
        for (name, dims, ty, bytes) in &tdefs {
            while data.len() % 32 != 0 { data.push(0); }
            let off = data.len() as u64;
            data.extend_from_slice(bytes);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { buf.extend_from_slice(&d.to_le_bytes()); }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        buf.extend_from_slice(&data);
        buf
    }

    // ---- Reference test -----------------------------------------------------------------
    // A small F32 model (4 query heads over 2 key/value heads, non-unit norm weights) whose
    // weights are a closed-form formula, so `os/scripts/reference_logits.py` builds the
    // identical model. That script is an independent float64 implementation that processes
    // the whole sequence at once with a causal mask and no KV cache. REF_LOGITS is its output.
    const REF_DIM: usize = 16;
    const REF_HIDDEN: usize = 24;
    const REF_VOCAB: usize = 12;
    const REF_LAYERS: usize = 2;
    const REF_HEADS: usize = 4;
    const REF_KV_HEADS: usize = 2;
    const REF_TOKENS: [usize; 5] = [3, 7, 1, 7, 10];
    // Measured worst difference is 5.2e-5 (f32 engine with its own sin/cos/exp vs float64).
    const REF_TOL: f32 = 1.0e-3;
    // tokens [3, 7, 1, 7, 10]; generated by os/scripts/reference_logits.py
    const REF_LOGITS: [[f32; 12]; 5] = [
        [0.195736, 2.19148, 1.14259, -0.172991, 0.46405, 0.0958164, -1.17473, -0.392582, -1.79814, -1.79373, 1.01314, 2.21794],
        [0.993431, 0.0834336, 0.343587, -1.0134, -0.811824, -0.213071, 0.570266, -0.0241201, -0.674088, 1.7507, -0.201768, 0.0115886],
        [-0.288988, 0.495416, 0.0236314, -0.399409, -0.903473, -0.936241, 1.17687, 0.228418, 0.445051, -0.019326, 0.384488, 0.48638],
        [0.603251, -0.309719, 0.336086, -1.22227, -0.240662, 1.14953, 0.211146, -0.142732, -0.740206, 1.14124, -0.0447784, -0.40816],
        [-0.910047, 1.20371, -0.350568, -0.61678, -0.357176, -0.0626426, -0.283908, 0.0615261, 0.326775, -0.283981, 0.0557777, 1.2089],
    ];

    fn build_reference_gguf() -> Vec<u8> {
        let (dim, hidden, vocab) = (REF_DIM, REF_HIDDEN, REF_VOCAB);
        let kv_dim = REF_KV_HEADS * (dim / REF_HEADS);
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };
        // Same formulas as weights() / norm_weights() in reference_logits.py.
        let weights = |n: usize, seed: usize| -> Vec<u8> {
            let mut o = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = (((i * 37 + seed * 13) % 97) as f32 - 48.0) * 0.015;
                o.extend_from_slice(&v.to_le_bytes());
            }
            o
        };
        let norm_weights = |n: usize, seed: usize| -> Vec<u8> {
            let mut o = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = 0.5f32 + 0.03f32 * ((i % 7) as f32) + 0.01f32 * (seed as f32);
                o.extend_from_slice(&v.to_le_bytes());
            }
            o
        };
        // (name, [cols, rows] as GGUF lists them, bytes): matrices are row-major [rows, cols].
        let mut tdefs: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        tdefs.push(("token_embd.weight".into(), vec![dim as u64, vocab as u64], weights(vocab * dim, 1)));
        tdefs.push(("output.weight".into(), vec![dim as u64, vocab as u64], weights(vocab * dim, 2)));
        tdefs.push(("output_norm.weight".into(), vec![dim as u64], norm_weights(dim, 3)));
        for l in 0..REF_LAYERS {
            let s = 10 * (l + 1);
            tdefs.push((format!("blk.{}.attn_norm.weight", l), vec![dim as u64], norm_weights(dim, s + 1)));
            tdefs.push((format!("blk.{}.attn_q.weight", l), vec![dim as u64, dim as u64], weights(dim * dim, s + 2)));
            tdefs.push((format!("blk.{}.attn_k.weight", l), vec![dim as u64, kv_dim as u64], weights(kv_dim * dim, s + 3)));
            tdefs.push((format!("blk.{}.attn_v.weight", l), vec![dim as u64, kv_dim as u64], weights(kv_dim * dim, s + 4)));
            tdefs.push((format!("blk.{}.attn_output.weight", l), vec![dim as u64, dim as u64], weights(dim * dim, s + 5)));
            tdefs.push((format!("blk.{}.ffn_norm.weight", l), vec![dim as u64], norm_weights(dim, s + 6)));
            tdefs.push((format!("blk.{}.ffn_gate.weight", l), vec![dim as u64, hidden as u64], weights(hidden * dim, s + 7)));
            tdefs.push((format!("blk.{}.ffn_up.weight", l), vec![dim as u64, hidden as u64], weights(hidden * dim, s + 8)));
            tdefs.push((format!("blk.{}.ffn_down.weight", l), vec![hidden as u64, dim as u64], weights(dim * hidden, s + 9)));
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tdefs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&7u64.to_le_bytes());
        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "llama.embedding_length", dim as u32);
        push_kv_u32(&mut buf, "llama.feed_forward_length", hidden as u32);
        push_kv_u32(&mut buf, "llama.block_count", REF_LAYERS as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count", REF_HEADS as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", REF_KV_HEADS as u32);
        push_kv_u32(&mut buf, "llama.context_length", 32);
        let mut data = Vec::new();
        for (name, dims, bytes) in &tdefs {
            while data.len() % 32 != 0 { data.push(0); }
            let off = data.len() as u64;
            data.extend_from_slice(bytes);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { buf.extend_from_slice(&d.to_le_bytes()); }
            buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn test_forward_pass_matches_independent_reference() {
        let raw = build_reference_gguf();
        let gguf = GgufModel::parse(&raw).expect("parse reference gguf");
        let caps = SimdCaps { sse2: true, avx: false, avx2: false, fma: false };
        let mut tr = Transformer::from_gguf(&gguf, 32).expect("build transformer");
        assert_eq!((tr.cfg.n_heads, tr.cfg.n_kv_heads, tr.cfg.head_dim), (REF_HEADS, REF_KV_HEADS, 4));
        let mut worst = 0.0f32;
        for (pos, &tok) in REF_TOKENS.iter().enumerate() {
            let next = tr.forward_token(tok, pos, caps).expect("forward");
            let got = tr.logits();
            assert_eq!(got.len(), REF_VOCAB);
            for (i, (&g, &want)) in got.iter().zip(REF_LOGITS[pos].iter()).enumerate() {
                let err = (g - want).abs();
                if err > worst { worst = err; }
                assert!(err < REF_TOL, "pos {pos} logit {i}: engine {g} vs reference {want} (diff {err})");
            }
            // The predicted token must be the reference's best, or tied with it within tolerance.
            let ref_best = REF_LOGITS[pos].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            assert!(ref_best - REF_LOGITS[pos][next] < 2.0 * REF_TOL, "pos {pos}: predicted token {next} is not the reference's best");
        }
        println!("worst logit difference vs reference: {worst}");
    }

    /// `build_tiny_gguf` with its head counts overwritten (they are stored as u32 values right
    /// after their key strings, so the bytes can be patched in place).
    fn tiny_gguf_with_heads(heads: u32, kv_heads: u32) -> Vec<u8> {
        let mut raw = build_tiny_gguf(32, 64, 16, 1);
        for (key, val) in [("llama.attention.head_count_kv", kv_heads), ("llama.attention.head_count", heads)] {
            let kb = key.as_bytes();
            let at = raw.windows(kb.len()).position(|w| w == kb).expect("key present");
            let v_at = at + kb.len() + 4; // skip the u32 value-type tag
            raw[v_at..v_at + 4].copy_from_slice(&val.to_le_bytes());
        }
        raw
    }

    #[test]
    fn test_malformed_head_counts_are_errors_not_panics() {
        for (heads, kv_heads, why) in [
            (0u32, 2u32, "zero heads"),
            (2, 0, "zero kv heads"),
            (2, 4, "more kv heads than heads"),
            (3, 3, "heads do not divide the embedding"),
            (4, 3, "kv heads do not divide heads"),
            (32, 32, "odd (1-wide) head dimension"),
        ] {
            let raw = tiny_gguf_with_heads(heads, kv_heads);
            let gguf = GgufModel::parse(&raw).expect("header still parses");
            assert!(Transformer::from_gguf(&gguf, 32).is_err(), "{why} must be rejected");
        }
        let raw = tiny_gguf_with_heads(2, 2);
        let gguf = GgufModel::parse(&raw).expect("parse");
        assert!(Transformer::from_gguf(&gguf, 32).is_ok(), "the unmodified model must still load");
        assert!(Transformer::from_gguf(&gguf, 0).is_err(), "a zero context cap must be rejected");
    }

    #[test]
    fn test_quantized_dots_match_f32() {
        let caps = SimdCaps { sse2: true, avx: false, avx2: false, fma: false };
        let w: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).sin()).collect();
        let exact = dot_f32_scalar(&w, &x);
        let q8 = dot_q8_0_f32(&quantize_q8_0(&w), &x, caps);
        let q4 = dot_q4_0_f32(&quantize_q4_0(&w), &x, caps);
        assert!((exact - q8).abs() < 0.05, "q8 error too high: {exact} vs {q8}");
        assert!((exact - q4).abs() < 0.8, "q4 error too high: {exact} vs {q4}");
    }

    #[test]
    fn test_gguf_transformer_and_volume_roundtrip() {
        let raw = build_tiny_gguf(32, 64, 16, 2);
        let gguf = GgufModel::parse(&raw).expect("parse gguf");
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.arch(), "llama");

        let caps = SimdCaps { sse2: true, avx: false, avx2: false, fma: false };
        let mut tr = Transformer::from_gguf(&gguf, 32).expect("build transformer");
        let mut tok = 1usize;
        for pos in 0..6 {
            tok = tr.forward_token(tok, pos, caps).expect("forward");
            assert!(tok < 16);
            assert!(tr.logits().iter().all(|v| v.is_finite()));
        }

        // Volume header framing & CRC32 check
        let mut hdr = vec![0u8; VOLUME_HEADER_SIZE];
        hdr[0..8].copy_from_slice(&VOLUME_MAGIC);
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&(WorkloadMode::SelfTest as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&(raw.len() as u64).to_le_bytes());
        hdr[24..28].copy_from_slice(&crc32(&raw).to_le_bytes());
        hdr[28..32].copy_from_slice(&8u32.to_le_bytes());
        let parsed = VolumeHeader::parse(&hdr).expect("parse header");
        assert_eq!(parsed.payload_len as usize, raw.len());
        assert_eq!(parsed.payload_crc32, crc32(&raw));
    }
}
