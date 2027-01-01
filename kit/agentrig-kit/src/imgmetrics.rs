use flate2::read::ZlibDecoder;
use serde::Serialize;
use std::fs;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct ImageMetrics {
    pub ssim: f64,
    pub psnr_db: f64,
    pub delta_e: f64,
    pub silhouette_iou: f64,
    pub diff_pixel_ratio: f64,
    pub similarity_score_0_100: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ForegroundMetrics {
    pub fg_ssim: f64,
    pub fg_delta_e: f64,
    pub fg_silhouette_iou: f64,
    pub fg_edge_similarity: f64,
    pub fg_head_crop_similarity: f64,
    pub render_aspect_w_over_h: f64,
    pub ref_aspect_w_over_h: f64,
    pub aspect_match: f64,
    pub fg_similarity_score_0_100: f64,
}

fn round_dec(v: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (v * scale).round() / scale
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let ia = a as i32;
    let ib = b as i32;
    let ic = c as i32;
    let p = ia + ib - ic;
    let pa = (p - ia).abs();
    let pb = (p - ib).abs();
    let pc = (p - ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

pub fn decode_png_rgba_bytes(raw: &[u8], label: &str) -> Result<(usize, usize, Vec<[u8; 4]>), String> {
    if raw.len() < 33 || &raw[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(format!("{}: not a valid PNG", label));
    }
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut idat = Vec::new();
    let mut saw_ihdr = false;

    while pos + 12 <= raw.len() {
        let clen = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let ctype = &raw[pos + 4..pos + 8];
        pos += 8;
        if pos + clen + 4 > raw.len() {
            return Err(format!("{}: truncated PNG chunk", label));
        }
        let cdata = &raw[pos..pos + clen];
        pos += clen + 4; // skip payload + CRC
        if ctype == b"IHDR" {
            if clen < 13 {
                return Err(format!("{}: invalid IHDR length", label));
            }
            w = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]) as usize;
            h = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]) as usize;
            bit_depth = cdata[8];
            color_type = cdata[9];
            interlace = cdata[12];
            saw_ihdr = true;
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(cdata);
        } else if ctype == b"IEND" {
            break;
        }
    }

    if !saw_ihdr || w == 0 || h == 0 {
        return Err(format!("{}: missing or empty IHDR", label));
    }
    if interlace != 0 {
        return Err(format!("{}: interlaced PNG not supported", label));
    }
    if bit_depth != 8 || !matches!(color_type, 0 | 2 | 4 | 6) {
        return Err(format!(
            "{}: unsupported PNG format depth={} color={}",
            label, bit_depth, color_type
        ));
    }

    let bpp = match color_type {
        0 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let stride = w * bpp;
    let expected_len = h * (1 + stride);
    let mut decomp = Vec::with_capacity(expected_len);
    let mut decoder = ZlibDecoder::new(idat.as_slice());
    decoder
        .read_to_end(&mut decomp)
        .map_err(|e| format!("{}: zlib decompress failed: {}", label, e))?;
    if decomp.len() < expected_len {
        return Err(format!(
            "{}: decompressed scanlines truncated ({} < {})",
            label,
            decomp.len(),
            expected_len
        ));
    }

    let mut prev = vec![0u8; stride];
    let mut scan = vec![0u8; stride];
    let mut pixels = Vec::with_capacity(w * h);
    let mut idx = 0usize;

    for _y in 0..h {
        let ftype = decomp[idx];
        idx += 1;
        scan.copy_from_slice(&decomp[idx..idx + stride]);
        idx += stride;

        match ftype {
            0 => {}
            1 => {
                for i in bpp..stride {
                    scan[i] = scan[i].wrapping_add(scan[i - bpp]);
                }
            }
            2 => {
                for i in 0..stride {
                    scan[i] = scan[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..stride {
                    let left = if i >= bpp { scan[i - bpp] as u16 } else { 0 };
                    let up = prev[i] as u16;
                    scan[i] = scan[i].wrapping_add(((left + up) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..stride {
                    let left = if i >= bpp { scan[i - bpp] } else { 0 };
                    let up = prev[i];
                    let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                    scan[i] = scan[i].wrapping_add(paeth(left, up, up_left));
                }
            }
            other => return Err(format!("{}: unknown PNG filter {}", label, other)),
        }

        prev.copy_from_slice(&scan);
        match color_type {
            2 => {
                for x in (0..stride).step_by(3) {
                    pixels.push([scan[x], scan[x + 1], scan[x + 2], 255]);
                }
            }
            6 => {
                for x in (0..stride).step_by(4) {
                    pixels.push([scan[x], scan[x + 1], scan[x + 2], scan[x + 3]]);
                }
            }
            0 => {
                for &v in &scan {
                    pixels.push([v, v, v, 255]);
                }
            }
            4 => {
                for x in (0..stride).step_by(2) {
                    let v = scan[x];
                    pixels.push([v, v, v, scan[x + 1]]);
                }
            }
            _ => unreachable!(),
        }
    }

    Ok((w, h, pixels))
}

pub fn decode_png_rgb_bytes(raw: &[u8], label: &str) -> Result<(usize, usize, Vec<[u8; 3]>), String> {
    let (w, h, rgba) = decode_png_rgba_bytes(raw, label)?;
    let rgb = rgba.into_iter().map(|p| [p[0], p[1], p[2]]).collect();
    Ok((w, h, rgb))
}

pub fn load_png_rgba(path: &Path) -> Result<(usize, usize, Vec<[u8; 4]>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image.png");
    decode_png_rgba_bytes(&bytes, label)
}

pub fn load_png_rgb(path: &Path) -> Result<(usize, usize, Vec<[u8; 3]>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image.png");
    decode_png_rgb_bytes(&bytes, label)
}

fn resize_nearest(w: usize, h: usize, px: &[[u8; 3]], tw: usize, th: usize) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(tw * th);
    if w == tw && h == th {
        for p in px {
            out.push([p[0] as f64, p[1] as f64, p[2] as f64]);
        }
        return out;
    }
    for y in 0..th {
        let sy = if th > 1 && h > 1 {
            (((y as f64) * ((h - 1) as f64)) / ((th - 1) as f64)) as usize
        } else {
            0
        }
        .min(h.saturating_sub(1));
        for x in 0..tw {
            let sx = if tw > 1 && w > 1 {
                (((x as f64) * ((w - 1) as f64)) / ((tw - 1) as f64)) as usize
            } else {
                0
            }
            .min(w.saturating_sub(1));
            let p = px[sy * w + sx];
            out.push([p[0] as f64, p[1] as f64, p[2] as f64]);
        }
    }
    out
}

fn rgb_to_lab(r8: f64, g8: f64, b8: f64) -> [f64; 3] {
    let lin = |c: f64| -> f64 {
        let s = (c / 255.0).clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = lin(r8);
    let g = lin(g8);
    let b = lin(b8);
    let x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    let y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000;
    let z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
    let f = |t: f64| -> f64 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            (903.3 * t + 16.0) / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn corner_bg(img: &[[f64; 3]], w: usize, h: usize) -> [f64; 3] {
    if w == 0 || h == 0 || img.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let idx = [0, w - 1, (h - 1) * w, (h - 1) * w + (w - 1)];
    let mut rs = [img[idx[0]][0], img[idx[1]][0], img[idx[2]][0], img[idx[3]][0]];
    let mut gs = [img[idx[0]][1], img[idx[1]][1], img[idx[2]][1], img[idx[3]][1]];
    let mut bs = [img[idx[0]][2], img[idx[1]][2], img[idx[2]][2], img[idx[3]][2]];
    [median_f64(&mut rs), median_f64(&mut gs), median_f64(&mut bs)]
}

pub fn compare_rgb_buffers(
    wa: usize,
    ha: usize,
    px_a: &[[u8; 3]],
    wb: usize,
    hb: usize,
    px_b: &[[u8; 3]],
    pixel_tol: f64,
) -> ImageMetrics {
    let tw = wa.min(wb).max(1);
    let th = ha.min(hb).max(1);
    let a = resize_nearest(wa, ha, px_a, tw, th);
    let b = resize_nearest(wb, hb, px_b, tw, th);
    let n = (tw * th) as f64;

    let bg_a = corner_bg(&a, tw, th);
    let bg_b = corner_bg(&b, tw, th);

    let mut mse_sum = 0.0f64;
    let mut de_sum = 0.0f64;
    let mut diff_cnt = 0usize;
    let mut inter = 0usize;
    let mut union = 0usize;
    let mut ya = Vec::with_capacity(a.len());
    let mut yb = Vec::with_capacity(b.len());

    for i in 0..a.len() {
        let pa = a[i];
        let pb = b[i];
        let dr = pa[0] - pb[0];
        let dg = pa[1] - pb[1];
        let db = pa[2] - pb[2];
        mse_sum += (dr * dr + dg * dg + db * db) / 3.0;
        if dr.abs().max(dg.abs()).max(db.abs()) > pixel_tol {
            diff_cnt += 1;
        }
        ya.push(0.299 * pa[0] + 0.587 * pa[1] + 0.114 * pa[2]);
        yb.push(0.299 * pb[0] + 0.587 * pb[1] + 0.114 * pb[2]);

        let la = rgb_to_lab(pa[0], pa[1], pa[2]);
        let lb = rgb_to_lab(pb[0], pb[1], pb[2]);
        let de = ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt();
        de_sum += de;

        let da = ((pa[0] - bg_a[0]).powi(2) + (pa[1] - bg_a[1]).powi(2) + (pa[2] - bg_a[2]).powi(2)).sqrt();
        let db_bg = ((pb[0] - bg_b[0]).powi(2) + (pb[1] - bg_b[1]).powi(2) + (pb[2] - bg_b[2]).powi(2)).sqrt();
        let fa = da > 18.0;
        let fb = db_bg > 18.0;
        if fa || fb {
            union += 1;
            if fa && fb {
                inter += 1;
            }
        }
    }

    let mse = mse_sum / n;
    let psnr = if mse < 1e-9 {
        60.0
    } else {
        (10.0 * ((255.0 * 255.0) / mse).log10()).min(60.0)
    };
    let mu_a: f64 = ya.iter().sum::<f64>() / n;
    let mu_b: f64 = yb.iter().sum::<f64>() / n;
    let mut var_a = 0.0f64;
    let mut var_b = 0.0f64;
    let mut cov = 0.0f64;
    for i in 0..ya.len() {
        let da = ya[i] - mu_a;
        let db = yb[i] - mu_b;
        var_a += da * da;
        var_b += db * db;
        cov += da * db;
    }
    var_a /= n;
    var_b /= n;
    cov /= n;

    let c1 = (0.01 * 255.0f64).powi(2);
    let c2 = (0.03 * 255.0f64).powi(2);
    let ssim = (((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2))
        / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)).max(1e-9))
    .clamp(0.0, 1.0);
    let delta_e = de_sum / n;
    let iou = if union > 0 {
        (inter as f64) / (union as f64)
    } else if mse < 1e-6 {
        1.0
    } else {
        0.0
    };
    let diff_ratio = (diff_cnt as f64) / n;
    let color_sim = (1.0 - (delta_e.min(50.0) / 50.0)).max(0.0);
    let similarity_score = round_dec(100.0 * (0.45 * ssim + 0.35 * iou + 0.20 * color_sim), 2);

    ImageMetrics {
        ssim: round_dec(ssim, 4),
        psnr_db: round_dec(psnr, 2),
        delta_e: round_dec(delta_e, 2),
        silhouette_iou: round_dec(iou, 4),
        diff_pixel_ratio: round_dec(diff_ratio, 4),
        similarity_score_0_100: similarity_score,
    }
}

fn crop_foreground_box(w: usize, h: usize, px: &[[u8; 3]]) -> (usize, usize, Vec<[u8; 3]>, f64) {
    if h < 8 || w < 8 || px.len() != w * h {
        return (w, h, px.to_vec(), (w as f64) / (h.max(1) as f64));
    }
    let mut br = Vec::with_capacity(2 * w + 2 * h);
    let mut bg = Vec::with_capacity(2 * w + 2 * h);
    let mut bb = Vec::with_capacity(2 * w + 2 * h);
    for x in 0..w {
        let top = px[x];
        let bot = px[(h - 1) * w + x];
        br.push(top[0] as f64);
        bg.push(top[1] as f64);
        bb.push(top[2] as f64);
        br.push(bot[0] as f64);
        bg.push(bot[1] as f64);
        bb.push(bot[2] as f64);
    }
    for y in 0..h {
        let left = px[y * w];
        let right = px[y * w + (w - 1)];
        br.push(left[0] as f64);
        bg.push(left[1] as f64);
        bb.push(left[2] as f64);
        br.push(right[0] as f64);
        bg.push(right[1] as f64);
        bb.push(right[2] as f64);
    }
    let med_r = median_f64(&mut br);
    let med_g = median_f64(&mut bg);
    let med_b = median_f64(&mut bb);

    let mut y0 = h;
    let mut y1 = 0usize;
    let mut x0 = w;
    let mut x1 = 0usize;
    let mut hits = 0usize;
    for y in 0..h {
        for x in 0..w {
            let p = px[y * w + x];
            let dist = ((p[0] as f64 - med_r).powi(2)
                + (p[1] as f64 - med_g).powi(2)
                + (p[2] as f64 - med_b).powi(2))
            .sqrt();
            if dist > 22.0 {
                hits += 1;
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
            }
        }
    }
    let min_hits = ((h * w) / 250).max(16);
    if hits < min_hits || y1 <= y0 || x1 <= x0 {
        return (w, h, px.to_vec(), (w as f64) / (h.max(1) as f64));
    }
    y0 = y0.saturating_sub(4);
    x0 = x0.saturating_sub(4);
    y1 = (y1 + 4).min(h);
    x1 = (x1 + 4).min(w);
    let cw = (x1 - x0).max(1);
    let ch = (y1 - y0).max(1);
    let mut cropped = Vec::with_capacity(cw * ch);
    for y in y0..y1 {
        for x in x0..x1 {
            cropped.push(px[y * w + x]);
        }
    }
    (cw, ch, cropped, (cw as f64) / (ch as f64))
}

pub fn compare_png_files(path_a: &Path, path_b: &Path, pixel_tol: f64) -> Result<ImageMetrics, String> {
    let (wa, ha, px_a) = load_png_rgb(path_a)?;
    let (wb, hb, px_b) = load_png_rgb(path_b)?;
    Ok(compare_rgb_buffers(wa, ha, &px_a, wb, hb, &px_b, pixel_tol))
}

fn sobel_gradient_vec(w: usize, h: usize, px: &[[u8; 3]]) -> Vec<f64> {
    let mut out = vec![0.0f64; w * h];
    if w < 3 || h < 3 || px.len() != w * h {
        return out;
    }
    let luma: Vec<f64> = px
        .iter()
        .map(|p| 0.299 * (p[0] as f64) + 0.587 * (p[1] as f64) + 0.114 * (p[2] as f64))
        .collect();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let tl = luma[(y - 1) * w + (x - 1)];
            let tc = luma[(y - 1) * w + x];
            let tr = luma[(y - 1) * w + (x + 1)];
            let ml = luma[y * w + (x - 1)];
            let mr = luma[y * w + (x + 1)];
            let bl = luma[(y + 1) * w + (x - 1)];
            let bc = luma[(y + 1) * w + x];
            let br = luma[(y + 1) * w + (x + 1)];
            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            out[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    out
}

fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na < 1e-12 && nb < 1e-12 {
        return 1.0;
    }
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
}

fn compute_head_crop_similarity(size: usize, ra_u8: &[[u8; 3]], rb_u8: &[[u8; 3]]) -> f64 {
    let head_h = ((size * 42) / 100).max(8).min(size);
    let len = size * head_h;
    if ra_u8.len() < len || rb_u8.len() < len {
        return 0.0;
    }
    let ha_slice = &ra_u8[..len];
    let hb_slice = &rb_u8[..len];
    let hm = compare_rgb_buffers(size, head_h, ha_slice, size, head_h, hb_slice, 18.0);
    let ea = sobel_gradient_vec(size, head_h, ha_slice);
    let eb = sobel_gradient_vec(size, head_h, hb_slice);
    let head_edge = cosine_similarity(&ea, &eb);
    let head_col = (1.0 - (hm.delta_e.min(50.0) / 50.0)).max(0.0);
    (0.35 * hm.ssim + 0.45 * head_edge + 0.20 * head_col).clamp(0.0, 1.0)
}

pub fn compare_foreground_png_files(
    render_png: &Path,
    ref_png: &Path,
    size: usize,
) -> Result<ForegroundMetrics, String> {
    let (wa, ha, px_a) = load_png_rgb(render_png)?;
    let (wb, hb, px_b) = load_png_rgb(ref_png)?;
    let (ca_w, ca_h, ca_px, a_ar) = crop_foreground_box(wa, ha, &px_a);
    let (cb_w, cb_h, cb_px, b_ar) = crop_foreground_box(wb, hb, &px_b);
    let ra = resize_nearest(ca_w, ca_h, &ca_px, size, size);
    let rb = resize_nearest(cb_w, cb_h, &cb_px, size, size);
    let ra_u8: Vec<[u8; 3]> = ra
        .iter()
        .map(|p| [p[0].round() as u8, p[1].round() as u8, p[2].round() as u8])
        .collect();
    let rb_u8: Vec<[u8; 3]> = rb
        .iter()
        .map(|p| [p[0].round() as u8, p[1].round() as u8, p[2].round() as u8])
        .collect();
    let m = compare_rgb_buffers(size, size, &ra_u8, size, size, &rb_u8, 18.0);
    let edge_a = sobel_gradient_vec(size, size, &ra_u8);
    let edge_b = sobel_gradient_vec(size, size, &rb_u8);
    let edge_sim = cosine_similarity(&edge_a, &edge_b);
    let head_sim = compute_head_crop_similarity(size, &ra_u8, &rb_u8);
    let ar_ratio = a_ar.min(b_ar) / a_ar.max(b_ar).max(1e-6);
    let color_sim = (1.0 - (m.delta_e.min(50.0) / 50.0)).max(0.0);
    let feature_mix =
        0.20 * m.silhouette_iou + 0.18 * m.ssim + 0.26 * edge_sim + 0.10 * color_sim + 0.26 * head_sim;
    let detail_gate = (0.70 + 0.30 * (0.50 * edge_sim + 0.50 * head_sim)).clamp(0.55, 1.0);
    let fg_score = round_dec(100.0 * feature_mix * (0.55 + 0.45 * ar_ratio) * detail_gate, 2);
    Ok(ForegroundMetrics {
        fg_ssim: m.ssim,
        fg_delta_e: m.delta_e,
        fg_silhouette_iou: m.silhouette_iou,
        fg_edge_similarity: round_dec(edge_sim, 4),
        fg_head_crop_similarity: round_dec(head_sim, 4),
        render_aspect_w_over_h: round_dec(a_ar, 3),
        ref_aspect_w_over_h: round_dec(b_ar, 3),
        aspect_match: round_dec(ar_ratio, 3),
        fg_similarity_score_0_100: fg_score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            }
        }
        !crc
    }

    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let mut body = Vec::with_capacity(4 + payload.len());
        body.extend_from_slice(tag);
        body.extend_from_slice(payload);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }

    fn encode_rgb_png_paeth(w: usize, h: usize, px: &[[u8; 3]]) -> Vec<u8> {
        let mut raw_scanlines = Vec::with_capacity(h * (1 + w * 3));
        let stride = w * 3;
        let mut prev = vec![0u8; stride];
        for y in 0..h {
            raw_scanlines.push(4); // Paeth filter
            let mut row = Vec::with_capacity(stride);
            for x in 0..w {
                row.extend_from_slice(&px[y * w + x]);
            }
            for i in 0..stride {
                let left = if i >= 3 { row[i - 3] } else { 0 };
                let up = prev[i];
                let up_left = if i >= 3 { prev[i - 3] } else { 0 };
                raw_scanlines.push(row[i].wrapping_sub(paeth(left, up, up_left)));
            }
            prev = row;
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw_scanlines).unwrap();
        let compressed = enc.finish().unwrap();

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &compressed);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn png_roundtrip_and_identical_vs_shifted_metrics() {
        let w = 24usize;
        let h = 24usize;
        let mut img_a = vec![[30u8, 30, 36]; w * h];
        let mut img_b = vec![[30u8, 30, 36]; w * h];
        for y in 6..18 {
            for x in 6..18 {
                img_a[y * w + x] = [210, 70, 50];
            }
        }
        for y in 10..22 {
            for x in 10..22 {
                img_b[y * w + x] = [60, 180, 220];
            }
        }

        let png_a = encode_rgb_png_paeth(w, h, &img_a);
        let (dw, dh, decoded_a) = decode_png_rgb_bytes(&png_a, "a.png").unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded_a, img_a);

        let same = compare_rgb_buffers(dw, dh, &decoded_a, w, h, &img_a, 12.0);
        assert_eq!(same.ssim, 1.0);
        assert_eq!(same.psnr_db, 60.0);
        assert_eq!(same.delta_e, 0.0);
        assert_eq!(same.silhouette_iou, 1.0);
        assert_eq!(same.similarity_score_0_100, 100.0);

        let diff = compare_rgb_buffers(w, h, &img_a, w, h, &img_b, 12.0);
        assert!(diff.ssim < 0.85, "expected lower ssim, got {}", diff.ssim);
        assert!(diff.silhouette_iou < 0.5, "expected partial IoU, got {}", diff.silhouette_iou);
        assert!(diff.delta_e > 10.0, "expected large delta_e, got {}", diff.delta_e);
    }

    #[test]
    fn foreground_metrics_penalizes_missing_eyes_and_head_blur() {
        let w = 48usize;
        let h = 48usize;
        let mut ref_img = vec![[240u8, 240, 240]; w * h];
        let mut blur_img = vec![[240u8, 240, 240]; w * h];
        for y in 6..42 {
            for x in 14..34 {
                ref_img[y * w + x] = [95, 165, 72];
                blur_img[y * w + x] = [95, 165, 72];
            }
        }
        for y in 11..15 {
            for x in 17..21 {
                ref_img[y * w + x] = [20, 20, 25];
            }
            for x in 27..31 {
                ref_img[y * w + x] = [20, 20, 25];
            }
        }
        for x in 18..30 {
            ref_img[19 * w + x] = [30, 50, 20];
        }
        let dir = std::env::temp_dir().join("agentrig_imgmetrics_fg_test");
        let _ = std::fs::create_dir_all(&dir);
        let p_ref = dir.join("ref.png");
        let p_blur = dir.join("blur.png");
        std::fs::write(&p_ref, encode_rgb_png_paeth(w, h, &ref_img)).unwrap();
        std::fs::write(&p_blur, encode_rgb_png_paeth(w, h, &blur_img)).unwrap();

        let same = compare_foreground_png_files(&p_ref, &p_ref, 48).unwrap();
        assert_eq!(same.fg_similarity_score_0_100, 100.0);
        assert_eq!(same.fg_edge_similarity, 1.0);
        assert_eq!(same.fg_head_crop_similarity, 1.0);

        let mismatch = compare_foreground_png_files(&p_blur, &p_ref, 48).unwrap();
        assert!(mismatch.fg_edge_similarity < 0.85, "expected edge drop, got {}", mismatch.fg_edge_similarity);
        assert!(mismatch.fg_head_crop_similarity < 0.85, "expected head crop drop, got {}", mismatch.fg_head_crop_similarity);
        assert!(mismatch.fg_similarity_score_0_100 < 90.0, "expected lower overall fg score, got {}", mismatch.fg_similarity_score_0_100);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
