use crate::blueprint::MaterialSpec;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;

#[derive(Debug, Clone)]
pub struct BakedPbr {
    pub name: String,
    pub base_color_png: Vec<u8>,
    pub mr_png: Vec<u8>,
    pub normal_png: Vec<u8>,
    pub emissive: Option<[f32; 3]>,
    pub double_sided: bool,
}

struct PresetDef {
    base: [f32; 3],
    roughness: f32,
    metallic: f32,
    bump_scale: f32,
    pattern: u8, // 0=hammered, 1=brushed, 2=chainmail, 3=leather, 4=weave, 5=wood, 6=stone, 7=smooth, 8=rubber
    seed: u32,
}

fn preset_def(name: &str) -> PresetDef {
    match name {
        "forged_steel" => PresetDef { base: [0.64, 0.67, 0.72], roughness: 0.30, metallic: 0.88, bump_scale: 1.4, pattern: 0, seed: 101 },
        "brushed_titanium" => PresetDef { base: [0.58, 0.62, 0.68], roughness: 0.28, metallic: 0.90, bump_scale: 1.2, pattern: 1, seed: 202 },
        "blackened_steel" => PresetDef { base: [0.22, 0.24, 0.28], roughness: 0.36, metallic: 0.84, bump_scale: 1.3, pattern: 0, seed: 303 },
        "gilded_gold" => PresetDef { base: [0.85, 0.67, 0.26], roughness: 0.22, metallic: 0.94, bump_scale: 0.8, pattern: 1, seed: 404 },
        "chainmail" => PresetDef { base: [0.44, 0.46, 0.50], roughness: 0.40, metallic: 0.82, bump_scale: 2.6, pattern: 2, seed: 505 },
        "stitched_leather" => PresetDef { base: [0.36, 0.22, 0.14], roughness: 0.76, metallic: 0.0, bump_scale: 1.5, pattern: 3, seed: 606 },
        "matte_rubber" => PresetDef { base: [0.16, 0.17, 0.19], roughness: 0.84, metallic: 0.0, bump_scale: 0.9, pattern: 8, seed: 707 },
        "woven_cloth" => PresetDef { base: [0.64, 0.16, 0.14], roughness: 0.92, metallic: 0.0, bump_scale: 1.6, pattern: 4, seed: 808 },
        "cream_tabard" => PresetDef { base: [0.84, 0.80, 0.72], roughness: 0.90, metallic: 0.0, bump_scale: 1.4, pattern: 4, seed: 909 },
        "polished_wood" => PresetDef { base: [0.45, 0.28, 0.16], roughness: 0.55, metallic: 0.0, bump_scale: 1.3, pattern: 5, seed: 1010 },
        "tree_bark" => PresetDef { base: [0.34, 0.24, 0.16], roughness: 0.91, metallic: 0.0, bump_scale: 2.5, pattern: 16, seed: 2222 },
        "carved_stone" => PresetDef { base: [0.56, 0.54, 0.50], roughness: 0.88, metallic: 0.0, bump_scale: 2.2, pattern: 6, seed: 1111 },
        "ceramic_gloss" => PresetDef { base: [0.82, 0.84, 0.88], roughness: 0.14, metallic: 0.35, bump_scale: 0.02, pattern: 7, seed: 1212 },
        "skin_warm" => PresetDef { base: [0.76, 0.58, 0.46], roughness: 0.68, metallic: 0.0, bump_scale: 0.45, pattern: 15, seed: 1313 },
        "emissive_accent" => PresetDef { base: [0.20, 0.85, 0.95], roughness: 0.25, metallic: 0.1, bump_scale: 0.2, pattern: 7, seed: 1414 },
        "fur_coat" => PresetDef { base: [0.58, 0.42, 0.28], roughness: 0.88, metallic: 0.0, bump_scale: 1.9, pattern: 9, seed: 1616 },
        "scales_chitin" => PresetDef { base: [0.22, 0.36, 0.26], roughness: 0.42, metallic: 0.18, bump_scale: 2.3, pattern: 10, seed: 1717 },
        "foliage_leaf" => PresetDef { base: [0.22, 0.48, 0.20], roughness: 0.78, metallic: 0.0, bump_scale: 1.5, pattern: 11, seed: 1818 },
        "bone_horn" => PresetDef { base: [0.82, 0.77, 0.65], roughness: 0.54, metallic: 0.0, bump_scale: 1.4, pattern: 12, seed: 1919 },
        "brick_masonry" => PresetDef { base: [0.58, 0.26, 0.20], roughness: 0.90, metallic: 0.0, bump_scale: 2.4, pattern: 13, seed: 2020 },
        "roof_slate" => PresetDef { base: [0.26, 0.30, 0.36], roughness: 0.72, metallic: 0.06, bump_scale: 2.1, pattern: 14, seed: 2121 },
        "translucent_leaf" => PresetDef { base: [0.30, 0.58, 0.24], roughness: 0.62, metallic: 0.0, bump_scale: 1.4, pattern: 11, seed: 2323 },
        "cloth_banner" => PresetDef { base: [0.72, 0.14, 0.16], roughness: 0.86, metallic: 0.04, bump_scale: 1.5, pattern: 4, seed: 2424 },
        "moat_water" => PresetDef { base: [0.10, 0.28, 0.36], roughness: 0.10, metallic: 0.06, bump_scale: 0.45, pattern: 17, seed: 2525 },
        "translucent_crystal" => PresetDef { base: [0.58, 0.84, 0.96], roughness: 0.12, metallic: 0.08, bump_scale: 0.65, pattern: 18, seed: 2626 },
        _ => PresetDef { base: [0.60, 0.62, 0.66], roughness: 0.35, metallic: 0.80, bump_scale: 1.0, pattern: 0, seed: 1515 },
    }
}

#[inline]
fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374761393)
        ^ (y as u32).wrapping_mul(668265263)
        ^ seed.wrapping_mul(1442695041);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^= h >> 16;
    (h as f32) / (u32::MAX as f32)
}

fn tile_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let m = |a: i32| ((a % period) + period) % period;
    let a = hash2(m(xi), m(yi), seed);
    let b = hash2(m(xi + 1), m(yi), seed);
    let c = hash2(m(xi), m(yi + 1), seed);
    let d = hash2(m(xi + 1), m(yi + 1), seed);
    let ab = a + (b - a) * sx;
    let cd = c + (d - c) * sx;
    ab + (cd - ab) * sy
}

fn fbm(u: f32, v: f32, base_period: i32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.48;
    let mut p = base_period;
    for oct in 0..5 {
        sum += amp * tile_noise(u, v, p, seed.wrapping_add(oct * 31));
        p = (p * 2).min(512);
        amp *= 0.52;
    }
    sum
}

pub fn bake_material(name: &str, spec: &MaterialSpec, size: usize) -> BakedPbr {
    let def = preset_def(&spec.preset);
    let base = spec.tint.unwrap_or(def.base);
    let rough = spec.roughness.unwrap_or(def.roughness).clamp(0.04, 1.0);
    let metal = spec.metallic.unwrap_or(def.metallic).clamp(0.0, 1.0);
    let wear = spec.wear.unwrap_or(0.18).clamp(0.0, 1.0);
    let tiling = spec.tiling.unwrap_or(1.0).max(0.25);

    let sz = size.max(32);
    let mut height = vec![0.5f32; sz * sz];
    let mut albedo = vec![0u8; sz * sz * 3];
    let mut mr = vec![0u8; sz * sz * 3];
    let mut normal = vec![0u8; sz * sz * 3];

    for y in 0..sz {
        let vf = (y as f32 / sz as f32) * tiling;
        for x in 0..sz {
            let uf = (x as f32 / sz as f32) * tiling;
            let n_fine = fbm(uf, vf, 12, def.seed);
            let n_hi = tile_noise(uf, vf, 64, def.seed + 77);
            let h = match def.pattern {
                0 => {
                    // Hammered metal: dimples + fine micro-scratches
                    let dimple = tile_noise(uf, vf, 10, def.seed + 3);
                    (0.55 * dimple + 0.30 * n_fine + 0.15 * n_hi).clamp(0.0, 1.0)
                }
                1 => {
                    // Anisotropic brushed metal streaks
                    let streak = tile_noise(uf * 0.25, vf * 4.0, 16, def.seed + 5);
                    (0.65 * streak + 0.35 * n_fine).clamp(0.0, 1.0)
                }
                2 => {
                    // Interlocking chainmail rings
                    let rx = (uf * 16.0).fract() - 0.5;
                    let ry = (vf * 16.0).fract() - 0.5;
                    let r = (rx * rx + ry * ry).sqrt();
                    let ring = (1.0 - ((r - 0.34).abs() * 9.0).min(1.0)).max(0.0);
                    (0.75 * ring + 0.25 * n_fine).clamp(0.0, 1.0)
                }
                3 => {
                    // Pebble leather + subtle seam stitch
                    let pebble = tile_noise(uf, vf, 20, def.seed + 9);
                    let stitch = if (vf * 4.0).fract() < 0.04 && ((uf * 24.0).fract() < 0.5) {
                        0.15
                    } else {
                        0.0
                    };
                    (0.6 * pebble + 0.4 * n_fine - stitch).clamp(0.0, 1.0)
                }
                4 => {
                    // Woven cloth warp/weft
                    let warp = ((uf * 28.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.5;
                    let weft = ((vf * 28.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.5;
                    (0.45 * (warp + weft) + 0.55 * n_fine).clamp(0.0, 1.0)
                }
                5 => {
                    // Wood grain rings
                    let g = ((uf * 12.0 + n_fine * 2.5) * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    (0.65 * g + 0.35 * n_hi).clamp(0.0, 1.0)
                }
                6 => {
                    // Carved stone masonry blocks + porous surface
                    let bx = (uf * 4.0).fract();
                    let by = (vf * 6.0).fract();
                    let mortar = if bx < 0.04 || by < 0.05 { 0.12 } else { 0.65 };
                    (mortar * 0.6 + 0.4 * n_fine).clamp(0.0, 1.0)
                }
                7 => {
                    // Flat automotive clearcoat / polished ceramic lacquer (zero skin/clay pores)
                    0.5
                }
                8 => {
                    // Matte technical rubber tread micro-grain
                    (0.35 * n_fine + 0.65 * n_hi).clamp(0.0, 1.0)
                }
                9 => {
                    // Crisp directional fur strands + fine undercoat filaments
                    let strand = tile_noise(uf * 8.0, vf * 0.65, 40, def.seed + 13);
                    let filament = ((uf * 48.0 + n_fine * 2.4) * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let tuft = tile_noise(uf * 2.5, vf * 0.9, 16, def.seed + 29);
                    (0.40 * filament + 0.32 * strand + 0.16 * tuft + 0.12 * n_hi).clamp(0.0, 1.0)
                }
                10 => {
                    // Sharp overlapping diamond reptile/dragon scales
                    let row = (vf * 16.0).floor();
                    let sx = ((uf * 16.0 + if (row as i32) % 2 == 0 { 0.0 } else { 0.5 }).fract() - 0.5).abs();
                    let sy = ((vf * 16.0).fract() - 0.5).abs();
                    let scale = (1.0 - (sx + sy) * 1.48).clamp(0.0, 1.0);
                    (0.76 * (scale * scale) + 0.14 * n_fine + 0.10 * n_hi).clamp(0.0, 1.0)
                }
                11 => {
                    // Botanical leaf midrib + lateral herringbone veins + chlorophyll variation
                    let uc = (uf - 0.5).abs();
                    let midrib = (1.0 - (uc * 26.0).min(1.0)).max(0.0);
                    let vein_phase = (vf * 9.0 - uc * 14.0) * std::f32::consts::TAU;
                    let lat_vein = (vein_phase.sin() * 0.5 + 0.5).powf(3.0) * (1.0 - uc * 1.4).max(0.0);
                    let mottle = tile_noise(uf, vf, 18, def.seed + 41);
                    (0.42 * mottle + 0.26 * midrib + 0.20 * lat_vein + 0.12 * n_hi).clamp(0.0, 1.0)
                }
                12 => {
                    // Striated keratin / bone / horn ridges
                    let ridge = ((vf * 16.0 + n_fine * 1.2) * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let grain = tile_noise(uf * 3.0, vf * 0.5, 18, def.seed + 53);
                    (0.50 * ridge + 0.35 * grain + 0.15 * n_hi).clamp(0.0, 1.0)
                }
                13 => {
                    // Running-bond brick masonry with recessed mortar joints
                    let row = (vf * 8.0).floor() as i32;
                    let bx = (uf * 4.0 + if row % 2 == 0 { 0.0 } else { 0.5 }).fract();
                    let by = (vf * 8.0).fract();
                    let mortar = if bx < 0.05 || by < 0.08 { 0.10 } else { 0.72 };
                    (0.62 * mortar + 0.38 * n_fine).clamp(0.0, 1.0)
                }
                14 => {
                    // Overlapping castle roof slate / timber shingles
                    let row = (vf * 10.0).floor() as i32;
                    let sx = (uf * 6.0 + if row % 2 == 0 { 0.0 } else { 0.5 }).fract();
                    let sy = (vf * 10.0).fract();
                    let edge = if sx < 0.04 || sy < 0.06 { 0.16 } else { 0.45 + 0.35 * sy };
                    (0.68 * edge + 0.32 * n_fine).clamp(0.0, 1.0)
                }
                16 => {
                    // Deep longitudinal furrowed tree bark plates + fibrous crevices
                    let warp = n_fine * 2.4 + tile_noise(uf * 2.0, vf * 0.5, 10, def.seed + 19) * 0.8;
                    let furrow = ((uf * 14.0 + warp) * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let cross_crack = tile_noise(uf * 6.0, vf * 1.5, 22, def.seed + 61);
                    (furrow * 0.62 + cross_crack * 0.26 + n_hi * 0.12).powf(1.25).clamp(0.0, 1.0)
                }
                17 => {
                    // Smooth wind-rippled moat / fountain water normal heightfield
                    let w1 = ((uf * 6.0 + n_fine * 0.9) * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let w2 = ((vf * 9.0 - uf * 3.0 + n_fine * 0.7) * std::f32::consts::TAU).cos() * 0.5 + 0.5;
                    (0.45 * w1 + 0.40 * w2 + 0.15 * n_fine).clamp(0.0, 1.0)
                }
                18 => {
                    // Faceted translucent crystal / arcane mineral planes
                    let f1 = (uf * 4.0 + vf * 2.0).fract();
                    let f2 = (uf * 2.0 - vf * 5.0).fract();
                    (0.40 * f1 + 0.40 * f2 + 0.20 * n_fine).clamp(0.0, 1.0)
                }
                _ => (0.5 + (n_fine - 0.5) * 0.25).clamp(0.0, 1.0),
            };
            height[y * sz + x] = h;
        }
    }

    // Compute albedo (with cavity AO + edge-wear highlights), MR map (G=roughness, B=metallic), and Sobel normals.
    for y in 0..sz {
        let ym = (y + sz - 1) % sz;
        let yp = (y + 1) % sz;
        for x in 0..sz {
            let xm = (x + sz - 1) % sz;
            let xp = (x + 1) % sz;
            let h = height[y * sz + x];

            let tl = height[ym * sz + xm];
            let t = height[ym * sz + x];
            let tr = height[ym * sz + xp];
            let l = height[y * sz + xm];
            let r = height[y * sz + xp];
            let bl = height[yp * sz + xm];
            let b = height[yp * sz + x];
            let br = height[yp * sz + xp];

            let dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
            let dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
            let nx = -dx * def.bump_scale;
            let ny = -dy * def.bump_scale;
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();

            // Cavity AO darkens low crevices; wear brightens high ridges slightly
            let ao = 1.0 - wear * 0.42 * (1.0 - h);
            let highlight = 1.0 + wear * 0.14 * (h - 0.5);
            let shade = (ao * highlight).clamp(0.45, 1.25);

            let idx = (y * sz + x) * 3;
            albedo[idx] = (base[0] * shade * 255.0).clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = (base[1] * shade * 255.0).clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = (base[2] * shade * 255.0).clamp(0.0, 255.0) as u8;

            let r_var = (rough + (0.5 - h) * wear * 0.28).clamp(0.04, 1.0);
            let m_var = (metal - (1.0 - h) * wear * 0.10).clamp(0.0, 1.0);
            let ao_tex = (0.48 + 0.52 * h).clamp(0.32, 1.0);
            mr[idx] = (ao_tex * 255.0).clamp(0.0, 255.0) as u8; // R = cavity occlusion (glTF ORM)
            mr[idx + 1] = (r_var * 255.0).clamp(0.0, 255.0) as u8; // G = roughness
            mr[idx + 2] = (m_var * 255.0).clamp(0.0, 255.0) as u8; // B = metallic

            normal[idx] = ((nx * inv * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            normal[idx + 1] = ((ny * inv * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            normal[idx + 2] = ((nz * inv * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }

    let emissive = spec.emissive.or_else(|| {
        if spec.preset == "emissive_accent" {
            Some([base[0] * 1.4, base[1] * 1.4, base[2] * 1.4])
        } else {
            None
        }
    });

    BakedPbr {
        name: name.to_string(),
        base_color_png: encode_png_rgb(sz as u32, sz as u32, &albedo),
        mr_png: encode_png_rgb(sz as u32, sz as u32, &mr),
        normal_png: encode_png_rgb(sz as u32, sz as u32, &normal),
        emissive,
        double_sided: matches!(spec.preset.as_str(), "foliage_leaf" | "translucent_leaf" | "cloth_banner" | "woven_cloth" | "cream_tabard"),
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn png_chunk(tag: &[u8; 4], data: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut crc_buf = Vec::with_capacity(4 + data.len());
    crc_buf.extend_from_slice(tag);
    crc_buf.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
}

pub fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let stride = (w as usize) * 3;
    let mut raw = Vec::with_capacity((stride + 1) * (h as usize));
    for y in 0..(h as usize) {
        raw.push(0); // filter type None
        raw.extend_from_slice(&rgb[y * stride..(y + 1) * stride]);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&raw).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut out = Vec::with_capacity(compressed.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // RGB
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    png_chunk(b"IHDR", &ihdr, &mut out);
    png_chunk(b"IDAT", &compressed, &mut out);
    png_chunk(b"IEND", &[], &mut out);
    out
}
