use crate::blueprint::{Blueprint, LoftStation, PartSpec, PrimitiveSpec, SdfOp};
use std::collections::HashMap;
use std::f32::consts::PI;

#[derive(Debug, Clone)]
pub struct MeshData {
    pub name: String,
    pub material: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

#[inline]
pub fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v3_len(a: [f32; 3]) -> f32 {
    v3_dot(a, a).sqrt()
}

#[inline]
pub fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v3_len(a);
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Euler XYZ rotation (degrees) matching BoneDry / verify/meshkit right-handed Z-up convention:
/// R = Rz(rz) * Ry(ry) * Rx(rx).
fn euler_xyz_mat(rot_deg: [f32; 3]) -> [[f32; 3]; 3] {
    let (rx, ry, rz) = (
        rot_deg[0].to_radians(),
        rot_deg[1].to_radians(),
        rot_deg[2].to_radians(),
    );
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

fn mat_mul_v3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

struct RawMesh {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl RawMesh {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_vert(&mut self, p: [f32; 3], uv: [f32; 2]) -> u32 {
        let id = self.positions.len() as u32;
        self.positions.push(p);
        self.uvs.push(uv);
        id
    }

    fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    fn transform(&mut self, scale: [f32; 3], rot_deg: [f32; 3], at: [f32; 3], global_scale: f32) {
        let m = euler_xyz_mat(rot_deg);
        for p in &mut self.positions {
            let sp = [p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]];
            let rp = mat_mul_v3(&m, sp);
            *p = [
                (rp[0] + at[0]) * global_scale,
                (rp[1] + at[1]) * global_scale,
                (rp[2] + at[2]) * global_scale,
            ];
        }
    }

    fn mirror_y(&mut self) {
        for p in &mut self.positions {
            p[1] = -p[1];
        }
        // Reflection reverses triangle winding; flip (b, c) so normals stay outward.
        for tri in self.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }

    pub(crate) fn closed_signed_volume(&self) -> Option<f64> {
        let tcount = self.indices.len() / 3;
        if tcount < 4 || self.positions.is_empty() {
            return None;
        }
        let mut qmap: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(self.positions.len());
        let mut v_to_q: Vec<u32> = Vec::with_capacity(self.positions.len());
        let mut next_q = 0u32;
        for p in &self.positions {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return None;
            }
            let key = (
                (p[0] * 10000.0).round() as i64,
                (p[1] * 10000.0).round() as i64,
                (p[2] * 10000.0).round() as i64,
            );
            let qid = *qmap.entry(key).or_insert_with(|| {
                let id = next_q;
                next_q += 1;
                id
            });
            v_to_q.push(qid);
        }
        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(tcount * 2);
        for tri in self.indices.chunks_exact(3) {
            let qa = v_to_q[tri[0] as usize];
            let qb = v_to_q[tri[1] as usize];
            let qc = v_to_q[tri[2] as usize];
            for &(u, v) in &[(qa, qb), (qb, qc), (qc, qa)] {
                if u == v {
                    continue;
                }
                let e = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(e).or_insert(0) += 1;
            }
        }
        if edge_counts.is_empty() || edge_counts.values().any(|&c| c != 2) {
            return None;
        }
        let mut cx = 0.0f64;
        let mut cy = 0.0f64;
        let mut cz = 0.0f64;
        for p in &self.positions {
            cx += p[0] as f64;
            cy += p[1] as f64;
            cz += p[2] as f64;
        }
        let inv_n = 1.0 / (self.positions.len() as f64);
        cx *= inv_n;
        cy *= inv_n;
        cz *= inv_n;
        let mut vol6 = 0.0f64;
        for tri in self.indices.chunks_exact(3) {
            let pa = self.positions[tri[0] as usize];
            let pb = self.positions[tri[1] as usize];
            let pc = self.positions[tri[2] as usize];
            let ax = pa[0] as f64 - cx;
            let ay = pa[1] as f64 - cy;
            let az = pa[2] as f64 - cz;
            let bx = pb[0] as f64 - cx;
            let by = pb[1] as f64 - cy;
            let bz = pb[2] as f64 - cz;
            let cxp = pc[0] as f64 - cx;
            let cyp = pc[1] as f64 - cy;
            let czp = pc[2] as f64 - cz;
            vol6 += ax * (by * czp - bz * cyp)
                - ay * (bx * czp - bz * cxp)
                + az * (bx * cyp - by * cxp);
        }
        Some(vol6 / 6.0)
    }

    fn ensure_outward_winding_if_closed(&mut self) {
        if let Some(vol) = self.closed_signed_volume() {
            if vol < -1e-9 {
                for tri in self.indices.chunks_exact_mut(3) {
                    tri.swap(1, 2);
                }
            }
        }
    }
}

fn build_beveled_box(size: [f32; 3], bevel: f32, segments: usize) -> RawMesh {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let b = bevel.min(hx * 0.45).min(hy * 0.45).min(hz * 0.45).max(0.0);
    let seg = segments.max(1);
    let mut mesh = RawMesh::new();

    if b < 1e-6 {
        // Clean 24-vertex sharp box with face UVs
        let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]),       // +X
            ([-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]),   // -X
            ([hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]),       // +Y
            ([-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]),   // -Y
            ([-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]),       // +Z
            ([-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]),   // -Z
        ];
        for (p0, p1, p2, p3) in faces {
            let a = mesh.push_vert(p0, [0.0, 0.0]);
            let b = mesh.push_vert(p1, [1.0, 0.0]);
            let c = mesh.push_vert(p2, [1.0, 1.0]);
            let d = mesh.push_vert(p3, [0.0, 1.0]);
            mesh.push_quad(a, b, c, d);
        }
        return mesh;
    }

    // Spherified-cube subdivision mapped onto rounded/beveled box surface -> watertight & smooth bevels.
    let n = (seg * 2 + 2).max(4);
    let ix = hx - b;
    let iy = hy - b;
    let iz = hz - b;

    let project = |u: f32, v: f32, face: usize| -> [f32; 3] {
        // Map (u, v) in [-1, 1] onto unit cube face then push corners into bevel radius
        let raw = match face {
            0 => [1.0, u, v],    // +X
            1 => [-1.0, -u, v],  // -X
            2 => [-u, 1.0, v],   // +Y
            3 => [u, -1.0, v],   // -Y
            4 => [u, v, 1.0],    // +Z
            _ => [u, -v, -1.0],  // -Z
        };
        let d = v3_norm(raw);
        let cx = raw[0].signum() * ix;
        let cy = raw[1].signum() * iy;
        let cz = raw[2].signum() * iz;
        // Blend cleanly between inner core box and spherical corner offset
        let px = (raw[0] * hx).clamp(-ix, ix) + d[0] * b;
        let py = (raw[1] * hy).clamp(-iy, iy) + d[1] * b;
        let pz = (raw[2] * hz).clamp(-iz, iz) + d[2] * b;
        let _ = (cx, cy, cz);
        [px, py, pz]
    };

    for face in 0..6 {
        let base = mesh.positions.len() as u32;
        for j in 0..=n {
            let vf = j as f32 / n as f32;
            let v = vf * 2.0 - 1.0;
            for i in 0..=n {
                let uf = i as f32 / n as f32;
                let u = uf * 2.0 - 1.0;
                let p = project(u, v, face);
                mesh.push_vert(p, [uf, vf]);
            }
        }
        let stride = (n + 1) as u32;
        for j in 0..n as u32 {
            for i in 0..n as u32 {
                let a = base + j * stride + i;
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                mesh.push_quad(a, b, c, d);
            }
        }
    }
    mesh
}

fn superellipse_point(theta: f32, rx: f32, ry: f32, sq: f32) -> (f32, f32) {
    let p = (2.0 / sq.clamp(0.5, 8.0)).clamp(0.25, 4.0);
    let (s, c) = theta.sin_cos();
    let x = c.signum() * c.abs().powf(p) * rx;
    let y = s.signum() * s.abs().powf(p) * ry;
    (x, y)
}

fn build_loft(
    stations: &[LoftStation],
    segments: usize,
    cap_bottom: bool,
    cap_top: bool,
    flute_count: usize,
    flute_amp: f32,
) -> RawMesh {
    let seg = segments.max(6);
    let mut mesh = RawMesh::new();
    let n_st = stations.len();
    let z_min = stations.first().map(|s| s.z).unwrap_or(0.0);
    let z_max = stations.last().map(|s| s.z).unwrap_or(1.0);
    let z_span = (z_max - z_min).abs().max(1e-5);

    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_st);
    for (si, st) in stations.iter().enumerate() {
        let v_uv = (st.z - z_min) / z_span;
        // Fade fluting at top/bottom caps so ends close cleanly
        let end_taper = if n_st > 2 && (si == 0 || si + 1 == n_st) { 0.0 } else { 1.0 };
        let mut ring = Vec::with_capacity(seg + 1);
        for i in 0..=seg {
            let u_uv = i as f32 / seg as f32;
            let theta = u_uv * 2.0 * PI;
            let flute = if flute_count > 0 && flute_amp != 0.0 {
                1.0 + flute_amp * end_taper * (theta * flute_count as f32).cos()
            } else {
                1.0
            };
            let (px, py) = superellipse_point(theta, st.rx * flute, st.ry * flute, st.squareness);
            ring.push(mesh.push_vert([px + st.ox, py + st.oy, st.z], [u_uv, v_uv]));
        }
        rings.push(ring);
    }

    let ascending = z_max >= z_min;
    for si in 0..(n_st - 1) {
        for i in 0..seg {
            let a = rings[si][i];
            let b = rings[si][i + 1];
            let c = rings[si + 1][i + 1];
            let d = rings[si + 1][i];
            if ascending {
                mesh.push_quad(a, b, c, d);
            } else {
                mesh.push_quad(a, d, c, b);
            }
        }
    }

    if cap_bottom {
        let st = &stations[0];
        let center = mesh.push_vert([st.ox, st.oy, st.z], [0.5, 0.5]);
        for i in 0..seg {
            let a = rings[0][i];
            let b = rings[0][i + 1];
            if ascending {
                mesh.push_tri(center, b, a);
            } else {
                mesh.push_tri(center, a, b);
            }
        }
    }
    if cap_top {
        let st = &stations[n_st - 1];
        let center = mesh.push_vert([st.ox, st.oy, st.z], [0.5, 0.5]);
        for i in 0..seg {
            let a = rings[n_st - 1][i];
            let b = rings[n_st - 1][i + 1];
            if ascending {
                mesh.push_tri(center, a, b);
            } else {
                mesh.push_tri(center, b, a);
            }
        }
    }
    mesh.ensure_outward_winding_if_closed();
    mesh
}

fn build_lathe(profile: &[[f32; 2]], segments: usize, flute_count: usize, flute_amp: f32) -> RawMesh {
    let stations: Vec<LoftStation> = profile
        .iter()
        .map(|pt| LoftStation {
            z: pt[1],
            rx: pt[0].max(1e-4),
            ry: pt[0].max(1e-4),
            ox: 0.0,
            oy: 0.0,
            squareness: 2.0,
        })
        .collect();
    let cap_bot = profile.first().map(|p| p[0] > 1e-4).unwrap_or(false);
    let cap_top = profile.last().map(|p| p[0] > 1e-4).unwrap_or(false);
    build_loft(&stations, segments, cap_bot, cap_top, flute_count, flute_amp)
}

fn signed_area_2d(pts: &[[f32; 2]]) -> f32 {
    let mut area = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    area * 0.5
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let cross = |o: [f32; 2], u: [f32; 2], v: [f32; 2]| (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0]);
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    c1 >= -1e-7 && c2 >= -1e-7 && c3 >= -1e-7
}

/// Ear-clipping triangulation for arbitrary simple CCW 2D polygons.
fn triangulate_ccw(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0;
    while idx.len() > 3 && guard < n * n {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = idx[(i + m - 1) % m];
            let curr = idx[i];
            let next = idx[(i + 1) % m];
            let (a, b, c) = (pts[prev], pts[curr], pts[next]);
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= 1e-8 {
                continue;
            }
            let any_inside = idx.iter().any(|&k| {
                k != prev && k != curr && k != next && point_in_tri_2d(pts[k], a, b, c)
            });
            if !any_inside {
                tris.push([prev, curr, next]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    } else if tris.is_empty() && n >= 3 {
        for i in 1..(n - 1) {
            tris.push([0, i, i + 1]);
        }
    }
    tris
}

/// Extrude a 2D polygon along +Z_local (front face at +depth/2, back at -depth/2) with optional bevel.
fn build_extrude_poly(points: &[[f32; 2]], depth: f32, bevel: f32) -> RawMesh {
    let mut poly: Vec<[f32; 2]> = points.to_vec();
    if signed_area_2d(&poly) < 0.0 {
        poly.reverse();
    }
    let n = poly.len();
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in &poly {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
        cx += p[0];
        cy += p[1];
    }
    cx /= n as f32;
    cy /= n as f32;
    let sx = (max_x - min_x).max(1e-5);
    let sy = (max_y - min_y).max(1e-5);

    let hz = depth * 0.5;
    let b = bevel.min(hz * 0.45).min(sx.min(sy) * 0.2).max(0.0);
    let shrink = if b > 1e-6 {
        let avg_r = (sx + sy) * 0.25;
        ((avg_r - b) / avg_r.max(1e-5)).clamp(0.75, 0.995)
    } else {
        1.0
    };
    let inset: Vec<[f32; 2]> = poly
        .iter()
        .map(|p| [cx + (p[0] - cx) * shrink, cy + (p[1] - cy) * shrink])
        .collect();

    let mut mesh = RawMesh::new();
    let uv_of = |p: [f32; 2]| [(p[0] - min_x) / sx, (p[1] - min_y) / sy];

    // Build 4 rings if beveled: back_cap (-hz), back_rim (-hz+b), front_rim (hz-b), front_cap (hz)
    let ring_specs: Vec<(f32, &Vec<[f32; 2]>, f32)> = if b > 1e-6 {
        vec![
            (-hz, &inset, 0.0),
            (-hz + b, &poly, 0.15),
            (hz - b, &poly, 0.85),
            (hz, &inset, 1.0),
        ]
    } else {
        vec![(-hz, &poly, 0.0), (hz, &poly, 1.0)]
    };

    let mut side_rings: Vec<Vec<u32>> = Vec::with_capacity(ring_specs.len());
    for (z, pts, v_uv) in &ring_specs {
        let mut r = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let p = pts[i % n];
            r.push(mesh.push_vert([p[0], p[1], *z], [i as f32 / n as f32, *v_uv]));
        }
        side_rings.push(r);
    }
    for ri in 0..(side_rings.len() - 1) {
        for i in 0..n {
            let a = side_rings[ri][i];
            let b = side_rings[ri][i + 1];
            let c = side_rings[ri + 1][i + 1];
            let d = side_rings[ri + 1][i];
            mesh.push_quad(a, b, c, d);
        }
    }

    let tris = triangulate_ccw(&inset);
    // Front cap (+hz, normal +Z)
    let front_verts: Vec<u32> = inset
        .iter()
        .map(|&p| mesh.push_vert([p[0], p[1], hz], uv_of(p)))
        .collect();
    for [a, b, c] in &tris {
        mesh.push_tri(front_verts[*a], front_verts[*b], front_verts[*c]);
    }
    // Back cap (-hz, normal -Z)
    let back_verts: Vec<u32> = inset
        .iter()
        .map(|&p| mesh.push_vert([p[0], p[1], -hz], uv_of(p)))
        .collect();
    for [a, b, c] in &tris {
        mesh.push_tri(back_verts[*a], back_verts[*c], back_verts[*b]);
    }
    mesh
}

fn build_capsule(r: f32, len: f32, axis: &str, segments: usize, rings: usize) -> RawMesh {
    let seg = segments.max(8);
    let r_hemi = rings.max(3);
    let half = len * 0.5;
    let mut prof: Vec<[f32; 2]> = Vec::new();
    for i in 0..=r_hemi {
        let a = -PI * 0.5 + (i as f32 / r_hemi as f32) * (PI * 0.5);
        prof.push([(r * a.cos()).max(1e-4), -half + r * a.sin()]);
    }
    for i in 0..=r_hemi {
        let a = (i as f32 / r_hemi as f32) * (PI * 0.5);
        prof.push([(r * a.cos()).max(1e-4), half + r * a.sin()]);
    }
    let mut mesh = build_lathe(&prof, seg, 0, 0.0);
    match axis.to_ascii_lowercase().as_str() {
        "x" => {
            for p in &mut mesh.positions {
                *p = [p[2], p[1], -p[0]];
            }
        }
        "y" => {
            for p in &mut mesh.positions {
                *p = [p[0], p[2], -p[1]];
            }
        }
        _ => {}
    }
    mesh
}

fn build_sphere(r: f32, segments: usize, rings: usize) -> RawMesh {
    let seg = segments.max(8);
    let r_cnt = rings.max(6);
    let mut prof: Vec<[f32; 2]> = Vec::with_capacity(r_cnt + 1);
    for i in 0..=r_cnt {
        let a = -PI * 0.5 + (i as f32 / r_cnt as f32) * PI;
        prof.push([(r * a.cos()).max(1e-4), r * a.sin()]);
    }
    build_lathe(&prof, seg, 0, 0.0)
}

fn build_cone(r_bottom: f32, r_top: f32, h: f32, segments: usize) -> RawMesh {
    let prof = vec![[r_bottom.max(1e-4), -h * 0.5], [r_top.max(1e-4), h * 0.5]];
    build_lathe(&prof, segments.max(8), 0, 0.0)
}

fn build_torus(major_r: f32, minor_r: f32, segments: usize, tube_segs: usize) -> RawMesh {
    let seg = segments.max(10);
    let tseg = tube_segs.max(6);
    let mut mesh = RawMesh::new();
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(seg + 1);
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let phi = u * 2.0 * PI;
        let (sp, cp) = phi.sin_cos();
        let mut ring = Vec::with_capacity(tseg + 1);
        for j in 0..=tseg {
            let v = j as f32 / tseg as f32;
            let theta = v * 2.0 * PI;
            let (st, ct) = theta.sin_cos();
            let rad = major_r + minor_r * ct;
            ring.push(mesh.push_vert([rad * cp, rad * sp, minor_r * st], [u, v]));
        }
        rings.push(ring);
    }
    for i in 0..seg {
        for j in 0..tseg {
            let a = rings[i][j];
            let b = rings[i + 1][j];
            let c = rings[i + 1][j + 1];
            let d = rings[i][j + 1];
            mesh.push_quad(a, b, c, d);
        }
    }
    mesh
}

/// Volume-preserving Taubin smoothing constants (matching Sculta's low-pass filter).
const TAUBIN_LAMBDA: f32 = 0.2863;
const TAUBIN_MU: f32 = -0.3008;

#[inline]
fn quantize_pos(p: [f32; 3]) -> [i32; 3] {
    [
        (p[0] * 1e4).round() as i32,
        (p[1] * 1e4).round() as i32,
        (p[2] * 1e4).round() as i32,
    ]
}

/// Group coincident 3D vertices (e.g. UV seam duplicates) into canonical spatial vertices
/// so subdivision and Taubin smoothing stay 100% watertight with zero seam cracks.
fn weld_canonical_vertices(positions: &[[f32; 3]]) -> (Vec<usize>, Vec<[f32; 3]>) {
    let mut map: HashMap<[i32; 3], usize> = HashMap::with_capacity(positions.len());
    let mut v_to_c = Vec::with_capacity(positions.len());
    let mut c_pos = Vec::with_capacity(positions.len());
    for &p in positions {
        let q = quantize_pos(p);
        let cid = match map.get(&q) {
            Some(&id) => id,
            None => {
                let id = c_pos.len();
                map.insert(q, id);
                c_pos.push(p);
                id
            }
        };
        v_to_c.push(cid);
    }
    (v_to_c, c_pos)
}

struct CanonicalTopology {
    v_to_c: Vec<usize>,
    c_pos: Vec<[f32; 3]>,
    edge_adj: HashMap<(usize, usize), Vec<(usize, usize)>>,
    sharp_edges: HashMap<(usize, usize), bool>,
    all_nbrs: Vec<Vec<usize>>,
    crease_nbrs: Vec<Vec<usize>>,
}

fn build_canonical_topology(raw: &RawMesh, crease_deg: Option<f32>) -> CanonicalTopology {
    let (v_to_c, c_pos) = weld_canonical_vertices(&raw.positions);
    let n_canon = c_pos.len();
    let n_tris = raw.indices.len() / 3;
    let mut face_nrms = Vec::with_capacity(n_tris);
    let mut edge_adj: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::with_capacity(n_tris * 2);

    for (ti, tri) in raw.indices.chunks_exact(3).enumerate() {
        let (c0, c1, c2) = (
            v_to_c[tri[0] as usize],
            v_to_c[tri[1] as usize],
            v_to_c[tri[2] as usize],
        );
        let a = c_pos[c0];
        let b = c_pos[c1];
        let c = c_pos[c2];
        face_nrms.push(v3_norm(v3_cross(v3_sub(b, a), v3_sub(c, a))));
        for &(u, v, opp) in &[(c0, c1, c2), (c1, c2, c0), (c2, c0, c1)] {
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            edge_adj.entry(key).or_default().push((ti, opp));
        }
    }

    let cos_thresh = crease_deg.map(|d| d.clamp(1.0, 179.0).to_radians().cos());
    let mut sharp_edges: HashMap<(usize, usize), bool> = HashMap::with_capacity(edge_adj.len());
    let mut all_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_canon];
    let mut crease_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_canon];

    for (&(u, v), adj) in &edge_adj {
        let is_sharp = if adj.len() != 2 {
            true
        } else if let Some(ct) = cos_thresh {
            v3_dot(face_nrms[adj[0].0], face_nrms[adj[1].0]) < ct
        } else {
            false
        };
        sharp_edges.insert((u, v), is_sharp);
        if !all_nbrs[u].contains(&v) {
            all_nbrs[u].push(v);
        }
        if !all_nbrs[v].contains(&u) {
            all_nbrs[v].push(u);
        }
        if is_sharp {
            if !crease_nbrs[u].contains(&v) {
                crease_nbrs[u].push(v);
            }
            if !crease_nbrs[v].contains(&u) {
                crease_nbrs[v].push(u);
            }
        }
    }

    CanonicalTopology {
        v_to_c,
        c_pos,
        edge_adj,
        sharp_edges,
        all_nbrs,
        crease_nbrs,
    }
}

/// Crease-aware Loop triangle subdivision (Hoppe/DeRose crease & corner rules).
/// Sharp edges (>= crease_deg) and open boundaries stay crisp with zero shrinkage,
/// while smooth curved panels subdivide into glassy, high-density surfaces.
fn subdivide_loop_creased(raw: &mut RawMesh, levels: u8, crease_deg: Option<f32>) {
    for _ in 0..levels.min(2) {
        if raw.indices.len() < 3 {
            break;
        }
        let topo = build_canonical_topology(raw, crease_deg);
        let n_canon = topo.c_pos.len();

        // 1. Update original canonical vertices using Hoppe/DeRose rules.
        let mut updated_c = vec![[0.0f32; 3]; n_canon];
        for c in 0..n_canon {
            let p = topo.c_pos[c];
            let cn = &topo.crease_nbrs[c];
            updated_c[c] = if cn.len() >= 3 || cn.len() == 1 {
                // Pin sharp corners (3+ creases) and crease darts (1 crease).
                p
            } else if cn.len() == 2 {
                // Smooth crease curve: (6*P + n0 + n1) / 8.
                let sum = v3_add(topo.c_pos[cn[0]], topo.c_pos[cn[1]]);
                v3_add(v3_scale(p, 0.75), v3_scale(sum, 0.125))
            } else {
                let nb = &topo.all_nbrs[c];
                let k = nb.len();
                if k >= 3 {
                    let beta = if k == 3 {
                        3.0 / 16.0
                    } else {
                        3.0 / (8.0 * k as f32)
                    };
                    let mut sum = [0.0f32; 3];
                    for &ni in nb {
                        sum = v3_add(sum, topo.c_pos[ni]);
                    }
                    v3_add(v3_scale(p, 1.0 - (k as f32) * beta), v3_scale(sum, beta))
                } else {
                    p
                }
            };
        }

        // 2. Build next vertex buffer keeping seam UV splits while welding 3D positions.
        let mut next_pos: Vec<[f32; 3]> = Vec::with_capacity(raw.positions.len() * 4);
        let mut next_uv: Vec<[f32; 2]> = Vec::with_capacity(raw.uvs.len() * 4);
        for vi in 0..raw.positions.len() {
            next_pos.push(updated_c[topo.v_to_c[vi]]);
            next_uv.push(raw.uvs[vi]);
        }

        // Precompute canonical edge midpoint positions so UV-seam pairs stay identical.
        let mut canon_mid: HashMap<(usize, usize), [f32; 3]> = HashMap::with_capacity(topo.edge_adj.len());
        for (&(u, v), adj) in &topo.edge_adj {
            let is_sharp = *topo.sharp_edges.get(&(u, v)).unwrap_or(&true);
            let pu = topo.c_pos[u];
            let pv = topo.c_pos[v];
            let mp = if !is_sharp && adj.len() == 2 {
                let w0 = topo.c_pos[adj[0].1];
                let w1 = topo.c_pos[adj[1].1];
                v3_add(
                    v3_scale(v3_add(pu, pv), 0.375),
                    v3_scale(v3_add(w0, w1), 0.125),
                )
            } else {
                v3_scale(v3_add(pu, pv), 0.5)
            };
            canon_mid.insert((u, v), mp);
        }

        let mut raw_edge_mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(raw.indices.len());
        let mut next_idx: Vec<u32> = Vec::with_capacity(raw.indices.len() * 4);

        for tri in raw.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let mut get_mid = |a: u32, b: u32| -> u32 {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&id) = raw_edge_mid.get(&key) {
                    return id;
                }
                let ca = topo.v_to_c[a as usize];
                let cb = topo.v_to_c[b as usize];
                let pos = if ca == cb {
                    updated_c[ca]
                } else {
                    let ckey = if ca < cb { (ca, cb) } else { (cb, ca) };
                    canon_mid
                        .get(&ckey)
                        .copied()
                        .unwrap_or_else(|| v3_scale(v3_add(topo.c_pos[ca], topo.c_pos[cb]), 0.5))
                };
                let uva = raw.uvs[a as usize];
                let uvb = raw.uvs[b as usize];
                let uv = [0.5 * (uva[0] + uvb[0]), 0.5 * (uva[1] + uvb[1])];
                let id = next_pos.len() as u32;
                next_pos.push(pos);
                next_uv.push(uv);
                raw_edge_mid.insert(key, id);
                id
            };
            let m01 = get_mid(i0, i1);
            let m12 = get_mid(i1, i2);
            let m20 = get_mid(i2, i0);
            next_idx.extend_from_slice(&[
                i0, m01, m20,
                m01, i1, m12,
                m20, m12, i2,
                m01, m12, m20,
            ]);
        }

        raw.positions = next_pos;
        raw.uvs = next_uv;
        raw.indices = next_idx;
    }
}

/// Crease-preserving, volume-preserving Taubin smoothing (lambda=0.2863, mu=-0.3008).
/// Eliminates polygon faceting without shrinking thin geometry, while pinning sharp corners
/// and keeping 2-crease curves smooth along their edge chains.
fn taubin_smooth_creased(raw: &mut RawMesh, passes: u8, crease_deg: Option<f32>) {
    let iters = passes.min(8) as usize;
    if iters == 0 || raw.indices.len() < 3 {
        return;
    }
    let mut topo = build_canonical_topology(raw, crease_deg);
    let n_canon = topo.c_pos.len();
    let mut prev = vec![[0.0f32; 3]; n_canon];

    for _ in 0..iters {
        for &factor in &[TAUBIN_LAMBDA, TAUBIN_MU] {
            prev.copy_from_slice(&topo.c_pos);
            for c in 0..n_canon {
                let cn = &topo.crease_nbrs[c];
                if cn.len() >= 3 || cn.len() == 1 {
                    continue;
                }
                let nbrs: &[usize] = if cn.len() == 2 { cn } else { &topo.all_nbrs[c] };
                if nbrs.is_empty() {
                    continue;
                }
                let mut avg = [0.0f32; 3];
                for &ni in nbrs {
                    avg = v3_add(avg, prev[ni]);
                }
                avg = v3_scale(avg, 1.0 / (nbrs.len() as f32));
                topo.c_pos[c] = v3_add(prev[c], v3_scale(v3_sub(avg, prev[c]), factor));
            }
        }
    }

    for (vi, p) in raw.positions.iter_mut().enumerate() {
        *p = topo.c_pos[topo.v_to_c[vi]];
    }
}

/// Polish an arbitrary triangle mesh (e.g. marching-cubes neural mesh or procedural asset):
/// removes degenerate triangles, runs crease-preserving Taubin smoothing to suppress stair-step
/// jitter, applies bounded dihedral ridge unsharp sharpening, and recomputes seam-welded normals
/// (respecting optional `crease_deg`) plus MikkTSpace tangents while keeping vertex ordering intact
/// so existing `COLOR_0` / `TEXCOORD_0` accessors stay aligned.
pub fn polish_mesh_attributes(
    positions: &mut [[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    indices: &[u32],
    taubin_passes: u8,
    sharpen_strength: f32,
    crease_deg: Option<f32>,
) -> (Vec<u32>, Vec<[f32; 3]>, Option<Vec<[f32; 4]>>, usize) {
    let vcount = positions.len();
    let total_tris = indices.len() / 3;
    let mut valid_idx = Vec::with_capacity(indices.len());
    let mut degenerates_removed = 0usize;
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vcount || i1 >= vcount || i2 >= vcount || i0 == i1 || i1 == i2 || i2 == i0 {
            degenerates_removed += 1;
            continue;
        }
        let cross = v3_cross(
            v3_sub(positions[i1], positions[i0]),
            v3_sub(positions[i2], positions[i0]),
        );
        if v3_dot(cross, cross) < 1e-18 {
            degenerates_removed += 1;
            continue;
        }
        valid_idx.push(tri[0]);
        valid_idx.push(tri[1]);
        valid_idx.push(tri[2]);
    }
    if valid_idx.len() < 3 || vcount == 0 {
        let fallback_nrm = vec![[0.0, 1.0, 0.0]; vcount];
        let fallback_tan = uvs
            .filter(|u| u.len() == vcount)
            .map(|u| compute_tangents(positions, &fallback_nrm, u, &valid_idx));
        return (valid_idx, fallback_nrm, fallback_tan, degenerates_removed);
    }

    let dummy_uvs;
    let uv_slice: &[[f32; 2]] = match uvs.filter(|u| u.len() == vcount) {
        Some(u) => u,
        None => {
            dummy_uvs = vec![[0.0, 0.0]; vcount];
            &dummy_uvs
        }
    };

    let mut raw = RawMesh {
        positions: positions.to_vec(),
        uvs: uv_slice.to_vec(),
        indices: valid_idx.clone(),
    };
    if taubin_passes > 0 {
        // Run manifold-interior Taubin relaxation first (`crease_deg = None`) so voxel /
        // marching-cubes stair-step facets are never misclassified as hard creases and pinned.
        // Open boundaries (`adj.len() != 2`) remain pinned automatically.
        taubin_smooth_creased(&mut raw, taubin_passes, None);
    }

    let alpha = if sharpen_strength.is_finite() {
        sharpen_strength.clamp(0.0, 0.55)
    } else {
        0.0
    };
    if alpha > 1e-4 {
        let mut topo = build_canonical_topology(&raw, crease_deg);
        let n_canon = topo.c_pos.len();
        let mut c_nrm_acc = vec![[0.0f32; 3]; n_canon];
        for tri in raw.indices.chunks_exact(3) {
            let (c0, c1, c2) = (
                topo.v_to_c[tri[0] as usize],
                topo.v_to_c[tri[1] as usize],
                topo.v_to_c[tri[2] as usize],
            );
            let fnrm = v3_cross(
                v3_sub(topo.c_pos[c1], topo.c_pos[c0]),
                v3_sub(topo.c_pos[c2], topo.c_pos[c0]),
            );
            c_nrm_acc[c0] = v3_add(c_nrm_acc[c0], fnrm);
            c_nrm_acc[c1] = v3_add(c_nrm_acc[c1], fnrm);
            c_nrm_acc[c2] = v3_add(c_nrm_acc[c2], fnrm);
        }
        let c_nrm: Vec<[f32; 3]> = c_nrm_acc.into_iter().map(v3_norm).collect();
        let prev = topo.c_pos.clone();
        for c in 0..n_canon {
            let cn = &topo.crease_nbrs[c];
            if cn.len() == 1 || cn.len() >= 3 {
                continue;
            }
            let nbrs: &[usize] = if cn.len() == 2 { cn } else { &topo.all_nbrs[c] };
            if nbrs.is_empty() {
                continue;
            }
            let mut avg = [0.0f32; 3];
            let mut edge_sum = 0.0f32;
            let mut min_dot = 1.0f32;
            let nc = c_nrm[c];
            for &ni in nbrs {
                avg = v3_add(avg, prev[ni]);
                edge_sum += v3_len(v3_sub(prev[ni], prev[c]));
                let d = v3_dot(nc, c_nrm[ni]);
                if d < min_dot {
                    min_dot = d;
                }
            }
            avg = v3_scale(avg, 1.0 / (nbrs.len() as f32));
            let mean_edge = edge_sum / (nbrs.len() as f32);
            // Only boost gentle-to-moderate ridges (1 - dot in [0.03 .. 0.65], ~14 deg .. 70 deg)
            let curv = 1.0 - min_dot.clamp(-1.0, 1.0);
            let mask = if curv < 0.03 || curv > 0.72 {
                0.0
            } else {
                let ramp_in = ((curv - 0.03) / 0.12).clamp(0.0, 1.0);
                let ramp_out = ((0.72 - curv) / 0.22).clamp(0.0, 1.0);
                ramp_in * ramp_out
            };
            if mask <= 1e-4 {
                continue;
            }
            let delta = v3_scale(v3_sub(prev[c], avg), alpha * mask);
            let dlen = v3_len(delta);
            let cap = 0.25 * mean_edge;
            let clamped = if dlen > cap && dlen > 1e-8 {
                v3_scale(delta, cap / dlen)
            } else {
                delta
            };
            topo.c_pos[c] = v3_add(prev[c], clamped);
        }
        for (vi, p) in raw.positions.iter_mut().enumerate() {
            *p = topo.c_pos[topo.v_to_c[vi]];
        }
    }

    positions.copy_from_slice(&raw.positions);

    // Recompute seam-welded normals respecting optional crease threshold without changing vertex order.
    let n_tris = valid_idx.len() / 3;
    let mut face_raw = Vec::with_capacity(n_tris);
    let mut face_nrm = Vec::with_capacity(n_tris);
    let mut vert_own_acc = vec![[0.0f32; 3]; vcount];
    let mut pos_faces: HashMap<[i32; 3], Vec<usize>> = HashMap::with_capacity(vcount);
    for (ti, tri) in valid_idx.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let area_nrm = v3_cross(
            v3_sub(positions[i1], positions[i0]),
            v3_sub(positions[i2], positions[i0]),
        );
        let unit_nrm = v3_norm(area_nrm);
        face_raw.push(area_nrm);
        face_nrm.push(unit_nrm);
        for &vi in &[i0, i1, i2] {
            vert_own_acc[vi] = v3_add(vert_own_acc[vi], area_nrm);
            pos_faces.entry(quantize_pos(positions[vi])).or_default().push(ti);
        }
    }

    let cos_thresh = crease_deg.map(|d| d.clamp(1.0, 179.0).to_radians().cos());
    let mut normals = Vec::with_capacity(vcount);
    for vi in 0..vcount {
        let own = vert_own_acc[vi];
        let own_dir = v3_norm(own);
        let q = quantize_pos(positions[vi]);
        let mut acc = [0.0f32; 3];
        if let Some(nbrs) = pos_faces.get(&q) {
            for &nti in nbrs {
                if let Some(ct) = cos_thresh {
                    if v3_dot(own_dir, face_nrm[nti]) < ct {
                        continue;
                    }
                }
                acc = v3_add(acc, face_raw[nti]);
            }
        }
        let nrm = if v3_len(acc) > 1e-8 {
            v3_norm(acc)
        } else if v3_len(own) > 1e-8 {
            own_dir
        } else {
            [0.0, 1.0, 0.0]
        };
        normals.push(nrm);
    }

    let tangents = uvs
        .filter(|u| u.len() == vcount)
        .map(|u| compute_tangents(positions, &normals, u, &valid_idx));
    let _ = total_tris;
    (valid_idx, normals, tangents, degenerates_removed)
}

/// Compute smooth or crease-angle-split normals and Mikktspace-style per-vertex tangents.
fn finalize_mesh(name: String, material: String, raw: RawMesh, crease_deg: Option<f32>) -> MeshData {
    let n_tris = raw.indices.len() / 3;
    let mut face_raw = Vec::with_capacity(n_tris);
    let mut face_normals = Vec::with_capacity(n_tris);
    for tri in raw.indices.chunks_exact(3) {
        let a = raw.positions[tri[0] as usize];
        let b = raw.positions[tri[1] as usize];
        let c = raw.positions[tri[2] as usize];
        let area_nrm = v3_cross(v3_sub(b, a), v3_sub(c, a));
        face_raw.push(area_nrm);
        face_normals.push(v3_norm(area_nrm));
    }

    let (positions, normals, uvs, indices) = if let Some(cdeg) = crease_deg {
        let cos_thresh = cdeg.clamp(1.0, 179.0).to_radians().cos();
        // Group face corners by quantized position to detect sharp creases across seam vertices too
        let mut pos_faces: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
        for (ti, tri) in raw.indices.chunks_exact(3).enumerate() {
            for &vi in tri {
                let q = quantize_pos(raw.positions[vi as usize]);
                pos_faces.entry(q).or_default().push(ti);
            }
        }
        let mut out_pos = Vec::with_capacity(raw.indices.len());
        let mut out_nrm = Vec::with_capacity(raw.indices.len());
        let mut out_uv = Vec::with_capacity(raw.indices.len());
        let mut out_idx = Vec::with_capacity(raw.indices.len());
        for (ti, tri) in raw.indices.chunks_exact(3).enumerate() {
            let fnrm = face_normals[ti];
            for &vi in tri {
                let p = raw.positions[vi as usize];
                let q = quantize_pos(p);
                let mut acc = [0.0f32; 3];
                if let Some(nbrs) = pos_faces.get(&q) {
                    for &nti in nbrs {
                        let nn = face_normals[nti];
                        if v3_dot(fnrm, nn) >= cos_thresh {
                            acc = v3_add(acc, face_raw[nti]);
                        }
                    }
                }
                let nrm = if v3_len(acc) > 1e-8 { v3_norm(acc) } else { fnrm };
                let id = out_pos.len() as u32;
                out_pos.push(p);
                out_nrm.push(nrm);
                out_uv.push(raw.uvs[vi as usize]);
                out_idx.push(id);
            }
        }
        (out_pos, out_nrm, out_uv, out_idx)
    } else {
        // Weld area-weighted smooth normals across UV-seam duplicate vertices so curved surfaces
        // render seamlessly with zero vertical seam shading lines.
        let (v_to_c, c_pos) = weld_canonical_vertices(&raw.positions);
        let mut c_acc = vec![[0.0f32; 3]; c_pos.len()];
        for (ti, tri) in raw.indices.chunks_exact(3).enumerate() {
            let fnrm = face_raw[ti];
            for &vi in tri {
                let cid = v_to_c[vi as usize];
                c_acc[cid] = v3_add(c_acc[cid], fnrm);
            }
        }
        let c_nrms: Vec<[f32; 3]> = c_acc.into_iter().map(v3_norm).collect();
        let nrms: Vec<[f32; 3]> = v_to_c.iter().map(|&cid| c_nrms[cid]).collect();
        (raw.positions, nrms, raw.uvs, raw.indices)
    };

    let tangents = compute_tangents(&positions, &normals, &uvs, &indices);
    MeshData {
        name,
        material,
        positions,
        normals,
        uvs,
        tangents,
        indices,
    }
}

pub fn compute_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let n = positions.len();
    let mut tan1 = vec![[0.0f32; 3]; n];
    let mut tan2 = vec![[0.0f32; 3]; n];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let e1 = v3_sub(positions[i1], positions[i0]);
        let e2 = v3_sub(positions[i2], positions[i0]);
        let du1 = uvs[i1][0] - uvs[i0][0];
        let dv1 = uvs[i1][1] - uvs[i0][1];
        let du2 = uvs[i2][0] - uvs[i0][0];
        let dv2 = uvs[i2][1] - uvs[i0][1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-8 {
            continue;
        }
        let inv = 1.0 / det;
        let sdir = v3_scale(v3_sub(v3_scale(e1, dv2), v3_scale(e2, dv1)), inv);
        let tdir = v3_scale(v3_sub(v3_scale(e2, du1), v3_scale(e1, du2)), inv);
        for &i in &[i0, i1, i2] {
            tan1[i] = v3_add(tan1[i], sdir);
            tan2[i] = v3_add(tan2[i], tdir);
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let nrm = normals[i];
        let t = tan1[i];
        // Gram-Schmidt orthogonalize
        let ortho = v3_sub(t, v3_scale(nrm, v3_dot(nrm, t)));
        let (tx, ty, tz) = if v3_len(ortho) > 1e-6 {
            let u = v3_norm(ortho);
            (u[0], u[1], u[2])
        } else {
            let fallback = if nrm[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
            let u = v3_norm(v3_cross(fallback, nrm));
            (u[0], u[1], u[2])
        };
        let sign = if v3_dot(v3_cross(nrm, [tx, ty, tz]), tan2[i]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        out.push([tx, ty, tz, sign]);
    }
    out
}


#[inline]
fn sdf_smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn sdf_capsule_dist(p: [f32; 3], a: [f32; 3], b: [f32; 3], r: f32) -> f32 {
    let pa = v3_sub(p, a);
    let ba = v3_sub(b, a);
    let denom = v3_dot(ba, ba).max(1e-12);
    let h = (v3_dot(pa, ba) / denom).clamp(0.0, 1.0);
    let d = v3_sub(pa, v3_scale(ba, h));
    v3_dot(d, d).sqrt() - r
}

#[inline]
fn sdf_box_dist(p: [f32; 3], at: [f32; 3], size: [f32; 3], bevel: f32) -> f32 {
    let b = bevel.min(size[0].min(size[1]).min(size[2]) * 0.45).max(0.0);
    let hx = (size[0] * 0.5 - b).max(1e-5);
    let hy = (size[1] * 0.5 - b).max(1e-5);
    let hz = (size[2] * 0.5 - b).max(1e-5);
    let qx = (p[0] - at[0]).abs() - hx;
    let qy = (p[1] - at[1]).abs() - hy;
    let qz = (p[2] - at[2]).abs() - hz;
    let out_d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt();
    let in_d = qx.max(qy.max(qz)).min(0.0);
    out_d + in_d - b
}

fn eval_sdf_ops(p: [f32; 3], ops: &[SdfOp], default_k: f32) -> f32 {
    let mut d = f32::INFINITY;
    let mut has_add = false;
    for op in ops {
        let (prim_d, subtract, k_opt) = match op {
            SdfOp::Sphere { at, r, subtract, smooth_k } => {
                let dv = v3_sub(p, *at);
                (v3_dot(dv, dv).sqrt() - *r, *subtract, *smooth_k)
            }
            SdfOp::Capsule { a, b, r, subtract, smooth_k } => {
                (sdf_capsule_dist(p, *a, *b, *r), *subtract, *smooth_k)
            }
            SdfOp::Box { at, size, bevel, subtract, smooth_k } => {
                (sdf_box_dist(p, *at, *size, *bevel), *subtract, *smooth_k)
            }
        };
        let k = k_opt.unwrap_or(default_k).max(0.0);
        if subtract {
            if has_add {
                d = -sdf_smin(-d, prim_d, k);
            }
        } else if !has_add {
            d = prim_d;
            has_add = true;
        } else {
            d = sdf_smin(d, prim_d, k);
        }
    }
    d
}

fn build_sdf_blend(ops: &[SdfOp], smooth_k: f32, resolution: usize) -> RawMesh {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for op in ops {
        match op {
            SdfOp::Sphere { at, r, subtract, .. } if !*subtract => {
                for k in 0..3 {
                    mn[k] = mn[k].min(at[k] - *r);
                    mx[k] = mx[k].max(at[k] + *r);
                }
            }
            SdfOp::Capsule { a, b, r, subtract, .. } if !*subtract => {
                for k in 0..3 {
                    mn[k] = mn[k].min(a[k].min(b[k]) - *r);
                    mx[k] = mx[k].max(a[k].max(b[k]) + *r);
                }
            }
            SdfOp::Box { at, size, subtract, .. } if !*subtract => {
                for k in 0..3 {
                    mn[k] = mn[k].min(at[k] - size[k] * 0.5);
                    mx[k] = mx[k].max(at[k] + size[k] * 0.5);
                }
            }
            _ => {}
        }
    }
    let res = resolution.clamp(10, 64);
    let span = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]).max(0.05);
    let pad = (smooth_k * 0.75 + span * 0.14).max(0.02);
    for k in 0..3 {
        mn[k] -= pad;
        mx[k] += pad;
    }
    let ext = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
    let voxel = ext[0].max(ext[1]).max(ext[2]) / (res as f32);
    let nx = ((ext[0] / voxel).ceil() as usize).clamp(8, 64);
    let ny = ((ext[1] / voxel).ceil() as usize).clamp(8, 64);
    let nz = ((ext[2] / voxel).ceil() as usize).clamp(8, 64);
    let dx = ext[0] / (nx as f32);
    let dy = ext[1] / (ny as f32);
    let dz = ext[2] / (nz as f32);

    let sx = nx + 1;
    let sy = ny + 1;
    let sz = nz + 1;
    let gidx = |x: usize, y: usize, z: usize| -> usize { (x * sy + y) * sz + z };
    let mut vals = vec![0.0f32; sx * sy * sz];
    for ix in 0..sx {
        let px = mn[0] + (ix as f32) * dx;
        for iy in 0..sy {
            let py = mn[1] + (iy as f32) * dy;
            for iz in 0..sz {
                let pz = mn[2] + (iz as f32) * dz;
                let border = ix == 0 || ix == nx || iy == 0 || iy == ny || iz == 0 || iz == nz;
                let v = eval_sdf_ops([px, py, pz], ops, smooth_k);
                vals[gidx(ix, iy, iz)] = if border { v.max(voxel * 0.25) } else { v };
            }
        }
    }

    let cidx = |x: usize, y: usize, z: usize| -> usize { (x * ny + y) * nz + z };
    let mut cell_vert = vec![u32::MAX; nx * ny * nz];
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let edges: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    let corners: [(usize, usize, usize); 8] = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    ];

    let eps = voxel * 0.25;
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let mut cv = [0.0f32; 8];
                let mut neg = 0u8;
                for (ci, &(ox, oy, oz)) in corners.iter().enumerate() {
                    let v = vals[gidx(ix + ox, iy + oy, iz + oz)];
                    cv[ci] = v;
                    if v < 0.0 {
                        neg += 1;
                    }
                }
                if neg == 0 || neg == 8 {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for &(a, b) in &edges {
                    let va = cv[a];
                    let vb = cv[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = corners[a];
                        let cb = corners[b];
                        sum[0] += ((ix + ca.0) as f32 * (1.0 - t) + (ix + cb.0) as f32 * t) * dx + mn[0];
                        sum[1] += ((iy + ca.1) as f32 * (1.0 - t) + (iy + cb.1) as f32 * t) * dy + mn[1];
                        sum[2] += ((iz + ca.2) as f32 * (1.0 - t) + (iz + cb.2) as f32 * t) * dz + mn[2];
                        cnt += 1.0;
                    }
                }
                let mut p = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
                // Project toward iso-surface along gradient
                let f0 = eval_sdf_ops(p, ops, smooth_k);
                let gx = eval_sdf_ops([p[0] + eps, p[1], p[2]], ops, smooth_k) - eval_sdf_ops([p[0] - eps, p[1], p[2]], ops, smooth_k);
                let gy = eval_sdf_ops([p[0], p[1] + eps, p[2]], ops, smooth_k) - eval_sdf_ops([p[0], p[1] - eps, p[2]], ops, smooth_k);
                let gz = eval_sdf_ops([p[0], p[1], p[2] + eps], ops, smooth_k) - eval_sdf_ops([p[0], p[1], p[2] - eps], ops, smooth_k);
                let glen = (gx * gx + gy * gy + gz * gz).sqrt();
                let (nx_u, ny_u, nz_u) = if glen > 1e-6 {
                    let s = f0.clamp(-voxel * 0.45, voxel * 0.45) / glen;
                    p[0] -= gx * s;
                    p[1] -= gy * s;
                    p[2] -= gz * s;
                    (gx / glen, gy / glen, gz / glen)
                } else {
                    (0.0, 0.0, 1.0)
                };
                // Continuous triplanar UV matching dominant axis
                let uv = if nx_u.abs() >= ny_u.abs() && nx_u.abs() >= nz_u.abs() {
                    [p[1] * 2.0, p[2] * 2.0]
                } else if ny_u.abs() >= nx_u.abs() && ny_u.abs() >= nz_u.abs() {
                    [p[0] * 2.0, p[2] * 2.0]
                } else {
                    [p[0] * 2.0, p[1] * 2.0]
                };
                cell_vert[cidx(ix, iy, iz)] = positions.len() as u32;
                positions.push(p);
                uvs.push(uv);
            }
        }
    }

    let mut indices: Vec<u32> = Vec::new();
    let mut emit_quad = |c0: u32, c1: u32, c2: u32, c3: u32, flip: bool| {
        if c0 == u32::MAX || c1 == u32::MAX || c2 == u32::MAX || c3 == u32::MAX {
            return;
        }
        if !flip {
            indices.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
        } else {
            indices.extend_from_slice(&[c0, c2, c1, c0, c3, c2]);
        }
    };

    for ix in 0..nx {
        for iy in 1..ny {
            for iz in 1..nz {
                let s0 = vals[gidx(ix, iy, iz)] < 0.0;
                let s1 = vals[gidx(ix + 1, iy, iz)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        cell_vert[cidx(ix, iy - 1, iz - 1)],
                        cell_vert[cidx(ix, iy, iz - 1)],
                        cell_vert[cidx(ix, iy, iz)],
                        cell_vert[cidx(ix, iy - 1, iz)],
                        !s0,
                    );
                }
            }
        }
    }
    for ix in 1..nx {
        for iy in 0..ny {
            for iz in 1..nz {
                let s0 = vals[gidx(ix, iy, iz)] < 0.0;
                let s1 = vals[gidx(ix, iy + 1, iz)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        cell_vert[cidx(ix - 1, iy, iz - 1)],
                        cell_vert[cidx(ix - 1, iy, iz)],
                        cell_vert[cidx(ix, iy, iz)],
                        cell_vert[cidx(ix, iy, iz - 1)],
                        !s0,
                    );
                }
            }
        }
    }
    for ix in 1..nx {
        for iy in 1..ny {
            for iz in 0..nz {
                let s0 = vals[gidx(ix, iy, iz)] < 0.0;
                let s1 = vals[gidx(ix, iy, iz + 1)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        cell_vert[cidx(ix - 1, iy - 1, iz)],
                        cell_vert[cidx(ix, iy - 1, iz)],
                        cell_vert[cidx(ix, iy, iz)],
                        cell_vert[cidx(ix - 1, iy, iz)],
                        !s0,
                    );
                }
            }
        }
    }

    RawMesh { positions, uvs, indices }
}


#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn rand01(state: &mut u32) -> f32 {
    *state = hash_u32(state.wrapping_add(0x9e37_79b9));
    ((*state >> 8) as f32) / 16_777_216.0
}

fn perp_basis(tan: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let t = v3_norm(tan);
    let helper = if t[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u = v3_norm(v3_cross(helper, t));
    let v = v3_norm(v3_cross(t, u));
    (u, v)
}

fn catmull_rom_v4(p0: [f32; 4], p1: [f32; 4], p2: [f32; 4], p3: [f32; 4], t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        out[k] = 0.5
            * ((2.0 * p1[k])
                + (-p0[k] + p2[k]) * t
                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3);
    }
    out[3] = out[3].max(0.0025);
    out
}

fn subdivide_branch_spline(pts: &[[f32; 4]], sub_steps: usize, seed: u32, gnarl_amp: f32) -> Vec<[f32; 4]> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let steps = sub_steps.max(2);
    let mut out = Vec::with_capacity((pts.len() - 1) * steps + 1);
    let n = pts.len();
    for i in 0..(n - 1) {
        let p0 = if i == 0 {
            [
                2.0 * pts[0][0] - pts[1][0],
                2.0 * pts[0][1] - pts[1][1],
                2.0 * pts[0][2] - pts[1][2],
                (2.0 * pts[0][3] - pts[1][3]).max(pts[0][3]),
            ]
        } else {
            pts[i - 1]
        };
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = if i + 2 >= n {
            [
                2.0 * pts[n - 1][0] - pts[n - 2][0],
                2.0 * pts[n - 1][1] - pts[n - 2][1],
                2.0 * pts[n - 1][2] - pts[n - 2][2],
                (2.0 * pts[n - 1][3] - pts[n - 2][3]).max(0.0025),
            ]
        } else {
            pts[i + 2]
        };
        let limit = if i + 2 == n { steps + 1 } else { steps };
        for s in 0..limit {
            let lt = s as f32 / steps as f32;
            let mut sp = catmull_rom_v4(p0, p1, p2, p3, lt);
            if gnarl_amp > 0.0 && !(i == 0 && s == 0) && !(i + 2 == n && s == steps) {
                let mut st = seed ^ ((i as u32).wrapping_mul(131)) ^ ((s as u32).wrapping_mul(977));
                let gx = (rand01(&mut st) - 0.5) * 2.0 * gnarl_amp * sp[3];
                let gy = (rand01(&mut st) - 0.5) * 2.0 * gnarl_amp * sp[3];
                sp[0] += gx;
                sp[1] += gy;
            }
            out.push(sp);
        }
    }
    out
}

fn append_swept_branch(
    mesh: &mut RawMesh,
    ctrl_pts: &[[f32; 4]],
    segs: usize,
    flute_count: usize,
    flute_amp: f32,
    seed: u32,
    is_root_base: bool,
) -> (Vec<[f32; 4]>, Vec<[f32; 3]>) {
    let spine = subdivide_branch_spline(ctrl_pts, 4, seed, if is_root_base { 0.14 } else { 0.10 });
    let n_st = spine.len();
    if n_st < 2 {
        return (spine, vec![[0.0, 0.0, 1.0]]);
    }
    let seg = segs.clamp(6, 40);

    let mut tangents: Vec<[f32; 3]> = Vec::with_capacity(n_st);
    for si in 0..n_st {
        let a = if si == 0 { spine[0] } else { spine[si - 1] };
        let b = if si + 1 == n_st { spine[n_st - 1] } else { spine[si + 1] };
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let mut tvec = v3_norm(d);
        if is_root_base && si == 0 && tvec[2] > 0.4 {
            tvec = [0.0, 0.0, 1.0];
        }
        tangents.push(tvec);
    }

    let (mut cur_u, mut cur_v) = perp_basis(tangents[0]);
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_st);

    for si in 0..n_st {
        let tan = tangents[si];
        if si > 0 {
            let proj = v3_sub(cur_u, v3_scale(tan, v3_dot(cur_u, tan)));
            if v3_len(proj) > 1e-4 {
                cur_u = v3_norm(proj);
                cur_v = v3_norm(v3_cross(tan, cur_u));
            } else {
                let (nu, nv) = perp_basis(tan);
                cur_u = nu;
                cur_v = nv;
            }
        }
        let t = si as f32 / (n_st - 1) as f32;
        let flare = if is_root_base { (1.0 - t).powf(2.2) } else { (1.0 - t) * 0.35 };
        let rad = spine[si][3].max(0.0025);
        let center = [spine[si][0], spine[si][1], spine[si][2]];
        let mut ring = Vec::with_capacity(seg + 1);
        for i in 0..=seg {
            let u_uv = i as f32 / seg as f32;
            let theta = u_uv * 2.0 * PI;
            let flute = if flute_count > 0 && flute_amp != 0.0 {
                1.0 + flute_amp * flare * (theta * flute_count as f32 + t * 1.4).cos()
            } else {
                1.0 + 0.05 * (theta * 3.0 + t * 4.2 + (seed as f32) * 0.1).sin() * (t * PI).sin()
            };
            let rr = rad * flute.max(0.35);
            let (s, c) = theta.sin_cos();
            let offset = v3_add(v3_scale(cur_u, c * rr), v3_scale(cur_v, s * rr));
            let pos = v3_add(center, offset);
            ring.push(mesh.push_vert(pos, [u_uv * 2.0, t * 4.0]));
        }
        rings.push(ring);
    }

    for si in 0..(n_st - 1) {
        for i in 0..seg {
            let a = rings[si][i];
            let b = rings[si][i + 1];
            let c = rings[si + 1][i + 1];
            let d = rings[si + 1][i];
            mesh.push_quad(a, b, c, d);
        }
    }

    let c0 = [spine[0][0], spine[0][1], spine[0][2]];
    let cap0 = mesh.push_vert(c0, [0.5, 0.0]);
    for i in 0..seg {
        mesh.push_tri(cap0, rings[0][i + 1], rings[0][i]);
    }
    let cn = [spine[n_st - 1][0], spine[n_st - 1][1], spine[n_st - 1][2]];
    let cap_n = mesh.push_vert(v3_add(cn, v3_scale(tangents[n_st - 1], spine[n_st - 1][3] * 0.25)), [0.5, 1.0]);
    for i in 0..seg {
        mesh.push_tri(cap_n, rings[n_st - 1][i], rings[n_st - 1][i + 1]);
    }

    (spine, tangents)
}

fn emit_branch_recursive(
    mesh: &mut RawMesh,
    ctrl_pts: &[[f32; 4]],
    segs: usize,
    flute_count: usize,
    flute_amp: f32,
    depth: u8,
    max_depth: u8,
    fork_count: usize,
    seed: u32,
) {
    let (spine, tangents) = append_swept_branch(
        mesh,
        ctrl_pts,
        segs,
        if depth == 0 { flute_count } else { 0 },
        if depth == 0 { flute_amp } else { 0.0 },
        seed,
        depth == 0,
    );
    if depth >= max_depth || spine.len() < 3 || fork_count == 0 {
        return;
    }

    let mut total_len = 0.0f32;
    for si in 1..spine.len() {
        let d = [
            spine[si][0] - spine[si - 1][0],
            spine[si][1] - spine[si - 1][1],
            spine[si][2] - spine[si - 1][2],
        ];
        total_len += v3_len(d);
    }
    if total_len < 0.08 {
        return;
    }

    let n_forks = if depth == 0 {
        fork_count.clamp(1, 8)
    } else {
        fork_count.clamp(1, 4).min(3)
    };
    let mut rng = seed.wrapping_add((depth as u32 + 1) * 7919);

    for fi in 0..n_forks {
        let frac = if n_forks == 1 {
            0.72
        } else {
            0.40 + 0.50 * (fi as f32 / (n_forks - 1) as f32)
        };
        let si = ((frac * (spine.len() - 1) as f32).round() as usize).clamp(1, spine.len() - 1);
        let p = spine[si];
        let p_tan = tangents[si];
        let (u, v) = perp_basis(p_tan);

        let az = (fi as f32) * 2.399_963 + (rand01(&mut rng) - 0.5) * 0.55 + (seed as f32) * 0.37;
        let lateral = v3_norm(v3_add(v3_scale(u, az.cos()), v3_scale(v, az.sin())));
        let tilt = 0.58 + 0.34 * rand01(&mut rng);
        let c_dir = v3_norm(v3_add(v3_scale(p_tan, 1.0 - 0.35 * tilt), v3_scale(lateral, tilt)));

        let r0 = (p[3] * (0.58 - 0.08 * (depth as f32))).max(0.008);
        let c_len = (total_len * (0.56 - 0.14 * frac) * (0.85 + 0.25 * rand01(&mut rng))).max(0.14);

        // Anchor root slightly inside parent spine so there is zero floating gap.
        let origin = v3_sub([p[0], p[1], p[2]], v3_scale(p_tan, p[3] * 0.15));
        let mid_lift = v3_norm(v3_add(c_dir, [0.0, 0.0, 0.28 + 0.18 * rand01(&mut rng)]));
        let tip_dir = v3_norm(v3_add(mid_lift, [0.0, 0.0, 0.35]));

        let p_mid = v3_add(origin, v3_scale(c_dir, c_len * 0.52));
        let p_tip = v3_add(p_mid, v3_scale(tip_dir, c_len * 0.52));

        let child_pts = [
            [origin[0], origin[1], origin[2], r0],
            [p_mid[0], p_mid[1], p_mid[2], (r0 * 0.58).max(0.006)],
            [p_tip[0], p_tip[1], p_tip[2], (r0 * 0.24).max(0.004)],
        ];
        emit_branch_recursive(
            mesh,
            &child_pts,
            (segs * 2 / 3).max(8),
            0,
            0.0,
            depth + 1,
            max_depth,
            fork_count,
            hash_u32(rng ^ ((fi as u32) * 4099)),
        );
    }
}

fn build_botanical_branch(
    points: &[[f32; 4]],
    segments: usize,
    flute_count: usize,
    flute_amp: f32,
    fork_depth: u8,
    fork_count: usize,
    seed: u32,
) -> RawMesh {
    let mut mesh = RawMesh::new();
    emit_branch_recursive(
        &mut mesh,
        points,
        segments.clamp(6, 40),
        flute_count,
        flute_amp,
        0,
        fork_depth.min(3),
        fork_count.min(8),
        seed,
    );
    if let Some(first) = points.first() {
        let min_ctrl_z = points.iter().map(|q| q[2]).fold(first[2], f32::min);
        for pos in &mut mesh.positions {
            if pos[2] < min_ctrl_z {
                pos[2] = min_ctrl_z;
            }
        }
    }
    mesh
}

fn emit_leaf_blade(
    mesh: &mut RawMesh,
    origin: [f32; 3],
    fwd: [f32; 3],
    side: [f32; 3],
    up: [f32; 3],
    len: f32,
    width: f32,
) {
    let pt = |u: f32, s: f32, lift: f32| -> [f32; 3] {
        [
            origin[0] + fwd[0] * u + side[0] * s + up[0] * lift,
            origin[1] + fwd[1] * u + side[1] * s + up[1] * lift,
            origin[2] + fwd[2] * u + side[2] * s + up[2] * lift,
        ]
    };
    let hw = width * 0.5;
    let v0 = mesh.push_vert(pt(0.0, 0.0, 0.0), [0.5, 0.0]);
    let v1 = mesh.push_vert(pt(0.32 * len, -0.92 * hw, 0.14 * hw), [0.06, 0.32]);
    let v2 = mesh.push_vert(pt(0.42 * len, 0.0, -0.08 * hw), [0.5, 0.42]);
    let v3 = mesh.push_vert(pt(0.32 * len, 0.92 * hw, 0.14 * hw), [0.94, 0.32]);
    let v4 = mesh.push_vert(pt(0.72 * len, -0.68 * hw, 0.04 * hw - 0.04 * len), [0.16, 0.72]);
    let v5 = mesh.push_vert(pt(0.72 * len, 0.68 * hw, 0.04 * hw - 0.04 * len), [0.84, 0.72]);
    let v6 = mesh.push_vert(pt(len, 0.0, -0.14 * len), [0.5, 1.0]);

    mesh.push_tri(v0, v1, v2);
    mesh.push_tri(v0, v2, v3);
    mesh.push_tri(v1, v4, v2);
    mesh.push_tri(v2, v5, v3);
    mesh.push_tri(v4, v6, v2);
    mesh.push_tri(v2, v6, v5);
}

fn build_leaf_spray(
    spread: [f32; 3],
    leaf_count: usize,
    leaf_len: f32,
    leaf_width: f32,
    leaf_style: &str,
    twig_branches: usize,
    seed: u32,
) -> RawMesh {
    let mut mesh = RawMesh::new();
    let mut rng = seed.wrapping_add(0x517c_c1b7);
    let rx = spread[0].max(0.05);
    let ry = spread[1].max(0.05);
    let rz = spread[2].max(0.04);

    let twig_root = [0.0, 0.0, -rz * 0.62];
    let n_twigs = twig_branches.min(16);
    let mut twig_tips: Vec<[f32; 3]> = Vec::with_capacity(n_twigs.max(1));

    for ti in 0..n_twigs {
        let ang = (ti as f32) * 2.399_963 + (rand01(&mut rng) - 0.5) * 0.4;
        let rad_f = 0.48 + 0.36 * rand01(&mut rng);
        let z_f = -0.10 + 0.62 * rand01(&mut rng);
        let tip = [ang.cos() * rx * rad_f, ang.sin() * ry * rad_f, rz * z_f];
        let mid = [
            0.48 * tip[0] + (rand01(&mut rng) - 0.5) * 0.06 * rx,
            0.48 * tip[1] + (rand01(&mut rng) - 0.5) * 0.06 * ry,
            0.5 * (twig_root[2] + tip[2]) + 0.08 * rz,
        ];
        let r_base = (0.016 * (rx + ry).min(1.8)).clamp(0.006, 0.022);
        let ctrl = [
            [twig_root[0], twig_root[1], twig_root[2], r_base],
            [mid[0], mid[1], mid[2], r_base * 0.62],
            [tip[0], tip[1], tip[2], r_base * 0.28],
        ];
        append_swept_branch(&mut mesh, &ctrl, 6, 0, 0.0, rng ^ ((ti as u32) * 193), false);
        twig_tips.push(tip);
    }
    if twig_tips.is_empty() {
        twig_tips.push([0.0, 0.0, 0.0]);
    }

    let style = leaf_style.trim().to_ascii_lowercase();
    let is_needle = style.contains("needle") || style.contains("pine") || style.contains("conifer") || style.contains("spruce");
    let w_mul = if is_needle {
        0.24
    } else if style.contains("lance") || style.contains("willow") {
        0.52
    } else if style.contains("blossom") || style.contains("flower") {
        1.32
    } else {
        1.0
    };

    let n_leaves = leaf_count.clamp(1, 1000);
    for li in 0..n_leaves {
        let anchor = twig_tips[li % twig_tips.len()];
        let u = rand01(&mut rng);
        let v = rand01(&mut rng);
        let theta = (li as f32) * 2.399_963 + (u - 0.5) * 0.6;
        let phi = (2.0 * v - 1.0).clamp(-0.82, 0.96).acos();
        let shell_r = 0.42 + 0.58 * rand01(&mut rng).sqrt();

        let dir_raw = [phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos()];
        let pos = [
            anchor[0] * 0.45 + dir_raw[0] * rx * shell_r * 0.85,
            anchor[1] * 0.45 + dir_raw[1] * ry * shell_r * 0.85,
            anchor[2] * 0.45 + dir_raw[2] * rz * shell_r * 0.85,
        ];

        let mut fwd = v3_norm([
            dir_raw[0] + (rand01(&mut rng) - 0.5) * 0.5,
            dir_raw[1] + (rand01(&mut rng) - 0.5) * 0.5,
            dir_raw[2] + 0.35 + (rand01(&mut rng) - 0.5) * 0.35,
        ]);
        let (u0, v0) = perp_basis(fwd);
        let roll = rand01(&mut rng) * 2.0 * PI;
        let side = v3_norm(v3_add(v3_scale(u0, roll.cos()), v3_scale(v0, roll.sin())));
        let up = v3_norm(v3_cross(fwd, side));
        // Slight outward gravity droop
        fwd = v3_norm(v3_sub(fwd, [0.0, 0.0, 0.14 * rand01(&mut rng)]));

        let sc = 0.78 + 0.46 * rand01(&mut rng);
        let l_len = (leaf_len * sc).max(0.015);
        let l_w = (leaf_width * w_mul * sc).max(0.005);

        if is_needle {
            for k in 0..3 {
                let k_ang = (k as f32) * (2.0 * PI / 3.0) + roll * 0.25;
                let k_fwd = v3_norm(v3_add(
                    v3_scale(fwd, 0.86),
                    v3_add(v3_scale(side, k_ang.cos() * 0.45), v3_scale(up, k_ang.sin() * 0.45)),
                ));
                let k_side = v3_norm(v3_cross(k_fwd, up));
                let k_up = v3_norm(v3_cross(k_fwd, k_side));
                emit_leaf_blade(&mut mesh, pos, k_fwd, k_side, k_up, l_len, l_w);
            }
        } else {
            emit_leaf_blade(&mut mesh, pos, fwd, side, up, l_len, l_w);
        }
    }

    mesh
}

fn build_part_raw(part: &PartSpec) -> RawMesh {
    match &part.shape {
        PrimitiveSpec::BeveledBox { size, bevel, segments } => build_beveled_box(*size, *bevel, *segments),
        PrimitiveSpec::Loft {
            stations,
            segments,
            cap_bottom,
            cap_top,
            flute_count,
            flute_amp,
        } => build_loft(stations, *segments, *cap_bottom, *cap_top, *flute_count, *flute_amp),
        PrimitiveSpec::Lathe {
            profile,
            segments,
            flute_count,
            flute_amp,
        } => build_lathe(profile, *segments, *flute_count, *flute_amp),
        PrimitiveSpec::ExtrudePoly { points, depth, bevel } => build_extrude_poly(points, *depth, *bevel),
        PrimitiveSpec::Capsule {
            r,
            len,
            axis,
            segments,
            rings,
        } => build_capsule(*r, *len, axis, *segments, *rings),
        PrimitiveSpec::Sphere { r, segments, rings } => build_sphere(*r, *segments, *rings),
        PrimitiveSpec::Cone {
            r_bottom,
            r_top,
            h,
            segments,
        } => build_cone(*r_bottom, *r_top, *h, *segments),
        PrimitiveSpec::Torus {
            major_r,
            minor_r,
            segments,
            tube_segments,
        } => build_torus(*major_r, *minor_r, *segments, *tube_segments),
        PrimitiveSpec::SdfBlend {
            ops,
            smooth_k,
            resolution,
        } => build_sdf_blend(ops, *smooth_k, *resolution),
        PrimitiveSpec::BotanicalBranch {
            points,
            segments,
            flute_count,
            flute_amp,
            fork_depth,
            fork_count,
            seed,
        } => build_botanical_branch(
            points,
            *segments,
            *flute_count,
            *flute_amp,
            *fork_depth,
            *fork_count,
            *seed,
        ),
        PrimitiveSpec::LeafSpray {
            spread,
            leaf_count,
            leaf_len,
            leaf_width,
            leaf_style,
            twig_branches,
            seed,
        } => build_leaf_spray(
            *spread,
            *leaf_count,
            *leaf_len,
            *leaf_width,
            leaf_style,
            *twig_branches,
            *seed,
        ),
    }
}

fn rot_pt_deg(p: [f32; 3], rot_deg: [f32; 3]) -> [f32; 3] {
    let (rx, ry, rz) = (
        rot_deg[0].to_radians(),
        rot_deg[1].to_radians(),
        rot_deg[2].to_radians(),
    );
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let (x1, y1, z1) = (p[0], p[1] * cx - p[2] * sx, p[1] * sx + p[2] * cx);
    let (x2, y2, z2) = (x1 * cy + z1 * sy, y1, -x1 * sy + z1 * cy);
    [x2 * cz - y2 * sz, x2 * sz + y2 * cz, z2]
}

pub fn sculpt_blueprint(bp: &Blueprint) -> Vec<MeshData> {
    let mut out = Vec::new();
    let gscale = bp.asset.scale;
    for part in &bp.parts {
        let rep_count = part.repeat.as_ref().map(|r| r.count.clamp(1, 64)).unwrap_or(1);
        for ri in 0..rep_count {
            let mut at = part.at;
            let mut rot = part.rot;
            let mut scale = part.scale;
            if let Some(rep) = &part.repeat {
                let rf = ri as f32;
                let step_rot = [rep.rot[0] * rf, rep.rot[1] * rf, rep.rot[2] * rf];
                for k in 0..3 {
                    scale[k] *= rep.scale_step[k].powf(rf);
                    rot[k] += step_rot[k];
                    at[k] += rep.offset[k] * rf;
                }
                if let Some(ax) = &rep.radial_axis {
                    let ang = 360.0 * rf / (rep_count as f32);
                    let rvec = match ax.trim().to_ascii_lowercase().as_str() {
                        "x" => [ang, 0.0, 0.0],
                        "y" => [0.0, ang, 0.0],
                        _ => [0.0, 0.0, ang],
                    };
                    at = rot_pt_deg(at, rvec);
                    rot = [rot[0] + rvec[0], rot[1] + rvec[1], rot[2] + rvec[2]];
                }
            }
            let inst_name = if part.repeat.is_some() {
                format!("{}_{}", part.name, ri)
            } else {
                part.name.clone()
            };
            let mut raw = build_part_raw(part);
            raw.transform(scale, rot, at, gscale);
            raw.ensure_outward_winding_if_closed();
            if !matches!(part.shape, PrimitiveSpec::LeafSpray { .. }) {
                if part.subdiv_levels > 0 {
                    subdivide_loop_creased(&mut raw, part.subdiv_levels, part.crease_deg);
                }
                if part.smooth_passes > 0 {
                    taubin_smooth_creased(&mut raw, part.smooth_passes, part.crease_deg);
                }
            }
            if part.mirror_y {
                let mut mirrored = RawMesh {
                    positions: raw.positions.clone(),
                    uvs: raw.uvs.clone(),
                    indices: raw.indices.clone(),
                };
                mirrored.mirror_y();
                out.push(finalize_mesh(
                    format!("{inst_name}_L"),
                    part.material.clone(),
                    raw,
                    part.crease_deg,
                ));
                out.push(finalize_mesh(
                    format!("{inst_name}_R"),
                    part.material.clone(),
                    mirrored,
                    part.crease_deg,
                ));
            } else {
                out.push(finalize_mesh(
                    inst_name,
                    part.material.clone(),
                    raw,
                    part.crease_deg,
                ));
            }
        }
    }
    out
}
