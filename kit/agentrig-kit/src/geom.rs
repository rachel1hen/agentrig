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
            if part.subdiv_levels > 0 {
                subdivide_loop_creased(&mut raw, part.subdiv_levels, part.crease_deg);
            }
            if part.smooth_passes > 0 {
                taubin_smooth_creased(&mut raw, part.smooth_passes, part.crease_deg);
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
