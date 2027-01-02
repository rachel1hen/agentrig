use crate::blueprint::{Blueprint, PrimitiveSpec};
use crate::glb::{load_glb, read_accessor_f32, read_accessor_u32, yup_to_zup, GlbDoc};
use crate::imgmetrics::{compare_foreground_png_files, ForegroundMetrics};
use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct CriticFinding {
    pub severity: String, // "major" | "minor"
    pub part: String,
    pub code: String,
    pub issue: String,
    pub fix_hint: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PartMetrics {
    pub name: String,
    pub vertices: usize,
    pub triangles: usize,
    pub min_zup: [f32; 3],
    pub max_zup: [f32; 3],
    pub has_uv: bool,
    pub has_tangent: bool,
    pub skinned: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CriticReport {
    pub file: String,
    pub ok: bool,
    pub score_0_100: u32,
    pub geometry_score_0_100: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_fidelity_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_metrics: Option<ForegroundMetrics>,
    pub major_count: usize,
    pub minor_count: usize,
    pub mesh_count: usize,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub material_count: usize,
    pub texture_count: usize,
    pub skinned_meshes: usize,
    pub bounds_zup_min: [f32; 3],
    pub bounds_zup_max: [f32; 3],
    pub ground_z: f32,
    pub findings: Vec<CriticFinding>,
    pub parts: Vec<PartMetrics>,
}

type Mat4 = [f32; 16]; // column-major glTF matrix

fn mat4_identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

fn mat4_from_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> Mat4 {
    let [qx, qy, qz, qw] = q;
    let x2 = qx + qx;
    let y2 = qy + qy;
    let z2 = qz + qz;
    let xx = qx * x2;
    let xy = qx * y2;
    let xz = qx * z2;
    let yy = qy * y2;
    let yz = qy * z2;
    let zz = qz * z2;
    let wx = qw * x2;
    let wy = qw * y2;
    let wz = qw * z2;

    [
        (1.0 - (yy + zz)) * s[0],
        (xy + wz) * s[0],
        (xz - wy) * s[0],
        0.0,
        (xy - wz) * s[1],
        (1.0 - (xx + zz)) * s[1],
        (yz + wx) * s[1],
        0.0,
        (xz + wy) * s[2],
        (yz - wx) * s[2],
        (1.0 - (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn mat4_transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn node_local_matrix(node: &Value) -> Mat4 {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            let mut m = [0.0f32; 16];
            for i in 0..16 {
                m[i] = arr[i].as_f64().unwrap_or(0.0) as f32;
            }
            return m;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [
            a[0].as_f64().unwrap_or(0.0) as f32,
            a[1].as_f64().unwrap_or(0.0) as f32,
            a[2].as_f64().unwrap_or(0.0) as f32,
        ])
        .unwrap_or([0.0, 0.0, 0.0]);
    let q = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| [
            a[0].as_f64().unwrap_or(0.0) as f32,
            a[1].as_f64().unwrap_or(0.0) as f32,
            a[2].as_f64().unwrap_or(0.0) as f32,
            a[3].as_f64().unwrap_or(1.0) as f32,
        ])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [
            a[0].as_f64().unwrap_or(1.0) as f32,
            a[1].as_f64().unwrap_or(1.0) as f32,
            a[2].as_f64().unwrap_or(1.0) as f32,
        ])
        .unwrap_or([1.0, 1.0, 1.0]);
    mat4_from_trs(t, q, s)
}

fn compute_world_matrices(doc: &Value) -> Vec<Mat4> {
    let nodes = match doc.get("nodes").and_then(|v| v.as_array()) {
        Some(n) => n,
        None => return Vec::new(),
    };
    let n = nodes.len();
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for (i, node) in nodes.iter().enumerate() {
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for c in children {
                if let Some(ci) = c.as_u64() {
                    let ci = ci as usize;
                    if ci < n {
                        parent[ci] = Some(i);
                    }
                }
            }
        }
    }
    let locals: Vec<Mat4> = nodes.iter().map(node_local_matrix).collect();
    let mut worlds: Vec<Option<Mat4>> = vec![None; n];

    fn resolve(
        i: usize,
        parent: &[Option<usize>],
        locals: &[Mat4],
        worlds: &mut [Option<Mat4>],
        depth: usize,
    ) -> Mat4 {
        if let Some(w) = worlds[i] {
            return w;
        }
        if depth > 64 {
            return locals[i];
        }
        let w = match parent[i] {
            Some(p) => {
                let pw = resolve(p, parent, locals, worlds, depth + 1);
                mat4_mul(&pw, &locals[i])
            }
            None => locals[i],
        };
        worlds[i] = Some(w);
        w
    }

    for i in 0..n {
        resolve(i, &parent, &locals, &mut worlds, 0);
    }
    worlds.into_iter().map(|w| w.unwrap_or_else(mat4_identity)).collect()
}

fn aabb_gap_vec(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> ([f32; 3], f32) {
    let mut d = [0.0f32; 3];
    for k in 0..3 {
        if a_max[k] < b_min[k] {
            d[k] = b_min[k] - a_max[k]; // shift a by +d[k] to touch b
        } else if b_max[k] < a_min[k] {
            d[k] = b_max[k] - a_min[k]; // shift a by d[k] (negative) to touch b
        }
    }
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    (d, dist)
}

pub fn critic_glb(
    glb_path: &Path,
    bp: Option<&Blueprint>,
    ground_z_override: Option<f32>,
) -> Result<CriticReport, String> {
    critic_glb_with_reference(glb_path, bp, ground_z_override, None, None, 85.0)
}

pub fn critic_glb_with_reference(
    glb_path: &Path,
    bp: Option<&Blueprint>,
    ground_z_override: Option<f32>,
    ref_image: Option<&Path>,
    render_image: Option<&Path>,
    ref_threshold: f32,
) -> Result<CriticReport, String> {
    let glb = load_glb(glb_path)?;
    critic_doc_with_reference(
        &glb,
        &glb_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| glb_path.display().to_string()),
        bp,
        ground_z_override,
        ref_image,
        render_image,
        ref_threshold,
    )
}

pub fn critic_doc(
    glb: &GlbDoc,
    file_label: &str,
    bp: Option<&Blueprint>,
    ground_z_override: Option<f32>,
) -> Result<CriticReport, String> {
    critic_doc_with_reference(glb, file_label, bp, ground_z_override, None, None, 85.0)
}

pub fn critic_doc_with_reference(
    glb: &GlbDoc,
    file_label: &str,
    bp: Option<&Blueprint>,
    ground_z_override: Option<f32>,
    ref_image: Option<&Path>,
    render_image: Option<&Path>,
    ref_threshold: f32,
) -> Result<CriticReport, String> {
    let ground_z = ground_z_override
        .or_else(|| bp.map(|b| b.asset.ground_z))
        .unwrap_or(0.0);

    let doc = &glb.doc;
    let bin = &glb.bin;

    let nodes = doc.get("nodes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let meshes = doc.get("meshes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let skins = doc.get("skins").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let materials = doc.get("materials").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let textures = doc.get("textures").and_then(|v| v.as_array()).cloned().unwrap_or_default();

    let world_mats = compute_world_matrices(doc);

    // Map each mesh index to the node(s) that instantiate it.
    let mut mesh_instances: Vec<(usize, Mat4, Option<usize>, String)> = Vec::new();
    for (ni, node) in nodes.iter().enumerate() {
        if let Some(mi) = node.get("mesh").and_then(|v| v.as_u64()) {
            let mi = mi as usize;
            if mi < meshes.len() {
                let skin_idx = node.get("skin").and_then(|v| v.as_u64()).map(|s| s as usize);
                let name = meshes[mi]
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| node.get("name").and_then(|v| v.as_str()))
                    .unwrap_or("mesh")
                    .to_string();
                let wm = world_mats.get(ni).copied().unwrap_or_else(mat4_identity);
                mesh_instances.push((mi, wm, skin_idx, name));
            }
        }
    }
    // Fallback if meshes exist without scene nodes referencing them.
    if mesh_instances.is_empty() {
        for (mi, mesh) in meshes.iter().enumerate() {
            let name = mesh
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("mesh")
                .to_string();
            mesh_instances.push((mi, mat4_identity(), None, name));
        }
    }

    let mut findings: Vec<CriticFinding> = Vec::new();
    let mut parts: Vec<PartMetrics> = Vec::new();

    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut skinned_meshes = 0usize;
    let mut global_min = [f32::INFINITY; 3];
    let mut global_max = [f32::NEG_INFINITY; 3];

    if mesh_instances.is_empty() {
        findings.push(CriticFinding {
            severity: "major".into(),
            part: "asset".into(),
            code: "empty_asset".into(),
            issue: "GLB contains zero meshes.".into(),
            fix_hint: "Add at least one mesh part to the blueprint or mesh script.".into(),
        });
    }

    for (mi, wm, skin_opt, mname) in &mesh_instances {
        let mesh = &meshes[*mi];
        let prims = mesh
            .get("primitives")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        let mut part_verts = 0usize;
        let mut part_tris = 0usize;
        let mut part_has_uv = true;
        let mut part_has_tangent = true;
        let mut part_skinned = false;

        for prim in &prims {
            let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) else {
                continue;
            };
            let Some(pos_i) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
                findings.push(CriticFinding {
                    severity: "major".into(),
                    part: mname.clone(),
                    code: "missing_position".into(),
                    issue: format!("Mesh '{}' primitive is missing POSITION attribute.", mname),
                    fix_hint: "Ensure every mesh part outputs valid vertex positions.".into(),
                });
                continue;
            };
            let (pos_flat, _) = read_accessor_f32(doc, bin, pos_i as usize)?;
            let vcount = pos_flat.len() / 3;
            part_verts += vcount;

            let mut non_finite_pos = 0usize;
            let mut world_zup: Vec<[f32; 3]> = Vec::with_capacity(vcount);
            for chunk in pos_flat.chunks_exact(3) {
                if !chunk[0].is_finite() || !chunk[1].is_finite() || !chunk[2].is_finite() {
                    non_finite_pos += 1;
                    world_zup.push([0.0, 0.0, 0.0]);
                    continue;
                }
                let wy = mat4_transform_point(wm, [chunk[0], chunk[1], chunk[2]]);
                let wz = yup_to_zup(wy);
                for k in 0..3 {
                    if wz[k] < pmin[k] {
                        pmin[k] = wz[k];
                    }
                    if wz[k] > pmax[k] {
                        pmax[k] = wz[k];
                    }
                    if wz[k] < global_min[k] {
                        global_min[k] = wz[k];
                    }
                    if wz[k] > global_max[k] {
                        global_max[k] = wz[k];
                    }
                }
                world_zup.push(wz);
            }
            if non_finite_pos > 0 {
                findings.push(CriticFinding {
                    severity: "major".into(),
                    part: mname.clone(),
                    code: "non_finite_attribute".into(),
                    issue: format!("Mesh '{}' has {} non-finite POSITION vertices (NaN/Inf).", mname, non_finite_pos),
                    fix_hint: "Check primitive dimensions, radii, and scale values so none are zero or NaN.".into(),
                });
            }

            // Check NORMAL finite & unit length
            if let Some(nrm_i) = attrs.get("NORMAL").and_then(|v| v.as_u64()) {
                if let Ok((nrm_flat, 3)) = read_accessor_f32(doc, bin, nrm_i as usize) {
                    let mut bad_nrm = 0usize;
                    let mut non_fin_nrm = 0usize;
                    for c in nrm_flat.chunks_exact(3) {
                        if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                            non_fin_nrm += 1;
                        } else {
                            let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                            if (l - 1.0).abs() > 0.1 {
                                bad_nrm += 1;
                            }
                        }
                    }
                    if non_fin_nrm > 0 {
                        findings.push(CriticFinding {
                            severity: "major".into(),
                            part: mname.clone(),
                            code: "non_finite_attribute".into(),
                            issue: format!("Mesh '{}' has {} non-finite NORMAL entries.", mname, non_fin_nrm),
                            fix_hint: "Avoid zero-area faces or collapsed loft stations.".into(),
                        });
                    } else if bad_nrm > (vcount / 20).max(4) {
                        findings.push(CriticFinding {
                            severity: "minor".into(),
                            part: mname.clone(),
                            code: "bad_normals".into(),
                            issue: format!("Mesh '{}' has {} non-unit normals.", mname, bad_nrm),
                            fix_hint: "Recompute normals with a valid crease_deg angle.".into(),
                        });
                    }
                }
            }

            // Check UV & TANGENT presence & finiteness
            if let Some(uv_i) = attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                if let Ok((uv_flat, _)) = read_accessor_f32(doc, bin, uv_i as usize) {
                    if uv_flat.iter().any(|x| !x.is_finite()) {
                        findings.push(CriticFinding {
                            severity: "major".into(),
                            part: mname.clone(),
                            code: "non_finite_attribute".into(),
                            issue: format!("Mesh '{}' has NaN/Inf in TEXCOORD_0.", mname),
                            fix_hint: "Ensure UV coordinates are finite floats.".into(),
                        });
                    }
                }
            } else {
                part_has_uv = false;
            }

            if let Some(tan_i) = attrs.get("TANGENT").and_then(|v| v.as_u64()) {
                if let Ok((tan_flat, _)) = read_accessor_f32(doc, bin, tan_i as usize) {
                    if tan_flat.iter().any(|x| !x.is_finite()) {
                        findings.push(CriticFinding {
                            severity: "major".into(),
                            part: mname.clone(),
                            code: "non_finite_attribute".into(),
                            issue: format!("Mesh '{}' has NaN/Inf in TANGENT.", mname),
                            fix_hint: "Re-graft tangents via agentrig-kit graft.".into(),
                        });
                    }
                }
            } else {
                part_has_tangent = false;
            }

            // Degenerate triangles check
            let indices: Vec<u32> = if let Some(idx_i) = prim.get("indices").and_then(|v| v.as_u64()) {
                read_accessor_u32(doc, bin, idx_i as usize)?.0
            } else {
                (0..vcount as u32).collect()
            };
            let tcount = indices.len() / 3;
            part_tris += tcount;
            let mut deg_tris = 0usize;
            for tri in indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= vcount || i1 >= vcount || i2 >= vcount {
                    findings.push(CriticFinding {
                        severity: "major".into(),
                        part: mname.clone(),
                        code: "index_oob".into(),
                        issue: format!("Mesh '{}' has triangle index out of vertex bounds.", mname),
                        fix_hint: "Ensure mesh index buffer references valid vertices.".into(),
                    });
                    break;
                }
                let a = world_zup[i0];
                let b = world_zup[i1];
                let c = world_zup[i2];
                let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cr = [
                    ab[1] * ac[2] - ab[2] * ac[1],
                    ab[2] * ac[0] - ab[0] * ac[2],
                    ab[0] * ac[1] - ab[1] * ac[0],
                ];
                let area2 = cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2];
                if area2 < 1e-16 {
                    deg_tris += 1;
                }
            }
            if tcount > 0 {
                let deg_ratio = deg_tris as f32 / tcount as f32;
                if deg_ratio > 0.05 {
                    findings.push(CriticFinding {
                        severity: "major".into(),
                        part: mname.clone(),
                        code: "degenerate_triangles".into(),
                        issue: format!(
                            "Mesh '{}' has {}/{} ({:.1}%) zero-area triangles.",
                            mname,
                            deg_tris,
                            tcount,
                            deg_ratio * 100.0
                        ),
                        fix_hint: "Avoid duplicate loft/lathe rings at the same Z or zero radii.".into(),
                    });
                } else if deg_ratio > 0.01 && deg_tris >= 8 {
                    findings.push(CriticFinding {
                        severity: "minor".into(),
                        part: mname.clone(),
                        code: "degenerate_triangles".into(),
                        issue: format!("Mesh '{}' has {} degenerate triangles.", mname, deg_tris),
                        fix_hint: "Check bevel or cap rings for collapsed vertices.".into(),
                    });
                }
                if tcount >= 4 && !world_zup.is_empty() && non_finite_pos == 0 {
                    let mut qmap: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(world_zup.len());
                    let mut v_to_q: Vec<u32> = Vec::with_capacity(world_zup.len());
                    let mut next_q = 0u32;
                    for p in &world_zup {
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
                    for tri in indices.chunks_exact(3) {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        if i0 >= v_to_q.len() || i1 >= v_to_q.len() || i2 >= v_to_q.len() {
                            edge_counts.clear();
                            break;
                        }
                        let (qa, qb, qc) = (v_to_q[i0], v_to_q[i1], v_to_q[i2]);
                        for &(u, v) in &[(qa, qb), (qb, qc), (qc, qa)] {
                            if u == v {
                                continue;
                            }
                            let e = if u < v { (u, v) } else { (v, u) };
                            *edge_counts.entry(e).or_insert(0) += 1;
                        }
                    }
                    if !edge_counts.is_empty() && next_q >= 8 {
                        let nq = next_q as usize;
                        let mut parent: Vec<u32> = (0..next_q).collect();
                        let find = |par: &mut [u32], mut x: u32| -> u32 {
                            while par[x as usize] != x {
                                par[x as usize] = par[par[x as usize] as usize];
                                x = par[x as usize];
                            }
                            x
                        };
                        for &(u, v) in edge_counts.keys() {
                            let ru = find(&mut parent, u);
                            let rv = find(&mut parent, v);
                            if ru != rv {
                                parent[rv as usize] = ru;
                            }
                        }
                        let mut comp_sz: HashMap<u32, usize> = HashMap::new();
                        for qi in 0..nq {
                            let r = find(&mut parent, qi as u32);
                            *comp_sz.entry(r).or_insert(0) += 1;
                        }
                        let mut sizes: Vec<usize> = comp_sz.into_values().filter(|&c| c >= 3).collect();
                        sizes.sort_unstable_by(|a, b| b.cmp(a));
                        let stem = mname.split('#').next().unwrap_or(&mname);
                        let bp_allows_multi_shell = bp
                            .map(|b| {
                                b.parts.iter().any(|p| {
                                    let ms = mname.as_str();
                                    let name_hit = p.name == ms
                                        || p.name == stem
                                        || (p.mirror_y && (ms == format!("{}_L", p.name) || ms == format!("{}_R", p.name)));
                                    name_hit
                                        && (p.repeat.is_some()
                                            || matches!(p.shape, PrimitiveSpec::BotanicalBranch { .. } | PrimitiveSpec::LeafSpray { .. }))
                                })
                            })
                            .unwrap_or(false);
                        let ml = mname.to_ascii_lowercase();
                        let name_is_foliage = [
                            "leaf", "foliage", "canopy", "spray", "petal", "blossom",
                            "bough", "branch", "trunk", "root", "grass", "needle",
                        ]
                        .iter()
                        .any(|k| ml.contains(k));
                        if !bp_allows_multi_shell && !name_is_foliage && sizes.len() >= 2 {
                            let main_sz = sizes[0];
                            let stray_sz: usize = sizes.iter().skip(1).sum();
                            let island_cnt = sizes.len() - 1;
                            if (island_cnt == 1 && stray_sz * 100 >= nq.max(1) * 5)
                                || (stray_sz * 100 >= nq.max(1) && island_cnt >= 2)
                                || island_cnt >= 4
                            {
                                findings.push(CriticFinding {
                                    severity: "major".into(),
                                    part: mname.clone(),
                                    code: "disconnected_islands".into(),
                                    issue: format!(
                                        "Mesh '{}' contains {} disconnected floating islands ({} vertices, {:.1}% of mesh).",
                                        mname,
                                        island_cnt,
                                        stray_sz,
                                        (stray_sz as f32 * 100.0) / (nq.max(1) as f32)
                                    ),
                                    fix_hint: "Reconstruct with keep_largest_component=true and taubin_passes>=1 to prune detached floating fragments.".into(),
                                });
                            } else if island_cnt >= 2 && main_sz > 0 {
                                findings.push(CriticFinding {
                                    severity: "minor".into(),
                                    part: mname.clone(),
                                    code: "disconnected_islands".into(),
                                    issue: format!("Mesh '{}' contains {} minor disconnected islands.", mname, island_cnt),
                                    fix_hint: "Enable keep_largest_component=true to keep a single clean connected shell.".into(),
                                });
                            }
                        }
                        let nm_edges = edge_counts.values().filter(|&&c| c > 2).count();
                        if nm_edges > (edge_counts.len() / 32).max(120) {
                            findings.push(CriticFinding {
                                severity: "major".into(),
                                part: mname.clone(),
                                code: "non_manifold_geometry".into(),
                                issue: format!("Mesh '{}' has {} non-manifold edges.", mname, nm_edges),
                                fix_hint: "Enable taubin_passes>=1 and keep_largest_component=true to clean pinched non-manifold voxels.".into(),
                            });
                        } else if nm_edges > (edge_counts.len() / 80).max(48) {
                            findings.push(CriticFinding {
                                severity: "minor".into(),
                                part: mname.clone(),
                                code: "non_manifold_geometry".into(),
                                issue: format!("Mesh '{}' has {} non-manifold edges.", mname, nm_edges),
                                fix_hint: "Increase taubin_passes>=1 to relax pinched voxel corners.".into(),
                            });
                        }
                    }
                    if !edge_counts.is_empty() && edge_counts.values().all(|&cnt| cnt == 2) {
                        let mut cx = 0.0f64;
                        let mut cy = 0.0f64;
                        let mut cz = 0.0f64;
                        for p in &world_zup {
                            cx += p[0] as f64;
                            cy += p[1] as f64;
                            cz += p[2] as f64;
                        }
                        let inv_n = 1.0 / (world_zup.len() as f64);
                        cx *= inv_n;
                        cy *= inv_n;
                        cz *= inv_n;
                        let mut vol6 = 0.0f64;
                        for tri in indices.chunks_exact(3) {
                            let pa = world_zup[tri[0] as usize];
                            let pb = world_zup[tri[1] as usize];
                            let pc = world_zup[tri[2] as usize];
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
                        let signed_vol = vol6 / 6.0;
                        if signed_vol < -1e-6 {
                            findings.push(CriticFinding {
                                severity: "major".into(),
                                part: mname.clone(),
                                code: "inverted_volume".into(),
                                issue: format!(
                                    "Closed sub-mesh '{}' has inverted negative volume ({:.6} m^3; inside-out faces).",
                                    mname, signed_vol
                                ),
                                fix_hint: "Re-orient triangle winding outward (or ensure monotone lathe profile Z ordering).".into(),
                            });
                        }
                    }
                }
            }

            // Skinning checks (JOINTS_0 / WEIGHTS_0)
            if attrs.contains_key("JOINTS_0") || attrs.contains_key("WEIGHTS_0") {
                part_skinned = true;
                let joint_limit = skin_opt
                    .and_then(|si| skins.get(si))
                    .and_then(|sk| sk.get("joints"))
                    .and_then(|j| j.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);

                if let Some(j_i) = attrs.get("JOINTS_0").and_then(|v| v.as_u64()) {
                    if let Ok((j_vals, _)) = read_accessor_u32(doc, bin, j_i as usize) {
                        if joint_limit > 0 {
                            let oob = j_vals.iter().filter(|&&jv| (jv as usize) >= joint_limit).count();
                            if oob > 0 {
                                findings.push(CriticFinding {
                                    severity: "major".into(),
                                    part: mname.clone(),
                                    code: "joint_index_oob".into(),
                                    issue: format!(
                                        "Mesh '{}' has {} JOINTS_0 indices >= skin joint count ({}).",
                                        mname, oob, joint_limit
                                    ),
                                    fix_hint: "Re-check part attachments and skinning bounds in blueprint.yml.".into(),
                                });
                            }
                        }
                    }
                }
                if let Some(w_i) = attrs.get("WEIGHTS_0").and_then(|v| v.as_u64()) {
                    if let Ok((w_vals, 4)) = read_accessor_f32(doc, bin, w_i as usize) {
                        let mut bad_w = 0usize;
                        for w in w_vals.chunks_exact(4) {
                            let finite = w.iter().all(|x| x.is_finite() && *x >= -1e-4);
                            let sum = w[0] + w[1] + w[2] + w[3];
                            if !finite || (sum - 1.0).abs() > 0.025 {
                                bad_w += 1;
                            }
                        }
                        if bad_w > 0 {
                            findings.push(CriticFinding {
                                severity: "major".into(),
                                part: mname.clone(),
                                code: "bad_skin_weights".into(),
                                issue: format!(
                                    "Mesh '{}' has {} vertices whose WEIGHTS_0 do not sum to 1.0.",
                                    mname, bad_w
                                ),
                                fix_hint: "Normalize skin weights or adjust bind_skin falloff/radius.".into(),
                            });
                        }
                    }
                }
            }
        }

        if part_skinned {
            skinned_meshes += 1;
        }
        if !part_has_uv {
            findings.push(CriticFinding {
                severity: "minor".into(),
                part: mname.clone(),
                code: "missing_uv".into(),
                issue: format!("Mesh '{}' lacks TEXCOORD_0 UVs.", mname),
                fix_hint: "Run agentrig-kit graft or generate UVs in blueprint/mesh script.".into(),
            });
        } else if !part_has_tangent {
            findings.push(CriticFinding {
                severity: "minor".into(),
                part: mname.clone(),
                code: "missing_tangent".into(),
                issue: format!("Mesh '{}' lacks TANGENT attribute for normal maps.", mname),
                fix_hint: "Run agentrig-kit graft to compute Mikktspace tangents.".into(),
            });
        }

        total_verts += part_verts;
        total_tris += part_tris;
        if !pmin[0].is_finite() {
            pmin = [0.0; 3];
            pmax = [0.0; 3];
        }
        parts.push(PartMetrics {
            name: mname.clone(),
            vertices: part_verts,
            triangles: part_tris,
            min_zup: pmin,
            max_zup: pmax,
            has_uv: part_has_uv,
            has_tangent: part_has_tangent,
            skinned: part_skinned,
        });
    }

    if !global_min[0].is_finite() {
        global_min = [0.0; 3];
        global_max = [0.0; 3];
    }

    let extent = [
        (global_max[0] - global_min[0]).max(0.0),
        (global_max[1] - global_min[1]).max(0.0),
        (global_max[2] - global_min[2]).max(0.0),
    ];
    let diag = (extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2]).sqrt();

    // 1. Ground contact check (in Z-up meters)
    if total_verts > 0 {
        let ground_err = global_min[2] - ground_z;
        if ground_err.abs() > 0.03 {
            let dir = if ground_err > 0.0 { "down" } else { "up" };
            findings.push(CriticFinding {
                severity: "major".into(),
                part: "asset".into(),
                code: "ground_contact".into(),
                issue: format!(
                    "Asset lowest Z is {:.3}m, expected ground_z={:.3}m (off by {:+.3}m).",
                    global_min[2], ground_z, ground_err
                ),
                fix_hint: format!(
                    "Shift the asset/feet {} by {:.3}m along Z so min_z rests flush on ground_z={:.3}m.",
                    dir,
                    ground_err.abs(),
                    ground_z
                ),
            });
        } else if ground_err.abs() > 0.012 {
            findings.push(CriticFinding {
                severity: "minor".into(),
                part: "asset".into(),
                code: "ground_contact".into(),
                issue: format!(
                    "Asset slightly off ground: min_z={:.3}m vs ground_z={:.3}m.",
                    global_min[2], ground_z
                ),
                fix_hint: format!("Adjust foot/base Z by {:+.3}m.", -ground_err),
            });
        }
    }

    // 2. Blueprint attach_to gap checks
    let part_by_name: HashMap<&str, &PartMetrics> =
        parts.iter().map(|p| (p.name.as_str(), p)).collect();

    if let Some(blueprint) = bp {
        for spec in &blueprint.parts {
            // Check mirror overlap warning
            if spec.mirror_y && spec.at[1].abs() < 0.005 {
                findings.push(CriticFinding {
                    severity: "minor".into(),
                    part: spec.name.clone(),
                    code: "mirror_overlap".into(),
                    issue: format!(
                        "Part '{}' has mirror_y: true but at.y={:.3}m (overlapping itself on centerline).",
                        spec.name, spec.at[1]
                    ),
                    fix_hint: "Set at.y > 0 for paired left/right parts, or set mirror_y: false for centered parts.".into(),
                });
            }

            if let Some(target_name) = &spec.attach_to {
                let child_names: Vec<String> = if spec.mirror_y {
                    vec![format!("{}_L", spec.name), format!("{}_R", spec.name)]
                } else {
                    vec![spec.name.clone()]
                };
                for cname in child_names {
                    let Some(child) = part_by_name.get(cname.as_str()) else {
                        continue;
                    };
                    // Match either exact parent or side-matched mirrored parent (_L/_R)
                    let suffix = if cname.ends_with("_L") {
                        "_L"
                    } else if cname.ends_with("_R") {
                        "_R"
                    } else {
                        ""
                    };
                    let parent = part_by_name
                        .get(format!("{}{}", target_name, suffix).as_str())
                        .or_else(|| part_by_name.get(target_name.as_str()));
                    if let Some(par) = parent {
                        let attach_tol = (diag * 0.005).max(0.004).min(0.012);
                        let (dv, dist) =
                            aabb_gap_vec(child.min_zup, child.max_zup, par.min_zup, par.max_zup);
                        if dist > attach_tol {
                            findings.push(CriticFinding {
                                severity: "major".into(),
                                part: cname.clone(),
                                code: "floating_part".into(),
                                issue: format!(
                                    "Part '{}' is detached from attach_to='{}' by {:.3}m (delta [{:+.3}, {:+.3}, {:+.3}]m).",
                                    cname, par.name, dist, dv[0], dv[1], dv[2]
                                ),
                                fix_hint: format!(
                                    "Move '{}' by [{:+.3}, {:+.3}, {:+.3}]m so it seats solidly into '{}'.",
                                    spec.name, dv[0], dv[1], dv[2], target_name
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    // 3. Connected-component floating part check across ALL parts
    if parts.len() > 1 {
        let weld_tol = (diag * 0.004).max(0.003).min(0.010);
        let n = parts.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                let (_, d) = aabb_gap_vec(
                    parts[i].min_zup,
                    parts[i].max_zup,
                    parts[j].min_zup,
                    parts[j].max_zup,
                );
                if d <= weld_tol {
                    adj[i].push(j);
                    adj[j].push(i);
                }
            }
        }
        let mut comp_id: Vec<Option<usize>> = vec![None; n];
        let mut comp_sizes: Vec<usize> = Vec::new();
        for start in 0..n {
            if comp_id[start].is_some() {
                continue;
            }
            let cid = comp_sizes.len();
            let mut q = VecDeque::new();
            q.push_back(start);
            comp_id[start] = Some(cid);
            let mut sz = 0usize;
            while let Some(u) = q.pop_front() {
                sz += 1;
                for &v in &adj[u] {
                    if comp_id[v].is_none() {
                        comp_id[v] = Some(cid);
                        q.push_back(v);
                    }
                }
            }
            comp_sizes.push(sz);
        }

        if comp_sizes.len() > 1 {
            let main_cid = comp_sizes
                .iter()
                .enumerate()
                .max_by_key(|&(_, sz)| sz)
                .map(|(i, _)| i)
                .unwrap_or(0);

            for i in 0..n {
                if comp_id[i] == Some(main_cid) {
                    continue;
                }
                // Avoid duplicate if already reported by attach_to check
                if findings
                    .iter()
                    .any(|f| f.code == "floating_part" && f.part == parts[i].name)
                {
                    continue;
                }
                // Find closest part in main component
                let mut best_j = 0usize;
                let mut best_dist = f32::INFINITY;
                let mut best_dv = [0.0f32; 3];
                for j in 0..n {
                    if comp_id[j] != Some(main_cid) {
                        continue;
                    }
                    let (dv, d) = aabb_gap_vec(
                        parts[i].min_zup,
                        parts[i].max_zup,
                        parts[j].min_zup,
                        parts[j].max_zup,
                    );
                    if d < best_dist {
                        best_dist = d;
                        best_j = j;
                        best_dv = dv;
                    }
                }
                findings.push(CriticFinding {
                    severity: "major".into(),
                    part: parts[i].name.clone(),
                    code: "floating_part".into(),
                    issue: format!(
                        "Floating/disconnected part '{}' is {:.3}m away from nearest body part '{}'.",
                        parts[i].name, best_dist, parts[best_j].name
                    ),
                    fix_hint: format!(
                        "Translate '{}' by [{:+.3}, {:+.3}, {:+.3}]m (or bridge it with a connector) to attach to '{}'.",
                        parts[i].name, best_dv[0], best_dv[1], best_dv[2], parts[best_j].name
                    ),
                });
            }
        }
    }

    // 4. Skeleton / joint hierarchy sanity checks (if rigged)
    for skin in &skins {
        let Some(j_arr) = skin.get("joints").and_then(|v| v.as_array()) else {
            continue;
        };
        let joint_indices: Vec<usize> = j_arr
            .iter()
            .filter_map(|v| v.as_u64().map(|u| u as usize))
            .filter(|&i| i < nodes.len())
            .collect();

        let mut joint_pos_zup: HashMap<String, [f32; 3]> = HashMap::new();
        for &ji in &joint_indices {
            let wm = world_mats.get(ji).copied().unwrap_or_else(mat4_identity);
            let p_zup = yup_to_zup([wm[12], wm[13], wm[14]]);
            let jname = nodes[ji]
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("joint")
                .to_string();
            joint_pos_zup.insert(jname.clone(), p_zup);

            if let Some(children) = nodes[ji].get("children").and_then(|v| v.as_array()) {
                for ch in children {
                    if let Some(ci) = ch.as_u64().map(|u| u as usize) {
                        if ci < nodes.len() && joint_indices.contains(&ci) {
                            let cwm = world_mats.get(ci).copied().unwrap_or_else(mat4_identity);
                            let cp = yup_to_zup([cwm[12], cwm[13], cwm[14]]);
                            let dx = cp[0] - p_zup[0];
                            let dy = cp[1] - p_zup[1];
                            let dz = cp[2] - p_zup[2];
                            let blen = (dx * dx + dy * dy + dz * dz).sqrt();
                            if blen < 1e-4 {
                                let cname = nodes[ci]
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("child_joint");
                                findings.push(CriticFinding {
                                    severity: "major".into(),
                                    part: format!("{}->{}", jname, cname),
                                    code: "zero_length_bone".into(),
                                    issue: format!(
                                        "Rig bone '{}' -> '{}' has near-zero length ({:.5}m).",
                                        jname, cname, blen
                                    ),
                                    fix_hint: "Separate parent and child part joint anchors in blueprint.yml.".into(),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Check paired _L/_R joint symmetry across Y=0
        for (jname, lp) in &joint_pos_zup {
            if let Some(base) = jname.strip_suffix("_L").or_else(|| jname.strip_suffix(".L")) {
                let r_alt1 = format!("{}_R", base);
                let r_alt2 = format!("{}.R", base);
                if let Some(rp) = joint_pos_zup.get(&r_alt1).or_else(|| joint_pos_zup.get(&r_alt2)) {
                    let sym_err = ((lp[0] - rp[0]).powi(2)
                        + (lp[1] + rp[1]).powi(2)
                        + (lp[2] - rp[2]).powi(2))
                    .sqrt();
                    if sym_err > 0.04 {
                        findings.push(CriticFinding {
                            severity: "minor".into(),
                            part: jname.clone(),
                            code: "asymmetric_rig".into(),
                            issue: format!(
                                "Left/right joint pair '{}' is asymmetric across Y=0 by {:.3}m.",
                                base, sym_err
                            ),
                            fix_hint: "Mirror _L and _R joint coordinates by negating Y only.".into(),
                        });
                    }
                }
            }
        }
    }

    // 5. Craftsmanship heuristics
    if parts.len() == 1 && total_tris < 120 {
        findings.push(CriticFinding {
            severity: "minor".into(),
            part: "asset".into(),
            code: "low_part_detail".into(),
            issue: "Asset consists of a single low-poly part (<120 tris).".into(),
            fix_hint: "Decompose into primary, secondary, and detail-tier parts with beveled edges, fluting, and accent materials.".into(),
        });
    }
    if textures.is_empty() && !parts.is_empty() {
        findings.push(CriticFinding {
            severity: "minor".into(),
            part: "asset".into(),
            code: "missing_pbr_textures".into(),
            issue: "GLB has no embedded PBR textures (albedo/metallicRoughness/normal).".into(),
            fix_hint: "Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb.".into(),
        });
    }

    let geom_major = findings.iter().filter(|f| f.severity == "major").count();
    let geom_minor = findings.iter().filter(|f| f.severity == "minor").count();
    let geom_penalty = (geom_major as i32) * 18 + (geom_minor as i32) * 5;
    let geometry_score_0_100 = (100 - geom_penalty).clamp(0, 100) as u32;

    let mut ref_fidelity_score: Option<f32> = None;
    let mut ref_metrics: Option<ForegroundMetrics> = None;
    if let (Some(ref_p), Some(ren_p)) = (ref_image, render_image) {
        if ref_p.is_file() && ren_p.is_file() {
            let fg = compare_foreground_png_files(ren_p, ref_p, 128)?;
            let fscore = fg.fg_similarity_score_0_100 as f32;
            ref_fidelity_score = Some((fscore * 100.0).round() / 100.0);
            if fg.fg_head_crop_similarity < 0.68 {
                findings.push(CriticFinding {
                    severity: "major".into(),
                    part: "head_face".into(),
                    code: "ref_head_mismatch".into(),
                    issue: format!(
                        "Head/upper region similarity vs reference image is {:.3} (< 0.68).",
                        fg.fg_head_crop_similarity
                    ),
                    fix_hint: "Unlock mesh, project sharp front reference UV texture, and refine procedural eyes/horn/head sub-parts.".into(),
                });
            }
            if fg.fg_edge_similarity < 0.58 {
                findings.push(CriticFinding {
                    severity: "minor".into(),
                    part: "surface_detail".into(),
                    code: "ref_edge_blur".into(),
                    issue: format!(
                        "Edge/contour similarity vs reference image is {:.3} (< 0.58).",
                        fg.fg_edge_similarity
                    ),
                    fix_hint: "Sweep higher grid_res, reduce taubin_passes, and increase front UV sharpness.".into(),
                });
            }
            if fg.fg_silhouette_iou < 0.62 || fg.aspect_match < 0.78 {
                findings.push(CriticFinding {
                    severity: "major".into(),
                    part: "silhouette".into(),
                    code: "ref_silhouette_mismatch".into(),
                    issue: format!(
                        "Silhouette/aspect vs reference image too low (iou={:.3}, aspect={:.3}).",
                        fg.fg_silhouette_iou, fg.aspect_match
                    ),
                    fix_hint: "Re-reconstruct mesh and adjust depth_exponent/relief_scale/thickness_scale.".into(),
                });
            } else if fscore < ref_threshold {
                findings.push(CriticFinding {
                    severity: "major".into(),
                    part: "asset".into(),
                    code: "ref_fidelity_below_threshold".into(),
                    issue: format!(
                        "Deterministic reference fidelity {:.2}/100 is below threshold {:.1}.",
                        fscore, ref_threshold
                    ),
                    fix_hint: "Unlock mesh and sweep reconstruction/UV/procedural focal-part parameters.".into(),
                });
            }
            ref_metrics = Some(fg);
        }
    }

    let major_count = findings.iter().filter(|f| f.severity == "major").count();
    let minor_count = findings.iter().filter(|f| f.severity == "minor").count();
    let score_0_100 = if let Some(rf) = ref_fidelity_score {
        let blended = (0.40 * (geometry_score_0_100 as f32) + 0.60 * rf).round() as i32;
        blended.min(geometry_score_0_100 as i32).clamp(0, 100) as u32
    } else {
        geometry_score_0_100
    };
    Ok(CriticReport {
        file: file_label.to_string(),
        ok: major_count == 0,
        score_0_100,
        geometry_score_0_100,
        ref_fidelity_score,
        ref_metrics,
        major_count,
        minor_count,
        mesh_count: parts.len(),
        total_vertices: total_verts,
        total_triangles: total_tris,
        material_count: materials.len(),
        texture_count: textures.len(),
        skinned_meshes,
        bounds_zup_min: global_min,
        bounds_zup_max: global_max,
        ground_z,
        findings,
        parts,
    })
}
