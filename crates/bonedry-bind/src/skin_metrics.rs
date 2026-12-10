//! Skinning-quality metrics for exported (glTF / LBS) skin weights.
//!
//! Follows the evaluation code of PIS (Yin, Lei & Liu, "Pose-Interpolation Smoothness for
//! Skinning Weight Refinement", NeurIPS 2026, MIT, github.com/Fugtemypt123/PIS):
//!
//! * [`fragility`]: `core/ar_gs_fragility.py::compute_fragility`, i.e. per-vertex
//!   edge-stretch variance + `0.5 *` normal (1 - cos) variance over random poses.
//! * [`surface_metrics`]: `pis_rebuttal_core.py::rotation_invariant_surface_metrics`, i.e.
//!   per-face 3x2 tangent deformation gradient -> ARAP membrane energy, Jacobian sigma-ratio,
//!   |log area change|, plus edge strain.
//! * [`motion_preservation`]: `pis_rebuttal_core.py::motion_preservation_metrics`, i.e.
//!   amplitude ratios (global / high-motion / blend / part centroid), direction cosine, NRMTE.
//!
//! Poses rotate every non-root skin joint by a uniform-random axis and an angle drawn from
//! `U(-max_angle, max_angle)` about its rest head, propagated down the bone tree (roots stay
//! fixed), and are skinned with plain LBS, which is what game engines play back. The reference
//! samples with torch; here a [`SplitMix64`] stream gives the same distribution and is mirrored
//! bit-for-bit by `bench/oracle.py`, so the oracle can recompute every number from a `.glb`.

use crate::cor::deform_lbs;
use bonedry_core::{Quat, RigGraph, SkinnedMesh, Transform, Vec3};
use serde::{Deserialize, Serialize};

/// Normal-term weight in the reference fragility (`fragility = stretch_var + 0.5 * normal_var`).
pub const FRAGILITY_NORMAL_ALPHA: f64 = 0.5;

/// Deterministic SplitMix64 stream (mirrored in `bench/oracle.py`).
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Random-pose protocol. Defaults match the reference (`n_poses=16, max_angle=0.5`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinPoseConfig {
    pub n_poses: usize,
    /// Max per-joint rotation angle in radians.
    pub max_angle: f64,
    pub seed: u64,
}

impl Default for SkinPoseConfig {
    fn default() -> Self {
        Self { n_poses: 16, max_angle: 0.5, seed: 0 }
    }
}

/// Parent of every skin joint as an index into `skinned.joint_links`: the nearest tree ancestor
/// (loop-closure joints ignored) that is itself a skin joint, or `None` for skin roots.
pub fn skin_joint_parents(rig: &RigGraph, skinned: &SkinnedMesh) -> Vec<Option<usize>> {
    let mut link_parent: Vec<Option<usize>> = vec![None; rig.links.len()];
    for j in rig.joints.iter().filter(|j| !j.is_loop_closure) {
        if j.child.0 < link_parent.len() {
            link_parent[j.child.0] = Some(j.parent.0);
        }
    }
    let mut skin_index: Vec<Option<usize>> = vec![None; rig.links.len()];
    for (k, lid) in skinned.joint_links.iter().enumerate() {
        if lid.0 < skin_index.len() {
            skin_index[lid.0] = Some(k);
        }
    }
    skinned
        .joint_links
        .iter()
        .map(|lid| {
            let mut cur = link_parent.get(lid.0).copied().flatten();
            let mut guard = 0;
            while let Some(p) = cur {
                if let Some(k) = skin_index[p] {
                    return Some(k);
                }
                cur = link_parent[p];
                guard += 1;
                if guard > rig.links.len() {
                    break;
                }
            }
            None
        })
        .collect()
}

/// Draw one random local rotation per skin joint, consuming three uniforms in the fixed order
/// `angle, cos_polar, azimuth` (mirrored in `bench/oracle.py`).
pub fn draw_rotation(rng: &mut SplitMix64, max_angle: f64) -> Quat {
    let angle = (2.0 * rng.next_f64() - 1.0) * max_angle;
    let z = 2.0 * rng.next_f64() - 1.0;
    let phi = std::f64::consts::TAU * rng.next_f64();
    let r = (1.0 - z * z).max(0.0).sqrt();
    Quat::from_axis_angle(Vec3::new(r * phi.cos(), r * phi.sin(), z), angle)
}

/// Skin-joint skeleton for forward kinematics from per-joint local rotations.
#[derive(Debug, Clone)]
pub struct SkinSkeleton {
    /// Parent index within the skin joints (`None` = root, kept fixed).
    pub parents: Vec<Option<usize>>,
    /// Rest world transform per skin joint.
    pub rest: Vec<Transform>,
    /// `rest[parent]^-1 * rest[k]` per non-root joint.
    rel: Vec<Transform>,
    order: Vec<usize>,
}

impl SkinSkeleton {
    pub fn new(rig: &RigGraph, skinned: &SkinnedMesh) -> Self {
        let parents = skin_joint_parents(rig, skinned);
        let rest: Vec<Transform> = skinned.joint_links.iter().map(|l| rig.links[l.0].rest_world).collect();
        let rel = (0..parents.len())
            .map(|k| match parents[k] {
                Some(p) => rest[p].inverse_rigid().compose(&rest[k]),
                None => Transform::IDENTITY,
            })
            .collect();
        let order = parents_first_order(&parents);
        Self { parents, rest, rel, order }
    }

    pub fn len(&self) -> usize {
        self.parents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }

    /// Random local rotations for one pose (identity at roots; every joint consumes draws).
    pub fn draw_pose(&self, rng: &mut SplitMix64, max_angle: f64) -> Vec<Quat> {
        (0..self.len())
            .map(|k| {
                let q = draw_rotation(rng, max_angle);
                if self.parents[k].is_some() { q } else { Quat::IDENTITY }
            })
            .collect()
    }

    /// Posed world transform per skin joint: rotate each non-root joint by `rots[k]` about its
    /// rest head, in its rest frame, carried by its parent. Roots stay at rest.
    pub fn posed(&self, rots: &[Quat]) -> Vec<Transform> {
        let mut posed = self.rest.clone();
        for &k in &self.order {
            if let Some(p) = self.parents[k] {
                posed[k] = posed[p].compose(&self.rel[k]).compose(&Transform::from_pos_rot(Vec3::ZERO, rots[k]));
            }
        }
        posed
    }
}

/// Sample `cfg.n_poses` random skeleton poses. Each entry is indexed by link id (the layout
/// [`deform_lbs`] expects); links that are not skin joints keep their rest transform.
pub fn sample_skin_poses(
    rig: &RigGraph,
    skinned: &SkinnedMesh,
    cfg: &SkinPoseConfig,
) -> Vec<Vec<Transform>> {
    let skel = SkinSkeleton::new(rig, skinned);
    let mut rng = SplitMix64::new(cfg.seed);
    let base: Vec<Transform> = rig.links.iter().map(|l| l.rest_world).collect();
    (0..cfg.n_poses)
        .map(|_| {
            let posed = skel.posed(&skel.draw_pose(&mut rng, cfg.max_angle));
            let mut out = base.clone();
            for (k, lid) in skinned.joint_links.iter().enumerate() {
                out[lid.0] = posed[k];
            }
            out
        })
        .collect()
}

fn parents_first_order(parents: &[Option<usize>]) -> Vec<usize> {
    let depth = |mut k: usize| {
        let mut d = 0usize;
        while let Some(p) = parents[k] {
            k = p;
            d += 1;
            if d > parents.len() {
                break;
            }
        }
        d
    };
    let mut order: Vec<usize> = (0..parents.len()).collect();
    order.sort_by_key(|&k| (depth(k), k));
    order
}

/// Rest pose for every link (all skin joints at rest).
pub fn rest_pose(rig: &RigGraph) -> Vec<Transform> {
    rig.links.iter().map(|l| l.rest_world).collect()
}

/// Unique undirected edges of a triangle list, sorted.
pub fn unique_edges(faces: &[[u32; 3]]) -> Vec<[usize; 2]> {
    let mut e: Vec<[usize; 2]> = faces
        .iter()
        .flat_map(|f| {
            let (a, b, c) = (f[0] as usize, f[1] as usize, f[2] as usize);
            [[a.min(b), a.max(b)], [b.min(c), b.max(c)], [c.min(a), c.max(a)]]
        })
        .filter(|e| e[0] != e[1])
        .collect();
    e.sort_unstable();
    e.dedup();
    e
}

/// Mean / median / p90 / max of a non-empty sample (empty -> zeros).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ScalarStats {
    pub mean: f64,
    pub median: f64,
    pub p90: f64,
    pub max: f64,
}

impl ScalarStats {
    pub fn of(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        Self {
            mean: v.iter().sum::<f64>() / v.len() as f64,
            median: quantile_sorted(&v, 0.5),
            p90: quantile_sorted(&v, 0.9),
            max: *v.last().unwrap(),
        }
    }
}

/// Linear-interpolated quantile of sorted data (numpy / torch default).
fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    let pos = q * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

fn normalize_eps(v: Vec3, eps: f64) -> Vec3 {
    v / v.length().max(eps)
}

/// Per-vertex fragility (reference `compute_fragility`) for `posed[b][v]` deformations.
/// Returns `(fragility_v, stretch_var_v, normal_var_v)`.
pub fn fragility_per_vertex(
    rest: &[Vec3],
    faces: &[[u32; 3]],
    posed: &[Vec<Vec3>],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nv = rest.len();
    let nb = posed.len().max(1) as f64;
    let edges = unique_edges(faces);

    // Edge stretch variance (population variance over poses), mean over incident edges.
    let mut stretch_sum = vec![0.0; nv];
    let mut deg = vec![0usize; nv];
    for &[i, j] in &edges {
        let rest_len = rest[i].distance(rest[j]).max(1e-6);
        let s: Vec<f64> = posed.iter().map(|p| (p[i].distance(p[j]) / rest_len).clamp(0.0, 5.0)).collect();
        let mean = s.iter().sum::<f64>() / nb;
        let var = s.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / nb;
        for v in [i, j] {
            stretch_sum[v] += var;
            deg[v] += 1;
        }
    }
    let stretch_var: Vec<f64> = stretch_sum.iter().zip(&deg).map(|(s, &d)| s / d.max(1) as f64).collect();

    // Vertex normals: sum of unit face normals (unweighted), normalized, per pose.
    let vertex_normals = |p: &[Vec3]| -> Vec<Vec3> {
        let mut vn = vec![Vec3::ZERO; nv];
        for f in faces {
            let (a, b, c) = (p[f[0] as usize], p[f[1] as usize], p[f[2] as usize]);
            let n = normalize_eps((b - a).cross(c - a), 1e-8);
            for &i in f {
                vn[i as usize] += n;
            }
        }
        vn.into_iter().map(|n| normalize_eps(n, 1e-12)).collect()
    };
    let vns: Vec<Vec<Vec3>> = posed.iter().map(|p| vertex_normals(p)).collect();
    let normal_var: Vec<f64> = (0..nv)
        .map(|v| {
            let mean = normalize_eps(vns.iter().fold(Vec3::ZERO, |acc, n| acc + n[v]) / nb, 1e-12);
            vns.iter().map(|n| 1.0 - n[v].dot(mean).clamp(-1.0, 1.0)).sum::<f64>() / nb
        })
        .collect();

    let frag = stretch_var.iter().zip(&normal_var).map(|(s, n)| s + FRAGILITY_NORMAL_ALPHA * n).collect();
    (frag, stretch_var, normal_var)
}

/// Per-face surface distortion aggregated over all valid faces and poses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfaceMetrics {
    /// Mean `0.5 * ((s1 - 1)^2 + (s2 - 1)^2)` (ARAP membrane energy).
    pub arap_membrane: f64,
    /// Mean `s1 / s2` (Jacobian sigma-ratio, 1 for rigid / uniform scale).
    pub jacobian_anisotropy: f64,
    /// Mean `|ln(s1 * s2)|` (area distortion).
    pub log_area_change: f64,
    /// Mean and 95th percentile of `|len / rest_len - 1|` over valid edges and poses.
    pub edge_strain_mean: f64,
    pub edge_strain_p95: f64,
    /// Faces passing the rest-quality filter / total.
    pub valid_faces: usize,
    pub total_faces: usize,
}

/// Reference `rotation_invariant_surface_metrics` over posed frames.
pub fn surface_metrics(rest: &[Vec3], faces: &[[u32; 3]], posed: &[Vec<Vec3>]) -> SurfaceMetrics {
    let bbox_diag = bbox_diagonal(rest);

    // Rest-frame inverse 2x2 edge matrices for faces passing the quality filter.
    struct FaceFrame {
        f: [usize; 3],
        inv: [[f64; 2]; 2],
    }
    let mut frames: Vec<FaceFrame> = Vec::new();
    for f in faces {
        let f = [f[0] as usize, f[1] as usize, f[2] as usize];
        let e1 = rest[f[1]] - rest[f[0]];
        let e2 = rest[f[2]] - rest[f[0]];
        let e3 = rest[f[2]] - rest[f[1]];
        let doubled_area = e1.cross(e2).length();
        let denom = (e1.length_sq() + e2.length_sq() + e3.length_sq()).max(1e-20);
        if 2.0 * 3f64.sqrt() * doubled_area / denom <= 1e-4 {
            continue;
        }
        let u = normalize_eps(e1, 1e-12);
        let n = normalize_eps(e1.cross(e2), 1e-12);
        let v = n.cross(u);
        // Columns are e1, e2 in the (u, v) frame; regularized like the reference (+1e-10 I).
        let (a, b, c, d) = (e1.dot(u) + 1e-10, e2.dot(u), e1.dot(v), e2.dot(v) + 1e-10);
        let det = a * d - b * c;
        frames.push(FaceFrame { f, inv: [[d / det, -b / det], [-c / det, a / det]] });
    }

    let (mut arap, mut aniso, mut area, mut count) = (0.0, 0.0, 0.0, 0usize);
    for p in posed {
        for fr in &frames {
            let e1 = p[fr.f[1]] - p[fr.f[0]];
            let e2 = p[fr.f[2]] - p[fr.f[0]];
            // G = [e1 e2] @ inv  (3x2)
            let g0 = e1 * fr.inv[0][0] + e2 * fr.inv[1][0];
            let g1 = e1 * fr.inv[0][1] + e2 * fr.inv[1][1];
            let (s1, s2) = singular_values_3x2(g0, g1);
            arap += 0.5 * ((s1 - 1.0).powi(2) + (s2 - 1.0).powi(2));
            aniso += s1 / s2.max(1e-8);
            area += (s1 * s2).max(1e-8).ln().abs();
            count += 1;
        }
    }

    let edges: Vec<(usize, usize, f64)> = unique_edges(faces)
        .into_iter()
        .map(|[i, j]| (i, j, rest[i].distance(rest[j]).max(1e-12)))
        .filter(|&(_, _, l)| l > 1e-7 * bbox_diag)
        .collect();
    let mut strain: Vec<f64> = Vec::with_capacity(edges.len() * posed.len());
    for p in posed {
        for &(i, j, l) in &edges {
            strain.push((p[i].distance(p[j]) / l - 1.0).abs());
        }
    }
    strain.sort_by(|a, b| a.total_cmp(b));

    let c = count.max(1) as f64;
    SurfaceMetrics {
        arap_membrane: arap / c,
        jacobian_anisotropy: aniso / c,
        log_area_change: area / c,
        edge_strain_mean: if strain.is_empty() { 0.0 } else { strain.iter().sum::<f64>() / strain.len() as f64 },
        edge_strain_p95: if strain.is_empty() { 0.0 } else { quantile_sorted(&strain, 0.95) },
        valid_faces: frames.len(),
        total_faces: faces.len(),
    }
}

/// Singular values `(s_max, s_min)` of the 3x2 matrix with columns `c0, c1`.
fn singular_values_3x2(c0: Vec3, c1: Vec3) -> (f64, f64) {
    let (a, b, d) = (c0.dot(c0), c0.dot(c1), c1.dot(c1));
    let mean = 0.5 * (a + d);
    let disc = (0.25 * (a - d) * (a - d) + b * b).sqrt();
    ((mean + disc).max(0.0).sqrt(), (mean - disc).max(0.0).sqrt())
}

fn bbox_diagonal(p: &[Vec3]) -> f64 {
    if p.is_empty() {
        return 0.0;
    }
    let (lo, hi) = p.iter().fold((p[0], p[0]), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    lo.distance(hi)
}

/// Skinning quality of one skinned mesh under plain LBS (the glTF / engine playback path).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SkinQualityReport {
    pub mesh: String,
    pub vertices: usize,
    pub joints: usize,
    pub pose: SkinPoseConfig,
    /// Per-vertex fragility summary; `fragility.mean` is the headline number.
    pub fragility: ScalarStats,
    pub stretch_var_mean: f64,
    pub normal_var_mean: f64,
    pub surface: SurfaceMetrics,
}

/// Fragility + surface metrics for `skinned` under `cfg` random poses, skinned with LBS.
pub fn skin_quality(rig: &RigGraph, skinned: &SkinnedMesh, cfg: &SkinPoseConfig) -> SkinQualityReport {
    let rest = deform_lbs(skinned, &rest_pose(rig));
    let posed: Vec<Vec<Vec3>> = sample_skin_poses(rig, skinned, cfg).iter().map(|tfs| deform_lbs(skinned, tfs)).collect();
    let faces = &skinned.mesh.indices;
    let (frag, stretch, normal) = fragility_per_vertex(&rest, faces, &posed);
    let mean = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    SkinQualityReport {
        mesh: skinned.name.clone(),
        vertices: rest.len(),
        joints: skinned.joint_links.len(),
        pose: *cfg,
        fragility: ScalarStats::of(&frag),
        stretch_var_mean: mean(&stretch),
        normal_var_mean: mean(&normal),
        surface: surface_metrics(&rest, faces, &posed),
    }
}

/// How much of the original weights' motion a weight edit keeps (1.0 = unchanged amplitude).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MotionPreservation {
    /// `||D_final||_F / ||D_initial||_F` over all poses and vertices (displacement from rest).
    pub global_amplitude_ratio: f64,
    /// Same, restricted to vertices in the top quartile of initial motion.
    pub high_motion_amplitude_ratio: f64,
    /// Same, restricted to blend vertices (initial max weight < 0.9).
    pub blend_amplitude_ratio: f64,
    /// Median over vertices of per-vertex amplitude ratios.
    pub vertex_median_amplitude_ratio: f64,
    /// Median over dominant-bone groups (>= 8 vertices) of centroid-displacement ratios.
    pub part_centroid_amplitude_ratio: f64,
    /// Mean per-vertex cosine between initial and final displacement trajectories.
    pub direction_cosine: f64,
    pub high_motion_direction_cosine: f64,
    /// `||X_final - X_initial||_F / ||D_initial||_F`.
    pub trajectory_nrmte: f64,
    /// Mean `|w_final - w_initial|` over vertices and joints (dense).
    pub weight_l1_change: f64,
}

/// Dense `[vertex][joint]` weights from glTF-style top-4 arrays.
pub fn dense_weights(skinned: &SkinnedMesh) -> Vec<Vec<f64>> {
    let nj = skinned.joint_links.len();
    skinned
        .joints
        .iter()
        .zip(&skinned.weights)
        .map(|(j, w)| {
            let mut row = vec![0.0; nj];
            for k in 0..4 {
                if (j[k] as usize) < nj {
                    row[j[k] as usize] += w[k] as f64;
                }
            }
            row
        })
        .collect()
}

/// Reference `motion_preservation_metrics` for two weightings of the same mesh and skeleton
/// (`initial` and `final` must share mesh, `joint_links` and inverse binds).
pub fn motion_preservation(
    rig: &RigGraph,
    initial: &SkinnedMesh,
    final_: &SkinnedMesh,
    cfg: &SkinPoseConfig,
) -> MotionPreservation {
    let rest = deform_lbs(initial, &rest_pose(rig));
    let poses = sample_skin_poses(rig, initial, cfg);
    let x0: Vec<Vec<Vec3>> = poses.iter().map(|tfs| deform_lbs(initial, tfs)).collect();
    let x1: Vec<Vec<Vec3>> = poses.iter().map(|tfs| deform_lbs(final_, tfs)).collect();
    let w0 = dense_weights(initial);
    let w1 = dense_weights(final_);
    motion_preservation_from_frames(&rest, &x0, &x1, &w0, &w1)
}

/// Motion metrics from precomputed deformations `x0[b][v]` (initial) and `x1[b][v]` (final).
pub fn motion_preservation_from_frames(
    rest: &[Vec3],
    x0: &[Vec<Vec3>],
    x1: &[Vec<Vec3>],
    w0: &[Vec<f64>],
    w1: &[Vec<f64>],
) -> MotionPreservation {
    let nv = rest.len();
    let amp = |x: &[Vec<Vec3>], v: usize| x.iter().map(|p| (p[v] - rest[v]).length_sq()).sum::<f64>().sqrt();
    let a0: Vec<f64> = (0..nv).map(|v| amp(x0, v)).collect();
    let a1: Vec<f64> = (0..nv).map(|v| amp(x1, v)).collect();

    let diag = bbox_diagonal(rest);
    let mut valid: Vec<bool> = a0.iter().map(|&a| a > 1e-5 * diag).collect();
    if !valid.iter().any(|&b| b) {
        valid = vec![true; nv];
    }
    let mut valid_amp: Vec<f64> = (0..nv).filter(|&v| valid[v]).map(|v| a0[v]).collect();
    valid_amp.sort_by(|a, b| a.total_cmp(b));
    let q75 = quantile_sorted(&valid_amp, 0.75);
    let high: Vec<bool> = (0..nv).map(|v| valid[v] && a0[v] >= q75).collect();
    let max_w0 = |v: usize| w0[v].iter().cloned().fold(0.0, f64::max);
    let mut blend: Vec<bool> = (0..nv).map(|v| valid[v] && max_w0(v) < 0.9).collect();
    if !blend.iter().any(|&b| b) {
        blend = valid.clone();
    }

    let ratio_over = |mask: &[bool]| {
        let num: f64 = (0..nv).filter(|&v| mask[v]).map(|v| a1[v] * a1[v]).sum();
        let den: f64 = (0..nv).filter(|&v| mask[v]).map(|v| a0[v] * a0[v]).sum();
        if den > 0.0 { (num / den).sqrt() } else { 1.0 }
    };
    let all = vec![true; nv];

    let mut vratios: Vec<f64> = (0..nv).filter(|&v| valid[v]).map(|v| a1[v] / a0[v].max(1e-12)).collect();
    vratios.sort_by(|a, b| a.total_cmp(b));

    // Part centroids by initial dominant bone.
    let nj = w0.first().map_or(0, |r| r.len());
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); nj];
    for v in 0..nv {
        let arg = w0[v]
            .iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |best, (j, &w)| if w > best.1 { (j, w) } else { best })
            .0;
        if nj > 0 {
            groups[arg].push(v);
        }
    }
    let centroid_amp = |x: &[Vec<Vec3>], g: &[usize]| {
        x.iter()
            .map(|p| {
                let c = g.iter().fold(Vec3::ZERO, |acc, &v| acc + (p[v] - rest[v])) / g.len() as f64;
                c.length_sq()
            })
            .sum::<f64>()
            .sqrt()
    };
    let mut part: Vec<f64> = groups
        .iter()
        .filter(|g| g.len() >= 8)
        .map(|g| centroid_amp(x1, g) / centroid_amp(x0, g).max(1e-12))
        .collect();
    part.sort_by(|a, b| a.total_cmp(b));

    let cosine = |v: usize| {
        let dot: f64 = x0.iter().zip(x1).map(|(p0, p1)| (p0[v] - rest[v]).dot(p1[v] - rest[v])).sum();
        dot / (a0[v] * a1[v]).max(1e-12)
    };
    let mean_cos = |mask: &[bool]| {
        let vs: Vec<usize> = (0..nv).filter(|&v| mask[v]).collect();
        if vs.is_empty() { 1.0 } else { vs.iter().map(|&v| cosine(v)).sum::<f64>() / vs.len() as f64 }
    };

    let diff_sq: f64 = x0.iter().zip(x1).flat_map(|(p0, p1)| p0.iter().zip(p1).map(|(a, b)| (*b - *a).length_sq())).sum();
    let disp_sq: f64 = a0.iter().map(|a| a * a).sum();

    let wl1 = {
        let n: usize = w0.iter().map(|r| r.len()).sum();
        let s: f64 = w0.iter().zip(w1).flat_map(|(r0, r1)| r0.iter().zip(r1).map(|(a, b)| (a - b).abs())).sum();
        if n > 0 { s / n as f64 } else { 0.0 }
    };

    MotionPreservation {
        global_amplitude_ratio: ratio_over(&all),
        high_motion_amplitude_ratio: ratio_over(&high),
        blend_amplitude_ratio: ratio_over(&blend),
        vertex_median_amplitude_ratio: if vratios.is_empty() { 1.0 } else { quantile_sorted(&vratios, 0.5) },
        part_centroid_amplitude_ratio: if part.is_empty() { 1.0 } else { quantile_sorted(&part, 0.5) },
        direction_cosine: mean_cos(&valid),
        high_motion_direction_cosine: mean_cos(&high),
        trajectory_nrmte: if disp_sq > 0.0 { (diff_sq / disp_sq).sqrt() } else { 0.0 },
        weight_l1_change: wl1,
    }
}

/// Per-model percentage reduction `100 * (1 - after / before)` (the paper's per-model form;
/// average these across models, never pooled means).
pub fn percent_reduction(before: f64, after: f64) -> f64 {
    if before.abs() < 1e-300 { 0.0 } else { 100.0 * (1.0 - after / before) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gvb::{bind_geodesic_voxel, GvbConfig};
    use bonedry_core::{Axis, DeformMode, TriMesh};
    use std::sync::Arc;

    fn twist_arm() -> (RigGraph, SkinnedMesh) {
        let mut rig = RigGraph::new("twist_arm");
        let b0 = rig.add_bone_world("upper", None, Vec3::ZERO, Vec3::new(0.0, 0.0, 0.4), None);
        let b1 = rig.add_bone_world("lower", Some(b0), Vec3::new(0.0, 0.0, 0.4), Vec3::new(0.0, 0.0, 0.8), None);
        let mesh = Arc::new(
            TriMesh::make_capsule("arm_cap", 0.09, 0.64, 24, 5, Axis::Z)
                .transformed(&Transform::from_pos(Vec3::new(0.0, 0.0, 0.4))),
        );
        let cfg = GvbConfig { resolution: 32, stiffness: 0.35, compute_cor: false, deform_mode: DeformMode::Lbs };
        let (skinned, _) = bind_geodesic_voxel(&rig, mesh, Transform::IDENTITY, &[b0, b1], &cfg).unwrap();
        (rig, skinned)
    }

    #[test]
    fn splitmix_matches_reference_vector() {
        // Reference outputs of SplitMix64 seeded with 0 (Vigna's splitmix64.c).
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn root_fixed_and_children_follow_parents() {
        let (rig, sm) = twist_arm();
        let cfg = SkinPoseConfig { n_poses: 8, ..Default::default() };
        let parents = skin_joint_parents(&rig, &sm);
        assert_eq!(parents.iter().filter(|p| p.is_none()).count(), 1);
        for pose in sample_skin_poses(&rig, &sm, &cfg) {
            for (k, lid) in sm.joint_links.iter().enumerate() {
                let rest = rig.links[lid.0].rest_world;
                match parents[k] {
                    None => assert_eq!(pose[lid.0], rest),
                    Some(p) => {
                        // Child head stays attached where the parent carries it.
                        let pl = sm.joint_links[p];
                        let expect = pose[pl.0].transform_point(rig.links[pl.0].rest_world.inverse_rigid().transform_point(rest.pos));
                        assert!(pose[lid.0].pos.distance(expect) < 1e-12);
                        let ang = pose[lid.0].rot.angle_between(pose[pl.0].rot.mul(rig.links[pl.0].rest_world.rot.conjugate()).mul(rest.rot));
                        assert!(ang <= cfg.max_angle + 1e-9, "local angle {ang} exceeds max");
                    }
                }
            }
        }
    }

    #[test]
    fn rigid_motion_is_metric_free() {
        // Every vertex bound 100% to the root: random poses never move the mesh.
        let (rig, mut sm) = twist_arm();
        for (j, w) in sm.joints.iter_mut().zip(sm.weights.iter_mut()) {
            *j = [0, 0, 0, 0];
            *w = [1.0, 0.0, 0.0, 0.0];
        }
        let r = skin_quality(&rig, &sm, &SkinPoseConfig::default());
        assert!(r.fragility.max < 1e-12, "{:?}", r.fragility);
        assert!(r.surface.arap_membrane < 1e-12);
        assert!((r.surface.jacobian_anisotropy - 1.0).abs() < 1e-6);
        // Only the reference's +1e-10 I regularizer of the rest edge matrix remains.
        assert!(r.surface.log_area_change < 1e-6, "{:?}", r.surface);
        assert!(r.surface.valid_faces > 0);
    }

    #[test]
    fn lbs_twist_arm_is_fragile_and_deterministic() {
        let (rig, sm) = twist_arm();
        let cfg = SkinPoseConfig::default();
        let a = skin_quality(&rig, &sm, &cfg);
        let b = skin_quality(&rig, &sm, &cfg);
        assert_eq!(a, b);
        assert!(a.fragility.mean > 0.0 && a.surface.arap_membrane > 0.0);
        assert!(a.surface.jacobian_anisotropy > 1.0 && a.surface.log_area_change > 0.0);
        let c = skin_quality(&rig, &sm, &SkinPoseConfig { seed: 7, ..cfg });
        assert_ne!(a.fragility, c.fragility);
    }

    #[test]
    fn identical_weights_preserve_motion_exactly() {
        let (rig, sm) = twist_arm();
        let m = motion_preservation(&rig, &sm, &sm, &SkinPoseConfig { n_poses: 64, ..Default::default() });
        for r in [m.global_amplitude_ratio, m.high_motion_amplitude_ratio, m.blend_amplitude_ratio, m.vertex_median_amplitude_ratio, m.part_centroid_amplitude_ratio, m.direction_cosine] {
            assert!((r - 1.0).abs() < 1e-9, "{m:?}");
        }
        assert!(m.trajectory_nrmte < 1e-12 && m.weight_l1_change == 0.0);
    }

    #[test]
    fn draining_weight_to_root_shrinks_motion() {
        // Move half of every vertex's non-root weight onto the fixed root: motion must shrink.
        let (rig, sm) = twist_arm();
        let mut drained = sm.clone();
        for (j, w) in drained.joints.iter_mut().zip(drained.weights.iter_mut()) {
            let mut dense = [0.0f32; 2];
            for k in 0..4 {
                dense[j[k] as usize] += w[k];
            }
            let moved = 0.5 * dense[1];
            *j = [0, 1, 0, 0];
            *w = [dense[0] + moved, dense[1] - moved, 0.0, 0.0];
        }
        let m = motion_preservation(&rig, &sm, &drained, &SkinPoseConfig { n_poses: 64, ..Default::default() });
        assert!(m.global_amplitude_ratio < 0.95, "{m:?}");
        assert!(m.trajectory_nrmte > 0.05 && m.weight_l1_change > 0.0);
    }

    #[test]
    fn percent_reduction_is_per_model_form() {
        assert!((percent_reduction(0.2, 0.15) - 25.0).abs() < 1e-12);
        assert_eq!(percent_reduction(0.0, 1.0), 0.0);
    }
}
