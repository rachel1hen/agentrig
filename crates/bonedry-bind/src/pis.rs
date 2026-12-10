//! PIS: Pose-Interpolation Smoothness skinning-weight refinement (Yin, Lei & Liu, NeurIPS 2026,
//! MIT, github.com/Fugtemypt123/PIS), ported from `scripts/rebuttal_2026/pis_rebuttal_core.py`
//! (`PISRefiner`) with a closed-form gradient instead of autograd.
//!
//! For a pose pair `(R1, R2)` of per-joint local rotations and their per-joint geodesic midpoint
//! `Rm`, LBS gives `S(R) = sum_j w_ij M_j(R) v_i`. The residual is
//! `r_i = S_i(Rm) - (S_i(R1) + S_i(R2)) / 2 = sum_j w_ij D_j v_i` with
//! `D_j = M_j(Rm) - (M_j(R1) + M_j(R2)) / 2`. The objective is
//!
//! `L = mean_{pairs, verts} |r_i|^2 + smooth * mean_edges |w_a - w_b|^2 + attach * mean_v |w - w0|^2`
//!
//! over `w = softmax(logits)`, `logits0 = ln(max(w0, 1e-8))`. Adam (torch defaults) with
//! global grad-norm clipping to 1.0. Fresh pairs every step. From `warmup` on, every 10 steps
//! and at the end, the objective on fixed validation pairs picks the best weights so far.
//! The initial weights are the first candidate. Output weights are dense; callers prune to
//! glTF top-4.

use crate::skin_metrics::{dense_weights, unique_edges, SkinSkeleton, SplitMix64};
use bonedry_core::{Quat, RigGraph, SkinnedMesh, Transform, Vec3};
use serde::{Deserialize, Serialize};

/// Reference defaults (`PISRefiner.__init__` / `.refine`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PisConfig {
    pub n_pairs: usize,
    /// Max per-joint rotation angle (radians) of each pose in a pair.
    pub max_angle: f64,
    pub lr: f64,
    pub smooth_weight: f64,
    pub attach_weight: f64,
    pub n_iterations: usize,
    pub warmup: usize,
    pub seed: u64,
}

impl Default for PisConfig {
    fn default() -> Self {
        Self {
            n_pairs: 16,
            max_angle: 0.5,
            lr: 0.05,
            smooth_weight: 2.0,
            attach_weight: 0.0,
            n_iterations: 500,
            warmup: 50,
            seed: 2026,
        }
    }
}

/// Seed offset of the fixed validation pairs (reference: `step = 10_000_000`).
const VALIDATION_STEP: u64 = 10_000_000;

/// Objective terms at one weighting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PisObjective {
    pub pis: f64,
    pub smooth: f64,
    pub attach: f64,
    pub total: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PisOutcome {
    /// Dense `[vertex][joint]` weights of the best checkpoint.
    pub weights: Vec<Vec<f64>>,
    pub initial: PisObjective,
    pub best: PisObjective,
    /// Step (1-based) of the best checkpoint; 0 = the initial weights were never beaten.
    pub best_step: usize,
    pub steps: usize,
}

/// 3x4 affine matrix (rows) for fast `M p`.
#[derive(Debug, Clone, Copy)]
struct Affine([[f64; 4]; 3]);

impl Affine {
    fn from_transform(tf: &Transform) -> Self {
        let t = tf.transform_point(Vec3::ZERO);
        let cx = tf.transform_point(Vec3::X) - t;
        let cy = tf.transform_point(Vec3::Y) - t;
        let cz = tf.transform_point(Vec3::Z) - t;
        Self([[cx.x, cy.x, cz.x, t.x], [cx.y, cy.y, cz.y, t.y], [cx.z, cy.z, cz.z, t.z]])
    }

    fn apply(&self, p: Vec3) -> Vec3 {
        let r = |row: &[f64; 4]| row[0] * p.x + row[1] * p.y + row[2] * p.z + row[3];
        Vec3::new(r(&self.0[0]), r(&self.0[1]), r(&self.0[2]))
    }

    fn mid_residual(mid: &Self, a: &Self, b: &Self) -> Self {
        let mut out = [[0.0; 4]; 3];
        for (r, row) in out.iter_mut().enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                *x = mid.0[r][c] - 0.5 * (a.0[r][c] + b.0[r][c]);
            }
        }
        Self(out)
    }
}

/// The skinned mesh, skeleton and initial weights PIS optimizes over.
pub struct PisProblem {
    skel: SkinSkeleton,
    ibm: Vec<Transform>,
    /// Mesh-local rest vertices (the space `inverse_bind_transforms` map from).
    verts: Vec<Vec3>,
    edges: Vec<[usize; 2]>,
    w0: Vec<Vec<f64>>,
}

impl PisProblem {
    pub fn new(rig: &RigGraph, skinned: &SkinnedMesh) -> Self {
        Self {
            skel: SkinSkeleton::new(rig, skinned),
            ibm: skinned.inverse_bind_transforms.clone(),
            verts: skinned.mesh.positions.clone(),
            edges: unique_edges(&skinned.mesh.indices),
            w0: dense_weights(skinned),
        }
    }

    pub fn initial_weights(&self) -> &[Vec<f64>] {
        &self.w0
    }

    fn skin_affines(&self, rots: &[Quat]) -> Vec<Affine> {
        self.skel
            .posed(rots)
            .iter()
            .zip(&self.ibm)
            .map(|(p, ibm)| Affine::from_transform(&p.compose(ibm)))
            .collect()
    }

    /// `D_j` per pair for the pairs of reference step `step` (seeds `seed + 2 step`, `+1`).
    fn pair_residual_mats(&self, cfg: &PisConfig, step: u64) -> Vec<Vec<Affine>> {
        let mut rng1 = SplitMix64::new(cfg.seed.wrapping_add(2 * step));
        let mut rng2 = SplitMix64::new(cfg.seed.wrapping_add(2 * step + 1));
        let r1: Vec<Vec<Quat>> = (0..cfg.n_pairs).map(|_| self.skel.draw_pose(&mut rng1, cfg.max_angle)).collect();
        let r2: Vec<Vec<Quat>> = (0..cfg.n_pairs).map(|_| self.skel.draw_pose(&mut rng2, cfg.max_angle)).collect();
        r1.iter()
            .zip(&r2)
            .map(|(a, b)| {
                // Per-joint geodesic midpoint (= polar projection of (R1 + R2) / 2, angle < pi).
                let mid: Vec<Quat> = a.iter().zip(b).map(|(qa, qb)| qa.slerp(*qb, 0.5)).collect();
                let (ma, mb, mm) = (self.skin_affines(a), self.skin_affines(b), self.skin_affines(&mid));
                (0..ma.len()).map(|j| Affine::mid_residual(&mm[j], &ma[j], &mb[j])).collect()
            })
            .collect()
    }

    /// Objective (and optionally its gradient w.r.t. the weights) on precomputed pair matrices.
    fn objective(&self, w: &[Vec<f64>], pairs: &[Vec<Affine>], cfg: &PisConfig, grad: Option<&mut [Vec<f64>]>) -> PisObjective {
        let nv = self.verts.len();
        let nj = self.skel.len();
        let mut grad = grad;
        let denom_pis = (pairs.len() * nv).max(1) as f64;
        let mut pis = 0.0;
        let mut d = vec![Vec3::ZERO; nj];
        for mats in pairs {
            for v in 0..nv {
                let p = self.verts[v];
                let mut r = Vec3::ZERO;
                for j in 0..nj {
                    d[j] = mats[j].apply(p);
                    r += d[j] * w[v][j];
                }
                pis += r.length_sq();
                if let Some(g) = grad.as_deref_mut() {
                    let s = 2.0 / denom_pis;
                    for j in 0..nj {
                        g[v][j] += s * r.dot(d[j]);
                    }
                }
            }
        }
        pis /= denom_pis;

        let ne = self.edges.len().max(1) as f64;
        let mut smooth = 0.0;
        for &[a, b] in &self.edges {
            for j in 0..nj {
                let diff = w[a][j] - w[b][j];
                smooth += diff * diff;
                if let Some(g) = grad.as_deref_mut() {
                    let s = cfg.smooth_weight * 2.0 * diff / ne;
                    g[a][j] += s;
                    g[b][j] -= s;
                }
            }
        }
        smooth /= ne;

        let mut attach = 0.0;
        if cfg.attach_weight != 0.0 {
            for v in 0..nv {
                for j in 0..nj {
                    let diff = w[v][j] - self.w0[v][j];
                    attach += diff * diff;
                    if let Some(g) = grad.as_deref_mut() {
                        g[v][j] += cfg.attach_weight * 2.0 * diff / nv.max(1) as f64;
                    }
                }
            }
            attach /= nv.max(1) as f64;
        }

        PisObjective { pis, smooth, attach, total: pis + cfg.smooth_weight * smooth + cfg.attach_weight * attach }
    }

    /// Objective of `w` on the pairs of reference step `step` (validation: [`VALIDATION_STEP`]).
    pub fn objective_at(&self, w: &[Vec<f64>], cfg: &PisConfig, step: u64) -> PisObjective {
        self.objective(w, &self.pair_residual_mats(cfg, step), cfg, None)
    }

    /// Objective and weight-gradient on the pairs of reference step `step` (for testing).
    pub fn objective_and_grad(&self, w: &[Vec<f64>], cfg: &PisConfig, step: u64) -> (PisObjective, Vec<Vec<f64>>) {
        let mut g = vec![vec![0.0; self.skel.len()]; self.verts.len()];
        let o = self.objective(w, &self.pair_residual_mats(cfg, step), cfg, Some(&mut g));
        (o, g)
    }

    /// Run the refiner.
    pub fn refine(&self, cfg: &PisConfig) -> PisOutcome {
        let nv = self.verts.len();
        let nj = self.skel.len();
        let mut logits: Vec<Vec<f64>> = self.w0.iter().map(|r| r.iter().map(|&w| w.max(1e-8).ln()).collect()).collect();
        let mut w = softmax_rows(&logits);
        let val = self.pair_residual_mats(cfg, VALIDATION_STEP);
        let initial = self.objective(&w, &val, cfg, None);
        let mut best = (initial, w.clone(), 0usize);

        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let mut m = vec![vec![0.0; nj]; nv];
        let mut s2 = vec![vec![0.0; nj]; nv];
        let warmup = cfg.warmup.min(cfg.n_iterations / 2);
        let mut g = vec![vec![0.0; nj]; nv];
        for step in 0..cfg.n_iterations {
            for row in g.iter_mut() {
                row.iter_mut().for_each(|x| *x = 0.0);
            }
            let pairs = self.pair_residual_mats(cfg, step as u64);
            self.objective(&w, &pairs, cfg, Some(&mut g));

            // Softmax backprop: dL/dl = w * (g - <g, w>).
            let mut gl: Vec<Vec<f64>> = w
                .iter()
                .zip(&g)
                .map(|(wr, gr)| {
                    let dot: f64 = wr.iter().zip(gr).map(|(a, b)| a * b).sum();
                    wr.iter().zip(gr).map(|(a, b)| a * (b - dot)).collect()
                })
                .collect();
            let norm = gl.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1.0 {
                let s = 1.0 / (norm + 1e-6);
                gl.iter_mut().flatten().for_each(|x| *x *= s);
            }
            let t = (step + 1) as i32;
            let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
            for v in 0..nv {
                for j in 0..nj {
                    let gj = gl[v][j];
                    m[v][j] = b1 * m[v][j] + (1.0 - b1) * gj;
                    s2[v][j] = b2 * s2[v][j] + (1.0 - b2) * gj * gj;
                    logits[v][j] -= cfg.lr * (m[v][j] / c1) / ((s2[v][j] / c2).sqrt() + eps);
                }
            }
            w = softmax_rows(&logits);

            let done = step + 1;
            if done >= warmup.max(1) && (done % 10 == 0 || done == cfg.n_iterations) {
                let o = self.objective(&w, &val, cfg, None);
                if o.total < best.0.total {
                    best = (o, w.clone(), done);
                }
            }
        }
        PisOutcome { weights: best.1, initial, best: best.0, best_step: best.2, steps: cfg.n_iterations }
    }
}

fn softmax_rows(logits: &[Vec<f64>]) -> Vec<Vec<f64>> {
    logits
        .iter()
        .map(|r| {
            let mx = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = r.iter().map(|x| (x - mx).exp()).collect();
            let s: f64 = e.iter().sum();
            e.into_iter().map(|x| x / s).collect()
        })
        .collect()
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
        let b2 = rig.add_bone_world("hand", Some(b1), Vec3::new(0.0, 0.0, 0.8), Vec3::new(0.0, 0.0, 0.95), None);
        let mesh = Arc::new(
            TriMesh::make_capsule("arm_cap", 0.09, 0.8, 12, 3, Axis::Z)
                .transformed(&Transform::from_pos(Vec3::new(0.0, 0.0, 0.48))),
        );
        let cfg = GvbConfig { resolution: 24, stiffness: 0.6, compute_cor: false, deform_mode: DeformMode::Lbs };
        let (sm, _) = bind_geodesic_voxel(&rig, mesh, Transform::IDENTITY, &[b0, b1, b2], &cfg).unwrap();
        (rig, sm)
    }

    fn small() -> PisConfig {
        PisConfig { n_pairs: 4, n_iterations: 40, warmup: 10, attach_weight: 0.1, ..Default::default() }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let (rig, sm) = twist_arm();
        let prob = PisProblem::new(&rig, &sm);
        let cfg = small();
        // A generic interior point (not the sparse GVB weights) so every term is active.
        let w: Vec<Vec<f64>> = prob.w0.iter().enumerate().map(|(v, r)| {
            let raw: Vec<f64> = r.iter().enumerate().map(|(j, x)| x + 0.1 + 0.05 * (((v * 7 + j * 3) % 5) as f64)).collect();
            let s: f64 = raw.iter().sum();
            raw.into_iter().map(|x| x / s).collect()
        }).collect();
        let (_, g) = prob.objective_and_grad(&w, &cfg, 3);
        let h = 1e-6;
        let mut worst: f64 = 0.0;
        for &(v, j) in &[(0usize, 0usize), (5, 1), (40, 2), (prob.verts.len() / 2, 1), (prob.verts.len() - 1, 0)] {
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[v][j] += h;
            wm[v][j] -= h;
            let fd = (prob.objective_at(&wp, &cfg, 3).total - prob.objective_at(&wm, &cfg, 3).total) / (2.0 * h);
            let rel = (fd - g[v][j]).abs() / fd.abs().max(g[v][j].abs()).max(1e-12);
            worst = worst.max(rel);
        }
        assert!(worst < 1e-5, "worst relative gradient error {worst}");
    }

    #[test]
    fn static_root_binding_has_zero_pis_residual() {
        // Prop. 1(ii) of the paper: a bone that never moves gives a zero-residual minimizer.
        let (rig, sm) = twist_arm();
        let prob = PisProblem::new(&rig, &sm);
        let mut w = prob.w0.clone();
        for row in w.iter_mut() {
            row.iter_mut().enumerate().for_each(|(j, x)| *x = if j == 0 { 1.0 } else { 0.0 });
        }
        let o = prob.objective_at(&w, &PisConfig::default(), 0);
        assert!(o.pis < 1e-24 && o.smooth == 0.0, "{o:?}");
    }

    #[test]
    fn midpoint_residual_vanishes_for_identical_pairs() {
        let (rig, sm) = twist_arm();
        let prob = PisProblem::new(&rig, &sm);
        let rots = prob.skel.draw_pose(&mut SplitMix64::new(9), 0.5);
        let a = prob.skin_affines(&rots);
        let mid: Vec<Quat> = rots.iter().map(|q| q.slerp(*q, 0.5)).collect();
        let m = prob.skin_affines(&mid);
        for j in 0..a.len() {
            let d = Affine::mid_residual(&m[j], &a[j], &a[j]);
            assert!(d.0.iter().flatten().all(|x| x.abs() < 1e-12));
        }
    }

    #[test]
    fn refine_lowers_validation_objective_deterministically() {
        let (rig, sm) = twist_arm();
        let prob = PisProblem::new(&rig, &sm);
        let cfg = small();
        let a = prob.refine(&cfg);
        assert!(a.best.total <= a.initial.total);
        assert!(a.best_step > 0, "40 Adam steps should beat the initial weights: {a:?}");
        for row in &a.weights {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9 && row.iter().all(|&x| x > 0.0));
        }
        assert_eq!(a, prob.refine(&cfg));
    }
}
