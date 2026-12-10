//! Opt-in, gated refinement of exported (glTF top-4, LBS) skin weights.
//!
//! * [`RefineMethod::Smooth`] is the RFC's smoothing-only baseline: Jacobi iterations of the
//!   uniform edge Laplacian on the dense weights, i.e. the smoothness term PIS adds to its loss
//!   (`mean_edges |w_i - w_j|^2`), without the pose-interpolation term. Candidates at
//!   1, 2, 4, ... iterations are scored and the best one that passes the gate is kept.
//! * [`RefineMethod::Pis`] runs the PIS refiner ([`crate::pis`]) and, with the gate on, keeps
//!   its result only if it also beats the gated smoothing baseline's fragility reduction by
//!   more than `pis_margin_pct` points.
//!
//! Every candidate is re-pruned to 4 influences and scored with [`crate::skin_metrics`]. The
//! gate keeps new weights only when motion is preserved (global and high-motion amplitude
//! ratios inside `motion_band`) and fragility, ARAP energy and area distortion all drop.
//! Otherwise the original weights are returned untouched.

use crate::cor::compute_cor_centers;
use crate::pis::{PisConfig, PisProblem};
use crate::skin_metrics::{
    dense_weights, motion_preservation, percent_reduction, skin_quality, unique_edges,
    MotionPreservation, SkinPoseConfig, SkinQualityReport,
};
use bonedry_core::{RigGraph, SkinnedMesh};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RefineMethod {
    /// Uniform-Laplacian weight smoothing (smoothing-only baseline).
    Smooth,
    /// PIS pose-interpolation smoothness refinement, gated against the smoothing baseline.
    Pis,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RefineConfig {
    pub method: RefineMethod,
    /// Keep the result only if it passes the motion + improvement gate.
    pub gate: bool,
    /// Largest smoothing iteration count tried (candidates are 1, 2, 4, ... up to this).
    pub max_iterations: usize,
    /// Jacobi step `w <- (1 - step) w + step * mean(neighbours)`, in `(0, 1]`.
    pub step: f64,
    /// Poses for fragility / surface metrics.
    pub quality_poses: SkinPoseConfig,
    /// Held-out poses for motion preservation.
    pub motion_poses: SkinPoseConfig,
    /// Accepted range of global and high-motion amplitude ratios.
    pub motion_band: (f64, f64),
    /// Minimum fragility reduction (percent) required to accept.
    pub min_fragility_reduction_pct: f64,
    /// PIS refiner settings (`method = Pis`).
    pub pis: PisConfig,
    /// Points by which PIS must beat the smoothing baseline's fragility reduction.
    pub pis_margin_pct: f64,
}

impl Default for RefineConfig {
    fn default() -> Self {
        Self {
            method: RefineMethod::Smooth,
            gate: true,
            max_iterations: 32,
            step: 0.5,
            quality_poses: SkinPoseConfig { n_poses: 16, max_angle: 0.5, seed: 0 },
            motion_poses: SkinPoseConfig { n_poses: 64, max_angle: 0.5, seed: 1 },
            motion_band: (0.95, 1.05),
            min_fragility_reduction_pct: 0.0,
            pis: PisConfig::default(),
            pis_margin_pct: 0.0,
        }
    }
}

/// One scored candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefineCandidate {
    /// Smoothing iterations, or the PIS checkpoint step (0 = initial weights).
    pub iterations: usize,
    pub fragility: f64,
    pub arap_membrane: f64,
    pub log_area_change: f64,
    pub global_amplitude_ratio: f64,
    pub high_motion_amplitude_ratio: f64,
    pub motion_ok: bool,
    pub improves: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefineReport {
    pub mesh: String,
    pub method: RefineMethod,
    /// True when the returned weights differ from the input.
    pub applied: bool,
    /// Iteration count of the chosen candidate (0 when nothing was applied).
    pub iterations: usize,
    pub before: SkinQualityReport,
    pub after: SkinQualityReport,
    pub motion: MotionPreservation,
    pub fragility_reduction_pct: f64,
    pub arap_reduction_pct: f64,
    pub area_reduction_pct: f64,
    /// `method = Pis`: fragility reduction of the gated smoothing baseline (0 if it declined).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_fragility_reduction_pct: Option<f64>,
    pub candidates: Vec<RefineCandidate>,
    pub reason: String,
}

/// A scored candidate: summary, mesh, quality and motion vs the original weights.
pub type Scored = (RefineCandidate, SkinnedMesh, SkinQualityReport, MotionPreservation);

/// Score `cand` against `original` (whose quality is `before`) under `cfg`'s gate.
pub fn score(
    rig: &RigGraph,
    original: &SkinnedMesh,
    before: &SkinQualityReport,
    cand: SkinnedMesh,
    iterations: usize,
    cfg: &RefineConfig,
) -> Scored {
    let q = skin_quality(rig, &cand, &cfg.quality_poses);
    let m = motion_preservation(rig, original, &cand, &cfg.motion_poses);
    let in_band = |r: f64| r >= cfg.motion_band.0 && r <= cfg.motion_band.1;
    let motion_ok = in_band(m.global_amplitude_ratio) && in_band(m.high_motion_amplitude_ratio);
    let improves = percent_reduction(before.fragility.mean, q.fragility.mean) > cfg.min_fragility_reduction_pct
        && q.surface.arap_membrane < before.surface.arap_membrane
        && q.surface.log_area_change < before.surface.log_area_change;
    let c = RefineCandidate {
        iterations,
        fragility: q.fragility.mean,
        arap_membrane: q.surface.arap_membrane,
        log_area_change: q.surface.log_area_change,
        global_amplitude_ratio: m.global_amplitude_ratio,
        high_motion_amplitude_ratio: m.high_motion_amplitude_ratio,
        motion_ok,
        improves,
    };
    (c, cand, q, m)
}

/// Refine `skinned`'s weights for `rig`. Returns the (possibly unchanged) mesh and a report.
pub fn refine_skin(rig: &RigGraph, skinned: &SkinnedMesh, cfg: &RefineConfig) -> (SkinnedMesh, RefineReport) {
    let before = skin_quality(rig, skinned, &cfg.quality_poses);
    let identity_motion = motion_preservation(rig, skinned, skinned, &cfg.motion_poses);
    let unchanged = |candidates: Vec<RefineCandidate>, baseline: Option<f64>, reason: String| {
        let report = RefineReport {
            mesh: skinned.name.clone(),
            method: cfg.method,
            applied: false,
            iterations: 0,
            after: before.clone(),
            before: before.clone(),
            motion: identity_motion,
            fragility_reduction_pct: 0.0,
            arap_reduction_pct: 0.0,
            area_reduction_pct: 0.0,
            baseline_fragility_reduction_pct: baseline,
            candidates,
            reason,
        };
        (skinned.clone(), report)
    };
    let applied = |s: Scored, candidates: Vec<RefineCandidate>, baseline: Option<f64>, reason: String| {
        let (c, mesh, after, motion) = s;
        let report = RefineReport {
            mesh: skinned.name.clone(),
            method: cfg.method,
            applied: true,
            iterations: c.iterations,
            fragility_reduction_pct: percent_reduction(before.fragility.mean, after.fragility.mean),
            arap_reduction_pct: percent_reduction(before.surface.arap_membrane, after.surface.arap_membrane),
            area_reduction_pct: percent_reduction(before.surface.log_area_change, after.surface.log_area_change),
            before: before.clone(),
            after,
            motion,
            baseline_fragility_reduction_pct: baseline,
            candidates,
            reason,
        };
        (mesh, report)
    };
    if skinned.joint_links.len() < 2 || skinned.mesh.indices.is_empty() {
        return unchanged(Vec::new(), None, "nothing to refine (fewer than 2 joints or no faces)".into());
    }

    if cfg.method == RefineMethod::Pis {
        let smooth_cfg = RefineConfig { method: RefineMethod::Smooth, gate: true, ..*cfg };
        let baseline = refine_skin(rig, skinned, &smooth_cfg).1.fragility_reduction_pct;
        let out = PisProblem::new(rig, skinned).refine(&cfg.pis);
        let s = score(rig, skinned, &before, with_dense_weights(skinned, &out.weights), out.best_step, cfg);
        let reduction = percent_reduction(before.fragility.mean, s.2.fragility.mean);
        let beats = reduction > baseline + cfg.pis_margin_pct;
        let candidates = vec![s.0.clone()];
        if !cfg.gate {
            return applied(s, candidates, Some(baseline), format!("gate off: applied PIS (checkpoint step {})", out.best_step));
        }
        let failed: Vec<&str> = [
            (!s.0.motion_ok, "motion out of band"),
            (!s.0.improves, "fragility, ARAP and area did not all drop"),
            (!beats, "did not beat the smoothing baseline"),
        ]
        .iter()
        .filter(|(f, _)| *f)
        .map(|(_, why)| *why)
        .collect();
        if !failed.is_empty() {
            return unchanged(
                candidates,
                Some(baseline),
                format!(
                    "gate: PIS {} (PIS {reduction:.1}% vs smoothing {baseline:.1}% fragility reduction); original weights kept",
                    failed.join(", ")
                ),
            );
        }
        let reason = format!("gate passed: PIS {reduction:.1}% vs smoothing {baseline:.1}% fragility reduction, motion in band");
        return applied(s, candidates, Some(baseline), reason);
    }

    let schedule: Vec<usize> = std::iter::successors(Some(1usize), |n| n.checked_mul(2))
        .take_while(|&n| n <= cfg.max_iterations.max(1))
        .collect();
    let step = cfg.step.clamp(1e-6, 1.0);
    let neighbours = vertex_neighbours(skinned);
    let mut dense = dense_weights(skinned);

    let mut scored: Vec<Scored> = Vec::new();
    let mut done = 0usize;
    for &n in &schedule {
        while done < n {
            dense = smooth_once(&dense, &neighbours, step);
            done += 1;
        }
        scored.push(score(rig, skinned, &before, with_dense_weights(skinned, &dense), n, cfg));
    }

    let pick = if cfg.gate {
        scored
            .iter()
            .enumerate()
            .filter(|(_, s)| s.0.motion_ok && s.0.improves)
            .min_by(|a, b| a.1 .0.fragility.total_cmp(&b.1 .0.fragility))
            .map(|(i, _)| i)
    } else {
        scored.len().checked_sub(1)
    };
    let candidates: Vec<RefineCandidate> = scored.iter().map(|s| s.0.clone()).collect();
    let Some(i) = pick else {
        let reason = if candidates.iter().any(|c| c.improves) {
            "gate: every improving candidate moved motion out of band; original weights kept"
        } else {
            "gate: no candidate lowered fragility, ARAP and area together; original weights kept"
        };
        return unchanged(candidates, None, reason.into());
    };
    let s = scored.swap_remove(i);
    let reason = if cfg.gate {
        format!("gate passed at {} iterations (lowest fragility in motion band)", s.0.iterations)
    } else {
        format!("gate off: applied {} iterations", s.0.iterations)
    };
    applied(s, candidates, None, reason)
}

fn vertex_neighbours(skinned: &SkinnedMesh) -> Vec<Vec<usize>> {
    let mut nb = vec![Vec::new(); skinned.mesh.positions.len()];
    for [i, j] in unique_edges(&skinned.mesh.indices) {
        nb[i].push(j);
        nb[j].push(i);
    }
    nb
}

fn smooth_once(w: &[Vec<f64>], nb: &[Vec<usize>], step: f64) -> Vec<Vec<f64>> {
    w.iter()
        .enumerate()
        .map(|(v, row)| {
            if nb[v].is_empty() {
                return row.clone();
            }
            let inv = 1.0 / nb[v].len() as f64;
            row.iter()
                .enumerate()
                .map(|(j, &x)| (1.0 - step) * x + step * inv * nb[v].iter().map(|&u| w[u][j]).sum::<f64>())
                .collect()
        })
        .collect()
}

/// Copy of `skinned` with dense weights pruned to the top 4 influences (ties to the lower
/// joint index), renormalized, and CoR centers recomputed when the input had them.
pub fn with_dense_weights(skinned: &SkinnedMesh, dense: &[Vec<f64>]) -> SkinnedMesh {
    let mut out = skinned.clone();
    for (v, row) in dense.iter().enumerate() {
        let mut idx: Vec<usize> = (0..row.len()).collect();
        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        let top: Vec<usize> = idx.into_iter().take(4).filter(|&j| row[j] > 0.0).collect();
        let sum: f64 = top.iter().map(|&j| row[j]).sum();
        let mut joints = [0u16; 4];
        let mut weights = [0f32; 4];
        if sum > 0.0 {
            for (k, &j) in top.iter().enumerate() {
                joints[k] = j as u16;
                weights[k] = (row[j] / sum) as f32;
            }
        } else {
            joints = skinned.joints[v];
            weights = skinned.weights[v];
        }
        out.joints[v] = joints;
        out.weights[v] = weights;
    }
    if skinned.cor_centers.is_some() {
        out.cor_centers = Some(compute_cor_centers(&out));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gvb::{bind_geodesic_voxel, GvbConfig};
    use bonedry_core::{Axis, DeformMode, Transform, TriMesh, Vec3};
    use std::sync::Arc;

    fn twist_arm(stiffness: f64, cor: bool) -> (RigGraph, SkinnedMesh) {
        let mut rig = RigGraph::new("twist_arm");
        let b0 = rig.add_bone_world("upper", None, Vec3::ZERO, Vec3::new(0.0, 0.0, 0.4), None);
        let b1 = rig.add_bone_world("lower", Some(b0), Vec3::new(0.0, 0.0, 0.4), Vec3::new(0.0, 0.0, 0.8), None);
        let mesh = Arc::new(
            TriMesh::make_capsule("arm_cap", 0.09, 0.64, 24, 5, Axis::Z)
                .transformed(&Transform::from_pos(Vec3::new(0.0, 0.0, 0.4))),
        );
        let cfg = GvbConfig { resolution: 32, stiffness, compute_cor: cor, deform_mode: DeformMode::Lbs };
        let (sm, _) = bind_geodesic_voxel(&rig, mesh, Transform::IDENTITY, &[b0, b1], &cfg).unwrap();
        (rig, sm)
    }

    fn quick() -> RefineConfig {
        RefineConfig {
            max_iterations: 8,
            quality_poses: SkinPoseConfig { n_poses: 8, ..Default::default() },
            motion_poses: SkinPoseConfig { n_poses: 16, seed: 1, ..Default::default() },
            ..Default::default()
        }
    }

    #[test]
    fn output_stays_gltf_valid() {
        let (rig, sm) = twist_arm(0.95, true);
        let (out, rep) = refine_skin(&rig, &sm, &RefineConfig { gate: false, ..quick() });
        assert!(rep.applied && rep.iterations == 8);
        assert_eq!(out.weights.len(), sm.weights.len());
        for (j, w) in out.joints.iter().zip(&out.weights) {
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(w.iter().all(|&x| x >= 0.0));
            assert!(j.iter().all(|&k| (k as usize) < out.joint_links.len()));
        }
        assert_eq!(out.cor_centers.as_ref().map(|c| c.len()), Some(sm.mesh.positions.len()));
    }

    #[test]
    fn gate_accepts_only_in_band_improvements() {
        // Stiff (crisp) weights leave room for smoothing to help.
        let (rig, sm) = twist_arm(0.95, false);
        let cfg = quick();
        let (out, rep) = refine_skin(&rig, &sm, &cfg);
        assert_eq!(rep.candidates.len(), 4);
        if rep.applied {
            let (lo, hi) = cfg.motion_band;
            assert!(rep.motion.global_amplitude_ratio >= lo && rep.motion.global_amplitude_ratio <= hi);
            assert!(rep.fragility_reduction_pct > 0.0 && rep.arap_reduction_pct > 0.0 && rep.area_reduction_pct > 0.0);
            let chosen = rep.candidates.iter().find(|c| c.iterations == rep.iterations).unwrap();
            assert!(chosen.motion_ok && chosen.improves);
        } else {
            assert_eq!(out.weights, sm.weights);
            assert!(rep.candidates.iter().all(|c| !(c.motion_ok && c.improves)));
        }
    }

    #[test]
    fn impossible_gate_keeps_original_weights() {
        let (rig, sm) = twist_arm(0.95, false);
        let cfg = RefineConfig { min_fragility_reduction_pct: 99.9, ..quick() };
        let (out, rep) = refine_skin(&rig, &sm, &cfg);
        assert!(!rep.applied && rep.iterations == 0);
        assert_eq!(out.weights, sm.weights);
        assert_eq!(out.joints, sm.joints);
        assert_eq!(rep.before, rep.after);
        assert!(rep.reason.starts_with("gate:"));
    }

    #[test]
    fn pis_gate_requires_beating_the_smoothing_baseline() {
        let (rig, sm) = twist_arm(0.95, false);
        let pis = crate::pis::PisConfig { n_pairs: 4, n_iterations: 40, warmup: 10, ..Default::default() };
        let cfg = RefineConfig { method: RefineMethod::Pis, pis, ..quick() };
        let (out, rep) = refine_skin(&rig, &sm, &cfg);
        let baseline = rep.baseline_fragility_reduction_pct.expect("PIS reports its smoothing baseline");
        assert_eq!(rep.candidates.len(), 1);
        if rep.applied {
            assert!(rep.fragility_reduction_pct > baseline);
            assert!(rep.candidates[0].motion_ok && rep.candidates[0].improves);
        } else {
            assert_eq!(out.weights, sm.weights);
            assert!(rep.reason.starts_with("gate: PIS"), "{}", rep.reason);
        }
        // Gate off always applies, and the weights stay glTF-valid.
        let (forced, frep) = refine_skin(&rig, &sm, &RefineConfig { gate: false, ..cfg });
        assert!(frep.applied);
        assert!(forced.weights.iter().all(|w| (w.iter().sum::<f32>() - 1.0).abs() < 1e-5));
    }

    #[test]
    fn smoothing_preserves_partition_of_unity_before_pruning() {
        let (_, sm) = twist_arm(0.5, false);
        let nb = vertex_neighbours(&sm);
        let w = smooth_once(&smooth_once(&dense_weights(&sm), &nb, 0.5), &nb, 0.5);
        for row in &w {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        }
    }
}
