//! PIS RFC Phase 0: does one fixed PIS setting beat smoothing alone across BoneDry's rigs?
//!
//! For every skinned 3D rig BoneDry builds (biped at the examples' binding settings plus the
//! defaults and a crisp variant, the oak tree, the 2-bone twist arm), run the gated smoothing
//! baseline once, then each PIS setting in a grid. A setting passes Phase 0 when, on >= 80%
//! of rigs, its output clears the gate (motion in band, fragility / ARAP / area all drop) and
//! beats smoothing's fragility reduction by >= 5 points.
//!
//! Run (single-threaded; writes `bench/results/pis_phase0.json`):
//!   cargo run --release -p bonedry-bind --example pis_phase0

use bonedry_bind::gvb::{bind_geodesic_voxel, GvbConfig};
use bonedry_bind::pis::{PisConfig, PisProblem};
use bonedry_bind::skin_metrics::percent_reduction;
use bonedry_bind::skin_refine::{refine_skin, score, with_dense_weights, RefineConfig};
use bonedry_bind::{build_rootcause_tree_rig, build_standard_biped_rig};
use bonedry_core::{Axis, DeformMode, RigGraph, Transform, TriMesh, Vec3};
use std::sync::Arc;
use std::time::Instant;

fn gvb(res: usize, stiffness: f64) -> GvbConfig {
    GvbConfig { resolution: res, stiffness, compute_cor: true, deform_mode: DeformMode::Cor }
}

fn twist_arm(stiffness: f64) -> RigGraph {
    let mut rig = RigGraph::new("twist_arm");
    let b0 = rig.add_bone_world("upper", None, Vec3::ZERO, Vec3::new(0.0, 0.0, 0.40), None);
    let b1 = rig.add_bone_world("lower", Some(b0), Vec3::new(0.0, 0.0, 0.40), Vec3::new(0.0, 0.0, 0.80), None);
    let mesh = Arc::new(
        TriMesh::make_capsule("arm_cap", 0.09, 0.64, 24, 5, Axis::Z)
            .transformed(&Transform::from_pos(Vec3::new(0.0, 0.0, 0.40))),
    );
    let cfg = GvbConfig { resolution: 40, stiffness, compute_cor: true, deform_mode: DeformMode::Cor };
    let (sm, _) = bind_geodesic_voxel(&rig, mesh, Transform::IDENTITY, &[b0, b1], &cfg).unwrap();
    rig.skinned_meshes.push(sm);
    rig
}

fn rigs() -> Vec<(String, RigGraph)> {
    let mut v = Vec::new();
    for res in [24, 28, 32, 36] {
        v.push((format!("biped_r{res}_s0.55"), build_standard_biped_rig("biped", &gvb(res, 0.55)).unwrap()));
    }
    v.push(("biped_r48_s0.50 (default)".into(), build_standard_biped_rig("biped", &GvbConfig::default()).unwrap()));
    v.push(("biped_r32_s0.90".into(), build_standard_biped_rig("biped", &gvb(32, 0.9)).unwrap()));
    v.push(("tree_r32_s0.50".into(), build_rootcause_tree_rig("oak", &gvb(32, 0.5)).unwrap()));
    v.push(("tree_r48_s0.50 (default)".into(), build_rootcause_tree_rig("oak", &GvbConfig::default()).unwrap()));
    v.push(("tree_r32_s0.90".into(), build_rootcause_tree_rig("oak", &gvb(32, 0.9)).unwrap()));
    v.push(("twist_arm_s0.35".into(), twist_arm(0.35)));
    v.push(("twist_arm_s0.95".into(), twist_arm(0.95)));
    v
}

fn grid() -> Vec<PisConfig> {
    let mut g = Vec::new();
    for &n_iterations in &[100usize, 500] {
        for &lr in &[0.01, 0.05] {
            for &smooth_weight in &[0.0, 0.5, 2.0] {
                for &attach_weight in &[0.0, 0.05] {
                    g.push(PisConfig { n_iterations, lr, smooth_weight, attach_weight, ..PisConfig::default() });
                }
            }
        }
    }
    g
}

fn label(c: &PisConfig) -> String {
    format!("it{} lr{} sm{} at{}", c.n_iterations, c.lr, c.smooth_weight, c.attach_weight)
}

fn main() {
    let t0 = Instant::now();
    let rigs = rigs();
    let grid = grid();
    let base_cfg = RefineConfig::default();
    eprintln!("{} rigs x {} PIS settings", rigs.len(), grid.len());

    let mut rig_rows = Vec::new();
    // results[setting][rig] = (pis_red, smooth_red, motion_ok, improves, global, high)
    let mut results: Vec<Vec<(f64, f64, bool, bool, f64, f64)>> = vec![Vec::new(); grid.len()];
    for (name, rig) in &rigs {
        let sm = &rig.skinned_meshes[0];
        let (_, base) = refine_skin(rig, sm, &base_cfg);
        let smooth_red = base.fragility_reduction_pct;
        eprintln!(
            "[{:>6.1}s] {name}: V={} J={} frag={:.4} smoothing {:+.1}% (iters {}, global {:.3})",
            t0.elapsed().as_secs_f64(),
            sm.mesh.positions.len(),
            sm.joint_links.len(),
            base.before.fragility.mean,
            smooth_red,
            base.iterations,
            base.motion.global_amplitude_ratio
        );
        let prob = PisProblem::new(rig, sm);
        let mut per_setting = Vec::new();
        for (gi, pcfg) in grid.iter().enumerate() {
            let out = prob.refine(pcfg);
            let s = score(rig, sm, &base.before, with_dense_weights(sm, &out.weights), out.best_step, &base_cfg);
            let red = percent_reduction(base.before.fragility.mean, s.2.fragility.mean);
            let row = (red, smooth_red, s.0.motion_ok, s.0.improves, s.0.global_amplitude_ratio, s.0.high_motion_amplitude_ratio);
            results[gi].push(row);
            per_setting.push(serde_json::json!({
                "setting": label(pcfg),
                "pis_fragility_reduction_pct": red,
                "arap_reduction_pct": percent_reduction(base.before.surface.arap_membrane, s.2.surface.arap_membrane),
                "area_reduction_pct": percent_reduction(base.before.surface.log_area_change, s.2.surface.log_area_change),
                "global_amplitude_ratio": s.0.global_amplitude_ratio,
                "high_motion_amplitude_ratio": s.0.high_motion_amplitude_ratio,
                "motion_ok": s.0.motion_ok,
                "improves": s.0.improves,
                "best_step": out.best_step,
                "objective_initial": out.initial.total,
                "objective_best": out.best.total,
            }));
        }
        eprintln!("[{:>6.1}s]   done {name}", t0.elapsed().as_secs_f64());
        rig_rows.push(serde_json::json!({
            "rig": name,
            "vertices": sm.mesh.positions.len(),
            "joints": sm.joint_links.len(),
            "fragility_before": base.before.fragility.mean,
            "smoothing": {
                "applied": base.applied,
                "iterations": base.iterations,
                "fragility_reduction_pct": smooth_red,
                "arap_reduction_pct": base.arap_reduction_pct,
                "area_reduction_pct": base.area_reduction_pct,
                "global_amplitude_ratio": base.motion.global_amplitude_ratio,
            },
            "pis": per_setting,
        }));
    }

    let n = rigs.len() as f64;
    let mut summary = Vec::new();
    println!("| PIS setting | gate pass | beats smoothing by >=5 pts | both | mean PIS frag red | mean (PIS - smoothing) | min global ratio |");
    println!("|---|---|---|---|---|---|---|");
    for (gi, pcfg) in grid.iter().enumerate() {
        let r = &results[gi];
        let gate = r.iter().filter(|x| x.2 && x.3).count();
        let beat = r.iter().filter(|x| x.0 >= x.1 + 5.0).count();
        let both = r.iter().filter(|x| x.2 && x.3 && x.0 >= x.1 + 5.0).count();
        let mean_red = r.iter().map(|x| x.0).sum::<f64>() / n;
        let mean_gap = r.iter().map(|x| x.0 - x.1).sum::<f64>() / n;
        let min_global = r.iter().map(|x| x.4).fold(f64::INFINITY, f64::min);
        println!(
            "| {} | {}/{} | {}/{} | {}/{} | {:.1}% | {:+.1} | {:.3} |",
            label(pcfg), gate, rigs.len(), beat, rigs.len(), both, rigs.len(), mean_red, mean_gap, min_global
        );
        summary.push(serde_json::json!({
            "setting": label(pcfg),
            "config": pcfg,
            "gate_pass": gate,
            "beats_smoothing_by_5": beat,
            "both": both,
            "phase0_pass": both as f64 >= 0.8 * n,
            "mean_pis_fragility_reduction_pct": mean_red,
            "mean_gap_vs_smoothing_pts": mean_gap,
            "min_global_amplitude_ratio": min_global,
        }));
    }
    let passing: Vec<&serde_json::Value> = summary.iter().filter(|s| s["phase0_pass"] == true).collect();
    let verdict = if passing.is_empty() { "FAIL: no fixed PIS setting clears the gate and beats smoothing by >= 5 points on >= 80% of rigs" } else { "PASS" };
    println!("\nPhase 0: {verdict} ({} of {} settings pass)", passing.len(), grid.len());

    let out = serde_json::json!({
        "criterion": "one fixed setting: gate pass (global & high-motion amplitude ratio in [0.95,1.05]; fragility, ARAP, area all drop) and fragility reduction >= smoothing + 5 pts, on >= 80% of rigs",
        "quality_poses": base_cfg.quality_poses,
        "motion_poses": base_cfg.motion_poses,
        "verdict": verdict,
        "settings": summary,
        "rigs": rig_rows,
        "elapsed_s": t0.elapsed().as_secs_f64(),
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/results/pis_phase0.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    eprintln!("wrote {} in {:.1}s", path.display(), t0.elapsed().as_secs_f64());
}
