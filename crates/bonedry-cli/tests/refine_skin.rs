//! `refine_skin()` (smoothing-only, gated): DSL wiring, gate behaviour, glTF validity, and an
//! outside check of the claimed gains by `bench/oracle.py SKINQ` on the exported weights.

use bonedry_bind::{build_standard_biped_rig, refine_skin, skin_quality, GvbConfig, RefineConfig};
use bonedry_cli::BoneDryEngine;
use bonedry_core::DeformMode;
use bonedry_export::export_glb_bytes;
use serde_json::Value;
use std::path::Path;
use std::process::Command;

#[test]
fn dsl_refine_skin_reports_gate_outcome() {
    let mut engine = BoneDryEngine::new_in_memory();
    let out = engine
        .eval_script(
            "rig = biped_rig(\"hero\", res=24, stiffness=0.9, mode=\"lbs\") | refine_skin(method=\"smooth\", gate=true, iters=8)",
            false,
            &[],
            None,
        )
        .expect("refine_skin eval");
    assert_eq!(out.skin_refine.len(), 1, "{out:?}");
    let s = &out.skin_refine[0];
    if s.applied {
        assert!(s.iterations >= 1 && s.iterations <= 8);
        assert!(s.fragility_reduction_pct > 0.0 && s.arap_reduction_pct > 0.0 && s.area_reduction_pct > 0.0);
        for r in [s.global_amplitude_ratio, s.high_motion_amplitude_ratio] {
            assert!((0.95..=1.05).contains(&r), "{s:?}");
        }
    } else {
        assert_eq!(s.iterations, 0);
        assert!(s.reason.starts_with("gate:"), "{s:?}");
    }
    // Report is serialized for agents, and omitted when the op is not used.
    let json = serde_json::to_value(&out).unwrap();
    assert!(json["skin_refine"][0]["reason"].is_string());
    let plain = engine.eval_script("rig = biped_rig(\"hero\", res=24)", false, &[], None).unwrap();
    assert!(serde_json::to_value(&plain).unwrap().get("skin_refine").is_none());
}

#[test]
fn dsl_refine_skin_rejects_bad_input() {
    let mut engine = BoneDryEngine::new_in_memory();
    let err = engine
        .eval_script("rig = biped_rig(\"hero\", res=24) | refine_skin(method=\"pca\")", false, &[], None)
        .unwrap_err();
    assert!(err.contains("unknown method 'pca'"), "{err}");
    let err = engine
        .eval_script("rig = biped_rig(\"hero\", res=24) | refine_skin(iters=0)", false, &[], None)
        .unwrap_err();
    assert!(err.contains("iters=0"), "{err}");
}

fn oracle(initial: &Path, final_: &Path) -> Option<Value> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/oracle.py");
    let out = match Command::new("python3").arg(&script).arg("SKINQ").arg(initial).arg(final_).output() {
        Ok(o) => o,
        Err(e) if std::env::var_os("CI").is_none() => {
            eprintln!("skipping oracle check: {e}");
            return None;
        }
        Err(e) => panic!("python3 required in CI: {e}"),
    };
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() && stderr.contains("ModuleNotFoundError") && std::env::var_os("CI").is_none() {
        eprintln!("skipping oracle check: {}", stderr.lines().last().unwrap_or(""));
        return None;
    }
    assert!(out.status.success(), "oracle failed:\n{stderr}");
    Some(serde_json::from_slice(&out.stdout).unwrap())
}

#[test]
fn applied_refinement_holds_up_under_the_oracle() {
    let gvb = GvbConfig { resolution: 32, stiffness: 0.9, compute_cor: false, deform_mode: DeformMode::Lbs };
    let before_rig = build_standard_biped_rig("biped", &gvb).unwrap();
    let cfg = RefineConfig { max_iterations: 16, ..RefineConfig::default() };
    let (refined, rep) = refine_skin(&before_rig, &before_rig.skinned_meshes[0], &cfg);
    eprintln!(
        "biped refine: applied={} iters={} frag={:.1}% arap={:.1}% area={:.1}% global={:.4} high={:.4} ({})",
        rep.applied, rep.iterations, rep.fragility_reduction_pct, rep.arap_reduction_pct,
        rep.area_reduction_pct, rep.motion.global_amplitude_ratio, rep.motion.high_motion_amplitude_ratio, rep.reason
    );
    for c in &rep.candidates {
        eprintln!("  candidate {c:?}");
    }
    if !rep.applied {
        assert_eq!(refined.weights, before_rig.skinned_meshes[0].weights);
        return;
    }
    let mut after_rig = before_rig.clone();
    after_rig.skinned_meshes[0] = refined;
    // The report's "after" is what an independent recomputation of the result gives.
    assert_eq!(skin_quality(&after_rig, &after_rig.skinned_meshes[0], &cfg.quality_poses), rep.after);

    let dir = std::env::temp_dir().join(format!("bonedry_refine_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b) = (dir.join("before.glb"), dir.join("after.glb"));
    std::fs::write(&a, export_glb_bytes(&before_rig, None).unwrap()).unwrap();
    std::fs::write(&b, export_glb_bytes(&after_rig, None).unwrap()).unwrap();
    let Some(o_before) = oracle(&a, &a) else { return };
    let o_after = oracle(&b, &b).unwrap();
    let motion = oracle(&a, &b).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let f0 = o_before["skins"][0]["fragility"]["mean"].as_f64().unwrap();
    let f1 = o_after["skins"][0]["fragility"]["mean"].as_f64().unwrap();
    let oracle_pct = 100.0 * (1.0 - f1 / f0);
    assert!((oracle_pct - rep.fragility_reduction_pct).abs() < 0.5, "oracle {oracle_pct:.2}% vs {:.2}%", rep.fragility_reduction_pct);
    // Different (held-out) pose seed from the gate's own motion check: still in band.
    let g = motion["skins"][0]["motion"]["global_amplitude_ratio"].as_f64().unwrap();
    assert!((0.95..=1.05).contains(&g), "oracle global amplitude ratio {g}");
}
