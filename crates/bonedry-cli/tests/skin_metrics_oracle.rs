//! Cross-check: skinning-quality metrics computed in Rust must match `bench/oracle.py SKINQ`,
//! which recomputes them independently (numpy only, zero BoneDry code) from the exported `.glb`.

use bonedry_bind::gvb::evaluate_weights_from_cache;
use bonedry_bind::{
    bind_geodesic_voxel, build_standard_biped_rig, motion_preservation, skin_quality, GvbConfig,
    SkinPoseConfig,
};
use bonedry_core::{Axis, DeformMode, RigGraph, Transform, TriMesh, Vec3};
use bonedry_export::export_glb_bytes;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

fn twist_arm(stiffness: f64) -> RigGraph {
    let mut rig = RigGraph::new("twist_arm");
    let b0 = rig.add_bone_world("upper", None, Vec3::ZERO, Vec3::new(0.0, 0.0, 0.40), None);
    let b1 = rig.add_bone_world("lower", Some(b0), Vec3::new(0.0, 0.0, 0.40), Vec3::new(0.0, 0.0, 0.80), None);
    let mesh = Arc::new(
        TriMesh::make_capsule("arm_cap", 0.09, 0.64, 24, 5, Axis::Z)
            .transformed(&Transform::from_pos(Vec3::new(0.0, 0.0, 0.40))),
    );
    let cfg = GvbConfig { resolution: 40, stiffness: 0.35, compute_cor: false, deform_mode: DeformMode::Lbs };
    let (mut skinned, cache) = bind_geodesic_voxel(&rig, mesh, Transform::IDENTITY, &[b0, b1], &cfg).unwrap();
    let (joints, weights) = evaluate_weights_from_cache(&cache, stiffness);
    skinned.joints = joints;
    skinned.weights = weights;
    rig.skinned_meshes.push(skinned);
    rig
}

fn write_glb(rig: &RigGraph, dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, export_glb_bytes(rig, None).expect("GLB export failed")).unwrap();
    path
}

/// Run the oracle; `None` means Python deps are missing outside CI (test skipped).
fn run_oracle(initial: &Path, final_: Option<&Path>) -> Option<Value> {
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/oracle.py");
    let mut cmd = Command::new("python3");
    cmd.arg(&oracle).arg("SKINQ").arg(initial);
    if let Some(f) = final_ {
        cmd.arg(f);
    }
    let out = match cmd.output() {
        Ok(o) => o,
        Err(e) if std::env::var_os("CI").is_none() => {
            eprintln!("skipping oracle cross-check: python3 unavailable ({e})");
            return None;
        }
        Err(e) => panic!("python3 required in CI: {e}"),
    };
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() && stderr.contains("ModuleNotFoundError") && std::env::var_os("CI").is_none() {
        eprintln!("skipping oracle cross-check: {}", stderr.lines().last().unwrap_or(""));
        return None;
    }
    assert!(out.status.success(), "oracle failed:\n{stderr}");
    Some(serde_json::from_slice(&out.stdout).expect("oracle JSON"))
}

fn assert_close(label: &str, rust: f64, py: &Value) {
    let py = py.as_f64().unwrap_or_else(|| panic!("{label}: oracle value missing"));
    // f32 GLB storage of positions / weights / matrices vs f64 in Rust.
    let tol = 1e-6 + 2e-4 * rust.abs().max(py.abs());
    assert!((rust - py).abs() <= tol, "{label}: rust={rust:.9} oracle={py:.9}");
}

fn compare_quality(rig: &RigGraph, oracle_skin: &Value) {
    let r = skin_quality(rig, &rig.skinned_meshes[0], &SkinPoseConfig::default());
    eprintln!("{}: {}", r.mesh, serde_json::to_string(&r).unwrap());
    assert_eq!(oracle_skin["vertices"].as_u64(), Some(r.vertices as u64));
    assert_eq!(oracle_skin["joints"].as_u64(), Some(r.joints as u64));
    assert_eq!(oracle_skin["surface"]["valid_faces"].as_u64(), Some(r.surface.valid_faces as u64));
    assert_close("fragility.mean", r.fragility.mean, &oracle_skin["fragility"]["mean"]);
    assert_close("fragility.median", r.fragility.median, &oracle_skin["fragility"]["median"]);
    assert_close("fragility.p90", r.fragility.p90, &oracle_skin["fragility"]["p90"]);
    assert_close("fragility.max", r.fragility.max, &oracle_skin["fragility"]["max"]);
    assert_close("stretch_var_mean", r.stretch_var_mean, &oracle_skin["stretch_var_mean"]);
    assert_close("normal_var_mean", r.normal_var_mean, &oracle_skin["normal_var_mean"]);
    let s = &oracle_skin["surface"];
    assert_close("arap_membrane", r.surface.arap_membrane, &s["arap_membrane"]);
    assert_close("jacobian_anisotropy", r.surface.jacobian_anisotropy, &s["jacobian_anisotropy"]);
    assert_close("log_area_change", r.surface.log_area_change, &s["log_area_change"]);
    assert_close("edge_strain_mean", r.surface.edge_strain_mean, &s["edge_strain_mean"]);
    assert_close("edge_strain_p95", r.surface.edge_strain_p95, &s["edge_strain_p95"]);
}

#[test]
fn exported_glb_records_bone_parents() {
    let glb = export_glb_bytes(&twist_arm(0.35), None).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let nodes = gltf["nodes"].as_array().unwrap();
    let lower = nodes.iter().find(|n| n["name"] == "lower").unwrap();
    let upper = nodes.iter().find(|n| n["name"] == "upper").unwrap();
    assert_eq!(lower["extras"]["bonedry_parent"], "upper");
    assert!(upper.get("extras").is_none());
}

#[test]
fn rust_metrics_match_independent_oracle() {
    let dir = std::env::temp_dir().join(format!("bonedry_skinq_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Biped (GVB defaults) and the 2-bone twist arm, plus a re-weighted twist arm for motion.
    let biped = build_standard_biped_rig("biped", &GvbConfig::default()).unwrap();
    let arm = twist_arm(0.35);
    let arm_stiff = twist_arm(0.95);
    let biped_glb = write_glb(&biped, &dir, "biped.glb");
    let arm_glb = write_glb(&arm, &dir, "twist_arm.glb");
    let arm_stiff_glb = write_glb(&arm_stiff, &dir, "twist_arm_stiff.glb");

    let Some(biped_o) = run_oracle(&biped_glb, None) else { return };
    compare_quality(&biped, &biped_o["skins"][0]);

    let arm_o = run_oracle(&arm_glb, Some(&arm_stiff_glb)).unwrap();
    compare_quality(&arm, &arm_o["skins"][0]);

    let m = motion_preservation(
        &arm,
        &arm.skinned_meshes[0],
        &arm_stiff.skinned_meshes[0],
        &SkinPoseConfig { n_poses: 64, ..Default::default() },
    );
    eprintln!("twist_arm motion: {}", serde_json::to_string(&m).unwrap());
    let mo = &arm_o["skins"][0]["motion"];
    assert_close("global_amplitude_ratio", m.global_amplitude_ratio, &mo["global_amplitude_ratio"]);
    assert_close("high_motion_amplitude_ratio", m.high_motion_amplitude_ratio, &mo["high_motion_amplitude_ratio"]);
    assert_close("blend_amplitude_ratio", m.blend_amplitude_ratio, &mo["blend_amplitude_ratio"]);
    assert_close("vertex_median_amplitude_ratio", m.vertex_median_amplitude_ratio, &mo["vertex_median_amplitude_ratio"]);
    assert_close("part_centroid_amplitude_ratio", m.part_centroid_amplitude_ratio, &mo["part_centroid_amplitude_ratio"]);
    assert_close("direction_cosine", m.direction_cosine, &mo["direction_cosine"]);
    assert_close("trajectory_nrmte", m.trajectory_nrmte, &mo["trajectory_nrmte"]);
    assert_close("weight_l1_change", m.weight_l1_change, &mo["weight_l1_change"]);

    let _ = std::fs::remove_dir_all(&dir);
}
