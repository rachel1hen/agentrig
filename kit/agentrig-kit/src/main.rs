mod blueprint;
mod critic;
mod geom;
mod glb;
mod pbr;

use crate::blueprint::{compact_schema_prompt, json_schema, Blueprint};
use crate::critic::critic_glb;
use crate::geom::sculpt_blueprint;
use crate::glb::{graft_glb, write_sculpted_glb};
use crate::pbr::{bake_material, BakedPbr};
use std::collections::HashMap;
use std::env;
use std::path::PathBuf;
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    eprintln!(
        "agentrig-kit {} — Procedural sculptor, PBR baker, UV/tangent grafter, and geometric critic\n\
         \n\
         USAGE:\n\
           agentrig-kit sculpt --in <blueprint.yml|json> --out <mesh.glb> [--tex-size 512] [--json]\n\
           agentrig-kit graft  --source <mesh.glb> --target <variant.glb> [--target <v2.glb>...] [--json]\n\
           agentrig-kit critic --in <asset.glb> [--blueprint <bp.yml>] [--ground-z 0.0] [--json]\n\
           agentrig-kit schema [--compact | --json-schema]\n\
           agentrig-kit --version | --help",
        VERSION
    );
}

fn cmd_sculpt(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut tex_size: usize = 512;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                in_path = Some(PathBuf::from(
                    args.get(i).ok_or("--in requires a path")?,
                ));
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires a path")?,
                ));
            }
            "--tex-size" => {
                i += 1;
                let s = args.get(i).ok_or("--tex-size requires an integer")?;
                tex_size = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --tex-size '{}'", s))?;
                if !(32..=2048).contains(&tex_size) {
                    return Err(format!("--tex-size {} out of range 32..=2048", tex_size));
                }
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown sculpt flag '{}'", other)),
        }
        i += 1;
    }

    let in_path = in_path.ok_or("sculpt requires --in <blueprint.yml|json>")?;
    let out_path = out_path.ok_or("sculpt requires --out <mesh.glb>")?;

    let bp = Blueprint::load(&in_path)?;
    let meshes = sculpt_blueprint(&bp);
    let mut baked: HashMap<String, BakedPbr> = HashMap::new();
    for (name, spec) in &bp.materials {
        baked.insert(name.clone(), bake_material(name, spec, tex_size));
    }
    let summary = write_sculpted_glb(&out_path, &bp, &meshes, &baked)?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "sculpted {} ({} meshes, {} verts, {} tris, {} textures, {} bytes) -> {}",
            summary.asset_name,
            summary.mesh_count,
            summary.vertex_count,
            summary.triangle_count,
            summary.texture_count,
            summary.glb_bytes,
            summary.out_path
        );
    }
    Ok(())
}

fn cmd_graft(args: &[String]) -> Result<(), String> {
    let mut source: Option<PathBuf> = None;
    let mut targets: Vec<PathBuf> = Vec::new();
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" | "-s" => {
                i += 1;
                source = Some(PathBuf::from(
                    args.get(i).ok_or("--source requires a path")?,
                ));
            }
            "--target" | "-t" => {
                i += 1;
                targets.push(PathBuf::from(
                    args.get(i).ok_or("--target requires a path")?,
                ));
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown graft flag '{}'", other)),
        }
        i += 1;
    }

    let source = source.ok_or("graft requires --source <mesh.glb>")?;
    if targets.is_empty() {
        return Err("graft requires at least one --target <variant.glb>".into());
    }

    let mut summaries = Vec::with_capacity(targets.len());
    for tgt in &targets {
        summaries.push(graft_glb(&source, tgt)?);
    }

    if as_json {
        if summaries.len() == 1 {
            println!(
                "{}",
                serde_json::to_string_pretty(&summaries[0]).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "{}",
                serde_json::to_string_pretty(&summaries).map_err(|e| e.to_string())?
            );
        }
    } else {
        for s in &summaries {
            println!(
                "grafted {}: {} meshes, {} textures, {} images",
                s.file, s.grafted_meshes, s.textures, s.images
            );
        }
    }
    Ok(())
}

fn cmd_critic(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut bp_path: Option<PathBuf> = None;
    let mut ground_z: Option<f32> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                in_path = Some(PathBuf::from(
                    args.get(i).ok_or("--in requires a path")?,
                ));
            }
            "--blueprint" | "-b" => {
                i += 1;
                bp_path = Some(PathBuf::from(
                    args.get(i).ok_or("--blueprint requires a path")?,
                ));
            }
            "--ground-z" => {
                i += 1;
                let s = args.get(i).ok_or("--ground-z requires a float")?;
                ground_z = Some(
                    s.parse::<f32>()
                        .map_err(|_| format!("invalid --ground-z '{}'", s))?,
                );
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown critic flag '{}'", other)),
        }
        i += 1;
    }

    let in_path = in_path.ok_or("critic requires --in <asset.glb>")?;
    let bp = match bp_path {
        Some(p) => Some(Blueprint::load(&p)?),
        None => None,
    };
    let report = critic_glb(&in_path, bp.as_ref(), ground_z)?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "critic {}: ok={} score={}/100 major={} minor={} ({} meshes, {} tris)",
            report.file,
            report.ok,
            report.score_0_100,
            report.major_count,
            report.minor_count,
            report.mesh_count,
            report.total_triangles
        );
        for f in &report.findings {
            println!("  [{}] {} ({}): {} -> {}", f.severity, f.part, f.code, f.issue, f.fix_hint);
        }
    }
    Ok(())
}

fn cmd_schema(args: &[String]) -> Result<(), String> {
    let mut mode = "compact";
    for a in args {
        match a.as_str() {
            "--compact" => mode = "compact",
            "--json-schema" => mode = "json-schema",
            other => return Err(format!("unknown schema flag '{}'", other)),
        }
    }
    if mode == "json-schema" {
        println!(
            "{}",
            serde_json::to_string_pretty(&json_schema()).map_err(|e| e.to_string())?
        );
    } else {
        print!("{}", compact_schema_prompt());
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_help();
        process::exit(2);
    }
    let res = match args[1].as_str() {
        "sculpt" => cmd_sculpt(&args[2..]),
        "graft" => cmd_graft(&args[2..]),
        "critic" => cmd_critic(&args[2..]),
        "schema" => cmd_schema(&args[2..]),
        "--version" | "-V" => {
            println!("agentrig-kit {}", VERSION);
            Ok(())
        }
        "--help" | "-h" | "help" => {
            print_help();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}' (try --help)", other)),
    };
    if let Err(e) = res {
        eprintln!("agentrig-kit error: {}", e);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blueprint::{Blueprint, PRESET_NAMES};
    use crate::critic::critic_doc;
    use crate::glb::{load_glb, write_glb};
    use serde_json::json;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        env::temp_dir().join(format!("agentrig_kit_test_{}_{}", nanos, name))
    }

    const SAMPLE_YAML: &str = r#"
version: 1
asset:
  name: sentinel_bust
  category: character
  ground_z: 0.0
materials:
  armor:
    preset: forged_steel
    wear: 0.25
  gold_trim:
    preset: gilded_gold
  visor:
    preset: emissive_accent
    emissive: [0.1, 0.8, 1.0]
  leather:
    preset: stitched_leather
parts:
  - name: pedestal
    tier: primary
    material: armor
    at: [0.0, 0.0, 0.10]
    primitive: beveled_box
    size: [0.36, 0.36, 0.20]
    bevel: 0.02
    segments: 2
  - name: torso
    tier: primary
    material: armor
    at: [0.0, 0.0, 0.19]
    attach_to: pedestal
    primitive: loft
    segments: 20
    flute_count: 8
    flute_amp: 0.008
    stations:
      - { z: 0.00, rx: 0.12, ry: 0.14, squareness: 0.2 }
      - { z: 0.22, rx: 0.14, ry: 0.18, squareness: 0.35 }
      - { z: 0.42, rx: 0.13, ry: 0.20, squareness: 0.25 }
  - name: pauldron
    tier: secondary
    material: gold_trim
    at: [0.0, 0.22, 0.56]
    mirror_y: true
    attach_to: torso
    primitive: sphere
    r: 0.09
    segments: 14
    rings: 10
  - name: collar
    tier: secondary
    material: leather
    at: [0.0, 0.0, 0.61]
    attach_to: torso
    primitive: torus
    major_r: 0.11
    minor_r: 0.025
    segments: 20
    tube_segments: 10
  - name: helmet
    tier: primary
    material: armor
    at: [0.0, 0.0, 0.62]
    attach_to: collar
    primitive: lathe
    segments: 20
    flute_count: 6
    flute_amp: 0.004
    profile:
      - [0.09, 0.00]
      - [0.11, 0.08]
      - [0.10, 0.18]
      - [0.04, 0.24]
      - [0.00, 0.25]
  - name: crest
    tier: detail
    material: gold_trim
    at: [0.0, 0.0, 0.85]
    rot: [90.0, 0.0, 0.0]
    attach_to: helmet
    primitive: extrude_poly
    depth: 0.02
    bevel: 0.003
    points:
      - [-0.08, -0.02]
      - [0.08, -0.02]
      - [0.10, 0.05]
      - [0.00, 0.09]
      - [-0.09, 0.04]
  - name: antenna
    tier: detail
    material: visor
    at: [0.0, 0.10, 0.78]
    mirror_y: true
    attach_to: helmet
    primitive: capsule
    r: 0.012
    len: 0.08
    segments: 10
  - name: finial
    tier: detail
    material: gold_trim
    at: [0.0, 0.0, 0.94]
    attach_to: crest
    primitive: cone
    r_bottom: 0.02
    r_top: 0.002
    h: 0.06
    segments: 12
"#;

    #[test]
    fn test_all_presets_bake_valid_png() {
        for &preset in PRESET_NAMES {
            let spec = crate::blueprint::MaterialSpec {
                preset: preset.to_string(),
                tint: None,
                roughness: None,
                metallic: None,
                wear: Some(0.2),
                tiling: Some(1.0),
                emissive: None,
            };
            let baked = bake_material(preset, &spec, 64);
            assert!(baked.base_color_png.starts_with(b"\x89PNG\r\n\x1a\n"));
            assert!(baked.mr_png.starts_with(b"\x89PNG\r\n\x1a\n"));
            assert!(baked.normal_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        }
    }

    #[test]
    fn test_sculpt_critic_and_graft_roundtrip() {
        let bp = Blueprint::parse(SAMPLE_YAML, Some("yml")).expect("parse sample blueprint");
        let meshes = sculpt_blueprint(&bp);
        // 6 unmirrored + 2 mirrored (x2) = 10 meshes
        assert_eq!(meshes.len(), 10);
        assert!(meshes.iter().any(|m| m.name == "pauldron_L"));
        assert!(meshes.iter().any(|m| m.name == "pauldron_R"));

        let mut baked = HashMap::new();
        for (name, spec) in &bp.materials {
            baked.insert(name.clone(), bake_material(name, spec, 64));
        }

        let src_glb = tmp_path("sculpted.glb");
        let summary = write_sculpted_glb(&src_glb, &bp, &meshes, &baked).expect("write glb");
        assert_eq!(summary.mesh_count, 10);
        assert!(summary.triangle_count > 1000);
        assert_eq!(summary.texture_count, 12); // 4 materials * 3 maps

        // Critic should pass cleanly with zero major issues!
        let report = critic_glb(&src_glb, Some(&bp), None).expect("critic");
        assert!(
            report.ok,
            "expected clean sculpt critic, got findings: {:?}",
            report.findings
        );
        assert!(report.score_0_100 >= 95, "score too low: {}", report.score_0_100);

        // Simulate BoneDry stripping TEXCOORD_0, TANGENT, textures, images, samplers + adding a trailing custom chunk
        let mut stripped = load_glb(&src_glb).expect("reload glb");
        if let Some(obj) = stripped.doc.as_object_mut() {
            obj.remove("textures");
            obj.remove("images");
            obj.remove("samplers");
            obj.insert("materials".into(), json!([]));
            if let Some(ms) = obj.get_mut("meshes").and_then(|v| v.as_array_mut()) {
                for m in ms {
                    if let Some(prims) = m.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                        for p in prims {
                            if let Some(attrs) = p.get_mut("attributes").and_then(|v| v.as_object_mut()) {
                                attrs.remove("TEXCOORD_0");
                                attrs.remove("TANGENT");
                            }
                            if let Some(po) = p.as_object_mut() {
                                po.remove("material");
                            }
                        }
                    }
                }
            }
        }
        let target_glb = tmp_path("stripped_variant.glb");
        let extra_chunk = vec![(0x58545241u32, b"ABCD".to_vec())];
        write_glb(&target_glb, &stripped.doc, &stripped.bin, &extra_chunk).expect("write stripped");

        // Graft from src_glb -> target_glb
        let g = graft_glb(&src_glb, &target_glb).expect("graft");
        assert_eq!(g.grafted_meshes, 10);
        assert_eq!(g.textures, 12);

        // Reload grafted GLB: verify UVs, TANGENT, textures, and preserved trailing chunk
        let reloaded = load_glb(&target_glb).expect("reload grafted");
        assert_eq!(reloaded.trailing.len(), 1);
        assert_eq!(reloaded.trailing[0].0, 0x58545241u32);
        let grafted_critic = critic_glb(&target_glb, Some(&bp), None).expect("critic grafted");
        assert!(grafted_critic.ok, "grafted critic failed: {:?}", grafted_critic.findings);
        assert_eq!(grafted_critic.texture_count, 12);

        let _ = fs::remove_file(&src_glb);
        let _ = fs::remove_file(&target_glb);
    }

    #[test]
    fn test_graft_synthesizes_fallback_uvs_for_engine_props() {
        let bp = Blueprint::parse(SAMPLE_YAML, Some("yml")).expect("parse sample blueprint");
        let meshes = sculpt_blueprint(&bp);
        let mut baked = HashMap::new();
        for (name, spec) in &bp.materials {
            baked.insert(name.clone(), bake_material(name, spec, 32));
        }
        let src_glb = tmp_path("src_for_prop.glb");
        write_sculpted_glb(&src_glb, &bp, &meshes, &baked).expect("write src");

        // Build a target GLB containing an engine-synthesized 'greatsword' mesh with no TEXCOORD_0
        let mut bin = Vec::new();
        let pos: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.8]];
        let nrm: [[f32; 3]; 3] = [[0.0, 1.0, 0.0]; 3];
        for v in pos {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_off = bin.len();
        for v in nrm {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let tgt_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "greatsword", "mesh": 0}],
            "meshes": [{"name": "greatsword", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": nrm_off},
                {"buffer": 0, "byteOffset": nrm_off, "byteLength": bin.len() - nrm_off}
            ],
            "buffers": [{"byteLength": bin.len()}]
        });
        let tgt_glb = tmp_path("tgt_engine_prop.glb");
        write_glb(&tgt_glb, &tgt_doc, &bin, &[]).expect("write tgt");

        let g = graft_glb(&src_glb, &tgt_glb).expect("graft fallback");
        assert_eq!(g.grafted_meshes, 1);
        let rep = critic_glb(&tgt_glb, None, None).expect("critic fallback");
        assert!(
            !rep.findings.iter().any(|f| f.code == "missing_uv"),
            "fallback UV synthesis missed greatsword: {:?}",
            rep.findings
        );
        let _ = fs::remove_file(&src_glb);
        let _ = fs::remove_file(&tgt_glb);
    }

    #[test]
    fn test_critic_catches_floating_and_ground_gap() {
        let bad_yaml = r#"
version: 1
asset:
  name: broken_prop
  category: prop
  ground_z: 0.0
materials:
  metal:
    preset: forged_steel
parts:
  - name: base
    material: metal
    at: [0.0, 0.0, 0.50]
    primitive: beveled_box
    size: [0.2, 0.2, 0.2]
  - name: floater
    material: metal
    at: [0.0, 0.0, 1.40]
    attach_to: base
    primitive: sphere
    r: 0.1
"#;
        let bp = Blueprint::parse(bad_yaml, Some("yml")).expect("parse");
        let meshes = sculpt_blueprint(&bp);
        let mut baked = HashMap::new();
        for (name, spec) in &bp.materials {
            baked.insert(name.clone(), bake_material(name, spec, 32));
        }
        let glb_p = tmp_path("broken.glb");
        write_sculpted_glb(&glb_p, &bp, &meshes, &baked).expect("write");
        let rep = critic_glb(&glb_p, Some(&bp), None).expect("critic");
        assert!(!rep.ok);
        assert!(rep.findings.iter().any(|f| f.code == "ground_contact" && f.severity == "major"));
        assert!(rep.findings.iter().any(|f| f.code == "floating_part" && f.severity == "major"));
        let _ = fs::remove_file(&glb_p);
    }

    #[test]
    fn test_critic_catches_nan_vertex() {
        let mut bin = Vec::new();
        // 3 vertices with NaN in vertex 1
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for v in verts {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "nan_mesh", "mesh": 0}],
            "meshes": [{"name": "nan_mesh", "primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": bin.len()}],
            "buffers": [{"byteLength": bin.len()}]
        });
        let glb = crate::glb::GlbDoc { doc, bin, trailing: vec![] };
        let rep = critic_doc(&glb, "nan.glb", None, Some(0.0)).expect("critic");
        assert!(!rep.ok);
        assert!(rep.findings.iter().any(|f| f.code == "non_finite_attribute"));
    }

    #[test]
    fn test_crease_aware_subdiv_and_taubin_smoothing() {
        let base_yaml = r#"
version: 1
asset: { name: smooth_test, category: prop, ground_z: 0.0 }
materials:
  steel: { preset: forged_steel }
parts:
  - name: base_block
    material: steel
    at: [0.0, 0.0, 0.10]
    crease_deg: 45
    primitive: beveled_box
    size: [0.20, 0.20, 0.20]
    bevel: 0.02
    segments: 2
  - name: dome
    material: steel
    at: [0.0, 0.0, 0.20]
    attach_to: base_block
    primitive: loft
    segments: 16
    stations:
      - { z: 0.00, rx: 0.09, ry: 0.09 }
      - { z: 0.08, rx: 0.11, ry: 0.10 }
      - { z: 0.16, rx: 0.05, ry: 0.05 }
"#;
        let smooth_yaml = r#"
version: 1
asset: { name: smooth_test, category: prop, ground_z: 0.0 }
materials:
  steel: { preset: forged_steel }
parts:
  - name: base_block
    material: steel
    at: [0.0, 0.0, 0.10]
    crease_deg: 45
    subdiv_levels: 1
    smooth_passes: 3
    primitive: beveled_box
    size: [0.20, 0.20, 0.20]
    bevel: 0.02
    segments: 2
  - name: dome
    material: steel
    at: [0.0, 0.0, 0.20]
    attach_to: base_block
    subdiv_levels: 1
    smooth_passes: 4
    primitive: loft
    segments: 16
    stations:
      - { z: 0.00, rx: 0.09, ry: 0.09 }
      - { z: 0.08, rx: 0.11, ry: 0.10 }
      - { z: 0.16, rx: 0.05, ry: 0.05 }
"#;
        let bp_base = Blueprint::parse(base_yaml, Some("yml")).expect("parse base");
        let bp_smooth = Blueprint::parse(smooth_yaml, Some("yml")).expect("parse smooth");
        let m_base = sculpt_blueprint(&bp_base);
        let m_smooth = sculpt_blueprint(&bp_smooth);
        assert_eq!(m_base.len(), 2);
        assert_eq!(m_smooth.len(), 2);

        // 1 level of Loop subdivision multiplies triangles by exactly 4x
        assert_eq!(m_smooth[0].indices.len(), m_base[0].indices.len() * 4);
        assert_eq!(m_smooth[1].indices.len(), m_base[1].indices.len() * 4);

        // Volume-preserving Taubin smoothing preserves bounding-box Z extent (no collapse)
        let z_span = |m: &crate::geom::MeshData| -> f32 {
            let min_z = m.positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
            let max_z = m.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
            max_z - min_z
        };
        let span_ratio = z_span(&m_smooth[0]) / z_span(&m_base[0]);
        assert!(
            span_ratio > 0.92 && span_ratio < 1.08,
            "Taubin smoothing shrunk/blew up bounding box: ratio={span_ratio}"
        );

        let mut baked = HashMap::new();
        for (name, spec) in &bp_smooth.materials {
            baked.insert(name.clone(), bake_material(name, spec, 32));
        }
        let glb_p = tmp_path("smooth_test.glb");
        write_sculpted_glb(&glb_p, &bp_smooth, &m_smooth, &baked).expect("write smooth glb");
        let rep = critic_glb(&glb_p, Some(&bp_smooth), None).expect("critic smooth");
        assert!(rep.ok, "smooth glb failed critic: {:?}", rep.findings);
        let _ = fs::remove_file(&glb_p);
    }

    #[test]
    fn test_blueprint_validation_rejects_excessive_subdiv_or_smooth() {
        let bad = r#"
version: 1
asset: { name: test, category: prop }
materials: { m: { preset: forged_steel } }
parts:
  - name: p
    material: m
    subdiv_levels: 5
    smooth_passes: 20
    primitive: sphere
    r: 0.1
"#;
        let err = Blueprint::parse(bad, Some("yml")).unwrap_err();
        assert!(err.contains("subdiv_levels") && err.contains("smooth_passes"));
    }

    #[test]
    fn test_blueprint_validation_rejects_unknown_preset() {
        let bad = r#"
version: 1
asset: { name: test, category: prop }
materials:
  m: { preset: nonexistent_material }
parts:
  - name: p
    material: m
    primitive: sphere
    r: 0.1
"#;
        let err = Blueprint::parse(bad, Some("yml")).unwrap_err();
        assert!(err.contains("unknown preset"));
    }

    #[test]
    fn test_organic_presets_and_semantic_aliases() {
        let bp_yaml = r#"
version: 1
asset: { name: forest_cat, category: quadruped, ground_z: 0.0 }
materials:
  coat: { preset: tabby_fur, tint: [0.76, 0.48, 0.24] }
  claws: { preset: claw_horn }
  eyes: { preset: glass_eye, tint: [0.22, 0.78, 0.30] }
  roof: { preset: slate_shingle }
  walls: { preset: castle_brick }
  wings: { preset: dragon_scale }
  vines: { preset: moss_foliage }
parts:
  - name: torso
    material: coat
    primitive: box
    pos: [0.0, 0.0, 0.35]
    rotation: [0.0, 0.0, 0.0]
    size: [0.45, 0.20, 0.22]
    bevel: 0.03
    subdiv: 1
    smooth: 2
  - name: ear
    material: coat
    primitive: cone
    pos: [0.26, 0.06, 0.56]
    mirror: true
    r_bottom: 0.035
    r_top: 0.005
    h: 0.08
"#;
        let bp = Blueprint::parse(bp_yaml, Some("yml")).expect("aliased organic blueprint should parse");
        assert_eq!(bp.materials["coat"].preset, "fur_coat");
        assert_eq!(bp.materials["claws"].preset, "bone_horn");
        assert_eq!(bp.materials["eyes"].preset, "ceramic_gloss");
        assert_eq!(bp.materials["roof"].preset, "roof_slate");
        assert_eq!(bp.materials["walls"].preset, "brick_masonry");
        assert_eq!(bp.materials["wings"].preset, "scales_chitin");
        assert_eq!(bp.materials["vines"].preset, "foliage_leaf");
        assert_eq!(bp.parts.len(), 2);
        assert!(bp.parts[1].mirror_y);
        assert_eq!(bp.parts[0].subdiv_levels, 1);
        assert_eq!(bp.parts[0].smooth_passes, 2);
    }

    #[test]
    fn test_graft_reindexes_permuted_vertices_and_rejects_mismatch() {
        let bp = Blueprint::parse(SAMPLE_YAML, Some("yml")).expect("parse sample");
        let meshes = sculpt_blueprint(&bp);
        let mut baked = HashMap::new();
        for (name, spec) in &bp.materials {
            baked.insert(name.clone(), bake_material(name, spec, 32));
        }
        let src_glb = tmp_path("graft_perm_src.glb");
        write_sculpted_glb(&src_glb, &bp, &meshes, &baked).expect("write src");

        // Create target GLB where mesh 0 keeps same vertex count & geometry, but reverses vertex order
        let torso = meshes.iter().find(|m| m.name == "torso").expect("torso mesh");
        let n = torso.positions.len();
        let mut rev_pos: Vec<[f32; 3]> = torso.positions.iter().map(|p| [p[0], p[2], -p[1]]).collect();
        let mut rev_nrm: Vec<[f32; 3]> = torso.normals.iter().map(|n| [n[0], n[2], -n[1]]).collect();
        rev_pos.reverse();
        rev_nrm.reverse();
        let mut bin = Vec::new();
        for p in &rev_pos {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_off = bin.len();
        for nv in &rev_nrm {
            for c in nv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // Also rename with Blender-style .001 suffix
        let tgt_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "torso.001", "mesh": 0}],
            "meshes": [{"name": "torso.001", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": nrm_off},
                {"buffer": 0, "byteOffset": nrm_off, "byteLength": bin.len() - nrm_off}
            ],
            "buffers": [{"byteLength": bin.len()}]
        });
        let tgt_glb = tmp_path("graft_perm_tgt.glb");
        write_glb(&tgt_glb, &tgt_doc, &bin, &[]).expect("write tgt");

        let g = graft_glb(&src_glb, &tgt_glb).expect("graft permuted");
        assert_eq!(g.reindexed_meshes, 1, "expected spatial reindexing for reversed vertex buffer");
        assert_eq!(g.rejected_mismatches, 0);

        // Now test mismatch rejection: feed pedestal geometry named "torso" -> must reject instead of scrambling UVs
        let pedestal = meshes.iter().find(|m| m.name == "pedestal").expect("pedestal mesh");
        let ped_pos: Vec<[f32; 3]> = pedestal.positions.iter().map(|p| [p[0], p[2], -p[1]]).collect();
        let mut pbin = Vec::new();
        for p in &ped_pos {
            for c in p {
                pbin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bad_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "torso", "mesh": 0}],
            "meshes": [{"name": "torso", "primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": ped_pos.len(), "type": "VEC3"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pbin.len()}],
            "buffers": [{"byteLength": pbin.len()}]
        });
        let bad_glb = tmp_path("graft_bad_tgt.glb");
        write_glb(&bad_glb, &bad_doc, &pbin, &[]).expect("write bad tgt");
        let g_bad = graft_glb(&src_glb, &bad_glb).expect("graft mismatch");
        assert_eq!(g_bad.rejected_mismatches, 1, "expected mismatch rejection for wrong geometry");

        let _ = fs::remove_file(&src_glb);
        let _ = fs::remove_file(&tgt_glb);
        let _ = fs::remove_file(&bad_glb);
    }

    #[test]
    fn test_sdf_blend_smooth_union_and_csg_subtract_plus_repeat() {
        let bp_yaml = r#"
version: 1
asset: { name: sdf_creature, category: creature, ground_z: 0.0 }
materials:
  chitin: { preset: scales_chitin }
parts:
  - name: body_core
    material: chitin
    primitive: sdf_blend
    smooth_k: 0.05
    resolution: 22
    ops:
      - op: capsule
        a: [0.0, 0.0, 0.14]
        b: [0.0, 0.0, 0.52]
        r: 0.14
      - op: sphere
        at: [0.0, 0.0, 0.65]
        r: 0.13
      - op: box
        at: [0.16, 0.0, 0.42]
        size: [0.16, 0.16, 0.16]
        bevel: 0.01
        subtract: true
  - name: dorsal_spine
    material: chitin
    primitive: cone
    at: [0.0, 0.0, 0.30]
    r_bottom: 0.03
    r_top: 0.004
    h: 0.09
    repeat:
      count: 4
      offset: [0.0, 0.0, 0.08]
      scale_step: [0.92, 0.92, 0.95]
"#;
        let bp = Blueprint::parse(bp_yaml, Some("yml")).expect("parse sdf+repeat blueprint");
        let meshes = sculpt_blueprint(&bp);
        assert_eq!(meshes.len(), 5, "1 SDF core + 4 repeated dorsal spines");
        assert!(meshes[0].indices.len() >= 180, "SDF surface nets mesh should be dense watertight");

        let mut baked = HashMap::new();
        for (name, spec) in &bp.materials {
            baked.insert(name.clone(), bake_material(name, spec, 32));
        }
        let glb_p = tmp_path("sdf_repeat_test.glb");
        write_sculpted_glb(&glb_p, &bp, &meshes, &baked).expect("write sdf glb");
        let rep = critic_glb(&glb_p, Some(&bp), None).expect("critic sdf glb");
        assert!(rep.ok, "SDF+repeat glb failed critic: {:?}", rep.findings);
        let _ = fs::remove_file(&glb_p);
    }

    #[test]
    fn test_ceramic_gloss_is_smooth_clearcoat() {
        let spec = blueprint::MaterialSpec {
            preset: "ceramic_gloss".to_string(),
            tint: Some([0.92, 0.68, 0.04]),
            roughness: Some(0.12),
            metallic: Some(0.45),
            wear: Some(0.01),
            emissive: None,
            tiling: None,
        };
        let baked = pbr::bake_material("lambo_paint", &spec, 64);
        assert!(!baked.normal_png.is_empty());
        assert!(!baked.mr_png.is_empty());
        assert!(!baked.double_sided);
    }

    #[test]
    fn test_botanical_branch_and_leaf_spray_sculpt_and_critic() {
        let yaml = r#"
version: 1
asset:
  name: oak_tree_test
  category: prop
  ground_z: 0.0
materials:
  bark:
    preset: tree_bark
    tint: [0.35, 0.25, 0.16]
    roughness: 0.90
  leaves:
    preset: foliage_leaf
    tint: [0.22, 0.48, 0.18]
    roughness: 0.72
parts:
  - name: trunk_and_roots
    tier: primary
    material: bark
    primitive: botanical_branch
    at: [0.0, 0.0, 0.0]
    points: [[0.0, 0.0, 0.0, 0.32], [0.04, 0.02, 0.85, 0.21], [0.08, -0.02, 1.80, 0.15]]
    segments: 16
    flute_count: 6
    flute_amp: 0.22
    fork_depth: 1
    fork_count: 3
  - name: bough_north
    tier: secondary
    material: bark
    primitive: botanical_branch
    at: [0.0, 0.0, 0.0]
    points: [[0.06, -0.01, 1.55, 0.13], [0.45, 0.25, 2.25, 0.08], [0.95, 0.55, 2.75, 0.03]]
    segments: 12
    fork_depth: 2
    fork_count: 3
  - name: crown_leaves_north
    tier: tertiary
    material: leaves
    primitive: leaf_spray
    at: [0.90, 0.50, 2.70]
    spread: [0.55, 0.55, 0.36]
    leaf_count: 90
    leaf_len: 0.14
    leaf_width: 0.07
    leaf_style: broadleaf
    twig_branches: 5
"#;
        let bp = blueprint::Blueprint::parse(yaml, Some("yml")).expect("tree parse");
        let meshes = sculpt_blueprint(&bp);
        assert_eq!(meshes.len(), 3);
        let mut baked = std::collections::HashMap::new();
        for (k, mspec) in &bp.materials {
            baked.insert(k.clone(), pbr::bake_material(k, mspec, 64));
        }
        assert!(baked["leaves"].double_sided);
        let glb_p = tmp_path("oak_tree_test.glb");
        let sum = write_sculpted_glb(&glb_p, &bp, &meshes, &baked).expect("write tree glb");
        assert!(sum.triangle_count > 1000);
        let rep = critic::critic_glb(&glb_p, Some(&bp), Some(0.0)).expect("critic tree");
        assert!(rep.ok, "tree glb failed critic: {:?}", rep.findings);
        let _ = fs::remove_file(&glb_p);
    }

    #[test]
    fn test_concave_lathe_wheel_hub_outward_volume_and_critic_inverted_check() {
        // Reproduce the exact concave recessed wheel_hub_FL lathe profile that gave -0.0148 m^3 before outward repair
        let yaml = r#"version: 1
asset:
  name: hub_winding_test
  category: prop
  ground_z: 0.0
materials:
  alloy:
    preset: brushed_titanium
    tint: [0.55, 0.55, 0.58]
    roughness: 0.28
    metallic: 0.85
parts:
  - name: wheel_hub_FL
    tier: secondary
    material: alloy
    primitive: lathe
    at: [0.0, 0.85, 0.34]
    rot: [-90.0, 0.0, 0.0]
    mirror_y: true
    segments: 24
    subdiv_levels: 1
    smooth_passes: 1
    profile:
      - [0.005, -0.10]
      - [0.08, -0.02]
      - [0.22, -0.14]
      - [0.04, -0.04]
      - [0.22, 0.14]
      - [0.08, 0.02]
      - [0.005, 0.10]"#;
        let bp = blueprint::Blueprint::parse(yaml, Some("yml")).expect("hub parse");
        let meshes = sculpt_blueprint(&bp);
        assert_eq!(meshes.len(), 2);
        let mut baked = std::collections::HashMap::new();
        baked.insert("alloy".to_string(), pbr::bake_material("alloy", &bp.materials["alloy"], 32));
        let glb_p = tmp_path("hub_winding_ok.glb");
        write_sculpted_glb(&glb_p, &bp, &meshes, &baked).expect("write hub glb");
        let rep = critic::critic_glb(&glb_p, Some(&bp), Some(0.0)).expect("critic hub");
        assert!(
            !rep.findings.iter().any(|f| f.code == "inverted_volume"),
            "concave lathe hub should have positive outward volume: {:?}",
            rep.findings
        );
        let _ = fs::remove_file(&glb_p);

        // Now deliberately invert triangle winding on a closed box and verify critic flags inverted_volume
        let box_yaml = r#"version: 1
asset:
  name: flipped_box_test
  category: prop
  ground_z: 0.0
materials:
  steel:
    preset: forged_steel
parts:
  - name: hull
    material: steel
    primitive: beveled_box
    at: [0.0, 0.0, 0.25]
    size: [0.5, 0.5, 0.5]
    bevel: 0.04"#;
        let bp2 = blueprint::Blueprint::parse(box_yaml, Some("yml")).expect("box parse");
        let mut meshes2 = sculpt_blueprint(&bp2);
        for tri in meshes2[0].indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
        let mut baked2 = std::collections::HashMap::new();
        baked2.insert("steel".to_string(), pbr::bake_material("steel", &bp2.materials["steel"], 32));
        let glb_bad = tmp_path("flipped_box_bad.glb");
        write_sculpted_glb(&glb_bad, &bp2, &meshes2, &baked2).expect("write bad box glb");
        let rep2 = critic::critic_glb(&glb_bad, Some(&bp2), Some(0.0)).expect("critic bad box");
        assert!(!rep2.ok && rep2.findings.iter().any(|f| f.code == "inverted_volume"), "expected inverted_volume finding: {:?}", rep2.findings);
        let _ = fs::remove_file(&glb_bad);
    }
}
