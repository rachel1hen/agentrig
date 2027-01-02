mod blueprint;
mod caveman;
mod codegraph;
mod critic;
mod geom;
mod glb;
mod imgmetrics;
mod pbr;
mod reconstruct;

use crate::blueprint::{compact_schema_prompt, json_schema, Blueprint};
use crate::caveman::{compress as caveman_compress, CavemanMode};
use crate::codegraph::{build_index as build_codegraph, query_index as query_codegraph, render_agent_map};
use crate::critic::{critic_glb, critic_glb_with_reference};
use crate::geom::sculpt_blueprint;
use crate::glb::{graft_glb, polish_glb, write_sculpted_glb};
use crate::imgmetrics::{compare_foreground_png_files, compare_png_files};
use crate::pbr::{bake_material, BakedPbr};
use crate::reconstruct::{evolve_weight_bank, reconstruct_from_image, reconstruct_with_options, route_backend, ReconstructionParams, ReconstructionParamsOverride};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    eprintln!(
        "agentrig-kit {} — Rust sculptor, PBR baker, UV grafter, critic, CodeGraph, Caveman & PNG metrics\n\
         \n\
         USAGE:\n\
           agentrig-kit sculpt  --in <blueprint.yml|json> --out <mesh.glb> [--tex-size 512] [--json]\n\
           agentrig-kit graft   --source <mesh.glb> --target <variant.glb> [--target <v2.glb>...] [--json]\n\
           agentrig-kit polish  --in <mesh.glb> --out <polished.glb> [--taubin-passes 3] [--sharpen 0.22] [--crease-deg 45] [--json]\n\
           agentrig-kit critic  --in <asset.glb> [--blueprint <bp.yml>] [--ground-z 0.0] [--ref-image <ref.png>] [--render <front.png>] [--ref-threshold 85.0] [--json]\n\
           agentrig-kit schema  [--compact | --json-schema]\n\
           agentrig-kit graph   <index|query|stats> [flags]\n\
           agentrig-kit caveman [--in <file> | --text <str>] [--out <file>] [--mode lite|full|ultra] [--json]\n\
           agentrig-kit reconstruct --image <ref.png> --out <mesh.glb> [--prior <p.json>] [--weights <w.json|dir>] [--evolve <w.json>] [--subject <name>] [--archetype <arch>] [--res 72] [--tex-size 512] [--depth-exp 0.42] [--relief-scale 0.045] [--thickness-scale 1.0] [--taubin-passes 2] [--back-mix 0.38] [--back-dome-ratio 0.78] [--keep-largest true|false] [--uv-front-sharpness 0.72] [--focal-parts auto] [--json]\n\
           agentrig-kit route       [--archetype <arch>] [--device cpu|cuda|mps] [--has-image] [--available b1,b2] [--weights <w.json>] [--json]\n\
           agentrig-kit evolve      --weights <w.json> --backend <name> --score <0..100> [--archetype <arch>] [--device cpu|cuda|mps] [--latency-ms 0] [--prior-slug <slug>] [--fg-iou 0.0] [--signed-vol 0.0] [--params-json <json>] [--json]\n\
           agentrig-kit metrics --a <img_a.png> --b <img_b.png> [--pixel-tol 12.0] [--foreground] [--fg-size 128] [--json]\n\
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
    let mut ref_image: Option<PathBuf> = None;
    let mut render_image: Option<PathBuf> = None;
    let mut ref_threshold: f32 = 85.0;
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
            "--ref-image" => {
                i += 1;
                ref_image = Some(PathBuf::from(
                    args.get(i).ok_or("--ref-image requires a path")?,
                ));
            }
            "--render" => {
                i += 1;
                render_image = Some(PathBuf::from(
                    args.get(i).ok_or("--render requires a path")?,
                ));
            }
            "--ref-threshold" => {
                i += 1;
                let s = args.get(i).ok_or("--ref-threshold requires a float")?;
                ref_threshold = s
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --ref-threshold '{}'", s))?;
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
    let report = critic_glb_with_reference(
        &in_path,
        bp.as_ref(),
        ground_z,
        ref_image.as_deref(),
        render_image.as_deref(),
        ref_threshold,
    )?;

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


fn cmd_polish(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut taubin_passes: u8 = 3;
    let mut sharpen: f32 = 0.22;
    let mut crease_deg: Option<f32> = Some(45.0);
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                in_path = Some(PathBuf::from(args.get(i).ok_or("--in requires a path")?));
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--taubin-passes" => {
                i += 1;
                let s = args.get(i).ok_or("--taubin-passes requires an integer")?;
                taubin_passes = s
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --taubin-passes '{}'", s))?;
            }
            "--sharpen" => {
                i += 1;
                let s = args.get(i).ok_or("--sharpen requires a float")?;
                sharpen = s
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --sharpen '{}'", s))?;
            }
            "--crease-deg" => {
                i += 1;
                let s = args.get(i).ok_or("--crease-deg requires a float or 'none'")?;
                if s.eq_ignore_ascii_case("none") {
                    crease_deg = None;
                } else {
                    crease_deg = Some(
                        s.parse::<f32>()
                            .map_err(|_| format!("invalid --crease-deg '{}'", s))?,
                    );
                }
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown polish flag '{}'", other)),
        }
        i += 1;
    }
    let in_path = in_path.ok_or("polish requires --in <mesh.glb>")?;
    let out_path = out_path.ok_or("polish requires --out <polished.glb>")?;
    let summary = polish_glb(&in_path, &out_path, taubin_passes, sharpen, crease_deg)?;
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "polished {} ({} meshes, {} verts, {} -> {} tris, {} degenerates removed) -> {}",
            summary.file,
            summary.meshes_polished,
            summary.vertices,
            summary.triangles_in,
            summary.triangles_out,
            summary.degenerates_removed,
            summary.out_path
        );
    }
    Ok(())
}


fn cmd_graph(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("stats");
    let rest = if args.is_empty() { &[][..] } else { &args[1..] };
    let mut root = PathBuf::from(".");
    let mut out_json: Option<PathBuf> = None;
    let mut out_map: Option<PathBuf> = None;
    let mut term: Option<String> = None;
    let mut limit: usize = 20;
    let mut as_json = false;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--root" | "-r" => {
                i += 1;
                root = PathBuf::from(rest.get(i).ok_or("--root requires a path")?);
            }
            "--out" | "-o" => {
                i += 1;
                out_json = Some(PathBuf::from(rest.get(i).ok_or("--out requires a path")?));
            }
            "--map" => {
                i += 1;
                out_map = Some(PathBuf::from(rest.get(i).ok_or("--map requires a path")?));
            }
            "--limit" => {
                i += 1;
                let s = rest.get(i).ok_or("--limit requires an integer")?;
                limit = s.parse::<usize>().map_err(|_| format!("invalid --limit '{}'", s))?;
            }
            "--json" => as_json = true,
            other if !other.starts_with('-') && term.is_none() => {
                term = Some(other.to_string());
            }
            other => return Err(format!("unknown graph flag '{}'", other)),
        }
        i += 1;
    }

    let idx = build_codegraph(&root)?;
    match sub {
        "index" => {
            let json_path = out_json.unwrap_or_else(|| root.join("docs").join("CODEGRAPH.json"));
            let map_path = out_map.unwrap_or_else(|| root.join("docs").join("AGENT_MAP.md"));
            if let Some(p) = json_path.parent() {
                fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
            }
            if let Some(p) = map_path.parent() {
                fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
            }
            let payload = serde_json::to_string_pretty(&idx).map_err(|e| e.to_string())?;
            fs::write(&json_path, payload).map_err(|e| format!("write {}: {}", json_path.display(), e))?;
            let md = render_agent_map(&idx);
            fs::write(&map_path, md).map_err(|e| format!("write {}: {}", map_path.display(), e))?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "repo_files": idx.repo_files,
                        "total_loc": idx.total_loc,
                        "rust_loc": idx.rust_loc,
                        "rust_loc_pct": idx.rust_loc_pct,
                        "edges": idx.edges.len(),
                        "codegraph_json": json_path.display().to_string(),
                        "agent_map_md": map_path.display().to_string(),
                    }))
                    .map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "indexed {} files ({} LOC, Rust {:.1}%, {} edges) -> {}, {}",
                    idx.repo_files,
                    idx.total_loc,
                    idx.rust_loc_pct,
                    idx.edges.len(),
                    json_path.display(),
                    map_path.display()
                );
            }
            Ok(())
        }
        "query" => {
            let q = term.ok_or("graph query requires <symbol_or_path>")?;
            let res = query_codegraph(&idx, &q, limit);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("query '{}' -> {} match(es)", res.term, res.total_matches);
                for m in &res.matches {
                    let syms: Vec<String> = m
                        .matched_symbols
                        .iter()
                        .map(|s| format!("{} {}@{}", s.kind, s.name, s.line))
                        .collect();
                    println!(
                        "  {} ({}, {}L) [{}] in={} out={}",
                        m.path,
                        m.lang,
                        m.loc,
                        syms.join(", "),
                        m.imported_by.len(),
                        m.imports_resolved.len()
                    );
                }
            }
            Ok(())
        }
        "stats" => {
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "repo_files": idx.repo_files,
                        "total_loc": idx.total_loc,
                        "rust_loc": idx.rust_loc,
                        "rust_loc_pct": idx.rust_loc_pct,
                        "edges": idx.edges.len(),
                        "languages": idx.languages,
                    }))
                    .map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "codegraph: {} files, {} LOC (Rust {:.1}%), {} edges",
                    idx.repo_files, idx.total_loc, idx.rust_loc_pct, idx.edges.len()
                );
                for l in &idx.languages {
                    println!("  {:<12} {:>4} files {:>7} LOC ({:>5.1}%)", l.lang, l.files, l.loc, l.pct);
                }
            }
            Ok(())
        }
        other => Err(format!("unknown graph subcommand '{}' (expected index|query|stats)", other)),
    }
}

fn cmd_caveman(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut inline_text: Option<String> = None;
    let mut mode = CavemanMode::Full;
    let mut as_json = false;
    let mut stats_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                in_path = Some(PathBuf::from(args.get(i).ok_or("--in requires a path")?));
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--text" | "-t" => {
                i += 1;
                inline_text = Some(args.get(i).ok_or("--text requires a string")?.clone());
            }
            "--mode" | "-m" => {
                i += 1;
                mode = CavemanMode::parse(args.get(i).ok_or("--mode requires lite|full|ultra")?)?;
            }
            "--stats" => stats_only = true,
            "--json" => as_json = true,
            other => return Err(format!("unknown caveman flag '{}'", other)),
        }
        i += 1;
    }

    let raw = if let Some(t) = inline_text {
        t
    } else if let Some(p) = in_path {
        fs::read_to_string(&p).map_err(|e| format!("read {}: {}", p.display(), e))?
    } else {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("read stdin: {}", e))?;
        buf
    };

    let res = caveman_compress(&raw, mode);
    if let Some(op) = &out_path {
        if let Some(p) = op.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
        }
        fs::write(op, &res.text).map_err(|e| format!("write {}: {}", op.display(), e))?;
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
        );
    } else if stats_only {
        println!(
            "caveman[{}]: {} -> {} chars (~{} -> ~{} tok, saved {:.1}%)",
            res.stats.mode,
            res.stats.orig_chars,
            res.stats.comp_chars,
            res.stats.orig_est_tokens,
            res.stats.comp_est_tokens,
            res.stats.saved_pct
        );
    } else if out_path.is_none() {
        print!("{}", res.text);
    } else {
        println!(
            "caveman[{}]: {} -> {} chars ({:.1}% saved) -> {}",
            res.stats.mode,
            res.stats.orig_chars,
            res.stats.comp_chars,
            res.stats.saved_pct,
            out_path.unwrap().display()
        );
    }
    Ok(())
}

fn cmd_metrics(args: &[String]) -> Result<(), String> {
    let mut path_a: Option<PathBuf> = None;
    let mut path_b: Option<PathBuf> = None;
    let mut pixel_tol: f64 = 12.0;
    let mut foreground = false;
    let mut fg_size: usize = 128;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--a" | "-a" => {
                i += 1;
                path_a = Some(PathBuf::from(args.get(i).ok_or("--a requires a PNG path")?));
            }
            "--b" | "-b" => {
                i += 1;
                path_b = Some(PathBuf::from(args.get(i).ok_or("--b requires a PNG path")?));
            }
            "--pixel-tol" => {
                i += 1;
                let s = args.get(i).ok_or("--pixel-tol requires a float")?;
                pixel_tol = s.parse::<f64>().map_err(|_| format!("invalid --pixel-tol '{}'", s))?;
            }
            "--foreground" => foreground = true,
            "--fg-size" => {
                i += 1;
                let s = args.get(i).ok_or("--fg-size requires an integer")?;
                fg_size = s.parse::<usize>().map_err(|_| format!("invalid --fg-size '{}'", s))?.clamp(16, 512);
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown metrics flag '{}'", other)),
        }
        i += 1;
    }

    let pa = path_a.ok_or("metrics requires --a <img_a.png>")?;
    let pb = path_b.ok_or("metrics requires --b <img_b.png>")?;

    if foreground {
        let fg = compare_foreground_png_files(&pa, &pb, fg_size)?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&fg).map_err(|e| e.to_string())?);
        } else {
            println!(
                "fg_metrics: score={:.2}/100 ssim={:.4} iou={:.4} edge={:.4} head={:.4} dE={:.2} aspect_match={:.3}",
                fg.fg_similarity_score_0_100, fg.fg_ssim, fg.fg_silhouette_iou, fg.fg_edge_similarity, fg.fg_head_crop_similarity, fg.fg_delta_e, fg.aspect_match
            );
        }
    } else {
        let m = compare_png_files(&pa, &pb, pixel_tol)?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&m).map_err(|e| e.to_string())?);
        } else {
            println!(
                "metrics: score={:.2}/100 ssim={:.4} psnr={:.2}dB dE={:.2} iou={:.4} diff={:.4}",
                m.similarity_score_0_100, m.ssim, m.psnr_db, m.delta_e, m.silhouette_iou, m.diff_pixel_ratio
            );
        }
    }
    Ok(())
}


fn cmd_reconstruct(args: &[String]) -> Result<(), String> {
    let mut image_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut prior_path: Option<PathBuf> = None;
    let mut weights_path: Option<PathBuf> = None;
    let mut evolve_path: Option<PathBuf> = None;
    let mut subject = String::new();
    let mut archetype = String::new();
    let mut res_opt: Option<usize> = None;
    let mut tex_size: usize = 512;
    let mut ov = ReconstructionParamsOverride::default();
    let mut has_ov = false;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--image" | "-i" => {
                i += 1;
                image_path = Some(PathBuf::from(
                    args.get(i).ok_or("--image requires a path")?,
                ));
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires a path")?,
                ));
            }
            "--prior" => {
                i += 1;
                prior_path = Some(PathBuf::from(
                    args.get(i).ok_or("--prior requires a path")?,
                ));
            }
            "--weights" | "--state" => {
                i += 1;
                weights_path = Some(PathBuf::from(
                    args.get(i).ok_or("--weights requires a path")?,
                ));
            }
            "--evolve" => {
                i += 1;
                evolve_path = Some(PathBuf::from(
                    args.get(i).ok_or("--evolve requires a weight bank path")?,
                ));
            }
            "--subject" => {
                i += 1;
                subject = args.get(i).ok_or("--subject requires a string")?.clone();
            }
            "--archetype" => {
                i += 1;
                archetype = args.get(i).ok_or("--archetype requires a string")?.clone();
            }
            "--res" => {
                i += 1;
                let s = args.get(i).ok_or("--res requires an integer")?;
                res_opt = Some(s.parse::<usize>().map_err(|_| format!("invalid --res '{}'", s))?);
            }
            "--tex-size" => {
                i += 1;
                let s = args.get(i).ok_or("--tex-size requires an integer")?;
                tex_size = s.parse::<usize>().map_err(|_| format!("invalid --tex-size '{}'", s))?;
            }
            "--depth-exp" => {
                i += 1;
                let s = args.get(i).ok_or("--depth-exp requires a float")?;
                ov.depth_exponent = Some(s.parse::<f32>().map_err(|_| format!("invalid --depth-exp '{}'", s))?);
                has_ov = true;
            }
            "--relief-scale" => {
                i += 1;
                let s = args.get(i).ok_or("--relief-scale requires a float")?;
                ov.relief_scale = Some(s.parse::<f32>().map_err(|_| format!("invalid --relief-scale '{}'", s))?);
                has_ov = true;
            }
            "--thickness-scale" => {
                i += 1;
                let s = args.get(i).ok_or("--thickness-scale requires a float")?;
                ov.thickness_scale = Some(s.parse::<f32>().map_err(|_| format!("invalid --thickness-scale '{}'", s))?);
                has_ov = true;
            }
            "--taubin-passes" => {
                i += 1;
                let s = args.get(i).ok_or("--taubin-passes requires an integer")?;
                ov.taubin_passes = Some(s.parse::<u8>().map_err(|_| format!("invalid --taubin-passes '{}'", s))?);
                has_ov = true;
            }
            "--back-mix" => {
                i += 1;
                let s = args.get(i).ok_or("--back-mix requires a float")?;
                ov.back_delight_mix = Some(s.parse::<f32>().map_err(|_| format!("invalid --back-mix '{}'", s))?);
                has_ov = true;
            }
            "--uv-front-sharpness" => {
                i += 1;
                let s = args.get(i).ok_or("--uv-front-sharpness requires a float")?;
                ov.uv_front_sharpness = Some(s.parse::<f32>().map_err(|_| format!("invalid --uv-front-sharpness '{}'", s))?);
                has_ov = true;
            }
            "--focal-parts" => {
                i += 1;
                let s = args.get(i).ok_or("--focal-parts requires a mode")?.clone();
                ov.procedural_focal_parts = Some(s);
                has_ov = true;
            }
            "--back-dome-ratio" => {
                i += 1;
                let s = args.get(i).ok_or("--back-dome-ratio requires a float")?;
                ov.back_dome_ratio = Some(s.parse::<f32>().map_err(|_| format!("invalid --back-dome-ratio '{}'", s))?);
                has_ov = true;
            }
            "--keep-largest" => {
                i += 1;
                let s = args.get(i).ok_or("--keep-largest requires true|false")?;
                let b = matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
                ov.keep_largest_component = Some(b);
                has_ov = true;
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown reconstruct flag '{}'", other)),
        }
        i += 1;
    }
    let img = image_path.ok_or("reconstruct requires --image <ref.png>")?;
    let out = out_path.ok_or("reconstruct requires --out <mesh.glb>")?;
    let summary = reconstruct_with_options(
        &img,
        &out,
        prior_path.as_deref(),
        weights_path.as_deref(),
        &subject,
        &archetype,
        res_opt,
        tex_size,
        if has_ov { Some(&ov) } else { None },
        evolve_path.as_deref(),
    )?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        println!(
            "Reconstructed {} ({} verts, {} tris, prior={}, vol={:.4} m3, critic={:?}) -> {}",
            summary.out_path,
            summary.vertex_count,
            summary.triangle_count,
            summary.prior_used,
            summary.signed_volume_m3,
            summary.critic_score,
            summary.weights_source
        );
    }
    Ok(())
}

fn cmd_route(args: &[String]) -> Result<(), String> {
    let mut archetype = String::from("prop_creature");
    let mut device = String::from("cpu");
    let mut has_image = false;
    let mut available: Vec<String> = Vec::new();
    let mut weights_path: Option<PathBuf> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--archetype" => {
                i += 1;
                archetype = args.get(i).ok_or("--archetype requires a string")?.clone();
            }
            "--device" => {
                i += 1;
                device = args.get(i).ok_or("--device requires a string")?.clone();
            }
            "--has-image" => has_image = true,
            "--no-image" => has_image = false,
            "--available" => {
                i += 1;
                let s = args.get(i).ok_or("--available requires comma-separated backends")?;
                available = s
                    .split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
            }
            "--weights" | "--state" => {
                i += 1;
                weights_path = Some(PathBuf::from(
                    args.get(i).ok_or("--weights requires a path")?,
                ));
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown route flag '{}'", other)),
        }
        i += 1;
    }
    let decision = route_backend(
        weights_path.as_deref(),
        &archetype,
        &device,
        has_image,
        &available,
    );
    if as_json {
        println!("{}", serde_json::to_string_pretty(&decision).unwrap());
    } else {
        println!(
            "Route [{}] -> {} (ranked={}, source={})",
            decision.context_key,
            decision.selected_backend,
            decision.ranked_backends.join(">"),
            decision.weights_source
        );
    }
    Ok(())
}

fn cmd_evolve(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<PathBuf> = None;
    let mut archetype = String::from("prop_creature");
    let mut device = String::from("cpu");
    let mut backend = String::new();
    let mut score: Option<f32> = None;
    let mut latency_ms: f32 = 0.0;
    let mut prior_slug: Option<String> = None;
    let mut fg_iou: Option<f32> = None;
    let mut signed_vol: Option<f32> = None;
    let mut params_json: Option<String> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "--state" => {
                i += 1;
                weights_path = Some(PathBuf::from(
                    args.get(i).ok_or("--weights requires a path")?,
                ));
            }
            "--archetype" => {
                i += 1;
                archetype = args.get(i).ok_or("--archetype requires a string")?.clone();
            }
            "--device" => {
                i += 1;
                device = args.get(i).ok_or("--device requires a string")?.clone();
            }
            "--backend" => {
                i += 1;
                backend = args.get(i).ok_or("--backend requires a string")?.clone();
            }
            "--score" => {
                i += 1;
                let s = args.get(i).ok_or("--score requires a float")?;
                score = Some(s.parse::<f32>().map_err(|_| format!("invalid --score '{}'", s))?);
            }
            "--latency-ms" => {
                i += 1;
                let s = args.get(i).ok_or("--latency-ms requires a float")?;
                latency_ms = s.parse::<f32>().map_err(|_| format!("invalid --latency-ms '{}'", s))?;
            }
            "--prior-slug" => {
                i += 1;
                prior_slug = Some(args.get(i).ok_or("--prior-slug requires a string")?.clone());
            }
            "--fg-iou" => {
                i += 1;
                let s = args.get(i).ok_or("--fg-iou requires a float")?;
                fg_iou = Some(s.parse::<f32>().map_err(|_| format!("invalid --fg-iou '{}'", s))?);
            }
            "--signed-vol" => {
                i += 1;
                let s = args.get(i).ok_or("--signed-vol requires a float")?;
                signed_vol = Some(s.parse::<f32>().map_err(|_| format!("invalid --signed-vol '{}'", s))?);
            }
            "--params-json" => {
                i += 1;
                params_json = Some(args.get(i).ok_or("--params-json requires a JSON string")?.clone());
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown evolve flag '{}'", other)),
        }
        i += 1;
    }
    let wp = weights_path.ok_or("evolve requires --weights <w.json>")?;
    if backend.is_empty() {
        return Err("evolve requires --backend <name>".to_string());
    }
    let sc = score.ok_or("evolve requires --score <0..100>")?;
    let parsed_params: Option<ReconstructionParams> = if let Some(pj) = params_json {
        Some(serde_json::from_str::<ReconstructionParams>(&pj).map_err(|e| format!("invalid --params-json: {}", e))?)
    } else {
        None
    };
    let summary = evolve_weight_bank(
        &wp,
        &archetype,
        &device,
        &backend,
        sc,
        latency_ms,
        prior_slug.as_deref(),
        fg_iou,
        signed_vol,
        parsed_params.as_ref(),
    )?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        println!(
            "Evolved {} [{} / {}] -> score={:.1}, ema={:.2}, count={}, promoted={}",
            summary.weights_path,
            summary.context_key,
            summary.backend,
            summary.score_recorded,
            summary.ema_quality_after,
            summary.count_after,
            summary.promoted_params
        );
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
        "polish" => cmd_polish(&args[2..]),
        "critic" => cmd_critic(&args[2..]),
        "schema" => cmd_schema(&args[2..]),
        "graph" => cmd_graph(&args[2..]),
        "caveman" => cmd_caveman(&args[2..]),
        "reconstruct" => cmd_reconstruct(&args[2..]),
        "route" => cmd_route(&args[2..]),
        "evolve" => cmd_evolve(&args[2..]),
        "metrics" => cmd_metrics(&args[2..]),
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

    #[test]
    fn test_polish_glb_smooths_jitter_removes_degenerates_and_preserves_colors() {
        let yaml = r#"version: 1
asset:
  name: polish_sphere_test
  category: prop
  ground_z: 0.0
materials:
  clay:
    preset: painted_wood
    tint: [0.7, 0.5, 0.4]
parts:
  - name: bust
    material: clay
    primitive: sphere
    at: [0.0, 0.0, 0.5]
    r: 0.5
    segments: 16
    rings: 12"#;
        let bp = blueprint::Blueprint::parse(yaml, Some("yml")).expect("parse sphere");
        let mut meshes = sculpt_blueprint(&bp);
        assert_eq!(meshes.len(), 1);
        // Inject high-frequency stair-step vertex noise centered around (0, 0.5, 0) in Z-up
        let mut noisy_pos = Vec::with_capacity(meshes[0].positions.len());
        let mut cols = Vec::with_capacity(meshes[0].positions.len());
        for (vi, &p) in meshes[0].positions.iter().enumerate() {
            let jitter = if vi % 2 == 0 { 0.03 } else { -0.03 };
            let dx = p[0];
            let dy = p[1];
            let dz = p[2] - 0.5;
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
            noisy_pos.push([
                p[0] + jitter * (dx / len),
                p[1] + jitter * (dy / len),
                p[2] + jitter * (dz / len),
            ]);
            cols.push([0.8f32, 0.35, 0.25]);
        }
        meshes[0].positions = noisy_pos;
        // Append one degenerate triangle referencing the same vertex twice
        let first_v = meshes[0].indices[0];
        meshes[0].indices.extend_from_slice(&[first_v, first_v, first_v]);

        let raw_p = tmp_path("polish_raw.glb");
        let out_p = tmp_path("polish_out.glb");
        // Write custom raw GLB carrying COLOR_0 + TEXCOORD_0 + POSITION + indices
        let mut bin = Vec::new();
        let align4 = |b: &mut Vec<u8>| {
            while b.len() % 4 != 0 {
                b.push(0);
            }
        };
        let push_f3 = |b: &mut Vec<u8>, data: &[[f32; 3]]| -> (usize, usize, [f32; 3], [f32; 3]) {
            align4(b);
            let off = b.len();
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for v in data {
                for k in 0..3 {
                    b.extend_from_slice(&v[k].to_le_bytes());
                    mn[k] = mn[k].min(v[k]);
                    mx[k] = mx[k].max(v[k]);
                }
            }
            (off, b.len() - off, mn, mx)
        };
        let push_f2 = |b: &mut Vec<u8>, data: &[[f32; 2]]| -> (usize, usize) {
            align4(b);
            let off = b.len();
            for v in data {
                b.extend_from_slice(&v[0].to_le_bytes());
                b.extend_from_slice(&v[1].to_le_bytes());
            }
            (off, b.len() - off)
        };
        let push_u32 = |b: &mut Vec<u8>, data: &[u32]| -> (usize, usize) {
            align4(b);
            let off = b.len();
            for &x in data {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (off, b.len() - off)
        };
        let (p_off, p_len, p_mn, p_mx) = push_f3(&mut bin, &meshes[0].positions);
        let (c_off, c_len, _, _) = push_f3(&mut bin, &cols);
        let (u_off, u_len) = push_f2(&mut bin, &meshes[0].uvs);
        let (i_off, i_len) = push_u32(&mut bin, &meshes[0].indices);
        let raw_doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{
                "name": "bust",
                "primitives": [{
                    "attributes": { "POSITION": 0, "COLOR_0": 1, "TEXCOORD_0": 2 },
                    "indices": 3
                }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": meshes[0].positions.len(), "type": "VEC3", "min": p_mn, "max": p_mx },
                { "bufferView": 1, "componentType": 5126, "count": cols.len(), "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": meshes[0].uvs.len(), "type": "VEC2" },
                { "bufferView": 3, "componentType": 5125, "count": meshes[0].indices.len(), "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962 },
                { "buffer": 0, "byteOffset": c_off, "byteLength": c_len, "target": 34962 },
                { "buffer": 0, "byteOffset": u_off, "byteLength": u_len, "target": 34962 },
                { "buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963 }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        write_glb(&raw_p, &raw_doc, &bin, &[]).expect("write raw polish glb");

        let sum = polish_glb(&raw_p, &out_p, 3, 0.15, Some(45.0)).expect("polish glb");
        assert_eq!(sum.meshes_polished, 1);
        assert_eq!(sum.degenerates_removed, 1);
        assert_eq!(sum.triangles_out + 1, sum.triangles_in);

        let out_doc = load_glb(&out_p).expect("reload polished glb");
        let prim = &out_doc.doc["meshes"][0]["primitives"][0];
        assert!(prim["attributes"].get("POSITION").is_some());
        assert!(prim["attributes"].get("NORMAL").is_some());
        assert!(prim["attributes"].get("TEXCOORD_0").is_some());
        assert!(prim["attributes"].get("TANGENT").is_some());
        assert!(prim["attributes"].get("COLOR_0").is_some());

        let p_acc = prim["attributes"]["POSITION"].as_u64().unwrap() as usize;
        let (p_flat, _) = crate::glb::read_accessor_f32(&out_doc.doc, &out_doc.bin, p_acc).unwrap();
        let rad_dev = |pts: &[[f32; 3]]| -> f32 {
            let mut s = 0.0f32;
            for p in pts {
                let r = (p[0] * p[0] + p[1] * p[1] + (p[2] - 0.5) * (p[2] - 0.5)).sqrt();
                s += (r - 0.5).abs();
            }
            s / (pts.len() as f32)
        };
        let polished_pts: Vec<[f32; 3]> = p_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let before_dev = rad_dev(&meshes[0].positions);
        let after_dev = rad_dev(&polished_pts);
        assert!(after_dev < before_dev * 0.65, "expected jitter reduced: {} -> {}", before_dev, after_dev);

        let _ = fs::remove_file(&raw_p);
        let _ = fs::remove_file(&out_p);
    }

    #[test]
    fn test_nextgen_pbr_presets_and_occlusion_texture() {
        assert_eq!(blueprint::resolve_preset_alias("sakura_petal"), Some("translucent_leaf"));
        assert_eq!(blueprint::resolve_preset_alias("royal_banner"), Some("cloth_banner"));
        assert_eq!(blueprint::resolve_preset_alias("castle_moat_water"), Some("moat_water"));
        assert_eq!(blueprint::resolve_preset_alias("stained_glass"), Some("translucent_crystal"));

        let yaml = r#"
version: 1
asset:
  name: fx_castle_props
  category: architecture
  ground_z: 0.0
materials:
  foliage:
    preset: translucent_leaf
  banner:
    preset: cloth_banner
  moat:
    preset: moat_water
parts:
  - name: ivy_bush
    primitive: beveled_box
    material: foliage
    at: [0.0, 0.0, 0.3]
    size: [0.6, 0.6, 0.6]
  - name: gate_banner
    primitive: beveled_box
    material: banner
    at: [0.8, 0.0, 0.8]
    size: [0.1, 0.4, 0.8]
  - name: moat_surface
    primitive: beveled_box
    material: moat
    at: [0.0, 1.0, 0.05]
    size: [1.5, 0.8, 0.1]
"#;
        let bp = blueprint::Blueprint::parse(yaml, Some("yml")).expect("fx props parse");
        let meshes = sculpt_blueprint(&bp);
        let mut baked = std::collections::HashMap::new();
        for (k, mspec) in &bp.materials {
            baked.insert(k.clone(), pbr::bake_material(k, mspec, 64));
        }
        assert!(baked["foliage"].double_sided);
        assert!(baked["banner"].double_sided);
        assert!(!baked["moat"].double_sided);

        let glb_p = tmp_path("nextgen_pbr_ao.glb");
        write_sculpted_glb(&glb_p, &bp, &meshes, &baked).expect("write fx glb");
        let doc = load_glb(&glb_p).expect("reload fx glb");
        let mats = doc.doc["materials"].as_array().expect("materials");
        assert_eq!(mats.len(), 3);
        for m in mats {
            let pbr = &m["pbrMetallicRoughness"];
            assert!(pbr.get("baseColorTexture").is_some(), "missing baseColorTexture");
            assert!(pbr.get("metallicRoughnessTexture").is_some(), "missing metallicRoughnessTexture");
            assert!(m.get("normalTexture").is_some(), "missing normalTexture");
            assert!(m.get("occlusionTexture").is_some(), "missing occlusionTexture");
        }
        let _ = fs::remove_file(&glb_p);
    }

    #[test]
    fn test_reconstruct_from_png_with_prior_and_critic_pass() {
        let w = 64u32;
        let h = 64u32;
        let mut rgb = vec![245u8; (w * h * 3) as usize];
        // Draw centered silhouette (pointed hat + blue torso + split legs) on light studio backdrop
        for py in 0..h {
            for px in 0..w {
                let nx = (px as f32 / w as f32) - 0.5;
                let ny = py as f32 / h as f32;
                let inside_hat = ny >= 0.08 && ny < 0.34 && nx.abs() <= (ny - 0.08) * 0.72 + 0.03;
                let inside_torso = ny >= 0.34 && ny < 0.68 && nx.abs() <= 0.22;
                let inside_legs = ny >= 0.68 && ny <= 0.92 && (nx.abs() >= 0.05 && nx.abs() <= 0.20);
                if inside_hat || inside_torso || inside_legs {
                    let idx = ((py * w + px) * 3) as usize;
                    rgb[idx] = 56;
                    rgb[idx + 1] = 104;
                    rgb[idx + 2] = 188;
                }
            }
        }
        let png_p = tmp_path("recon_wizard.png");
        fs::write(&png_p, pbr::encode_png_rgb(w, h, &rgb)).expect("write test png");
        let prior_p = tmp_path("recon_prior.json");
        let prior_json = serde_json::json!({
            "slug": "wizard_test",
            "subject": "Wizard",
            "archetype": "biped",
            "quality_score": 91.5,
            "bounds_m": { "length_x": 0.48, "width_y": 0.72, "height_z": 1.04 },
            "palette": { "roughness": 0.58, "metallic": 0.04 },
            "z_slices": [
                { "idx": 0, "z_frac": 0.06, "cx": 0.0, "cy": 0.0, "rx": 0.16, "ry": 0.18, "density": 0.1 },
                { "idx": 1, "z_frac": 0.50, "cx": 0.0, "cy": 0.0, "rx": 0.20, "ry": 0.26, "density": 0.2 },
                { "idx": 2, "z_frac": 0.92, "cx": 0.0, "cy": 0.0, "rx": 0.09, "ry": 0.09, "density": 0.1 }
            ]
        });
        fs::write(&prior_p, serde_json::to_string(&prior_json).unwrap()).expect("write prior json");
        let out_p = tmp_path("recon_wizard.glb");
        let sum = reconstruct_from_image(&png_p, &out_p, Some(&prior_p), None, "Frost Wizard", "biped", 48, 128)
            .expect("reconstruct_from_image");
        assert!(sum.vertex_count > 100 && sum.triangle_count > 150, "mesh too small: {:?}", sum);
        assert!(sum.signed_volume_m3 > 0.01, "expected positive outward signed volume: {}", sum.signed_volume_m3);
        assert!((sum.bounds_zup_min[2]).abs() < 0.02, "expected grounded z=0: {:?}", sum.bounds_zup_min);
        let rep = critic_glb(&out_p, None, Some(0.0)).expect("critic_glb");
        assert_eq!(rep.major_count, 0, "expected 0 major findings: {:?}", rep.findings);
        let _ = fs::remove_file(&png_p);
        let _ = fs::remove_file(&prior_p);
        let _ = fs::remove_file(&out_p);
    }

    #[test]
    fn test_ucb_routing_and_weight_bank_evolution() {
        let w = 48u32;
        let h = 48u32;
        let mut rgb = vec![245u8; (w * h * 3) as usize];
        for py in 0..h {
            for px in 0..w {
                let nx = (px as f32 / w as f32) - 0.5;
                let ny = py as f32 / h as f32;
                if ny >= 0.14 && ny <= 0.88 && nx.abs() <= 0.24 {
                    let idx = ((py * w + px) * 3) as usize;
                    rgb[idx] = 74;
                    rgb[idx + 1] = 128;
                    rgb[idx + 2] = 196;
                }
            }
        }
        let png_p = tmp_path("evolve_recon.png");
        fs::write(&png_p, pbr::encode_png_rgb(w, h, &rgb)).expect("write png");
        let bank_p = tmp_path("evolve_bank.json");
        let bank_json = serde_json::json!({
            "version": 1,
            "format": "agentrig_ar3w_v1",
            "generator_sources": ["triposr", "sf3d", "spar3d", "agentrig_kit_reconstruct"],
            "priors": {
                "wizard_evolve_test": {
                    "slug": "wizard_evolve_test",
                    "subject": "Wizard",
                    "archetype": "biped",
                    "quality_score": 88.0,
                    "bounds_m": { "length_x": 0.45, "width_y": 0.65, "height_z": 1.0 },
                    "palette": { "roughness": 0.55, "metallic": 0.05 },
                    "z_slices": [
                        { "idx": 0, "z_frac": 0.10, "cx": 0.0, "cy": 0.0, "rx": 0.16, "ry": 0.18, "density": 0.2 },
                        { "idx": 1, "z_frac": 0.55, "cx": 0.0, "cy": 0.0, "rx": 0.18, "ry": 0.22, "density": 0.3 }
                    ]
                }
            }
        });
        fs::write(&bank_p, serde_json::to_string_pretty(&bank_json).unwrap()).expect("write bank");
        let out_p = tmp_path("evolve_out.glb");
        let ov = ReconstructionParamsOverride {
            depth_exponent: Some(0.51),
            relief_scale: Some(0.062),
            thickness_scale: Some(1.08),
            grid_res: Some(44),
            taubin_passes: Some(2),
            back_delight_mix: Some(0.42),
            ..Default::default()
        };
        let sum = reconstruct_with_options(
            &png_p,
            &out_p,
            None,
            Some(&bank_p),
            "Wizard",
            "biped",
            None,
            96,
            Some(&ov),
            Some(&bank_p),
        )
        .expect("reconstruct with evolve");
        assert!(sum.evolved.is_some(), "expected evolve summary");
        let ev = sum.evolved.as_ref().unwrap();
        assert_eq!(ev.count_after, 1);
        assert!(ev.promoted_params);

        // Promote SF3D even higher, verify UCB picks SF3D when available and agentrig_kit_reconstruct retains promoted params
        let custom_params = ReconstructionParams {
            depth_exponent: 0.49,
            relief_scale: 0.055,
            thickness_scale: 1.05,
            grid_res: 80,
            taubin_passes: 3,
            back_delight_mix: 0.35,
            ..Default::default()
        };
        let ev2 = evolve_weight_bank(
            &bank_p,
            "biped",
            "cpu",
            "sf3d",
            99.5,
            420.0,
            Some("wizard_evolve_test"),
            Some(0.84),
            Some(0.22),
            Some(&custom_params),
        )
        .expect("evolve sf3d");
        assert_eq!(ev2.prior_updated, "wizard_evolve_test");
        assert!(ev2.promoted_params);

        // Lower triposr & agentrig_kit_reconstruct EMA below sf3d=99.5 so UCB selection is unambiguous
        for _ in 0..2 {
            let _ = evolve_weight_bank(
                &bank_p,
                "biped",
                "cpu",
                "agentrig_kit_reconstruct",
                70.0,
                310.0,
                None,
                None,
                None,
                None,
            )
            .expect("evolve rust lower");
        }
        let _ = evolve_weight_bank(
            &bank_p,
            "biped",
            "cpu",
            "triposr",
            61.0,
            900.0,
            None,
            None,
            None,
            None,
        )
        .expect("evolve triposr");

        let avail = vec![
            "triposr".to_string(),
            "sf3d".to_string(),
            "agentrig_kit_reconstruct".to_string(),
        ];
        let dec = route_backend(Some(&bank_p), "biped", "cpu", true, &avail);
        assert_eq!(dec.selected_backend, "sf3d");
        assert!((dec.recommended_params.depth_exponent - 0.49).abs() < 1e-4);
        assert_eq!(dec.recommended_params.grid_res, 80);

        let _ = fs::remove_file(&png_p);
        let _ = fs::remove_file(&bank_p);
        let _ = fs::remove_file(&out_p);
    }


    #[test]
    fn critic_with_reference_penalizes_missing_head_detail() {
        let dir = std::env::temp_dir().join("agentrig_critic_ref_test");
        let _ = std::fs::create_dir_all(&dir);
        let glb_p = dir.join("asset.glb");
        let bp = Blueprint::parse(SAMPLE_YAML, Some("yml")).unwrap();
        let meshes = sculpt_blueprint(&bp);
        let mut baked = HashMap::new();
        for (n, m) in &bp.materials {
            baked.insert(n.clone(), bake_material(n, m, 64));
        }
        write_sculpted_glb(&glb_p, &bp, &meshes, &baked).unwrap();

        let png_p = dir.join("img_ref.png");
        let png_blur_p = dir.join("img_blur.png");
        let w = 48usize;
        let h = 48usize;
        let mut ref_px = vec![[240u8, 240, 240]; w * h];
        let mut blur_px = vec![[240u8, 240, 240]; w * h];
        for y in 6..42 {
            for x in 14..34 {
                ref_px[y * w + x] = [95, 165, 72];
                blur_px[y * w + x] = [95, 165, 72];
            }
        }
        for y in 10..15 {
            for x in 17..21 {
                ref_px[y * w + x] = [18, 18, 24];
            }
            for x in 27..31 {
                ref_px[y * w + x] = [18, 18, 24];
            }
        }
        let write_png = |path: &std::path::Path, px: &[[u8; 3]]| {
            use flate2::write::ZlibEncoder;
            use flate2::Compression;
            use std::io::Write;
            let mut raw = Vec::new();
            for y in 0..h {
                raw.push(0u8);
                for x in 0..w {
                    raw.extend_from_slice(&px[y * w + x]);
                }
            }
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw).unwrap();
            let z = enc.finish().unwrap();
            let crc = |d: &[u8]| -> u32 {
                let mut c = 0xFFFF_FFFFu32;
                for &b in d {
                    c ^= b as u32;
                    for _ in 0..8 {
                        let m = (c & 1).wrapping_neg();
                        c = (c >> 1) ^ (0xEDB8_8320u32 & m);
                    }
                }
                !c
            };
            let push = |out: &mut Vec<u8>, tag: &[u8; 4], pay: &[u8]| {
                out.extend_from_slice(&(pay.len() as u32).to_be_bytes());
                out.extend_from_slice(tag);
                out.extend_from_slice(pay);
                let mut body = tag.to_vec();
                body.extend_from_slice(pay);
                out.extend_from_slice(&crc(&body).to_be_bytes());
            };
            let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
            let mut ihdr = (w as u32).to_be_bytes().to_vec();
            ihdr.extend_from_slice(&(h as u32).to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
            push(&mut png, b"IHDR", &ihdr);
            push(&mut png, b"IDAT", &z);
            push(&mut png, b"IEND", &[]);
            std::fs::write(path, png).unwrap();
        };
        write_png(&png_p, &ref_px);
        write_png(&png_blur_p, &blur_px);

        let clean_rep = critic_glb_with_reference(&glb_p, Some(&bp), None, Some(&png_p), Some(&png_p), 85.0).unwrap();
        assert!(clean_rep.geometry_score_0_100 >= 95, "expected clean geometry >= 95, got {}", clean_rep.geometry_score_0_100);
        assert!(clean_rep.score_0_100 >= 95, "expected clean score >= 95, got {}", clean_rep.score_0_100);

        let bad_rep = critic_glb_with_reference(&glb_p, Some(&bp), None, Some(&png_p), Some(&png_blur_p), 92.0).unwrap();
        assert_eq!(bad_rep.geometry_score_0_100, clean_rep.geometry_score_0_100);
        assert!(bad_rep.score_0_100 < clean_rep.score_0_100, "expected ref fidelity drop below {}, got {}", clean_rep.score_0_100, bad_rep.score_0_100);
        assert!(!bad_rep.ok, "expected critic ok=false when below threshold");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reconstruct_prunes_floating_islands_and_critic_detects_stray_shells() {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        let dir = std::env::temp_dir().join("agentrig_island_test");
        let _ = fs::create_dir_all(&dir);
        let png_p = dir.join("noisy_ref.png");
        let out_p = dir.join("clean_recon.glb");
        let w = 64usize;
        let h = 64usize;
        let mut raw = Vec::new();
        for y in 0..h {
            raw.push(0u8);
            for x in 0..w {
                let in_main = x >= 18 && x <= 46 && y >= 10 && y <= 56;
                let in_speck1 = x >= 2 && x <= 5 && y >= 2 && y <= 5;
                let in_speck2 = x >= 58 && x <= 61 && y >= 56 && y <= 59;
                if in_main {
                    raw.extend_from_slice(&[135, 118, 96, 255]);
                } else if in_speck1 || in_speck2 {
                    raw.extend_from_slice(&[180, 160, 140, 255]);
                } else {
                    raw.extend_from_slice(&[245, 245, 245, 255]);
                }
            }
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        let z = enc.finish().unwrap();
        let crc = |d: &[u8]| -> u32 {
            let mut c = 0xFFFF_FFFFu32;
            for &b in d {
                c ^= b as u32;
                for _ in 0..8 {
                    let m = (c & 1).wrapping_neg();
                    c = (c >> 1) ^ (0xEDB8_8320u32 & m);
                }
            }
            !c
        };
        let push = |out: &mut Vec<u8>, tag: &[u8; 4], pay: &[u8]| {
            out.extend_from_slice(&(pay.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(pay);
            let mut body = tag.to_vec();
            body.extend_from_slice(pay);
            out.extend_from_slice(&crc(&body).to_be_bytes());
        };
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = (w as u32).to_be_bytes().to_vec();
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        push(&mut png, b"IHDR", &ihdr);
        push(&mut png, b"IDAT", &z);
        push(&mut png, b"IEND", &[]);
        fs::write(&png_p, png).unwrap();

        let ov = ReconstructionParamsOverride {
            grid_res: Some(44),
            taubin_passes: Some(1),
            back_dome_ratio: Some(0.85),
            keep_largest_component: Some(true),
            ..Default::default()
        };
        let sum = reconstruct_with_options(
            &png_p,
            &out_p,
            None,
            None,
            "CleanBust",
            "prop_creature",
            None,
            64,
            Some(&ov),
            None,
        )
        .expect("reconstruct clean bust");
        assert!(sum.triangle_count > 100);
        let clean_rep = critic_glb(&out_p, None, None).expect("critic clean recon");
        assert!(
            !clean_rep.findings.iter().any(|f| f.code == "disconnected_islands"),
            "keep_largest_component should yield 0 disconnected_islands, got {:?}",
            clean_rep.findings
        );

        // Now synthesize a 1-mesh multi-island GLB (5 separated octas/boxes) and verify critic flags disconnected_islands
        let island_bp_yml = r#"version: 1
asset: { name: island_test, category: prop, ground_z: 0.0 }
materials: { m: { preset: forged_steel } }
parts:
  - { name: main_chunk, material: m, at: [0.0, 0.0, 0.25], primitive: beveled_box, size: [0.3, 0.3, 0.5], bevel: 0.02, segments: 1 }
"#;
        let ibp = Blueprint::parse(island_bp_yml, Some("yml")).unwrap();
        let mut meshes = sculpt_blueprint(&ibp);
        let orig = meshes[0].clone();
        // Append 4 detached small floating islands directly inside the single MeshData primitive
        for k in 1..=4 {
            let off = [0.6 * (k as f32), 0.2 * (k as f32), 0.4 + 0.1 * (k as f32)];
            let base = meshes[0].positions.len() as u32;
            for p in &orig.positions {
                meshes[0].positions.push([p[0] * 0.15 + off[0], p[1] * 0.15 + off[1], p[2] * 0.15 + off[2]]);
            }
            meshes[0].normals.extend_from_slice(&orig.normals);
            meshes[0].uvs.extend_from_slice(&orig.uvs);
            meshes[0].tangents.extend_from_slice(&orig.tangents);
            for &ix in &orig.indices {
                meshes[0].indices.push(base + ix);
            }
        }
        let mut baked = HashMap::new();
        for (n, m) in &ibp.materials {
            baked.insert(n.clone(), bake_material(n, m, 32));
        }
        let multi_glb = dir.join("multi_island.glb");
        write_sculpted_glb(&multi_glb, &ibp, &meshes, &baked).unwrap();
        let bad_rep = critic_glb(&multi_glb, None, None).expect("critic multi island");
        assert!(
            bad_rep.findings.iter().any(|f| f.code == "disconnected_islands" && f.severity == "major"),
            "expected major disconnected_islands finding, got {:?}",
            bad_rep.findings
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
