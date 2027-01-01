use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub line: usize,
    pub sig: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileNode {
    pub path: String,
    pub lang: String,
    pub loc: usize,
    pub imports: Vec<String>,
    pub symbols: Vec<SymbolDef>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DepEdge {
    pub from: String,
    pub to: String,
    pub via: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LangStat {
    pub lang: String,
    pub files: usize,
    pub loc: usize,
    pub pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hotspot {
    pub path: String,
    pub lang: String,
    pub loc: usize,
    pub in_degree: usize,
    pub out_degree: usize,
    pub symbol_count: usize,
    pub top_symbols: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphIndex {
    pub version: u32,
    pub repo_files: usize,
    pub total_loc: usize,
    pub rust_loc: usize,
    pub rust_loc_pct: f64,
    pub languages: Vec<LangStat>,
    pub hotspots: Vec<Hotspot>,
    pub edges: Vec<DepEdge>,
    pub files: Vec<FileNode>,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryMatch {
    pub path: String,
    pub lang: String,
    pub loc: usize,
    pub matched_symbols: Vec<SymbolDef>,
    pub imported_by: Vec<String>,
    pub imports_resolved: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryResult {
    pub term: String,
    pub total_matches: usize,
    pub matches: Vec<QueryMatch>,
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "target"
            | "node_modules"
            | "__pycache__"
            | ".llamacpp"
            | ".venv"
            | "venv"
            | "out"
            | "dist"
            | "build"
            | "improve-run"
            | ".pytest_cache"
            | ".mypy_cache"
    )
}

fn detect_lang(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "rs" => Some("rust"),
        "py" => Some("python"),
        "mjs" | "js" => Some("javascript"),
        "ts" | "tsx" => Some("typescript"),
        "gd" => Some("gdscript"),
        "cs" => Some("csharp"),
        "sh" => Some("shell"),
        _ => None,
    }
}

fn rel_posix(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn collect_files(cur: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = fs::read_dir(cur).map_err(|e| format!("read_dir {}: {}", cur.display(), e))?;
    let mut entries: Vec<PathBuf> = rd.filter_map(|r| r.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if p.is_dir() {
            if !should_skip_dir(fname) {
                collect_files(&p, out)?;
            }
        } else if p.is_file() && detect_lang(&p).is_some() {
            out.push(p);
        }
    }
    Ok(())
}

fn ident_prefix(s: &str) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if (i == 0 && (ch.is_ascii_alphabetic() || ch == '_'))
            || (i > 0 && (ch.is_ascii_alphanumeric() || ch == '_'))
        {
            out.push(ch);
        } else {
            break;
        }
    }
    out
}

fn trim_sig(s: &str) -> String {
    let line = s.trim();
    let end = line
        .find('{')
        .or_else(|| line.find("):").map(|k| k + 1))
        .unwrap_or(line.len());
    let mut clipped = line[..end].trim().to_string();
    if clipped.chars().count() > 96 {
        clipped = clipped.chars().take(93).collect::<String>() + "...";
    }
    clipped
}

fn parse_rust(text: &str, imports: &mut Vec<String>, symbols: &mut Vec<SymbolDef>) {
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
            continue;
        }
        // Track top-level and crate-internal imports/mods
        if let Some(rest) = t.strip_prefix("mod ").or_else(|| t.strip_prefix("pub mod ")) {
            let name = ident_prefix(rest.trim());
            if !name.is_empty() && t.ends_with(';') {
                imports.push(format!("mod:{}", name));
                symbols.push(SymbolDef {
                    name,
                    kind: "mod".into(),
                    line: line_no,
                    sig: trim_sig(t),
                });
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("use crate::").or_else(|| t.strip_prefix("pub use crate::")) {
            let mod_part = rest
                .split([':', ';', '{', ' '])
                .next()
                .unwrap_or("")
                .trim();
            if !mod_part.is_empty() {
                imports.push(format!("crate::{}", mod_part));
            }
            continue;
        }
        let body = t
            .strip_prefix("pub(crate) ")
            .or_else(|| t.strip_prefix("pub(super) "))
            .or_else(|| t.strip_prefix("pub "))
            .unwrap_or(t)
            .strip_prefix("async ")
            .unwrap_or_else(|| {
                t.strip_prefix("pub(crate) ")
                    .or_else(|| t.strip_prefix("pub(super) "))
                    .or_else(|| t.strip_prefix("pub "))
                    .unwrap_or(t)
            });

        let (kind, rest_opt) = if let Some(r) = body.strip_prefix("fn ") {
            ("fn", Some(r))
        } else if let Some(r) = body.strip_prefix("struct ") {
            ("struct", Some(r))
        } else if let Some(r) = body.strip_prefix("enum ") {
            ("enum", Some(r))
        } else if let Some(r) = body.strip_prefix("trait ") {
            ("trait", Some(r))
        } else if let Some(r) = body.strip_prefix("const ") {
            ("const", Some(r))
        } else {
            ("", None)
        };
        if let Some(rest) = rest_opt {
            let name = ident_prefix(rest.trim());
            if !name.is_empty() {
                symbols.push(SymbolDef {
                    name,
                    kind: kind.into(),
                    line: line_no,
                    sig: trim_sig(t),
                });
            }
        }
    }
}

fn parse_python(text: &str, imports: &mut Vec<String>, symbols: &mut Vec<SymbolDef>) {
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        if indent == 0 {
            if let Some(rest) = t.strip_prefix("from ") {
                if let Some((pkg, _)) = rest.split_once(" import ") {
                    let p = pkg.trim().trim_start_matches('.').to_string();
                    if !p.is_empty() {
                        imports.push(p);
                    }
                }
            } else if let Some(rest) = t.strip_prefix("import ") {
                for seg in rest.split(',') {
                    let m = seg.split(" as ").next().unwrap_or("").trim();
                    if !m.is_empty() {
                        imports.push(m.to_string());
                    }
                }
            }
        }
        if let Some(rest) = t.strip_prefix("class ") {
            let name = ident_prefix(rest.trim());
            if !name.is_empty() {
                symbols.push(SymbolDef {
                    name,
                    kind: "class".into(),
                    line: line_no,
                    sig: trim_sig(t),
                });
            }
        } else if let Some(rest) = t
            .strip_prefix("async def ")
            .or_else(|| t.strip_prefix("def "))
        {
            if indent <= 4 {
                let name = ident_prefix(rest.trim());
                if !name.is_empty() && !name.starts_with("__") {
                    symbols.push(SymbolDef {
                        name,
                        kind: "fn".into(),
                        line: line_no,
                        sig: trim_sig(t),
                    });
                }
            }
        }
    }
}

fn parse_js_ts(text: &str, imports: &mut Vec<String>, symbols: &mut Vec<SymbolDef>) {
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.starts_with("import ") && t.contains(" from ") {
            if let Some((_, rhs)) = t.split_once(" from ") {
                let spec = rhs.trim().trim_end_matches(';').trim_matches(&['\'', '"'][..]);
                if !spec.is_empty() {
                    imports.push(spec.to_string());
                }
            }
        }
        let body = t
            .strip_prefix("export default ")
            .or_else(|| t.strip_prefix("export "))
            .unwrap_or(t)
            .strip_prefix("async ")
            .unwrap_or_else(|| t.strip_prefix("export ").unwrap_or(t));
        if let Some(r) = body.strip_prefix("function ") {
            let name = ident_prefix(r.trim());
            if !name.is_empty() {
                symbols.push(SymbolDef {
                    name,
                    kind: "fn".into(),
                    line: line_no,
                    sig: trim_sig(t),
                });
            }
        } else if let Some(r) = body.strip_prefix("class ") {
            let name = ident_prefix(r.trim());
            if !name.is_empty() {
                symbols.push(SymbolDef {
                    name,
                    kind: "class".into(),
                    line: line_no,
                    sig: trim_sig(t),
                });
            }
        }
    }
}

fn parse_other(lang: &str, text: &str, symbols: &mut Vec<SymbolDef>) {
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("//") {
            continue;
        }
        match lang {
            "gdscript" => {
                if let Some(r) = t.strip_prefix("func ") {
                    let name = ident_prefix(r.trim());
                    if !name.is_empty() {
                        symbols.push(SymbolDef { name, kind: "fn".into(), line: line_no, sig: trim_sig(t) });
                    }
                } else if let Some(r) = t.strip_prefix("class ") {
                    let name = ident_prefix(r.trim());
                    if !name.is_empty() {
                        symbols.push(SymbolDef { name, kind: "class".into(), line: line_no, sig: trim_sig(t) });
                    }
                }
            }
            "shell" => {
                if let Some(r) = t.strip_prefix("function ") {
                    let name = ident_prefix(r.trim());
                    if !name.is_empty() {
                        symbols.push(SymbolDef { name, kind: "fn".into(), line: line_no, sig: trim_sig(t) });
                    }
                } else if t.contains("() {") {
                    let name = ident_prefix(t);
                    if !name.is_empty() {
                        symbols.push(SymbolDef { name, kind: "fn".into(), line: line_no, sig: trim_sig(t) });
                    }
                }
            }
            "csharp" => {
                for kw in ["class ", "struct ", "interface ", "void "] {
                    if let Some(pos) = t.find(kw) {
                        let name = ident_prefix(t[pos + kw.len()..].trim());
                        if !name.is_empty() {
                            let k = if kw == "void " { "fn" } else { kw.trim() };
                            symbols.push(SymbolDef { name, kind: k.into(), line: line_no, sig: trim_sig(t) });
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn resolve_edges(files: &[FileNode]) -> Vec<DepEdge> {
    let all_paths: BTreeSet<&str> = files.iter().map(|f| f.path.as_str()).collect();
    let mut py_by_mod: HashMap<String, Vec<String>> = HashMap::new();
    for f in files {
        if f.lang == "python" {
            if let Some(stem) = f.path.strip_suffix(".py") {
                let dotted = stem.replace('/', ".");
                py_by_mod.entry(dotted.clone()).or_default().push(f.path.clone());
                if let Some(last) = dotted.rsplit('.').next() {
                    py_by_mod.entry(last.to_string()).or_default().push(f.path.clone());
                }
                if let Some(stripped) = stem.strip_prefix("verify/") {
                    py_by_mod
                        .entry(stripped.replace('/', "."))
                        .or_default()
                        .push(f.path.clone());
                }
                if let Some(stripped) = stem.strip_prefix("verify/improve/") {
                    py_by_mod
                        .entry(stripped.replace('/', "."))
                        .or_default()
                        .push(f.path.clone());
                }
            }
        }
    }

    let mut edges: Vec<DepEdge> = Vec::new();
    let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();

    let add_edge = |from: &str,
                    to: &str,
                    via: &str,
                    seen: &mut BTreeSet<(String, String, String)>,
                    edges: &mut Vec<DepEdge>| {
        if from == to {
            return;
        }
        let key = (from.to_string(), to.to_string(), via.to_string());
        if seen.insert(key) {
            edges.push(DepEdge {
                from: from.to_string(),
                to: to.to_string(),
                via: via.to_string(),
            });
        }
    };

    for f in files {
        let dir = f.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        for imp in &f.imports {
            if f.lang == "rust" {
                let target_name = imp
                    .strip_prefix("mod:")
                    .or_else(|| imp.strip_prefix("crate::"))
                    .unwrap_or("");
                if target_name.is_empty() {
                    continue;
                }
                let crate_src = f
                    .path
                    .split_once("/src/")
                    .map(|(prefix, _)| format!("{}/src", prefix))
                    .unwrap_or_else(|| dir.to_string());
                let cands = [
                    format!("{}/{}.rs", dir, target_name),
                    format!("{}/{}/mod.rs", dir, target_name),
                    format!("{}/{}.rs", crate_src, target_name),
                    format!("{}/{}/mod.rs", crate_src, target_name),
                ];
                for c in &cands {
                    if all_paths.contains(c.as_str()) {
                        add_edge(&f.path, c, imp, &mut seen, &mut edges);
                        break;
                    }
                }
            } else if f.lang == "python" {
                if let Some(matches) = py_by_mod.get(imp.as_str()) {
                    let mut chosen: Option<&String> = matches.iter().find(|p| {
                        let pdir = p.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                        pdir == dir
                    });
                    if chosen.is_none() && matches.len() == 1 {
                        chosen = Some(&matches[0]);
                    } else if chosen.is_none() {
                        chosen = matches.first();
                    }
                    if let Some(target) = chosen {
                        add_edge(&f.path, target, imp, &mut seen, &mut edges);
                    }
                }
            } else if (f.lang == "javascript" || f.lang == "typescript") && imp.starts_with('.') {
                let cleaned = imp.trim_start_matches("./");
                let cands = [
                    if dir.is_empty() { cleaned.to_string() } else { format!("{}/{}", dir, cleaned) },
                    if dir.is_empty() { format!("{}.mjs", cleaned) } else { format!("{}/{}.mjs", dir, cleaned) },
                    if dir.is_empty() { format!("{}.js", cleaned) } else { format!("{}/{}.js", dir, cleaned) },
                ];
                for c in &cands {
                    if all_paths.contains(c.as_str()) {
                        add_edge(&f.path, c, imp, &mut seen, &mut edges);
                        break;
                    }
                }
            }
        }
    }
    edges
}

pub fn build_index(root: &Path) -> Result<GraphIndex, String> {
    let mut paths = Vec::new();
    collect_files(root, &mut paths)?;

    let mut files: Vec<FileNode> = Vec::with_capacity(paths.len());
    let mut lang_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_loc = 0usize;

    for p in paths {
        let lang = match detect_lang(&p) {
            Some(l) => l,
            None => continue,
        };
        let content = match fs::read_to_string(&p) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let loc = content.lines().count();
        let mut imports = Vec::new();
        let mut symbols = Vec::new();
        match lang {
            "rust" => parse_rust(&content, &mut imports, &mut symbols),
            "python" => parse_python(&content, &mut imports, &mut symbols),
            "javascript" | "typescript" => parse_js_ts(&content, &mut imports, &mut symbols),
            other => parse_other(other, &content, &mut symbols),
        }
        imports.sort();
        imports.dedup();
        total_loc += loc;
        let entry = lang_counts.entry(lang.to_string()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += loc;
        files.push(FileNode {
            path: rel_posix(root, &p),
            lang: lang.to_string(),
            loc,
            imports,
            symbols,
        });
    }

    let edges = resolve_edges(&files);
    let mut in_deg: HashMap<&str, usize> = HashMap::new();
    let mut out_deg: HashMap<&str, usize> = HashMap::new();
    for e in &edges {
        *in_deg.entry(e.to.as_str()).or_insert(0) += 1;
        *out_deg.entry(e.from.as_str()).or_insert(0) += 1;
    }

    let mut languages: Vec<LangStat> = lang_counts
        .into_iter()
        .map(|(lang, (fc, loc))| {
            let pct = if total_loc == 0 {
                0.0
            } else {
                ((loc as f64 / total_loc as f64) * 1000.0).round() / 10.0
            };
            LangStat {
                lang,
                files: fc,
                loc,
                pct,
            }
        })
        .collect();
    languages.sort_by(|a, b| b.loc.cmp(&a.loc).then_with(|| a.lang.cmp(&b.lang)));

    let rust_loc = languages
        .iter()
        .find(|l| l.lang == "rust")
        .map(|l| l.loc)
        .unwrap_or(0);
    let rust_loc_pct = if total_loc == 0 {
        0.0
    } else {
        ((rust_loc as f64 / total_loc as f64) * 1000.0).round() / 10.0
    };

    let mut scored: Vec<(usize, Hotspot)> = files
        .iter()
        .map(|f| {
            let ind = *in_deg.get(f.path.as_str()).unwrap_or(&0);
            let outd = *out_deg.get(f.path.as_str()).unwrap_or(&0);
            let sc = f.symbols.len();
            let score = ind * 120 + outd * 25 + sc * 15 + f.loc / 12;
            let top_syms: Vec<String> = f
                .symbols
                .iter()
                .filter(|s| !s.name.starts_with("test_"))
                .take(8)
                .map(|s| format!("{}@{}", s.name, s.line))
                .collect();
            (
                score,
                Hotspot {
                    path: f.path.clone(),
                    lang: f.lang.clone(),
                    loc: f.loc,
                    in_degree: ind,
                    out_degree: outd,
                    symbol_count: sc,
                    top_symbols: top_syms,
                },
            )
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.path.cmp(&b.1.path)));
    let hotspots: Vec<Hotspot> = scored.into_iter().take(18).map(|(_, h)| h).collect();

    Ok(GraphIndex {
        version: 1,
        repo_files: files.len(),
        total_loc,
        rust_loc,
        rust_loc_pct,
        languages,
        hotspots,
        edges,
        files,
    })
}

pub fn query_index(index: &GraphIndex, term: &str, limit: usize) -> QueryResult {
    let needle = term.trim().to_ascii_lowercase();
    let mut imported_by: HashMap<&str, Vec<String>> = HashMap::new();
    let mut imports_res: HashMap<&str, Vec<String>> = HashMap::new();
    for e in &index.edges {
        imported_by.entry(e.to.as_str()).or_default().push(e.from.clone());
        imports_res.entry(e.from.as_str()).or_default().push(e.to.clone());
    }

    let mut matches: Vec<(usize, QueryMatch)> = Vec::new();
    for f in &index.files {
        let path_low = f.path.to_ascii_lowercase();
        let path_hit = path_low.contains(&needle);
        let sym_hits: Vec<SymbolDef> = f
            .symbols
            .iter()
            .filter(|s| s.name.to_ascii_lowercase().contains(&needle))
            .take(12)
            .cloned()
            .collect();
        if path_hit || !sym_hits.is_empty() {
            let exact_bonus = if f.symbols.iter().any(|s| s.name.eq_ignore_ascii_case(&needle)) {
                1000
            } else {
                0
            };
            let score = exact_bonus + sym_hits.len() * 50 + if path_hit { 100 } else { 0 };
            matches.push((
                score,
                QueryMatch {
                    path: f.path.clone(),
                    lang: f.lang.clone(),
                    loc: f.loc,
                    matched_symbols: sym_hits,
                    imported_by: imported_by.get(f.path.as_str()).cloned().unwrap_or_default(),
                    imports_resolved: imports_res.get(f.path.as_str()).cloned().unwrap_or_default(),
                },
            ));
        }
    }
    matches.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.path.cmp(&b.1.path)));
    let total_matches = matches.len();
    let trimmed: Vec<QueryMatch> = matches.into_iter().take(limit.max(1)).map(|(_, m)| m).collect();
    QueryResult {
        term: term.to_string(),
        total_matches,
        matches: trimmed,
    }
}

pub fn render_agent_map(index: &GraphIndex) -> String {
    let mut s = String::with_capacity(8192);
    s.push_str("# AgentRig CodeGraph + Agent Map (Caveman AI Index)\n\n");
    s.push_str("Read this file + `README.md` FIRST on fresh context. Zero broad repo grep loops.\n\n");
    s.push_str("## 1. Repo Footprint\n\n");
    s.push_str(&format!(
        "- Source files: **{}** | Total LOC: **{}** | Rust share: **{} LOC ({:.1}%)** | Graph edges: **{}**\n\n",
        index.repo_files,
        index.total_loc,
        index.rust_loc,
        index.rust_loc_pct,
        index.edges.len()
    ));
    s.push_str("| Lang | Files | LOC | Share |\n|---|---:|---:|---:|\n");
    for l in &index.languages {
        s.push_str(&format!("| `{}` | {} | {} | {:.1}% |\n", l.lang, l.files, l.loc, l.pct));
    }

    s.push_str("\n## 2. Core Pipeline Data Flow\n\n");
    s.push_str("```text\n");
    s.push_str("Prompt / --reference-image\n");
    s.push_str("  ├─[neural/hybrid]─> verify/improve/local_gen3d.py + skill_3d_memory.py (UCB1 router -> reconstruct / TripoSR / SPAR3D / SF3D / Hunyuan3D)\n");
    s.push_str("  │                     └─> verify/improve/hybrid_front.py (front ref UV projection + procedural focal eye/horn parts) -> agentrig-kit polish\n");
    s.push_str("  └─[direct_mesh]───> verify/improve/blueprint_scaffold.py (optional Cloud->Local handoff + Caveman)\n");
    s.push_str("                        └─> verify/improve/assembly_line.py -> agentrig-kit sculpt + critic\n");
    s.push_str("        │\n");
    s.push_str("        ▼\n");
    s.push_str("verify/run_pipeline.py (glTF-Validator + critic --ref-image + metrics --foreground Sobel/head-crop + Blender + Godot 4 + Three.js)\n");
    s.push_str("        │\n");
    s.push_str("        ▼\n");
    s.push_str("verify/judge_vision.py (2-row 6-panel close-up ref_vs_render.png + head_match) -> verify/improve/run_improve.py\n");
    s.push_str("        └─[ref-fidelity gate fail]──> unlock preserve_source_mesh -> sweep.build_neural_refinement_variants -> improve-promote PR\n");
    s.push_str("```\n\n");

    s.push_str("## 3. Native Rust Binary (`kit/agentrig-kit`)\n\n");
    s.push_str("| Subcommand | Role |\n|---|---|\n");
    s.push_str("| `reconstruct` | CPU single-image -> grounded PBR `.glb` sculptor guided by `skills/ar3w_weights.json` + `--evolve` stats |\n");
    s.push_str("| `route` | Contextual UCB1 + EMA backend selector (`--archetype`, `--device`, `--has-image`) on `ar3w_weights.json` |\n");
    s.push_str("| `evolve` | Persists verified quality, latency, `fg_iou`, signed volume, and reconstruction params into `ar3w_weights.json` |\n");
    s.push_str("| `sculpt` | Blueprint YAML/JSON -> `.glb` (11 SDF/CSG/botanical primitives, Loop subdiv, Taubin, 25 PBR presets) |\n");
    s.push_str("| `polish` | Weld marching-cubes seams, smooth normals, Taubin denoise, Mikktspace tangents |\n");
    s.push_str("| `graft` | Position/name-verified UV/tangent/PBR transfer onto mesh variants |\n");
    s.push_str("| `critic` | `<10ms` deterministic GLB geometry/skinning/grounding/symmetry audit + `--ref-image` visual fidelity gate |\n");
    s.push_str("| `schema` | `--compact` LLM blueprint cheat sheet or `--json-schema` |\n");
    s.push_str("| `graph` | CodeGraph `index` / `query <sym>` / `stats` across all repo languages |\n");
    s.push_str("| `caveman` | Token compressor for AI-to-AI plans/prompts (keeps code/paths/numbers/negations verbatim) |\n");
    s.push_str("| `metrics` | Pure-Rust PNG SSIM, PSNR, CIE76 Lab Delta-E, Silhouette IoU, Sobel edge & upper head-crop similarity (`--foreground`) |\n\n");

    s.push_str("## 4. High-Centrality Hotspots (`path:line`)\n\n");
    s.push_str("| Module | Lang | LOC | In/Out | Key Symbols |\n|---|---|---:|---:|---|\n");
    for h in &index.hotspots {
        let syms = if h.top_symbols.is_empty() {
            "-".to_string()
        } else {
            h.top_symbols.join(", ")
        };
        s.push_str(&format!(
            "| `{}` | {} | {} | {}/{} | {} |\n",
            h.path, h.lang, h.loc, h.in_degree, h.out_degree, syms
        ));
    }

    s.push_str("\n## 5. Module Index by Subsystem\n\n");
    let mut by_dir: BTreeMap<String, Vec<&FileNode>> = BTreeMap::new();
    for f in &index.files {
        let top = match f.path.split('/').take(2).collect::<Vec<_>>().as_slice() {
            [a, b] if !b.contains('.') => format!("{}/{}/", a, b),
            [a, _] => format!("{}/", a),
            _ => "./".to_string(),
        };
        by_dir.entry(top).or_default().push(f);
    }
    for (dir, nodes) in by_dir {
        s.push_str(&format!("### `{}` ({} files)\n", dir, nodes.len()));
        for f in nodes.into_iter().take(24) {
            let preview: Vec<String> = f
                .symbols
                .iter()
                .filter(|sym| !sym.name.starts_with("test_"))
                .take(4)
                .map(|sym| format!("{}@{}", sym.name, sym.line))
                .collect();
            if preview.is_empty() {
                s.push_str(&format!("- `{}` ({}L)\n", f.path, f.loc));
            } else {
                s.push_str(&format!("- `{}` ({}L): {}\n", f.path, f.loc, preview.join(", ")));
            }
        }
        s.push('\n');
    }

    s.push_str("## 6. Critical Invariants + Env Vars\n\n");
    s.push_str("- Coordinate space: `+X` forward, `+Y` left/right, `+Z` up; `Z=0.0` floor contact; `max(rgb) >= 0.24` dark materials.\n");
    s.push_str("- Explicit `--reference-image` FAIL loudly if HTTP fetch fails (no silent fallback).\n");
    s.push_str("- `AGENTRIG_SPLIT_CLOUD_LOCAL=1`: Cloud Reasoner writes Caveman-compressed plan -> Local 4B worker (`4096` ctx, zero `<think>`) compiles output -> deterministic validator + cloud fallback.\n");
    s.push_str("- `AGENTRIG_KIT_BIN`: override compiled Rust binary path. `AGENTRIG_CAVEMAN_MODE=full|ultra|lite` (default `full`).\n");
    s.push_str("- CI rule (`CLAUDE.md`): never push twice rapidly on same branch (`cancel-in-progress: true` on `push`; `workflow_dispatch` uses `github.run_id`).\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = env::temp_dir().join(format!("agentrig_cg_test_{}_{}", nanos, name));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn indexes_rust_and_python_symbols_and_edges() {
        let root = tmp_dir("sample");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("py")).unwrap();
        fs::write(
            root.join("src/main.rs"),
            "mod helper;\nuse crate::helper::ping;\npub fn run_all() -> usize { ping() }\n",
        )
        .unwrap();
        fs::write(
            root.join("src/helper.rs"),
            "pub struct Config { pub val: u32 }\npub fn ping() -> usize { 42 }\n",
        )
        .unwrap();
        fs::write(
            root.join("py/runner.py"),
            "from helper_py import compute\n\ndef entry_point():\n    return compute()\n",
        )
        .unwrap();
        fs::write(
            root.join("py/helper_py.py"),
            "def compute():\n    return 7\n",
        )
        .unwrap();

        let idx = build_index(&root).expect("build index");
        assert_eq!(idx.repo_files, 4);
        assert!(idx.rust_loc > 0);
        assert!(idx.edges.iter().any(|e| e.from == "src/main.rs" && e.to == "src/helper.rs"));
        assert!(idx.edges.iter().any(|e| e.from == "py/runner.py" && e.to == "py/helper_py.py"));

        let q = query_index(&idx, "ping", 10);
        assert!(q.total_matches >= 1);
        assert_eq!(q.matches[0].path, "src/helper.rs");

        let map = render_agent_map(&idx);
        assert!(map.contains("CodeGraph + Agent Map"));
        assert!(map.contains("run_all@3"));

        let _ = fs::remove_dir_all(&root);
    }
}
