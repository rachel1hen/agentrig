use crate::blueprint::{AssetMeta, Blueprint};
use crate::critic::critic_glb;
use crate::geom::{polish_mesh_attributes, v3_cross, v3_dot, MeshData};
use crate::glb::write_sculpted_glb;
use crate::imgmetrics::load_png_rgba;
use crate::pbr::{encode_png_rgb, BakedPbr};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriorBounds {
    #[serde(default)]
    pub length_x: f32,
    #[serde(default)]
    pub width_y: f32,
    #[serde(default = "default_height_z")]
    pub height_z: f32,
    #[serde(default)]
    pub aspect_x_over_h: Option<f32>,
    #[serde(default)]
    pub aspect_y_over_h: Option<f32>,
    #[serde(default)]
    pub torso_bottom_z: Option<f32>,
}

fn default_height_z() -> f32 {
    1.05
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PriorPalette {
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub primary_rgb: Vec<f32>,
    #[serde(default)]
    pub secondary_rgb: Vec<f32>,
    #[serde(default)]
    pub accent_rgb: Vec<f32>,
    #[serde(default)]
    pub hex_swatches: Vec<String>,
}

fn default_roughness() -> f32 {
    0.58
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PriorTraits {
    #[serde(default)]
    pub has_tapered_peak: bool,
    #[serde(default)]
    pub has_upper_flare: bool,
    #[serde(default)]
    pub is_elongated_horizontally: bool,
    #[serde(default)]
    pub waist_pinch_ratio: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZSlicePrior {
    #[serde(default)]
    pub idx: usize,
    #[serde(default)]
    pub z_frac: f32,
    #[serde(default)]
    pub cx: f32,
    #[serde(default)]
    pub cy: f32,
    #[serde(default = "default_r")]
    pub rx: f32,
    #[serde(default = "default_r")]
    pub ry: f32,
    #[serde(default)]
    pub density: f32,
    #[serde(default)]
    pub hex: Option<String>,
    #[serde(default)]
    pub rgb: Vec<f32>,
    #[serde(default)]
    pub z_m: Option<f32>,
}

fn default_r() -> f32 {
    0.2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructionParams {
    #[serde(default = "default_depth_exp")]
    pub depth_exponent: f32,
    #[serde(default = "default_relief_scale")]
    pub relief_scale: f32,
    #[serde(default = "default_thickness_scale")]
    pub thickness_scale: f32,
    #[serde(default = "default_grid_res")]
    pub grid_res: usize,
    #[serde(default = "default_taubin_passes")]
    pub taubin_passes: u8,
    #[serde(default = "default_back_delight_mix")]
    pub back_delight_mix: f32,
    #[serde(default = "default_uv_front_sharpness")]
    pub uv_front_sharpness: f32,
    #[serde(default = "default_procedural_focal_parts")]
    pub procedural_focal_parts: String,
    #[serde(default = "default_back_dome_ratio")]
    pub back_dome_ratio: f32,
    #[serde(default = "default_keep_largest_component")]
    pub keep_largest_component: bool,
}

fn default_depth_exp() -> f32 {
    0.42
}
fn default_relief_scale() -> f32 {
    0.045
}
fn default_thickness_scale() -> f32 {
    1.0
}
fn default_grid_res() -> usize {
    72
}
fn default_taubin_passes() -> u8 {
    2
}
fn default_back_delight_mix() -> f32 {
    0.38
}

fn default_uv_front_sharpness() -> f32 {
    0.72
}

fn default_procedural_focal_parts() -> String {
    "auto".to_string()
}
fn default_back_dome_ratio() -> f32 {
    0.78
}
fn default_keep_largest_component() -> bool {
    true
}

impl Default for ReconstructionParams {
    fn default() -> Self {
        Self {
            depth_exponent: default_depth_exp(),
            relief_scale: default_relief_scale(),
            thickness_scale: default_thickness_scale(),
            grid_res: default_grid_res(),
            taubin_passes: default_taubin_passes(),
            back_delight_mix: default_back_delight_mix(),
            uv_front_sharpness: default_uv_front_sharpness(),
            procedural_focal_parts: default_procedural_focal_parts(),
            back_dome_ratio: default_back_dome_ratio(),
            keep_largest_component: default_keep_largest_component(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReconstructionParamsOverride {
    pub depth_exponent: Option<f32>,
    pub relief_scale: Option<f32>,
    pub thickness_scale: Option<f32>,
    pub grid_res: Option<usize>,
    pub taubin_passes: Option<u8>,
    pub back_delight_mix: Option<f32>,
    pub uv_front_sharpness: Option<f32>,
    pub procedural_focal_parts: Option<String>,
    pub back_dome_ratio: Option<f32>,
    pub keep_largest_component: Option<bool>,
}

impl ReconstructionParams {
    pub fn apply_override(&mut self, ov: &ReconstructionParamsOverride) {
        if let Some(v) = ov.depth_exponent {
            self.depth_exponent = v;
        }
        if let Some(v) = ov.relief_scale {
            self.relief_scale = v;
        }
        if let Some(v) = ov.thickness_scale {
            self.thickness_scale = v;
        }
        if let Some(v) = ov.grid_res {
            self.grid_res = v;
        }
        if let Some(v) = ov.taubin_passes {
            self.taubin_passes = v;
        }
        if let Some(v) = ov.back_delight_mix {
            self.back_delight_mix = v;
        }
        if let Some(v) = ov.uv_front_sharpness {
            self.uv_front_sharpness = v.clamp(0.0, 1.0);
        }
        if let Some(ref v) = ov.procedural_focal_parts {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                self.procedural_focal_parts = trimmed.to_string();
            }
        }
        if let Some(v) = ov.back_dome_ratio {
            self.back_dome_ratio = v;
        }
        if let Some(v) = ov.keep_largest_component {
            self.keep_largest_component = v;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PriorEvalStats {
    #[serde(default)]
    pub critic_score: f32,
    #[serde(default)]
    pub fg_iou: f32,
    #[serde(default)]
    pub signed_volume_m3: f32,
    #[serde(default)]
    pub uses: u32,
    #[serde(default)]
    pub wins: u32,
    #[serde(default)]
    pub ref_fidelity_score: f32,
    #[serde(default)]
    pub ref_head_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightPrior {
    #[serde(default)]
    pub slug: String,
    #[serde(default)]
    pub subject: String,
    #[serde(default)]
    pub archetype: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub source_glb: String,
    #[serde(default)]
    pub quality_score: f32,
    #[serde(default)]
    pub vertex_count: Option<usize>,
    #[serde(default)]
    pub is_bust_like: Option<bool>,
    #[serde(default)]
    pub bounds_m: Option<PriorBounds>,
    #[serde(default)]
    pub palette: PriorPalette,
    #[serde(default)]
    pub morphology_traits: PriorTraits,
    #[serde(default)]
    pub z_slices: Vec<ZSlicePrior>,
    #[serde(default)]
    pub neural_profile: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub structural_parts: Vec<serde_json::Value>,
    #[serde(default)]
    pub reconstruction_params: ReconstructionParams,
    #[serde(default)]
    pub eval_stats: PriorEvalStats,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BackendScore {
    #[serde(default)]
    pub count: u32,
    #[serde(default)]
    pub ema_quality: f32,
    #[serde(default)]
    pub ema_latency_ms: f32,
    #[serde(default)]
    pub best_score: f32,
    #[serde(default)]
    pub best_params: Option<ReconstructionParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightBankDoc {
    #[serde(default = "default_one")]
    pub version: u32,
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default)]
    pub generator_sources: Vec<String>,
    #[serde(default)]
    pub priors: BTreeMap<String, WeightPrior>,
    #[serde(default)]
    pub routing_policy: BTreeMap<String, BTreeMap<String, BackendScore>>,
}

fn default_one() -> u32 {
    1
}
fn default_format() -> String {
    "agentrig_ar3w_v1".to_string()
}

impl Default for WeightBankDoc {
    fn default() -> Self {
        Self {
            version: 1,
            format: default_format(),
            generator_sources: vec!["triposr".into(), "sf3d".into(), "spar3d".into(), "agentrig_kit_reconstruct".into()],
            priors: BTreeMap::new(),
            routing_policy: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RoutingCandidateScore {
    pub backend: String,
    pub ucb_score: f32,
    pub ema_quality: f32,
    pub count: u32,
    pub ema_latency_ms: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoutingDecision {
    pub context_key: String,
    pub selected_backend: String,
    pub ranked_backends: Vec<String>,
    pub scores: Vec<RoutingCandidateScore>,
    pub recommended_params: ReconstructionParams,
    pub weights_source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvolveSummary {
    pub weights_path: String,
    pub context_key: String,
    pub backend: String,
    pub score_recorded: f32,
    pub ema_quality_after: f32,
    pub count_after: u32,
    pub promoted_params: bool,
    pub prior_updated: String,
    pub recommended_params: ReconstructionParams,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct PriorQueryWrapper {
    #[serde(default)]
    pub primary: Option<WeightPrior>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct StateOrBankFile {
    #[serde(default)]
    pub learned_3d_priors: BTreeMap<String, WeightPrior>,
    #[serde(default)]
    pub priors: BTreeMap<String, WeightPrior>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReconstructSummary {
    pub out_path: String,
    pub image_path: String,
    pub prior_used: String,
    pub weights_source: String,
    pub grid_res: usize,
    pub depth_exponent: f32,
    pub relief_scale: f32,
    pub thickness_scale: f32,
    pub taubin_passes: u8,
    pub back_delight_mix: f32,
    pub fg_coverage: f32,
    pub signed_volume_m3: f32,
    pub elapsed_ms: f32,
    pub critic_score: Option<u32>,
    pub evolved: Option<EvolveSummary>,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub texture_size: usize,
    pub glb_bytes: usize,
    pub bounds_zup_min: [f32; 3],
    pub bounds_zup_max: [f32; 3],
}

fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_string())
        .collect()
}

fn score_prior(prior: &WeightPrior, subject: &str, archetype: &str, img_aspect_w_over_h: f32) -> f32 {
    if prior.z_slices.is_empty() {
        return -1.0;
    }
    let q_toks = tokenize(subject);
    let mut p_toks = tokenize(&prior.subject);
    p_toks.extend(tokenize(&prior.slug));
    for t in &prior.tags {
        p_toks.extend(tokenize(t));
    }
    let mut score = (prior.quality_score.clamp(0.0, 100.0)) * 0.01;
    for qt in &q_toks {
        if p_toks.iter().any(|pt| pt == qt) {
            score += 2.2;
        } else if p_toks.iter().any(|pt| pt.contains(qt.as_str()) || qt.contains(pt.as_str())) {
            score += 1.0;
        }
    }
    if !archetype.is_empty() && prior.archetype.eq_ignore_ascii_case(archetype) {
        score += 1.6;
    }
    if let Some(bm) = &prior.bounds_m {
        if bm.height_z > 0.05 && bm.width_y > 0.05 {
            let p_asp = bm.width_y / bm.height_z;
            let diff = (p_asp - img_aspect_w_over_h).abs();
            score += (1.0 - diff.min(1.0)) * 1.1;
        }
    }
    score
}

fn parse_priors_from_file(path: &Path) -> Result<(String, Vec<WeightPrior>), String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let is_yaml = matches!(
        path.extension().and_then(|s| s.to_str()).unwrap_or(""),
        "yml" | "yaml"
    );

    if !is_yaml {
        if let Ok(wrap) = serde_json::from_str::<PriorQueryWrapper>(&raw) {
            if let Some(p) = wrap.primary {
                if !p.z_slices.is_empty() {
                    return Ok((path.display().to_string(), vec![p]));
                }
            }
        }
        if let Ok(p) = serde_json::from_str::<WeightPrior>(&raw) {
            if !p.z_slices.is_empty() {
                return Ok((path.display().to_string(), vec![p]));
            }
        }
        if let Ok(bank) = serde_json::from_str::<StateOrBankFile>(&raw) {
            let mut out: Vec<WeightPrior> = bank.priors.into_values().collect();
            out.extend(bank.learned_3d_priors.into_values());
            out.retain(|p| !p.z_slices.is_empty());
            if !out.is_empty() {
                return Ok((path.display().to_string(), out));
            }
        }
        if let Ok(map) = serde_json::from_str::<BTreeMap<String, WeightPrior>>(&raw) {
            let out: Vec<WeightPrior> = map.into_values().filter(|p| !p.z_slices.is_empty()).collect();
            if !out.is_empty() {
                return Ok((path.display().to_string(), out));
            }
        }
    }

    // YAML fallback (handles skills/state.yml or YAML prior)
    if let Ok(wrap) = serde_yaml::from_str::<PriorQueryWrapper>(&raw) {
        if let Some(p) = wrap.primary {
            if !p.z_slices.is_empty() {
                return Ok((path.display().to_string(), vec![p]));
            }
        }
    }
    if let Ok(p) = serde_yaml::from_str::<WeightPrior>(&raw) {
        if !p.z_slices.is_empty() {
            return Ok((path.display().to_string(), vec![p]));
        }
    }
    if let Ok(bank) = serde_yaml::from_str::<StateOrBankFile>(&raw) {
        let mut out: Vec<WeightPrior> = bank.priors.into_values().collect();
        out.extend(bank.learned_3d_priors.into_values());
        out.retain(|p| !p.z_slices.is_empty());
        if !out.is_empty() {
            return Ok((path.display().to_string(), out));
        }
    }

    Err(format!("no learned_3d_priors / z_slices found in {}", path.display()))
}

fn load_best_prior(
    prior_path: Option<&Path>,
    weights_path: Option<&Path>,
    subject: &str,
    archetype: &str,
    img_aspect_w_over_h: f32,
) -> (Option<WeightPrior>, String) {
    let mut candidates: Vec<(String, WeightPrior)> = Vec::new();
    if let Some(pp) = prior_path {
        if pp.is_file() {
            if let Ok((src, list)) = parse_priors_from_file(pp) {
                for item in list {
                    candidates.push((src.clone(), item));
                }
            }
        }
    }
    if let Some(wp) = weights_path {
        let mut try_files = Vec::new();
        if wp.is_dir() {
            try_files.push(wp.join("ar3w_weights.json"));
            try_files.push(wp.join("weights.ar3w"));
            try_files.push(wp.join("learned_priors.json"));
        } else if wp.is_file() {
            try_files.push(wp.to_path_buf());
            if let Some(par) = wp.parent() {
                try_files.push(par.join("ar3w_weights.json"));
            }
        }
        for f in try_files {
            if f.is_file() {
                if let Ok((src, list)) = parse_priors_from_file(&f) {
                    for item in list {
                        candidates.push((src.clone(), item));
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        for def_rel in ["skills/ar3w_weights.json", "skills/state.yml"] {
            let p = Path::new(def_rel);
            if p.is_file() {
                if let Ok((src, list)) = parse_priors_from_file(p) {
                    for item in list {
                        candidates.push((src.clone(), item));
                    }
                    break;
                }
            }
        }
    }
    if candidates.is_empty() {
        return (None, "analytical_silhouette".to_string());
    }
    candidates.sort_by(|a, b| {
        let sa = score_prior(&a.1, subject, archetype, img_aspect_w_over_h);
        let sb = score_prior(&b.1, subject, archetype, img_aspect_w_over_h);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    let best = candidates.remove(0);
    (Some(best.1), best.0)
}

fn segment_foreground(w: usize, h: usize, rgba: &[[u8; 4]]) -> Vec<bool> {
    let n = w * h;
    let alpha_bg_cnt = rgba.iter().filter(|p| p[3] < 240).count();
    let mut fg = vec![false; n];

    if alpha_bg_cnt * 20 >= n {
        for i in 0..n {
            fg[i] = rgba[i][3] >= 28;
        }
    } else {
        // Sample border pixels to estimate backdrop color + spread, then flood-fill from image border.
        let mut br = Vec::new();
        let mut bg = Vec::new();
        let mut bb = Vec::new();
        for x in 0..w {
            for &y in &[0usize, h.saturating_sub(1)] {
                let p = rgba[y * w + x];
                br.push(p[0]);
                bg.push(p[1]);
                bb.push(p[2]);
            }
        }
        for y in 0..h {
            for &x in &[0usize, w.saturating_sub(1)] {
                let p = rgba[y * w + x];
                br.push(p[0]);
                bg.push(p[1]);
                bb.push(p[2]);
            }
        }
        br.sort_unstable();
        bg.sort_unstable();
        bb.sort_unstable();
        let mid = br.len() / 2;
        let bg_col = [br[mid] as f32, bg[mid] as f32, bb[mid] as f32];

        let mut dists = Vec::with_capacity(br.len());
        for i in 0..br.len() {
            let dr = br[i] as f32 - bg_col[0];
            let dg = bg[i] as f32 - bg_col[1];
            let db = bb[i] as f32 - bg_col[2];
            dists.push((dr * dr + dg * dg + db * db).sqrt());
        }
        dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p85 = dists.get((dists.len() * 85) / 100).copied().unwrap_or(10.0);
        let tol = (p85 * 2.1).clamp(24.0, 68.0);
        let tol_sq = tol * tol;

        let mut is_bg = vec![false; n];
        let mut q = VecDeque::new();
        let px_dist_sq = |idx: usize| -> f32 {
            let p = rgba[idx];
            let dr = p[0] as f32 - bg_col[0];
            let dg = p[1] as f32 - bg_col[1];
            let db = p[2] as f32 - bg_col[2];
            dr * dr + dg * dg + db * db
        };
        for x in 0..w {
            for &y in &[0usize, h.saturating_sub(1)] {
                let idx = y * w + x;
                if !is_bg[idx] && px_dist_sq(idx) <= tol_sq {
                    is_bg[idx] = true;
                    q.push_back((x, y));
                }
            }
        }
        for y in 0..h {
            for &x in &[0usize, w.saturating_sub(1)] {
                let idx = y * w + x;
                if !is_bg[idx] && px_dist_sq(idx) <= tol_sq {
                    is_bg[idx] = true;
                    q.push_back((x, y));
                }
            }
        }
        while let Some((cx, cy)) = q.pop_front() {
            let neigh = [
                (cx.wrapping_sub(1), cy, cx > 0),
                (cx + 1, cy, cx + 1 < w),
                (cx, cy.wrapping_sub(1), cy > 0),
                (cx, cy + 1, cy + 1 < h),
            ];
            for (nx, ny, ok) in neigh {
                if !ok {
                    continue;
                }
                let ni = ny * w + nx;
                if !is_bg[ni] && px_dist_sq(ni) <= tol_sq {
                    is_bg[ni] = true;
                    q.push_back((nx, ny));
                }
            }
        }
        for i in 0..n {
            fg[i] = !is_bg[i];
        }
    }

    // Fallback: if solid background or degenerate crop, assume centered elliptical foreground
    let fg_cnt = fg.iter().filter(|&&b| b).count();
    if fg_cnt * 100 < n {
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 / w.max(1) as f32 - 0.5) * 2.2;
                let dy = (y as f32 / h.max(1) as f32 - 0.5) * 2.1;
                fg[y * w + x] = dx * dx + dy * dy <= 1.0;
            }
        }
    }

    // 1 morphological close pass (dilate then erode) to seal tiny holes
    let mut dil = vec![false; n];
    for y in 0..h {
        for x in 0..w {
            let mut any = false;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let xx = x as isize + dx;
                    let yy = y as isize + dy;
                    if xx >= 0 && xx < w as isize && yy >= 0 && yy < h as isize {
                        if fg[(yy as usize) * w + (xx as usize)] {
                            any = true;
                        }
                    }
                }
            }
            dil[y * w + x] = any;
        }
    }
    let mut out = vec![false; n];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let xx = x as isize + dx;
                    let yy = y as isize + dy;
                    if xx < 0 || xx >= w as isize || yy < 0 || yy >= h as isize
                        || !dil[(yy as usize) * w + (xx as usize)]
                    {
                        all = false;
                    }
                }
            }
            out[y * w + x] = all;
        }
    }
    let mut base_mask = if out.iter().filter(|&&b| b).count() * 100 >= n {
        out
    } else {
        fg
    };
    // Prune tiny isolated 2D foreground speckles (< 4% of largest component) so noise never spawns 3D floaters
    let mut comp_id = vec![0usize; n];
    let mut comp_sizes: Vec<usize> = vec![0];
    let mut q = VecDeque::new();
    for sy in 0..h {
        for sx in 0..w {
            let si = sy * w + sx;
            if !base_mask[si] || comp_id[si] != 0 {
                continue;
            }
            let cid = comp_sizes.len();
            comp_id[si] = cid;
            q.push_back((sx, sy));
            let mut cnt = 0usize;
            while let Some((cx, cy)) = q.pop_front() {
                cnt += 1;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                            let ni = (ny as usize) * w + (nx as usize);
                            if base_mask[ni] && comp_id[ni] == 0 {
                                comp_id[ni] = cid;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }
            comp_sizes.push(cnt);
        }
    }
    if comp_sizes.len() > 2 {
        let max_c = comp_sizes.iter().skip(1).copied().max().unwrap_or(0);
        let min_keep = (max_c / 25).max(12);
        for i in 0..n {
            let cid = comp_id[i];
            if cid > 0 && comp_sizes[cid] < min_keep {
                base_mask[i] = false;
            }
        }
    }
    base_mask
}

/// 2-pass Chamfer signed Euclidean distance field (negative inside fg, positive outside fg, in pixels).
fn signed_2d_distance(w: usize, h: usize, fg: &[bool]) -> (Vec<f32>, f32) {
    let n = w * h;
    let inf = (w + h) as f32 * 2.0;

    let chamfer = |inside_target: bool| -> Vec<f32> {
        let mut d = vec![inf; n];
        for i in 0..n {
            if fg[i] == inside_target {
                d[i] = 0.0;
            }
        }
        let s1 = 1.0f32;
        let s2 = 1.4142135f32;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let mut cur = d[i];
                if x > 0 {
                    cur = cur.min(d[i - 1] + s1);
                }
                if y > 0 {
                    cur = cur.min(d[i - w] + s1);
                    if x > 0 {
                        cur = cur.min(d[i - w - 1] + s2);
                    }
                    if x + 1 < w {
                        cur = cur.min(d[i - w + 1] + s2);
                    }
                }
                d[i] = cur;
            }
        }
        for y in (0..h).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                let mut cur = d[i];
                if x + 1 < w {
                    cur = cur.min(d[i + 1] + s1);
                }
                if y + 1 < h {
                    cur = cur.min(d[i + w] + s1);
                    if x > 0 {
                        cur = cur.min(d[i + w - 1] + s2);
                    }
                    if x + 1 < w {
                        cur = cur.min(d[i + w + 1] + s2);
                    }
                }
                d[i] = cur;
            }
        }
        d
    };

    let d_in = chamfer(false); // distance to background inside fg
    let d_out = chamfer(true); // distance to foreground outside fg
    let mut max_in = 1.0f32;
    let mut sdf = vec![0.0f32; n];
    for i in 0..n {
        if fg[i] {
            max_in = max_in.max(d_in[i]);
            sdf[i] = -d_in[i];
        } else {
            sdf[i] = d_out[i];
        }
    }
    (sdf, max_in)
}

fn eval_z_slice_profile(prior: Option<&WeightPrior>, z_norm: f32, default_rx: f32, default_ry: f32) -> (f32, f32, f32) {
    let Some(pr) = prior else {
        // Gentle anatomical dome taper without prior
        let taper = if z_norm > 0.85 {
            1.0 - (z_norm - 0.85) * 2.2
        } else {
            1.0
        };
        return (0.0, (default_rx * taper.max(0.35)), default_ry);
    };
    if pr.z_slices.is_empty() {
        return (0.0, default_rx, default_ry);
    }
    let zc = z_norm.clamp(0.0, 1.0);
    let mut slices = pr.z_slices.clone();
    slices.sort_by(|a, b| a.z_frac.partial_cmp(&b.z_frac).unwrap_or(std::cmp::Ordering::Equal));
    if zc <= slices[0].z_frac {
        let s = &slices[0];
        return (s.cx, s.rx.max(0.03), s.ry.max(0.03));
    }
    if zc >= slices[slices.len() - 1].z_frac {
        let s = &slices[slices.len() - 1];
        return (s.cx, s.rx.max(0.025), s.ry.max(0.025));
    }
    for win in slices.windows(2) {
        let a = &win[0];
        let b = &win[1];
        if zc >= a.z_frac && zc <= b.z_frac {
            let span = (b.z_frac - a.z_frac).max(1e-5);
            let t = ((zc - a.z_frac) / span).clamp(0.0, 1.0);
            let cx = a.cx * (1.0 - t) + b.cx * t;
            let rx = a.rx * (1.0 - t) + b.rx * t;
            let ry = a.ry * (1.0 - t) + b.ry * t;
            return (cx, rx.max(0.025), ry.max(0.025));
        }
    }
    (0.0, default_rx, default_ry)
}

#[allow(clippy::too_many_arguments)]
pub fn reconstruct_from_image(
    image_path: &Path,
    out_glb_path: &Path,
    prior_path: Option<&Path>,
    weights_path: Option<&Path>,
    subject_hint: &str,
    archetype_hint: &str,
    grid_res: usize,
    tex_size: usize,
) -> Result<ReconstructSummary, String> {
    reconstruct_with_options(
        image_path,
        out_glb_path,
        prior_path,
        weights_path,
        subject_hint,
        archetype_hint,
        Some(grid_res),
        tex_size,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn reconstruct_with_options(
    image_path: &Path,
    out_glb_path: &Path,
    prior_path: Option<&Path>,
    weights_path: Option<&Path>,
    subject_hint: &str,
    archetype_hint: &str,
    grid_res_override: Option<usize>,
    tex_size: usize,
    params_override: Option<&ReconstructionParamsOverride>,
    evolve_weights_path: Option<&Path>,
) -> Result<ReconstructSummary, String> {
    let t_start = Instant::now();
    let (img_w, img_h, rgba) = load_png_rgba(image_path)?;
    if img_w < 8 || img_h < 8 {
        return Err("reference image too small (need >= 8x8 PNG)".to_string());
    }

    // Downsample to working analysis buffer (max longest side = 224) for fast EDT/Matting
    let work_max = 224usize;
    let scale_f = if img_w.max(img_h) > work_max {
        work_max as f32 / (img_w.max(img_h) as f32)
    } else {
        1.0
    };
    let ww = ((img_w as f32 * scale_f).round() as usize).max(16);
    let wh = ((img_h as f32 * scale_f).round() as usize).max(16);
    let mut w_rgba = Vec::with_capacity(ww * wh);
    for y in 0..wh {
        let sy = ((y as f32 / wh as f32) * img_h as f32).min((img_h - 1) as f32) as usize;
        for x in 0..ww {
            let sx = ((x as f32 / ww as f32) * img_w as f32).min((img_w - 1) as f32) as usize;
            w_rgba.push(rgba[sy * img_w + sx]);
        }
    }

    let w_fg = segment_foreground(ww, wh, &w_rgba);
    let fg_pixels = w_fg.iter().filter(|&&b| b).count();
    let fg_coverage = fg_pixels as f32 / (ww * wh) as f32;

    // Bounding box in working coords
    let (mut x0, mut y0, mut x1, mut y1) = (ww, wh, 0usize, 0usize);
    for y in 0..wh {
        for x in 0..ww {
            if w_fg[y * ww + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        x0 = 1;
        y0 = 1;
        x1 = ww - 2;
        y1 = wh - 2;
    }
    let crop_ww = (x1 - x0 + 1).max(4);
    let crop_wh = (y1 - y0 + 1).max(4);

    // Map crop box back to full-res image coordinates
    let fx0 = ((x0 as f32 / ww as f32) * img_w as f32).floor() as usize;
    let fy0 = ((y0 as f32 / wh as f32) * img_h as f32).floor() as usize;
    let fx1 = (((x1 + 1) as f32 / ww as f32) * img_w as f32).ceil().min(img_w as f32) as usize;
    let fy1 = (((y1 + 1) as f32 / wh as f32) * img_h as f32).ceil().min(img_h as f32) as usize;
    let crop_fw = fx1.saturating_sub(fx0).max(2);
    let crop_fh = fy1.saturating_sub(fy0).max(2);

    // Extract cropped foreground mask & luminance relief map
    let mut crop_fg = vec![false; crop_ww * crop_wh];
    let mut crop_luma = vec![0.5f32; crop_ww * crop_wh];
    let mut sum_rgb = [0.0f64; 3];
    let mut cnt_rgb = 0usize;
    for cy in 0..crop_wh {
        for cx in 0..crop_ww {
            let idx = (y0 + cy) * ww + (x0 + cx);
            let is_f = w_fg[idx];
            crop_fg[cy * crop_ww + cx] = is_f;
            let p = w_rgba[idx];
            let lum = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0;
            crop_luma[cy * crop_ww + cx] = lum;
            if is_f {
                sum_rgb[0] += p[0] as f64;
                sum_rgb[1] += p[1] as f64;
                sum_rgb[2] += p[2] as f64;
                cnt_rgb += 1;
            }
        }
    }
    let avg_fg_rgb = if cnt_rgb > 0 {
        [
            (sum_rgb[0] / cnt_rgb as f64) as f32,
            (sum_rgb[1] / cnt_rgb as f64) as f32,
            (sum_rgb[2] / cnt_rgb as f64) as f32,
        ]
    } else {
        [140.0, 140.0, 140.0]
    };

    let (sdf2d, max_d2d) = signed_2d_distance(crop_ww, crop_wh, &crop_fg);

    // Per-scanline foreground width & outer garment/rim color for seam-free back side synthesis
    let mut row_half_w = vec![0.05f32; crop_wh];
    let mut row_back_rgb = vec![[avg_fg_rgb[0] as u8, avg_fg_rgb[1] as u8, avg_fg_rgb[2] as u8]; crop_wh];
    for cy in 0..crop_wh {
        let mut r_min = crop_ww;
        let mut r_max = 0usize;
        for cx in 0..crop_ww {
            if crop_fg[cy * crop_ww + cx] {
                r_min = r_min.min(cx);
                r_max = r_max.max(cx);
            }
        }
        if r_max >= r_min {
            row_half_w[cy] = ((r_max - r_min + 1) as f32 * 0.5) / (crop_ww as f32);
            // Sample outer edge pixels (left 18% & right 18% of scanline) so back avoids center facial features
            let span = (r_max - r_min + 1).max(1);
            let band = (span / 5).max(1);
            let mut bsum = [0u32; 3];
            let mut bcnt = 0u32;
            for cx in r_min..=r_max {
                if cx <= r_min + band || cx + band >= r_max {
                    let p = w_rgba[(y0 + cy) * ww + (x0 + cx)];
                    bsum[0] += p[0] as u32;
                    bsum[1] += p[1] as u32;
                    bsum[2] += p[2] as u32;
                    bcnt += 1;
                }
            }
            if bcnt > 0 {
                row_back_rgb[cy] = [
                    (bsum[0] / bcnt) as u8,
                    (bsum[1] / bcnt) as u8,
                    (bsum[2] / bcnt) as u8,
                ];
            }
        }
    }

    let img_aspect = (crop_ww as f32) / (crop_wh as f32);
    let subj_name = if !subject_hint.trim().is_empty() {
        subject_hint.trim().to_string()
    } else {
        image_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("reconstructed_asset")
            .replace("_ref", "")
            .replace("ref_", "")
    };
    let (prior_opt, weights_src) = load_best_prior(
        prior_path,
        weights_path,
        &subj_name,
        archetype_hint,
        img_aspect,
    );

    let height_z = prior_opt
        .as_ref()
        .and_then(|p| p.bounds_m.as_ref())
        .map(|b| b.height_z.clamp(0.65, 3.6))
        .unwrap_or(1.05);
    let width_y = (height_z * img_aspect).clamp(0.28, height_z * 2.2);
    let base_rx = prior_opt
        .as_ref()
        .and_then(|p| p.bounds_m.as_ref())
        .map(|b| (b.length_x * 0.5).clamp(0.10, width_y * 0.85))
        .unwrap_or(width_y * 0.36);

    let mut eff_params = prior_opt
        .as_ref()
        .map(|p| p.reconstruction_params.clone())
        .unwrap_or_default();
    if let Some(wp) = weights_path.or(evolve_weights_path) {
        if wp.is_file() {
            let doc = load_weight_bank_doc(wp);
            let arch_lookup = if archetype_hint.is_empty() {
                prior_opt
                    .as_ref()
                    .map(|p| p.archetype.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("prop_creature")
            } else {
                archetype_hint
            };
            let ctx_k = format!("{}:cpu", arch_lookup.to_lowercase());
            if let Some(bs) = doc.routing_policy.get(&ctx_k).and_then(|m| m.get("agentrig_kit_reconstruct")) {
                if let Some(bp) = &bs.best_params {
                    let prior_c = prior_opt.as_ref().map(|p| p.eval_stats.critic_score).unwrap_or(0.0);
                    if prior_opt.is_none() || bs.best_score >= prior_c {
                        eff_params = bp.clone();
                    }
                }
            }
        }
    }
    if let Some(ov) = params_override {
        eff_params.apply_override(ov);
    }
    if let Some(gr) = grid_res_override {
        eff_params.grid_res = gr;
    }
    let grid_res = eff_params.grid_res.clamp(28, 128);
    let depth_exp = eff_params.depth_exponent.clamp(0.22, 0.85);
    let relief_scale = eff_params.relief_scale.clamp(0.0, 0.14);
    let thickness_scale = eff_params.thickness_scale.clamp(0.55, 1.55);
    let taubin_passes = eff_params.taubin_passes.clamp(0, 6);
    let back_delight_mix = eff_params.back_delight_mix.clamp(0.05, 0.85);
    let back_dome_ratio = eff_params.back_dome_ratio.clamp(0.45, 1.15);
    let keep_largest_comp = eff_params.keep_largest_component;
    // Smooth luma field (2 passes of 3x3 box blur) so back dome stays organic without sharp front crease mirroring
    let mut crop_luma_smooth = crop_luma.clone();
    for _pass in 0..2 {
        let prev = crop_luma_smooth.clone();
        for cy in 0..crop_wh {
            for cx in 0..crop_ww {
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let xx = (cx as isize + dx).clamp(0, crop_ww as isize - 1) as usize;
                        let yy = (cy as isize + dy).clamp(0, crop_wh as isize - 1) as usize;
                        acc += prev[yy * crop_ww + xx];
                        cnt += 1.0;
                    }
                }
                crop_luma_smooth[cy * crop_ww + cx] = acc / cnt;
            }
        }
    }
    let mut row_half_w_smooth = row_half_w.clone();
    for cy in 0..crop_wh {
        let mut acc = 0.0f32;
        let mut cnt = 0.0f32;
        for d in -2isize..=2 {
            let yy = (cy as isize + d).clamp(0, crop_wh as isize - 1) as usize;
            acc += row_half_w[yy];
            cnt += 1.0;
        }
        row_half_w_smooth[cy] = acc / cnt;
    }

    let prior_used_label = prior_opt
        .as_ref()
        .map(|p| {
            if !p.slug.is_empty() {
                p.slug.clone()
            } else {
                p.subject.clone()
            }
        })
        .unwrap_or_else(|| "analytical".to_string());

    // Compute world bounds for 3D SDF grid (X = depth front/back, Y = width L/R, Z = height 0..height_z)
    let mut max_rx_extent = base_rx * thickness_scale;
    for s_idx in 0..=8 {
        let zf = s_idx as f32 / 8.0;
        let (cx, rx, _) = eval_z_slice_profile(prior_opt.as_ref(), zf, base_rx, width_y * 0.5);
        max_rx_extent = max_rx_extent.max(cx.abs() + rx * thickness_scale * 1.25);
    }
    let voxel_size = (height_z.max(width_y).max(max_rx_extent * 2.0)) / (grid_res as f32);
    let pad = voxel_size * 3.0;
    let mn = [
        -max_rx_extent - pad,
        -width_y * 0.5 - pad,
        -pad,
    ];
    let mx = [
        max_rx_extent + pad,
        width_y * 0.5 + pad,
        height_z + pad,
    ];
    let nx = (((mx[0] - mn[0]) / voxel_size).ceil() as usize).clamp(16, 136);
    let ny = (((mx[1] - mn[1]) / voxel_size).ceil() as usize).clamp(16, 136);
    let nz = (((mx[2] - mn[2]) / voxel_size).ceil() as usize).clamp(16, 136);
    let dx = (mx[0] - mn[0]) / nx as f32;
    let dy = (mx[1] - mn[1]) / ny as f32;
    let dz = (mx[2] - mn[2]) / nz as f32;

    let sample_2d = |u: f32, v: f32| -> (f32, f32, f32, f32) {
        if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
            let ox = if u < 0.0 { -u } else if u > 1.0 { u - 1.0 } else { 0.0 };
            let oy = if v < 0.0 { -v } else if v > 1.0 { v - 1.0 } else { 0.0 };
            let outside_px = ((ox * crop_ww as f32).powi(2) + (oy * crop_wh as f32).powi(2)).sqrt();
            return (outside_px + 2.0, 0.5, 0.5, 0.0);
        }
        let fx = (u * (crop_ww - 1) as f32).clamp(0.0, (crop_ww - 1) as f32);
        let fy = (v * (crop_wh - 1) as f32).clamp(0.0, (crop_wh - 1) as f32);
        let ix = (fx.floor() as usize).min(crop_ww - 2);
        let iy = (fy.floor() as usize).min(crop_wh - 2);
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;

        let bilerp = |arr: &[f32]| -> f32 {
            let a = arr[iy * crop_ww + ix];
            let b = arr[iy * crop_ww + ix + 1];
            let c = arr[(iy + 1) * crop_ww + ix];
            let d = arr[(iy + 1) * crop_ww + ix + 1];
            (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty
        };
        let d2d = bilerp(&sdf2d);
        let lum = bilerp(&crop_luma);
        let lum_smooth = bilerp(&crop_luma_smooth);
        // Subtle crease relief from neighbor luminance delta
        let iy_m = iy.saturating_sub(1);
        let iy_p = (iy + 1).min(crop_wh - 1);
        let ix_m = ix.saturating_sub(1);
        let ix_p = (ix + 1).min(crop_ww - 1);
        let avg_n = 0.25
            * (crop_luma[iy * crop_ww + ix_m]
                + crop_luma[iy * crop_ww + ix_p]
                + crop_luma[iy_m * crop_ww + ix]
                + crop_luma[iy_p * crop_ww + ix]);
        let relief = (lum - avg_n).clamp(-0.22, 0.22);
        (d2d, lum, lum_smooth, relief)
    };

    // Scale 2D pixel distance into meters cleanly
    let px_to_m = (width_y / crop_ww as f32).min(height_z / crop_wh as f32);
    let eval_sdf = |x: f32, y: f32, z: f32| -> f32 {
        // Strict ground plane & height cap
        if z < 0.0 || z > height_z {
            let dz_out = if z < 0.0 { -z } else { z - height_z };
            let dy_out = (y.abs() - width_y * 0.5).max(0.0);
            let dx_out = (x.abs() - max_rx_extent).max(0.0);
            return (dz_out * dz_out + dy_out * dy_out + dx_out * dx_out).sqrt() + 0.01;
        }
        let z_norm = (z / height_z).clamp(0.0, 1.0);
        // Front camera convention: +Y is right (u=1), -Y is left (u=0); Z=0 is bottom (v=1)
        let u = (y + width_y * 0.5) / width_y;
        let v = 1.0 - z_norm;
        let (d2d_px, lum, lum_smooth, relief) = sample_2d(u, v);

        // Learned TripoSR / SF3D / SPAR3D Z-slice depth & camber
        let (slice_cx, slice_rx, slice_ry) = eval_z_slice_profile(prior_opt.as_ref(), z_norm, base_rx, width_y * 0.5);
        let cy_idx = ((v * (crop_wh - 1) as f32).round() as usize).min(crop_wh - 1);
        let img_ry = (row_half_w_smooth[cy_idx] * width_y).max(0.04);
        // Adapt prior rx smoothly to match actual image horizontal span at this height!
        let prior_thickness_ratio = ((slice_rx / slice_ry.max(0.04)) * thickness_scale).clamp(0.40, 1.85);
        let eff_max_rx = (img_ry * prior_thickness_ratio).clamp(0.04, max_rx_extent);

        if d2d_px >= 0.0 {
            let d_yz = d2d_px * px_to_m + 0.002;
            let dx_out = (x - slice_cx).abs() - eff_max_rx * 0.25;
            if dx_out > 0.0 {
                return (d_yz * d_yz + dx_out * dx_out).sqrt();
            }
            return d_yz;
        }

        // Inside silhouette: asymmetric front relief + rounded rear cranial/volume dome (prevents paper-thin rims & mirrored back spikes)
        let d_in_m = (-d2d_px) * px_to_m;
        let norm_in = ((-d2d_px) / max_d2d.max(1.0)).clamp(0.0, 1.0);
        let front_shape = (0.90 * norm_in + 0.10 * norm_in.sqrt()).powf(depth_exp);
        let back_shape = (0.86 * norm_in + 0.14 * norm_in.sqrt()).powf((depth_exp * 0.85).clamp(0.20, 0.78));
        let min_half_x = 0.026 * height_z;
        let front_half_x = (eff_max_rx * front_shape * (0.92 + 0.16 * lum) + (relief_scale * height_z * relief))
            .clamp(min_half_x, eff_max_rx * 1.18);
        let back_half_x = (eff_max_rx * back_dome_ratio * back_shape * (0.96 + 0.08 * lum_smooth)
            + (0.12 * relief_scale * height_z * relief))
            .clamp(min_half_x, eff_max_rx * 1.08);
        let t_front = (((x - slice_cx) / (0.045 * height_z).max(1e-4)) * 0.5 + 0.5).clamp(0.0, 1.0);
        let half_x = back_half_x * (1.0 - t_front) + front_half_x * t_front;
        let dx_sdf = (x - slice_cx).abs() - half_x;
        // Smooth union of lateral boundary distance (-d_in_m) and depth surface (dx_sdf)
        let d_z_floor = -z;
        let d_z_ceil = z - height_z;
        dx_sdf.max(-d_in_m).max(d_z_floor).max(d_z_ceil)
    };

    let gx = nx + 1;
    let gy = ny + 1;
    let gz = nz + 1;
    let gidx = |ix: usize, iy: usize, iz: usize| (iz * gy + iy) * gx + ix;
    let cidx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;

    let mut vals = vec![0.0f32; gx * gy * gz];
    for iz in 0..gz {
        let z = mn[2] + iz as f32 * dz;
        for iy in 0..gy {
            let y = mn[1] + iy as f32 * dy;
            for ix in 0..gx {
                let x = mn[0] + ix as f32 * dx;
                vals[gidx(ix, iy, iz)] = eval_sdf(x, y, z);
            }
        }
    }

    let corners: [(usize, usize, usize); 8] = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ];
    let edges: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];

    let mut cell_vert = vec![u32::MAX; nx * ny * nz];
    let mut raw_pos: Vec<[f32; 3]> = Vec::new();

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let mut cv = [0.0f32; 8];
                let mut any_neg = false;
                let mut any_pos = false;
                for (ci, &(ox, oy, oz)) in corners.iter().enumerate() {
                    let v = vals[gidx(ix + ox, iy + oy, iz + oz)];
                    cv[ci] = v;
                    if v < 0.0 {
                        any_neg = true;
                    } else {
                        any_pos = true;
                    }
                }
                if !any_neg || !any_pos {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for &(a, b) in &edges {
                    let va = cv[a];
                    let vb = cv[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = corners[a];
                        let cb = corners[b];
                        sum[0] += ((ix + ca.0) as f32 * (1.0 - t) + (ix + cb.0) as f32 * t) * dx + mn[0];
                        sum[1] += ((iy + ca.1) as f32 * (1.0 - t) + (iy + cb.1) as f32 * t) * dy + mn[1];
                        sum[2] += ((iz + ca.2) as f32 * (1.0 - t) + (iz + cb.2) as f32 * t) * dz + mn[2];
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    cell_vert[cidx(ix, iy, iz)] = raw_pos.len() as u32;
                    raw_pos.push([sum[0] / cnt, sum[1] / cnt, sum[2] / cnt]);
                }
            }
        }
    }

    let mut raw_idx: Vec<u32> = Vec::new();
    let mut emit_quad = |c0: u32, c1: u32, c2: u32, c3: u32, flip: bool| {
        if c0 == u32::MAX || c1 == u32::MAX || c2 == u32::MAX || c3 == u32::MAX {
            return;
        }
        if !flip {
            raw_idx.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
        } else {
            raw_idx.extend_from_slice(&[c0, c2, c1, c0, c3, c2]);
        }
    };

    for ix in 0..nx {
        for iy in 1..ny {
            for iz in 1..nz {
                let s0 = vals[gidx(ix, iy, iz)] < 0.0;
                let s1 = vals[gidx(ix + 1, iy, iz)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        cell_vert[cidx(ix, iy - 1, iz - 1)],
                        cell_vert[cidx(ix, iy, iz - 1)],
                        cell_vert[cidx(ix, iy, iz)],
                        cell_vert[cidx(ix, iy - 1, iz)],
                        !s0,
                    );
                }
            }
        }
    }
    for ix in 1..nx {
        for iy in 0..ny {
            for iz in 1..nz {
                let s0 = vals[gidx(ix, iy, iz)] < 0.0;
                let s1 = vals[gidx(ix, iy + 1, iz)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        cell_vert[cidx(ix - 1, iy, iz - 1)],
                        cell_vert[cidx(ix - 1, iy, iz)],
                        cell_vert[cidx(ix, iy, iz)],
                        cell_vert[cidx(ix, iy, iz - 1)],
                        !s0,
                    );
                }
            }
        }
    }
    for ix in 1..nx {
        for iy in 1..ny {
            for iz in 0..nz {
                let s0 = vals[gidx(ix, iy, iz)] < 0.0;
                let s1 = vals[gidx(ix, iy, iz + 1)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        cell_vert[cidx(ix - 1, iy - 1, iz)],
                        cell_vert[cidx(ix, iy - 1, iz)],
                        cell_vert[cidx(ix, iy, iz)],
                        cell_vert[cidx(ix - 1, iy, iz)],
                        !s0,
                    );
                }
            }
        }
    }

    if raw_pos.is_empty() || raw_idx.len() < 12 {
        return Err("reconstruct produced empty surface".to_string());
    }

    // Prune disconnected 3D floating islands so reconstructed assets form clean cohesive topology
    {
        let nv = raw_pos.len();
        let nt = raw_idx.len() / 3;
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (ti, tri) in raw_idx.chunks_exact(3).enumerate() {
            for &vi in tri {
                if (vi as usize) < nv {
                    v_tris[vi as usize].push(ti);
                }
            }
        }
        let mut tri_comp = vec![0usize; nt];
        let mut comp_counts: Vec<usize> = vec![0];
        let mut q: VecDeque<usize> = VecDeque::new();
        for start_t in 0..nt {
            if tri_comp[start_t] != 0 {
                continue;
            }
            let cid = comp_counts.len();
            tri_comp[start_t] = cid;
            q.push_back(start_t);
            let mut cnt = 0usize;
            while let Some(ct) = q.pop_front() {
                cnt += 1;
                let base = ct * 3;
                for k in 0..3 {
                    let v = raw_idx[base + k] as usize;
                    if v < nv {
                        for &nbr_t in &v_tris[v] {
                            if tri_comp[nbr_t] == 0 {
                                tri_comp[nbr_t] = cid;
                                q.push_back(nbr_t);
                            }
                        }
                    }
                }
            }
            comp_counts.push(cnt);
        }
        if comp_counts.len() > 2 {
            let (best_cid, &best_cnt) = comp_counts
                .iter()
                .enumerate()
                .skip(1)
                .max_by_key(|&(_, &c)| c)
                .unwrap_or((1, &0));
            let min_tris = (best_cnt / 15).max(24);
            let mut kept_idx: Vec<u32> = Vec::with_capacity(raw_idx.len());
            for (ti, tri) in raw_idx.chunks_exact(3).enumerate() {
                let cid = tri_comp[ti];
                let keep = if keep_largest_comp {
                    cid == best_cid
                } else {
                    cid == best_cid || comp_counts[cid] >= min_tris
                };
                if keep {
                    kept_idx.extend_from_slice(tri);
                }
            }
            if kept_idx.len() >= 12 {
                let mut remap = vec![u32::MAX; nv];
                let mut compact_pos: Vec<[f32; 3]> = Vec::with_capacity(nv);
                for vref in &mut kept_idx {
                    let old_v = *vref as usize;
                    if remap[old_v] == u32::MAX {
                        remap[old_v] = compact_pos.len() as u32;
                        compact_pos.push(raw_pos[old_v]);
                    }
                    *vref = remap[old_v];
                }
                raw_pos = compact_pos;
                raw_idx = kept_idx;
            }
        }
    }
    // Polish vertices smoothly while preserving silhouette & exact Z=0 grounding
    let (clean_idx, _, _, _) = polish_mesh_attributes(&mut raw_pos, None, &raw_idx, taubin_passes, 0.14, None);
    let mut min_z = f32::INFINITY;
    for p in &raw_pos {
        min_z = min_z.min(p[2]);
    }
    if min_z.is_finite() {
        for p in &mut raw_pos {
            p[2] -= min_z;
        }
    }

    // Compute signed volume check (ensure strictly outward positive winding)
    let mut signed_vol = 0.0f64;
    for tri in clean_idx.chunks_exact(3) {
        let a = raw_pos[tri[0] as usize];
        let b = raw_pos[tri[1] as usize];
        let c = raw_pos[tri[2] as usize];
        let cr = v3_cross(b, c);
        signed_vol += v3_dot(a, cr) as f64 / 6.0;
    }

    // Duplicate vertices at front/back UV atlas boundary so front keeps [0.02..0.48] and back keeps [0.52..0.98] without seam streaks!
    let mut final_pos: Vec<[f32; 3]> = Vec::with_capacity(raw_pos.len());
    let mut final_uv: Vec<[f32; 2]> = Vec::with_capacity(raw_pos.len());
    let mut final_idx: Vec<u32> = Vec::with_capacity(clean_idx.len());
    let mut cache: HashMap<(u32, bool), u32> = HashMap::new();

    for tri in clean_idx.chunks_exact(3) {
        let p0 = raw_pos[tri[0] as usize];
        let p1 = raw_pos[tri[1] as usize];
        let p2 = raw_pos[tri[2] as usize];
        let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
        let z_norm = (cz / height_z).clamp(0.0, 1.0);
        let (slice_cx, _, _) = eval_z_slice_profile(prior_opt.as_ref(), z_norm, base_rx, width_y * 0.5);
        let cx_tri = (p0[0] + p1[0] + p2[0]) / 3.0;
        // Triangle normal X component also breaks ties right on the silhouette plane
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let nx_tri = e1[1] * e2[2] - e1[2] * e2[1];
        let is_front = (cx_tri - slice_cx) > 0.002 || ((cx_tri - slice_cx).abs() <= 0.002 && nx_tri >= 0.0);

        for &vi in tri {
            let new_vi = *cache.entry((vi, is_front)).or_insert_with(|| {
                let p = raw_pos[vi as usize];
                let mut u_img = ((p[1] + width_y * 0.5) / width_y).clamp(0.0, 1.0);
                let v_img = (1.0 - (p[2] / height_z)).clamp(0.0, 1.0);
                let u_atlas = if is_front {
                    // Gently tuck extreme grazing side edges slightly inward so side silhouettes avoid dark edge halos
                    let dx_rel = ((p[0] - slice_cx) / max_rx_extent.max(0.05)).clamp(0.0, 1.0);
                    if dx_rel < 0.18 {
                        let tuck = (1.0 - dx_rel / 0.18) * 0.035;
                        u_img = u_img + (0.5 - u_img) * tuck;
                    }
                    0.02 + 0.46 * u_img
                } else {
                    // Cylindrical azimuth wrap around the back hemisphere so side profile transitions smoothly without horizontal pixel streaks
                    let dx_back = (slice_cx - p[0]).max(0.0);
                    let ang = p[1].atan2(dx_back.max(0.015));
                    let u_cyl = (0.5 - ang / std::f32::consts::PI).clamp(0.0, 1.0);
                    let u_blend = 0.65 * u_cyl + 0.35 * (1.0 - u_img);
                    0.52 + 0.46 * u_blend
                };
                let v_atlas = 0.02 + 0.96 * v_img;
                let id = final_pos.len() as u32;
                final_pos.push(p);
                final_uv.push([u_atlas, v_atlas]);
                id
            });
            final_idx.push(new_vi);
        }
    }

    let (clean_final_idx, final_normals, final_tangents, _) =
        polish_mesh_attributes(&mut final_pos, Some(&final_uv), &final_idx, 0, 0.0, None);
    let n_final = final_pos.len();
    let mesh = MeshData {
        name: format!("{}_reconstructed", subj_name.to_lowercase().replace(' ', "_")),
        material: "reconstructed_surface".to_string(),
        positions: final_pos,
        normals: final_normals,
        uvs: final_uv,
        tangents: final_tangents.unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 1.0]; n_final]),
        indices: clean_final_idx,
    };

    // Bake 512px Packed Front + Delit-Back Albedo, MetallicRoughness, & Tangent Normal PNGs
    let tsz = tex_size.clamp(64, 1024);
    let mut albedo_rgb = vec![0u8; tsz * tsz * 3];
    let mut mr_rgb = vec![0u8; tsz * tsz * 3];
    let mut nrm_rgb = vec![0u8; tsz * tsz * 3];

    let rough_val = prior_opt
        .as_ref()
        .map(|p| p.palette.roughness.clamp(0.18, 0.95))
        .unwrap_or(0.58);
    let metal_val = prior_opt
        .as_ref()
        .map(|p| p.palette.metallic.clamp(0.0, 0.95))
        .unwrap_or(0.04);

    // Precompute nearest-foreground color per cropped full-res pixel so border dilation prevents haloing
    let mut dilated_fg_rgb = vec![[avg_fg_rgb[0] as u8, avg_fg_rgb[1] as u8, avg_fg_rgb[2] as u8]; crop_fw * crop_fh];
    for fy in 0..crop_fh {
        let wy_c = ((fy as f32 / crop_fh as f32) * crop_wh as f32).min((crop_wh - 1) as f32) as usize;
        // Find scanline nearest foreground fallback
        let back_col = row_back_rgb[wy_c];
        for fx in 0..crop_fw {
            let wx_c = ((fx as f32 / crop_fw as f32) * crop_ww as f32).min((crop_ww - 1) as f32) as usize;
            let src_p = rgba[(fy0 + fy) * img_w + (fx0 + fx)];
            if crop_fg[wy_c * crop_ww + wx_c] {
                dilated_fg_rgb[fy * crop_fw + fx] = [src_p[0], src_p[1], src_p[2]];
            } else {
                // Search small horizontal window inside cropped foreground first, else row_back_rgb
                let mut found = back_col;
                for off in 1..=8isize {
                    let xl = wx_c as isize - off;
                    let xr = wx_c as isize + off;
                    if xl >= 0 && crop_fg[wy_c * crop_ww + xl as usize] {
                        let fx_n = (((xl as f32) / crop_ww as f32) * crop_fw as f32).min((crop_fw - 1) as f32) as usize;
                        let sp = rgba[(fy0 + fy) * img_w + (fx0 + fx_n)];
                        found = [sp[0], sp[1], sp[2]];
                        break;
                    }
                    if xr < crop_ww as isize && crop_fg[wy_c * crop_ww + xr as usize] {
                        let fx_n = (((xr as f32) / crop_ww as f32) * crop_fw as f32).min((crop_fw - 1) as f32) as usize;
                        let sp = rgba[(fy0 + fy) * img_w + (fx0 + fx_n)];
                        found = [sp[0], sp[1], sp[2]];
                        break;
                    }
                }
                dilated_fg_rgb[fy * crop_fw + fx] = found;
            }
        }
    }

    let sample_crop_rgb = |u_img: f32, v_img: f32| -> [u8; 3] {
        let fx = (u_img.clamp(0.0, 1.0) * (crop_fw - 1) as f32).round() as usize;
        let fy = (v_img.clamp(0.0, 1.0) * (crop_fh - 1) as f32).round() as usize;
        dilated_fg_rgb[fy * crop_fw + fx]
    };

    for py in 0..tsz {
        let v_atlas = py as f32 / (tsz - 1) as f32;
        let v_img = ((v_atlas - 0.02) / 0.96).clamp(0.0, 1.0);
        let wy_c = (v_img * (crop_wh - 1) as f32).round() as usize;
        let back_col = row_back_rgb[wy_c];

        for px in 0..tsz {
            let u_atlas = px as f32 / (tsz - 1) as f32;
            let oidx = (py * tsz + px) * 3;
            let rgb = if u_atlas < 0.50 {
                let u_img = ((u_atlas - 0.02) / 0.46).clamp(0.0, 1.0);
                sample_crop_rgb(u_img, v_img)
            } else {
                // Sample outer rim band only (avoiding central facial eyes/nose) + soft dome shading for cohesive 360 side/back tone
                let u_cyl = ((u_atlas - 0.52) / 0.46).clamp(0.0, 1.0);
                let rim_u = if u_cyl < 0.5 {
                    0.06 + 0.14 * (u_cyl * 2.0)
                } else {
                    0.94 - 0.14 * ((1.0 - u_cyl) * 2.0)
                };
                let rim_sample = sample_crop_rgb(rim_u, v_img);
                let rim_soft = sample_crop_rgb((rim_u + 0.02).min(0.98), (v_img + 0.015).min(0.98));
                let rim_mix = [
                    0.55 * rim_sample[0] as f32 + 0.45 * rim_soft[0] as f32,
                    0.55 * rim_sample[1] as f32 + 0.45 * rim_soft[1] as f32,
                    0.55 * rim_sample[2] as f32 + 0.45 * rim_soft[2] as f32,
                ];
                let center_bell = (1.0 - (u_cyl - 0.5).abs() * 2.0).clamp(0.0, 1.0);
                let w_back = (back_delight_mix + (1.0 - back_delight_mix) * (0.45 + 0.45 * center_bell)).clamp(0.35, 0.94);
                let dome_shade = 0.96 + 0.08 * (center_bell - 0.35);
                let r = ((rim_mix[0] * (1.0 - w_back) + back_col[0] as f32 * w_back) * dome_shade).clamp(20.0, 244.0);
                let g = ((rim_mix[1] * (1.0 - w_back) + back_col[1] as f32 * w_back) * dome_shade).clamp(20.0, 244.0);
                let b = ((rim_mix[2] * (1.0 - w_back) + back_col[2] as f32 * w_back) * dome_shade).clamp(20.0, 244.0);
                [r as u8, g as u8, b as u8]
            };
            albedo_rgb[oidx] = rgb[0];
            albedo_rgb[oidx + 1] = rgb[1];
            albedo_rgb[oidx + 2] = rgb[2];

            // Subtle PBR roughness & AO variation driven by pixel luminance
            let lum = (0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32) / 255.0;
            let ao = (0.78 + 0.22 * lum).clamp(0.55, 1.0);
            let r_eff = (rough_val + (0.5 - lum) * 0.10).clamp(0.14, 0.96);
            mr_rgb[oidx] = (ao * 255.0) as u8;
            mr_rgb[oidx + 1] = (r_eff * 255.0) as u8;
            mr_rgb[oidx + 2] = (metal_val * 255.0) as u8;
        }
    }

    // Sobel normal map from baked albedo luminance
    let lum_at = |x: isize, y: isize| -> f32 {
        let xx = x.clamp(0, tsz as isize - 1) as usize;
        let yy = y.clamp(0, tsz as isize - 1) as usize;
        let idx = (yy * tsz + xx) * 3;
        (0.299 * albedo_rgb[idx] as f32 + 0.587 * albedo_rgb[idx + 1] as f32 + 0.114 * albedo_rgb[idx + 2] as f32) / 255.0
    };
    for py in 0..tsz {
        for px in 0..tsz {
            let x = px as isize;
            let y = py as isize;
            let gx = (lum_at(x + 1, y) - lum_at(x - 1, y)) * 1.4;
            let gy = (lum_at(x, y + 1) - lum_at(x, y - 1)) * 1.4;
            let len = (gx * gx + gy * gy + 1.0).sqrt();
            let oidx = (py * tsz + px) * 3;
            nrm_rgb[oidx] = (((-gx / len) * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            nrm_rgb[oidx + 1] = (((-gy / len) * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            nrm_rgb[oidx + 2] = (((1.0 / len) * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }

    let baked_mat = BakedPbr {
        name: "reconstructed_surface".to_string(),
        base_color_png: encode_png_rgb(tsz as u32, tsz as u32, &albedo_rgb),
        mr_png: encode_png_rgb(tsz as u32, tsz as u32, &mr_rgb),
        normal_png: encode_png_rgb(tsz as u32, tsz as u32, &nrm_rgb),
        emissive: None,
        double_sided: false,
    };
    let mut baked_map = HashMap::new();
    baked_map.insert("reconstructed_surface".to_string(), baked_mat);

    let bp_header = Blueprint {
        version: 1,
        asset: AssetMeta {
            name: subj_name,
            category: if archetype_hint.is_empty() {
                prior_opt
                    .as_ref()
                    .map(|p| p.archetype.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "prop_creature".to_string())
            } else {
                archetype_hint.to_string()
            },
            ground_z: 0.0,
            scale: 1.0,
        },
        materials: BTreeMap::new(),
        parts: Vec::new(),
    };

    let sc_sum = write_sculpted_glb(out_glb_path, &bp_header, &[mesh], &baked_map)?;
    let elapsed_ms = (t_start.elapsed().as_secs_f32() * 1000.0 * 10.0).round() / 10.0;
    let signed_vol_f32 = (signed_vol as f32 * 10000.0).round() / 10000.0;

    let mut critic_score_opt: Option<u32> = None;
    let mut evolved_opt: Option<EvolveSummary> = None;
    if let Some(ewp) = evolve_weights_path {
        if let Ok(crep) = critic_glb(out_glb_path, None, Some(0.0)) {
            critic_score_opt = Some(crep.score_0_100);
            let eff_arch = if archetype_hint.is_empty() {
                prior_opt
                    .as_ref()
                    .map(|p| p.archetype.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("prop_creature")
            } else {
                archetype_hint
            };
            let slug_opt = if prior_used_label == "analytical" {
                None
            } else {
                Some(prior_used_label.as_str())
            };
            let composite = if crep.major_count == 0 && signed_vol_f32 > 0.0 {
                (crep.score_0_100 as f32).max(75.0)
            } else {
                (crep.score_0_100 as f32).min(45.0)
            };
            if let Ok(ev) = evolve_weight_bank(
                ewp,
                eff_arch,
                "cpu",
                "agentrig_kit_reconstruct",
                composite,
                elapsed_ms,
                slug_opt,
                None,
                Some(signed_vol_f32),
                Some(&eff_params),
            ) {
                evolved_opt = Some(ev);
            }
        }
    }

    Ok(ReconstructSummary {
        out_path: sc_sum.out_path,
        image_path: image_path.display().to_string(),
        prior_used: prior_used_label,
        weights_source: weights_src,
        grid_res,
        depth_exponent: eff_params.depth_exponent,
        relief_scale: eff_params.relief_scale,
        thickness_scale: eff_params.thickness_scale,
        taubin_passes,
        back_delight_mix: eff_params.back_delight_mix,
        fg_coverage: (fg_coverage * 1000.0).round() / 1000.0,
        signed_volume_m3: signed_vol_f32,
        elapsed_ms,
        critic_score: critic_score_opt,
        evolved: evolved_opt,
        vertex_count: sc_sum.vertex_count,
        triangle_count: sc_sum.triangle_count,
        texture_size: tsz,
        glb_bytes: sc_sum.glb_bytes,
        bounds_zup_min: sc_sum.bounds_zup_min,
        bounds_zup_max: sc_sum.bounds_zup_max,
    })
}

fn load_weight_bank_doc(path: &Path) -> WeightBankDoc {
    if let Ok(raw) = fs::read_to_string(path) {
        if let Ok(doc) = serde_json::from_str::<WeightBankDoc>(&raw) {
            return doc;
        }
    }
    WeightBankDoc::default()
}

fn save_weight_bank_doc(path: &Path, doc: &WeightBankDoc) -> Result<(), String> {
    if let Some(par) = path.parent() {
        fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {}", par.display(), e))?;
    }
    let json_txt = serde_json::to_string_pretty(doc).map_err(|e| format!("serialize bank: {}", e))?;
    fs::write(path, format!("{}\n", json_txt)).map_err(|e| format!("write {}: {}", path.display(), e))?;
    Ok(())
}

fn cold_start_quality(backend: &str, device: &str, has_image: bool) -> f32 {
    let is_gpu = matches!(device, "cuda" | "mps");
    if backend == "isolated_http_endpoint" {
        return 95.0;
    }
    if has_image {
        match backend {
            "trellis2" => if is_gpu { 91.0 } else { 30.0 },
            "hunyuan3d" => if is_gpu { 90.0 } else { 30.0 },
            "spar3d" => if is_gpu { 89.0 } else { 78.0 },
            "sf3d" => if is_gpu { 87.0 } else { 84.0 },
            "triposr" => if is_gpu { 84.0 } else { 79.0 },
            "agentrig_kit_reconstruct" => 82.0,
            "local_blender_procedural" => 65.0,
            _ => 72.0,
        }
    } else {
        match backend {
            "local_blender_procedural" => 84.0,
            "trellis2" => if is_gpu { 82.0 } else { 20.0 },
            _ => 60.0,
        }
    }
}

pub fn route_backend(
    weights_path: Option<&Path>,
    archetype: &str,
    device: &str,
    has_image: bool,
    available: &[String],
) -> RoutingDecision {
    let arch = if archetype.trim().is_empty() {
        "prop_creature"
    } else {
        archetype.trim()
    };
    let dev = if device.trim().is_empty() { "cpu" } else { device.trim() };
    let ctx_key = format!("{}:{}", arch.to_lowercase(), dev.to_lowercase());

    let mut bank_path_opt: Option<std::path::PathBuf> = weights_path.map(|p| p.to_path_buf());
    if bank_path_opt.is_none() {
        let def = Path::new("skills/ar3w_weights.json");
        if def.is_file() {
            bank_path_opt = Some(def.to_path_buf());
        }
    }
    let bank = bank_path_opt
        .as_deref()
        .map(load_weight_bank_doc)
        .unwrap_or_default();
    let weights_source = bank_path_opt
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "built_in_prior".to_string());

    let candidates: Vec<String> = if available.is_empty() {
        if has_image {
            vec!["agentrig_kit_reconstruct".into(), "local_blender_procedural".into()]
        } else {
            vec!["local_blender_procedural".into()]
        }
    } else {
        available.to_vec()
    };

    let ledger = bank.routing_policy.get(&ctx_key);
    let total_runs: u32 = ledger
        .map(|m| m.values().map(|s| s.count).sum())
        .unwrap_or(0);

    let mut scored: Vec<(RoutingCandidateScore, Option<ReconstructionParams>)> = Vec::with_capacity(candidates.len());
    for b in &candidates {
        let entry = ledger.and_then(|m| m.get(b));
        let (cnt, ema_q, ema_ms, best_p) = match entry {
            Some(es) if es.count > 0 => (es.count, es.ema_quality, es.ema_latency_ms, es.best_params.clone()),
            _ => (0, cold_start_quality(b, dev, has_image), 0.0, None),
        };
        let explore = 0.14 * (((total_runs as f32 + 1.0).ln()) / (cnt as f32 + 1.0)).sqrt();
        let ucb = (ema_q / 100.0) + explore;
        scored.push((
            RoutingCandidateScore {
                backend: b.clone(),
                ucb_score: (ucb * 10000.0).round() / 10000.0,
                ema_quality: (ema_q * 100.0).round() / 100.0,
                count: cnt,
                ema_latency_ms: (ema_ms * 10.0).round() / 10.0,
            },
            best_p,
        ));
    }
    scored.sort_by(|a, b| {
        b.0.ucb_score
            .partial_cmp(&a.0.ucb_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let selected = scored
        .first()
        .map(|s| s.0.backend.clone())
        .unwrap_or_else(|| "local_blender_procedural".to_string());
    let mut rec_params = scored
        .first()
        .and_then(|s| s.1.clone())
        .unwrap_or_default();
    if scored.first().and_then(|s| s.1.as_ref()).is_none() {
        for p in bank.priors.values() {
            if p.archetype.eq_ignore_ascii_case(arch) {
                rec_params = p.reconstruction_params.clone();
                break;
            }
        }
    }
    let ranked = scored.iter().map(|s| s.0.backend.clone()).collect();
    let scores = scored.into_iter().map(|s| s.0).collect();

    RoutingDecision {
        context_key: ctx_key,
        selected_backend: selected,
        ranked_backends: ranked,
        scores,
        recommended_params: rec_params,
        weights_source,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn evolve_weight_bank(
    weights_path: &Path,
    archetype: &str,
    device: &str,
    backend: &str,
    score_0_100: f32,
    latency_ms: f32,
    prior_slug: Option<&str>,
    fg_iou: Option<f32>,
    signed_vol: Option<f32>,
    params: Option<&ReconstructionParams>,
) -> Result<EvolveSummary, String> {
    let mut bank = load_weight_bank_doc(weights_path);
    let arch = if archetype.trim().is_empty() { "prop_creature" } else { archetype.trim() };
    let dev = if device.trim().is_empty() { "cpu" } else { device.trim() };
    let ctx_key = format!("{}:{}", arch.to_lowercase(), dev.to_lowercase());
    let clamped_score = score_0_100.clamp(0.0, 100.0);
    let lat = latency_ms.max(0.0);

    let ctx_map = bank.routing_policy.entry(ctx_key.clone()).or_default();
    let entry = ctx_map.entry(backend.to_string()).or_default();
    let alpha = 0.35f32;
    if entry.count == 0 {
        entry.ema_quality = clamped_score;
        entry.ema_latency_ms = lat;
    } else {
        entry.ema_quality = (1.0 - alpha) * entry.ema_quality + alpha * clamped_score;
        entry.ema_latency_ms = (1.0 - alpha) * entry.ema_latency_ms + alpha * lat;
    }
    entry.count += 1;

    let mut promoted = false;
    let used_params = params.cloned().unwrap_or_default();
    if clamped_score >= entry.best_score {
        entry.best_score = clamped_score;
        entry.best_params = Some(used_params.clone());
        promoted = true;
    }
    let ema_after = (entry.ema_quality * 100.0).round() / 100.0;
    let count_after = entry.count;
    let rec_params_out = entry.best_params.clone().unwrap_or_else(|| used_params.clone());

    let mut updated_prior = String::new();
    if let Some(slug) = prior_slug {
        if let Some(pr) = bank.priors.get_mut(slug) {
            pr.eval_stats.uses += 1;
            if clamped_score >= 70.0 {
                pr.eval_stats.wins += 1;
            }
            if clamped_score >= pr.eval_stats.critic_score {
                pr.eval_stats.critic_score = clamped_score;
                if let Some(v) = signed_vol {
                    pr.eval_stats.signed_volume_m3 = v;
                }
                if let Some(iou) = fg_iou {
                    pr.eval_stats.fg_iou = iou;
                }
                if params.is_some() {
                    pr.reconstruction_params = used_params;
                    promoted = true;
                }
            }
            updated_prior = slug.to_string();
        }
    }
    if !bank.generator_sources.iter().any(|g| g == backend) {
        bank.generator_sources.push(backend.to_string());
    }

    save_weight_bank_doc(weights_path, &bank)?;
    Ok(EvolveSummary {
        weights_path: weights_path.display().to_string(),
        context_key: ctx_key,
        backend: backend.to_string(),
        score_recorded: clamped_score,
        ema_quality_after: ema_after,
        count_after,
        promoted_params: promoted,
        prior_updated: updated_prior,
        recommended_params: rec_params_out,
    })
}
