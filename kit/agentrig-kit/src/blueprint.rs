use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Blueprint {
    #[serde(default = "default_version")]
    pub version: u32,
    pub asset: AssetMeta,
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialSpec>,
    pub parts: Vec<PartSpec>,
}

fn default_version() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetMeta {
    pub name: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default)]
    pub ground_z: f32,
    #[serde(default = "default_scale_f32")]
    pub scale: f32,
}

fn default_category() -> String {
    "generic".to_string()
}

fn default_scale_f32() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialSpec {
    #[serde(default = "default_preset")]
    pub preset: String,
    #[serde(default)]
    pub tint: Option<[f32; 3]>,
    #[serde(default)]
    pub roughness: Option<f32>,
    #[serde(default)]
    pub metallic: Option<f32>,
    #[serde(default)]
    pub wear: Option<f32>,
    #[serde(default)]
    pub tiling: Option<f32>,
    #[serde(default)]
    pub emissive: Option<[f32; 3]>,
}

fn default_preset() -> String {
    "forged_steel".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartSpec {
    pub name: String,
    #[serde(default = "default_tier")]
    pub tier: String,
    #[serde(default = "default_material_ref")]
    pub material: String,
    #[serde(default, alias = "pos", alias = "position")]
    pub at: [f32; 3],
    #[serde(default, alias = "rotation")]
    pub rot: [f32; 3],
    #[serde(default = "default_vec3_one")]
    pub scale: [f32; 3],
    #[serde(default, alias = "mirror")]
    pub mirror_y: bool,
    #[serde(default)]
    pub crease_deg: Option<f32>,
    #[serde(default, alias = "subdiv")]
    pub subdiv_levels: u8,
    #[serde(default, alias = "smooth")]
    pub smooth_passes: u8,
    #[serde(default)]
    pub attach_to: Option<String>,
    #[serde(default)]
    pub repeat: Option<RepeatSpec>,
    #[serde(flatten)]
    pub shape: PrimitiveSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepeatSpec {
    pub count: usize,
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default = "default_vec3_one")]
    pub scale_step: [f32; 3],
    #[serde(default)]
    pub radial_axis: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SdfOp {
    Sphere {
        #[serde(default)]
        at: [f32; 3],
        r: f32,
        #[serde(default)]
        subtract: bool,
        #[serde(default)]
        smooth_k: Option<f32>,
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        r: f32,
        #[serde(default)]
        subtract: bool,
        #[serde(default)]
        smooth_k: Option<f32>,
    },
    #[serde(alias = "box")]
    Box {
        #[serde(default)]
        at: [f32; 3],
        size: [f32; 3],
        #[serde(default)]
        bevel: f32,
        #[serde(default)]
        subtract: bool,
        #[serde(default)]
        smooth_k: Option<f32>,
    },
}

fn default_tier() -> String {
    "primary".to_string()
}

fn default_material_ref() -> String {
    "default".to_string()
}

fn default_vec3_one() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "primitive", rename_all = "snake_case")]
pub enum PrimitiveSpec {
    #[serde(alias = "box")]
    BeveledBox {
        size: [f32; 3],
        #[serde(default = "default_bevel")]
        bevel: f32,
        #[serde(default = "default_bevel_segs")]
        segments: usize,
    },
    Loft {
        stations: Vec<LoftStation>,
        #[serde(default = "default_radial_segs")]
        segments: usize,
        #[serde(default = "default_true")]
        cap_bottom: bool,
        #[serde(default = "default_true")]
        cap_top: bool,
        #[serde(default)]
        flute_count: usize,
        #[serde(default)]
        flute_amp: f32,
    },
    Lathe {
        profile: Vec<[f32; 2]>,
        #[serde(default = "default_radial_segs")]
        segments: usize,
        #[serde(default)]
        flute_count: usize,
        #[serde(default)]
        flute_amp: f32,
    },
    ExtrudePoly {
        points: Vec<[f32; 2]>,
        depth: f32,
        #[serde(default)]
        bevel: f32,
    },
    #[serde(alias = "cylinder", alias = "cyl")]
    Capsule {
        r: f32,
        len: f32,
        #[serde(default = "default_axis_z")]
        axis: String,
        #[serde(default = "default_radial_segs")]
        segments: usize,
        #[serde(default = "default_rings")]
        rings: usize,
    },
    Sphere {
        r: f32,
        #[serde(default = "default_radial_segs")]
        segments: usize,
        #[serde(default = "default_sphere_rings")]
        rings: usize,
    },
    Cone {
        r_bottom: f32,
        #[serde(default)]
        r_top: f32,
        h: f32,
        #[serde(default = "default_radial_segs")]
        segments: usize,
    },
    Torus {
        major_r: f32,
        minor_r: f32,
        #[serde(default = "default_radial_segs")]
        segments: usize,
        #[serde(default = "default_tube_segs")]
        tube_segments: usize,
    },
    #[serde(alias = "sdf")]
    SdfBlend {
        ops: Vec<SdfOp>,
        #[serde(default = "default_sdf_k")]
        smooth_k: f32,
        #[serde(default = "default_sdf_res")]
        resolution: usize,
    },
    #[serde(alias = "branch", alias = "tree_branch")]
    BotanicalBranch {
        points: Vec<[f32; 4]>,
        #[serde(default = "default_branch_segs")]
        segments: usize,
        #[serde(default)]
        flute_count: usize,
        #[serde(default)]
        flute_amp: f32,
        #[serde(default)]
        fork_depth: u8,
        #[serde(default = "default_fork_count")]
        fork_count: usize,
        #[serde(default = "default_branch_seed")]
        seed: u32,
    },
    #[serde(alias = "foliage_cluster", alias = "leaf_cluster")]
    LeafSpray {
        #[serde(default = "default_leaf_spread")]
        spread: [f32; 3],
        #[serde(default = "default_leaf_count")]
        leaf_count: usize,
        #[serde(default = "default_leaf_len")]
        leaf_len: f32,
        #[serde(default = "default_leaf_width")]
        leaf_width: f32,
        #[serde(default = "default_leaf_style")]
        leaf_style: String,
        #[serde(default = "default_twig_branches")]
        twig_branches: usize,
        #[serde(default = "default_leaf_seed")]
        seed: u32,
    },
}

fn default_sdf_k() -> f32 {
    0.04
}
fn default_sdf_res() -> usize {
    28
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoftStation {
    pub z: f32,
    pub rx: f32,
    pub ry: f32,
    #[serde(default)]
    pub ox: f32,
    #[serde(default)]
    pub oy: f32,
    #[serde(default = "default_squareness")]
    pub squareness: f32,
}

fn default_bevel() -> f32 {
    0.015
}
fn default_bevel_segs() -> usize {
    2
}
fn default_radial_segs() -> usize {
    24
}
fn default_rings() -> usize {
    8
}
fn default_sphere_rings() -> usize {
    14
}
fn default_tube_segs() -> usize {
    14
}
fn default_axis_z() -> String {
    "z".to_string()
}
fn default_true() -> bool {
    true
}
fn default_squareness() -> f32 {
    2.0
}
fn default_branch_segs() -> usize {
    14
}
fn default_fork_count() -> usize {
    3
}
fn default_branch_seed() -> u32 {
    1
}
fn default_leaf_spread() -> [f32; 3] {
    [0.55, 0.55, 0.35]
}
fn default_leaf_count() -> usize {
    140
}
fn default_leaf_len() -> f32 {
    0.13
}
fn default_leaf_width() -> f32 {
    0.068
}
fn default_leaf_style() -> String {
    "broadleaf".to_string()
}
fn default_twig_branches() -> usize {
    5
}
fn default_leaf_seed() -> u32 {
    42
}

pub const PRESET_NAMES: &[&str] = &[
    "forged_steel",
    "brushed_titanium",
    "blackened_steel",
    "gilded_gold",
    "chainmail",
    "stitched_leather",
    "matte_rubber",
    "woven_cloth",
    "cream_tabard",
    "polished_wood",
    "tree_bark",
    "carved_stone",
    "ceramic_gloss",
    "skin_warm",
    "emissive_accent",
    "fur_coat",
    "scales_chitin",
    "foliage_leaf",
    "bone_horn",
    "brick_masonry",
    "roof_slate",
    "translucent_leaf",
    "cloth_banner",
    "moat_water",
    "translucent_crystal",
];

/// Resolve canonical preset names plus common LLM material synonyms (e.g. `tabby_fur` -> `fur_coat`,
/// `castle_brick` -> `brick_masonry`, `iron_bars` -> `blackened_steel`). Returns `None` for truly
/// unclassifiable names so typos and invalid presets are still caught by validation.
pub fn resolve_preset_alias(raw: &str) -> Option<&'static str> {
    let key = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    if let Some(&exact) = PRESET_NAMES.iter().find(|&&p| p == key) {
        return Some(exact);
    }
    let has = |tokens: &[&str]| tokens.iter().any(|t| key.contains(t));
    if has(&["emissive", "glow", "neon", "plasma", "magic", "laser", "energy", "lantern"]) {
        return Some("emissive_accent");
    }
    if has(&["fur", "pelt", "mane", "whisker", "fleece", "wool", "feather", "plume", "hair", "coat", "tabby", "calico", "tuxedo"]) {
        return Some("fur_coat");
    }
    if has(&["scale", "chitin", "dragon", "reptile", "carapace", "shell", "lizard", "serpent"]) {
        return Some("scales_chitin");
    }
    if has(&["translucent_leaf", "petal", "blossom", "sakura", "flower", "subsurface_leaf"]) {
        return Some("translucent_leaf");
    }
    if has(&["moat", "water", "pond", "river", "lagoon", "fountain_water"]) {
        return Some("moat_water");
    }
    if has(&["stained_glass", "translucent_crystal", "arcane_crystal"]) {
        return Some("translucent_crystal");
    }
    if has(&["banner", "tapestry", "pennant", "flag", "cloth_banner"]) {
        return Some("cloth_banner");
    }
    if has(&["leaf", "leaves", "foliage", "moss", "grass", "vine", "bush", "canopy", "fern", "ivy"]) {
        return Some("foliage_leaf");
    }
    if has(&["bone", "horn", "ivory", "claw", "hoof", "tooth", "teeth", "fang", "antler", "tusk", "beak", "skull"]) {
        return Some("bone_horn");
    }
    if has(&["brick", "terracotta", "cobble", "masonry"]) {
        return Some("brick_masonry");
    }
    if has(&["slate", "shingle", "roof", "thatch", "tile"]) {
        return Some("roof_slate");
    }
    if has(&["stone", "rock", "granite", "marble", "limestone", "concrete", "plaster", "castle", "wall", "flagstone"]) {
        return Some("carved_stone");
    }
    if has(&["bark", "trunk", "bough", "twig", "branch", "root"]) {
        return Some("tree_bark");
    }
    if has(&["wood", "oak", "timber", "pine", "plank", "log", "mahogany", "walnut", "bamboo"]) {
        return Some("polished_wood");
    }
    if has(&["chain", "mail", "mesh_metal"]) {
        return Some("chainmail");
    }
    if has(&["gold", "brass", "bronze", "copper", "gilded", "crown", "amber"]) {
        return Some("gilded_gold");
    }
    if has(&["black", "dark_iron", "gunmetal", "obsidian", "charcoal", "wrought", "cast_iron"]) {
        return Some("blackened_steel");
    }
    if has(&["titanium", "aluminum", "brushed", "chrome", "silver", "alloy", "mech"]) {
        return Some("brushed_titanium");
    }
    if has(&["steel", "iron", "metal", "armor", "plate", "blade", "sword"]) {
        return Some("forged_steel");
    }
    if has(&["leather", "hide", "suede", "saddle", "strap", "belt", "boot", "harness", "bridle"]) {
        return Some("stitched_leather");
    }
    if has(&["rubber", "tire", "tread", "grip", "vinyl", "matte_dark", "paw_pad", "nose"]) {
        return Some("matte_rubber");
    }
    if has(&["tabard", "parchment", "cream", "canvas", "linen", "sail"]) {
        return Some("cream_tabard");
    }
    if has(&["cloth", "fabric", "silk", "velvet", "cape", "cloak", "banner", "robe", "tunic", "collar", "ribbon"]) {
        return Some("woven_cloth");
    }
    if has(&["ceramic", "porcelain", "glass", "enamel", "gloss", "eye", "gem", "crystal", "lacquer", "paint"]) {
        return Some("ceramic_gloss");
    }
    if has(&["skin", "flesh", "face", "hand"]) {
        return Some("skin_warm");
    }
    None
}

impl Blueprint {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read blueprint {}: {e}", path.display()))?;
        Self::parse(&raw, path.extension().and_then(|e| e.to_str()))
    }

    pub fn parse(raw: &str, ext_hint: Option<&str>) -> Result<Self, String> {
        let trimmed = raw.trim();
        let mut bp: Self = if matches!(ext_hint, Some("json")) || trimmed.starts_with('{') {
            serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON blueprint: {e}"))?
        } else {
            serde_yaml::from_str(trimmed).map_err(|e| format!("invalid YAML blueprint: {e}"))?
        };
        for mspec in bp.materials.values_mut() {
            if let Some(canon) = resolve_preset_alias(&mspec.preset) {
                mspec.preset = canon.to_string();
            }
        }
        bp.validate()?;
        Ok(bp)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut errs = Vec::new();
        if self.version != 1 {
            errs.push(format!("unsupported blueprint version {} (expected 1)", self.version));
        }
        if self.asset.name.trim().is_empty() {
            errs.push("asset.name must be non-empty".to_string());
        }
        if !self.asset.scale.is_finite() || self.asset.scale <= 0.0 {
            errs.push(format!("asset.scale must be > 0 (got {})", self.asset.scale));
        }
        if self.parts.is_empty() {
            errs.push("parts list must contain at least one sculpted part".to_string());
        }
        for (mname, mspec) in &self.materials {
            if !PRESET_NAMES.contains(&mspec.preset.as_str()) {
                errs.push(format!(
                    "material '{}': unknown preset '{}' (allowed: {})",
                    mname,
                    mspec.preset,
                    PRESET_NAMES.join(", ")
                ));
            }
        }
        let mut names = std::collections::HashSet::new();
        for (idx, part) in self.parts.iter().enumerate() {
            if part.name.trim().is_empty() {
                errs.push(format!("parts[{idx}]: name must be non-empty"));
            }
            let rep_count = match &part.repeat {
                Some(rep) => {
                    if rep.count == 0 || rep.count > 64 {
                        errs.push(format!("part '{}': repeat.count must be 1..=64 (got {})", part.name, rep.count));
                    }
                    if let Some(ax) = &rep.radial_axis {
                        let a = ax.trim().to_ascii_lowercase();
                        if !matches!(a.as_str(), "x" | "y" | "z") {
                            errs.push(format!("part '{}': repeat.radial_axis must be x|y|z", part.name));
                        }
                    }
                    rep.count.clamp(1, 64)
                }
                None => 1,
            };
            for ri in 0..rep_count {
                let base_nm = if part.repeat.is_some() {
                    format!("{}_{}", part.name, ri)
                } else {
                    part.name.clone()
                };
                if part.mirror_y {
                    let l = format!("{base_nm}_L");
                    let r = format!("{base_nm}_R");
                    if !names.insert(l.clone()) {
                        errs.push(format!("duplicate part name '{l}'"));
                    }
                    if !names.insert(r.clone()) {
                        errs.push(format!("duplicate part name '{r}'"));
                    }
                } else if !names.insert(base_nm.clone()) {
                    errs.push(format!("duplicate part name '{base_nm}'"));
                }
            }
            for c in part.at.iter().chain(part.rot.iter()).chain(part.scale.iter()) {
                if !c.is_finite() {
                    errs.push(format!("part '{}': non-finite transform value", part.name));
                }
            }
            if part.scale.iter().any(|&s| s <= 0.0) {
                errs.push(format!("part '{}': scale components must be > 0", part.name));
            }
            if part.subdiv_levels > 2 {
                errs.push(format!(
                    "part '{}': subdiv_levels must be 0..=2 (got {})",
                    part.name, part.subdiv_levels
                ));
            }
            if part.smooth_passes > 8 {
                errs.push(format!(
                    "part '{}': smooth_passes must be 0..=8 (got {})",
                    part.name, part.smooth_passes
                ));
            }
            match &part.shape {
                PrimitiveSpec::BeveledBox { size, bevel, .. } => {
                    if size.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        errs.push(format!("part '{}': beveled_box size components must be > 0", part.name));
                    }
                    if !bevel.is_finite() || *bevel < 0.0 {
                        errs.push(format!("part '{}': beveled_box bevel must be >= 0", part.name));
                    }
                }
                PrimitiveSpec::Loft { stations, segments, .. } => {
                    if stations.len() < 2 {
                        errs.push(format!("part '{}': loft needs at least 2 stations", part.name));
                    }
                    if *segments < 4 {
                        errs.push(format!("part '{}': loft segments must be >= 4", part.name));
                    }
                    for (si, st) in stations.iter().enumerate() {
                        if st.rx <= 0.0 || st.ry <= 0.0 || !st.z.is_finite() {
                            errs.push(format!(
                                "part '{}': loft station {} must have finite z and rx, ry > 0",
                                part.name, si
                            ));
                        }
                    }
                }
                PrimitiveSpec::Lathe { profile, segments, flute_amp, .. } => {
                    if !flute_amp.is_finite() || *flute_amp < 0.0 {
                        errs.push(format!("part '{}': lathe flute_amp must be finite and >= 0", part.name));
                    }
                    if profile.len() < 2 {
                        errs.push(format!("part '{}': lathe profile needs at least 2 [r, z] points", part.name));
                    }
                    if *segments < 4 {
                        errs.push(format!("part '{}': lathe segments must be >= 4", part.name));
                    }
                    for (pi, pt) in profile.iter().enumerate() {
                        if pt[0] < 0.0 || !pt[0].is_finite() || !pt[1].is_finite() {
                            errs.push(format!(
                                "part '{}': lathe profile[{}] must have finite [r >= 0, z]",
                                part.name, pi
                            ));
                        }
                    }
                }
                PrimitiveSpec::ExtrudePoly { points, depth, .. } => {
                    if points.len() < 3 {
                        errs.push(format!("part '{}': extrude_poly needs at least 3 2D points", part.name));
                    }
                    if !depth.is_finite() || *depth <= 0.0 {
                        errs.push(format!("part '{}': extrude_poly depth must be > 0", part.name));
                    }
                }
                PrimitiveSpec::Capsule { r, len, .. } => {
                    if !r.is_finite() || *r <= 0.0 || !len.is_finite() || *len < 0.0 {
                        errs.push(format!("part '{}': capsule needs r > 0 and len >= 0", part.name));
                    }
                }
                PrimitiveSpec::Sphere { r, .. } => {
                    if !r.is_finite() || *r <= 0.0 {
                        errs.push(format!("part '{}': sphere needs r > 0", part.name));
                    }
                }
                PrimitiveSpec::Cone { r_bottom, r_top, h, .. } => {
                    if *r_bottom < 0.0 || *r_top < 0.0 || (*r_bottom == 0.0 && *r_top == 0.0) || *h <= 0.0 {
                        errs.push(format!("part '{}': cone needs h > 0 and at least one radius > 0", part.name));
                    }
                }
                PrimitiveSpec::Torus { major_r, minor_r, .. } => {
                    if *major_r <= 0.0 || *minor_r <= 0.0 {
                        errs.push(format!("part '{}': torus needs major_r > 0 and minor_r > 0", part.name));
                    }
                }
                PrimitiveSpec::SdfBlend { ops, smooth_k, resolution } => {
                    if ops.is_empty() {
                        errs.push(format!("part '{}': sdf_blend needs at least 1 op", part.name));
                    }
                    if !ops.iter().any(|op| match op {
                        SdfOp::Sphere { subtract, .. }
                        | SdfOp::Capsule { subtract, .. }
                        | SdfOp::Box { subtract, .. } => !subtract,
                    }) {
                        errs.push(format!("part '{}': sdf_blend needs at least 1 additive op", part.name));
                    }
                    if !smooth_k.is_finite() || *smooth_k < 0.0 {
                        errs.push(format!("part '{}': sdf_blend smooth_k must be >= 0", part.name));
                    }
                    if *resolution < 10 || *resolution > 64 {
                        errs.push(format!("part '{}': sdf_blend resolution must be 10..=64", part.name));
                    }
                    for (oi, op) in ops.iter().enumerate() {
                        match op {
                            SdfOp::Sphere { r, .. } | SdfOp::Capsule { r, .. } => {
                                if !r.is_finite() || *r <= 0.0 {
                                    errs.push(format!("part '{}': sdf_blend op[{oi}] radius must be > 0", part.name));
                                }
                            }
                            SdfOp::Box { size, bevel, .. } => {
                                if size.iter().any(|&v| !v.is_finite() || v <= 0.0) || *bevel < 0.0 {
                                    errs.push(format!("part '{}': sdf_blend box op[{oi}] invalid size/bevel", part.name));
                                }
                            }
                        }
                    }
                }
                PrimitiveSpec::BotanicalBranch { points, flute_amp, fork_depth, fork_count, .. } => {
                    if points.len() < 2 {
                        errs.push(format!("part '{}': botanical_branch needs >= 2 points", part.name));
                    }
                    if !flute_amp.is_finite() {
                        errs.push(format!("part '{}': botanical_branch flute_amp must be finite", part.name));
                    }
                    if *fork_depth > 3 {
                        errs.push(format!("part '{}': botanical_branch fork_depth must be 0..=3", part.name));
                    }
                    if *fork_count > 8 {
                        errs.push(format!("part '{}': botanical_branch fork_count must be 0..=8", part.name));
                    }
                    for (pi, pt) in points.iter().enumerate() {
                        if pt.iter().any(|&v| !v.is_finite()) || pt[3] <= 0.0 {
                            errs.push(format!("part '{}': botanical_branch point[{pi}] invalid coord/radius", part.name));
                        }
                    }
                }
                PrimitiveSpec::LeafSpray { spread, leaf_count, leaf_len, leaf_width, twig_branches, .. } => {
                    if spread.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        errs.push(format!("part '{}': leaf_spray spread must be > 0", part.name));
                    }
                    if *leaf_count == 0 || *leaf_count > 1000 {
                        errs.push(format!("part '{}': leaf_spray leaf_count must be 1..=1000", part.name));
                    }
                    if !leaf_len.is_finite() || *leaf_len <= 0.0 || !leaf_width.is_finite() || *leaf_width <= 0.0 {
                        errs.push(format!("part '{}': leaf_spray leaf_len/leaf_width must be > 0", part.name));
                    }
                    if *twig_branches > 16 {
                        errs.push(format!("part '{}': leaf_spray twig_branches must be 0..=16", part.name));
                    }
                }
            }
        }
        if !errs.is_empty() {
            return Err(errs.join("; "));
        }
        Ok(())
    }
}

pub fn compact_schema_prompt() -> String {
    format!(
r#"# AgentRig-Kit Blueprint Contract (1B-1T Safe, YAML or JSON)
Coordinates: right-handed Z-up meters, +X forward, +Y left, -Y right, Z=0 ground.
Every part gets automatic UVs, crease normals, Mikktspace tangents, and baked PBR textures.

Top-level keys:
  version: 1
  asset: {{ name: <id>, category: biped|quadruped|mech|creature|vehicle|prop|architecture, ground_z: 0.0 }}
  materials:
    <mat_name>: {{ preset: <preset>, tint: [r,g,b], roughness: 0..1, metallic: 0..1, wear: 0..1, emissive: [r,g,b] }}
  parts:
    - name: <unique_mesh_name>
      tier: primary|secondary|tertiary
      material: <mat_name>
      primitive: beveled_box|loft|lathe|extrude_poly|capsule|sphere|cone|torus|sdf_blend|botanical_branch|leaf_spray
      at: [x, y, z]       # meters
      rot: [rx, ry, rz]   # Euler XYZ degrees
      mirror_y: true|false # emits <name>_L and <name>_R with outward winding
      crease_deg: 45      # optional hard-surface crease split (omit for smooth organic)
      subdiv_levels: 0..2 # optional crease-aware Loop subdivision (keeps edges >= crease_deg crisp)
      smooth_passes: 0..8 # optional volume-preserving Taubin smoothing (lambda=0.2863, mu=-0.3008)

Primitives:
  beveled_box:  size: [dx, dy, dz], bevel: 0.015, segments: 2
  loft:         stations: [{{ z, rx, ry, ox, oy, squareness }}], segments: 20
  lathe:        profile: [[r, z], ...], segments: 20
  extrude_poly: points: [[x, y], ...], depth: 0.04, bevel: 0.008  (front face is +Z_local)
  capsule:      r: 0.06, len: 0.25, axis: x|y|z   # centered at 'at' (-len/2..+len/2) along axis; keep axis:z when using rot, or rot:[0,0,0] when axis!=z
  sphere:       r: 0.12
  cone:         r_bottom: 0.12, r_top: 0.04, h: 0.30
  torus:        major_r: 0.14, minor_r: 0.025
  sdf_blend:    smooth_k: 0.04, resolution: 28, ops: [{{ op: sphere|capsule|box, subtract: false, ... }}]
  botanical_branch: points: [[x,y,z,r], ...], segments: 14, flute_count: 6, flute_amp: 0.22, fork_depth: 2, fork_count: 3
  leaf_spray:   spread: [0.55,0.55,0.35], leaf_count: 140, leaf_len: 0.13, leaf_width: 0.068, leaf_style: broadleaf|lanceolate|needle|blossom, twig_branches: 5
  repeat:       count: 4, offset: [0,0,0], rot: [0,0,90], radial_axis: z  # optional parametric array

Built-in PBR presets:
  {}
"#,
        PRESET_NAMES.join(", ")
    )
}

pub fn json_schema() -> serde_json::Value {
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "AgentRigKitBlueprint",
        "type": "object",
        "required": ["version", "asset", "parts"],
        "properties": {
            "version": { "const": 1 },
            "asset": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "minLength": 1 },
                    "category": { "type": "string" },
                    "ground_z": { "type": "number", "default": 0.0 },
                    "scale": { "type": "number", "exclusiveMinimum": 0 }
                }
            },
            "materials": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "preset": { "type": "string", "enum": PRESET_NAMES },
                        "tint": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                        "roughness": { "type": "number", "minimum": 0, "maximum": 1 },
                        "metallic": { "type": "number", "minimum": 0, "maximum": 1 },
                        "wear": { "type": "number", "minimum": 0, "maximum": 1 },
                        "tiling": { "type": "number", "exclusiveMinimum": 0 },
                        "emissive": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                    }
                }
            },
            "parts": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["name", "primitive"],
                    "properties": {
                        "name": { "type": "string", "minLength": 1 },
                        "tier": { "type": "string", "enum": ["primary", "secondary", "tertiary"] },
                        "material": { "type": "string" },
                        "primitive": {
                            "type": "string",
                            "enum": ["beveled_box", "loft", "lathe", "extrude_poly", "capsule", "sphere", "cone", "torus", "sdf_blend", "botanical_branch", "leaf_spray"]
                        },
                        "at": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                        "rot": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                        "scale": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                        "mirror_y": { "type": "boolean" },
                        "crease_deg": { "type": ["number", "null"] },
                        "subdiv_levels": { "type": "integer", "minimum": 0, "maximum": 2 },
                        "smooth_passes": { "type": "integer", "minimum": 0, "maximum": 8 },
                        "attach_to": { "type": ["string", "null"] }
                    }
                }
            }
        }
    })
}
