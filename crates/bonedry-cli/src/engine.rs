use crate::engine_2d::{eval_call_2d, finalize_clip_builder_2d, is_2d_call};
use bonedry_bind::{
    bake_twist_bones, bind_geodesic_voxel, bind_rigid_assembly, build_chest_prop_3d,
    build_door_prop_3d, build_quadruped_rig_3d, build_rootcause_tree_rig, build_rope_3d,
    build_standard_biped_rig, build_weapon_prop_3d, recompute_rig_inertia, refine_skin, GvbConfig,
    PartInput, RefineConfig, RefineMethod,
    PartInput2D, TwistBakeSpec,
};
use bonedry_core::dsl::{parse_program, Arg, CallExpr, PipeExpr, Stmt, Value};
use bonedry_core::{
    Axis, Clip, Clip2D, DeformMode, DrawOrderEvent2D, EqualityConstraint, EqualityConstraint2D,
    EquippedProp3D, ExportArtifact, ExportContext, JointKind, Link, LinkId, LinkTrack, LintReport,
    PistonSpec, Quat, Rig2D, RigGraph, SceneDomain, SkinBinding, Socket3D, TendonSpec, Transform,
    TriMesh, TxStore, Vec3,
};
use bonedry_export::{
    import_bvh_str, import_glb_animated_bytes, import_glb_bytes, AddonRegistry, BvhImportOptions,
};
use bonedry_lint::{lint_rig_and_clip, lint_rig_and_clip_2d, LintConfig};
use bonedry_motion::{
    apply_secondary_chain, build_humanoid_balance_rig, extract_joint_state_from_clip,
    generate_actuate, generate_explode, generate_ik_track, generate_turntable, generate_walk_cycle,
    generate_wind_sway, rollout_balance_policy, rollout_rig_policy, smooth_clip_spring,
    transition_inertial_quintic, ActuateTarget, ActuateTarget2D, BalanceEpisodeTelemetry, EaseMode,
    ExplodeAxis, IkTrack2DSpec, IkTrackSpec, Keyframe2DSpec, PolicyMlp, RigEpisodeTelemetry,
    RigRlSpec, RigRolloutConfig, ShoveEvent, StrideWheelConfig, WindSwayConfig, BALANCE_ACT_DIM,
    BALANCE_OBS_DIM,
};
use bonedry_render::{render_balance_telemetry_sheet_png, render_rig_telemetry_sheet_png};
use bonedry_solve::{
    resolve_clip_collisions, simulate_cloth_3d, simulate_grooms_3d, ClothSim3DConfig,
    CollisionResolveConfig, SdlsConfig, XpbdConfig,
};
use serde::Serialize;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(crate) struct AssemblyPart {
    part: PartInput,
    collision_hulls: Vec<Arc<TriMesh>>,
    lod_meshes: Vec<(u8, Arc<TriMesh>)>,
}

impl AssemblyPart {
    fn simple(part: PartInput) -> Self {
        Self {
            part,
            collision_hulls: Vec::new(),
            lod_meshes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum RuntimeVal {
    Unit,
    Assembly(Vec<AssemblyPart>),
    Rig(RigGraph),
    ClipBuilder {
        rig: RigGraph,
        name: String,
        duration: f64,
        fps: f64,
        looped: bool,
        actuates: Vec<ActuateTarget>,
        clip: Option<Clip>,
        lint_cfg: LintConfig,
    },
    Assembly2D(Vec<PartInput2D>),
    Rig2D(Rig2D),
    ClipBuilder2D {
        rig: Rig2D,
        name: String,
        duration: f64,
        fps: f64,
        looped: bool,
        actuates: Vec<ActuateTarget2D>,
        ik_tracks: Vec<IkTrack2DSpec>,
        keyframes: Vec<Keyframe2DSpec>,
        draw_orders: Vec<DrawOrderEvent2D>,
        clip: Option<Clip2D>,
        lint_cfg: LintConfig,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalOutput {
    pub links: usize,
    pub joints: usize,
    pub loops: usize,
    pub total_mass_kg: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_frames: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_loop_residual_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exported: Vec<String>,
    /// 0-token-when-clean: omitted completely from JSON when clean!
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lint: Option<LintReport>,
    /// One entry per skinned mesh processed by `refine_skin()` (omitted when unused).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skin_refine: Vec<SkinRefineSummary>,
}

/// Compact `refine_skin()` outcome: whether the gate kept new weights, and why.
#[derive(Debug, Clone, Serialize)]
pub struct SkinRefineSummary {
    pub mesh: String,
    pub applied: bool,
    pub iterations: usize,
    pub fragility_reduction_pct: f64,
    pub arap_reduction_pct: f64,
    pub area_reduction_pct: f64,
    pub global_amplitude_ratio: f64,
    pub high_motion_amplitude_ratio: f64,
    /// `method="pis"`: the gated smoothing baseline's fragility reduction it had to beat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_fragility_reduction_pct: Option<f64>,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub enum LastTelemetry {
    Balance(BalanceEpisodeTelemetry, Vec<BalanceEpisodeTelemetry>),
    Rig(RigEpisodeTelemetry, Vec<RigEpisodeTelemetry>),
}

pub struct BoneDryEngine {
    pub store: TxStore,
    pub registry: AddonRegistry,
    pub last_lint: Option<LintReport>,
    pub last_telemetry: Option<LastTelemetry>,
    /// Virtual mounted input files (e.g. `forma` `.glb` bytes mounted by WASM host or tests).
    pub virtual_inputs: BTreeMap<String, Vec<u8>>,
    /// When true (WASM mode), exports are captured in `captured_outputs` instead of calling `std::fs::write`.
    pub memory_only: bool,
    /// When true alongside `strict`, lint warnings also fail evaluation with exit code 2.
    pub deny_warnings: bool,
    pub captured_outputs: Vec<ExportArtifact>,
    /// `refine_skin()` outcomes of the script being evaluated.
    skin_refine_log: RefCell<Vec<SkinRefineSummary>>,
}

impl Default for BoneDryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl BoneDryEngine {
    pub fn new() -> Self {
        #[allow(unused_mut)]
        let mut registry = AddonRegistry::with_core();
        #[cfg(feature = "robotics")]
        {
            registry.register_addon(&bonedry_robotics::RoboticsAddon);
        }
        #[cfg(feature = "puffer")]
        {
            registry.register_addon(&bonedry_puffer::PufferAddon);
        }
        #[cfg(feature = "usd")]
        {
            registry.register_addon(&bonedry_usd::UsdAddon);
        }
        #[cfg(feature = "ue")]
        {
            registry.register_addon(&bonedry_ue::UnrealAddon);
        }
        #[cfg(feature = "godot")]
        {
            registry.register_addon(&bonedry_godot::GodotAddon);
        }
        #[cfg(feature = "unity")]
        {
            registry.register_addon(&bonedry_unity::UnityAddon);
        }
        #[cfg(feature = "spine")]
        {
            registry.register_addon(&bonedry_spine::SpineAddon);
        }
        Self {
            store: TxStore::new(),
            registry,
            last_lint: None,
            last_telemetry: None,
            virtual_inputs: BTreeMap::new(),
            memory_only: cfg!(target_arch = "wasm32"),
            deny_warnings: false,
            captured_outputs: Vec::new(),
            skin_refine_log: RefCell::new(Vec::new()),
        }
    }

    pub fn new_in_memory() -> Self {
        let mut e = Self::new();
        e.memory_only = true;
        e
    }

    pub fn mount_file(&mut self, path: impl Into<String>, bytes: Vec<u8>) {
        self.virtual_inputs.insert(path.into(), bytes);
    }

    pub fn take_captured_outputs(&mut self) -> Vec<ExportArtifact> {
        std::mem::take(&mut self.captured_outputs)
    }

    pub(crate) fn read_input_bytes_pub(
        &self,
        raw_path: &str,
        base_dir: Option<&Path>,
    ) -> Result<Vec<u8>, String> {
        self.read_input_bytes(raw_path, base_dir)
    }

    fn read_input_bytes(&self, raw_path: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, String> {
        if let Some(bytes) = self.virtual_inputs.get(raw_path) {
            return Ok(bytes.clone());
        }
        if let Some(fname) = Path::new(raw_path).file_name().and_then(|s| s.to_str()) {
            if let Some(bytes) = self.virtual_inputs.get(fname) {
                return Ok(bytes.clone());
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let p = Path::new(raw_path);
            let full = match base_dir {
                Some(bd) if p.is_relative() => bd.join(p),
                _ => p.to_path_buf(),
            };
            fs::read(&full).map_err(|e| format!("failed to read '{}': {e}", full.display()))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = base_dir;
            Err(format!("file '{raw_path}' not mounted in WASM virtual filesystem"))
        }
    }

    pub(crate) fn write_artifact(&mut self, art: ExportArtifact) -> Result<String, String> {
        let disp = art.path.display().to_string();
        if self.memory_only {
            self.captured_outputs.push(art);
            return Ok(disp);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(parent) = art.path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            fs::write(&art.path, &art.bytes)
                .map_err(|e| format!("failed to write '{}': {e}", art.path.display()))?;
            Ok(disp)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.captured_outputs.push(art);
            Ok(disp)
        }
    }

    pub fn eval_script(
        &mut self,
        code: &str,
        strict: bool,
        extra_out: &[PathBuf],
        base_dir: Option<&Path>,
    ) -> Result<EvalOutput, String> {
        self.skin_refine_log.borrow_mut().clear();
        let prog = parse_program(code)?;
        self.store.push_undo();

        let result = self.eval_program_inner(&prog, strict, extra_out, base_dir);
        if result.is_err() {
            let _ = self.store.undo();
        }
        result
    }

    fn eval_program_inner(
        &mut self,
        prog: &bonedry_core::dsl::Program,
        strict: bool,
        extra_out: &[PathBuf],
        base_dir: Option<&Path>,
    ) -> Result<EvalOutput, String> {
        let mut env: HashMap<String, RuntimeVal> = HashMap::new();
        let mut exported_paths: Vec<String> = Vec::new();
        let mut pending_artifacts: Vec<ExportArtifact> = Vec::new();
        let mut lint_cfg = LintConfig::default();
        let mut units_scale = self.store.current.units_scale;
        let mut ppu_2d = self.store.current.ppu_2d;
        let mut last_tel: Option<LastTelemetry> = None;

        for stmt in &prog.stmts {
            match stmt {
                Stmt::Assign { name, expr } => {
                    let val = self.eval_pipe(
                        expr,
                        &env,
                        &mut units_scale,
                        &mut ppu_2d,
                        &mut lint_cfg,
                        &mut pending_artifacts,
                        &mut last_tel,
                        base_dir,
                    )?;
                    let val = self.finalize_val(val);
                    self.commit_val(name, &val, units_scale, ppu_2d);
                    env.insert(name.clone(), val);
                }
                Stmt::Expr(expr) => {
                    let val = self.eval_pipe(
                        expr,
                        &env,
                        &mut units_scale,
                        &mut ppu_2d,
                        &mut lint_cfg,
                        &mut pending_artifacts,
                        &mut last_tel,
                        base_dir,
                    )?;
                    let val = self.finalize_val(val);
                    self.commit_val("_last", &val, units_scale, ppu_2d);
                }
            }
        }
        if last_tel.is_some() {
            self.last_telemetry = last_tel;
        }

        for art in pending_artifacts {
            exported_paths.push(self.write_artifact(art)?);
        }

        // Run deterministic lint (core + addon rules) on active domain (3D or 2D)
        let lint_report = match self.store.current.active_domain {
            SceneDomain::D2 => {
                if let Some(ref rig2d) = self.store.current.rig_2d {
                    let active_clip = self
                        .store
                        .current
                        .active_clip_2d
                        .as_ref()
                        .and_then(|k| self.store.current.clips_2d.get(k))
                        .map(|c| c.as_ref());
                    let rep = lint_rig_and_clip_2d(
                        rig2d,
                        active_clip,
                        &lint_cfg,
                        self.registry.lint_rules(),
                    );
                    self.last_lint = Some(rep.clone());
                    Some(rep)
                } else {
                    None
                }
            }
            SceneDomain::D3 => {
                if let Some(ref rig) = self.store.current.rig {
                    let active_clip = self
                        .store
                        .current
                        .active_clip
                        .as_ref()
                        .and_then(|k| self.store.current.clips.get(k))
                        .map(|c| c.as_ref());
                    let rep = lint_rig_and_clip(
                        rig,
                        active_clip,
                        &lint_cfg,
                        self.registry.lint_rules(),
                    );
                    self.last_lint = Some(rep.clone());
                    Some(rep)
                } else {
                    None
                }
            }
        };

        if strict {
            if let Some(ref rep) = lint_report {
                if rep.has_errors() || (self.deny_warnings && !rep.is_clean()) {
                    return Err(format!("strict lint failed:\n{}", rep.format_compact()));
                }
            }
        }

        // Export any CLI/MCP `out=[...]` targets in the same turn
        if !extra_out.is_empty() {
            let paths = self.export_paths(extra_out, base_dir)?;
            exported_paths.extend(paths);
        }

        let lint_out = lint_report.filter(|r| !r.is_clean());

        if self.store.current.active_domain == SceneDomain::D2 {
            let (links, joints, loops, total_mass_kg) =
                if let Some(ref rig) = self.store.current.rig_2d {
                    let (_, loop_j) = rig.partition_spanning_tree();
                    let loop_cnt = loop_j.len()
                        + rig
                            .equalities
                            .iter()
                            .filter(|e| !matches!(e, EqualityConstraint2D::GearCouple { .. }))
                            .count();
                    (rig.links.len(), rig.joints.len(), loop_cnt, rig.total_mass())
                } else {
                    (0, 0, 0, 0.0)
                };
            let active_clip = self
                .store
                .current
                .active_clip_2d
                .as_ref()
                .and_then(|k| self.store.current.clips_2d.get(k));
            return Ok(EvalOutput {
                links,
                joints,
                loops,
                total_mass_kg,
                clip_name: active_clip.map(|c| c.name.clone()),
                clip_frames: active_clip.map(|c| c.num_frames()),
                max_loop_residual_m: active_clip.map(|c| c.max_loop_residual_m),
                exported: exported_paths,
                lint: lint_out,
                skin_refine: self.skin_refine_log.take(),
            });
        }

        let (links, joints, loops, total_mass_kg) = if let Some(ref rig) = self.store.current.rig {
            let (_, loop_j) = rig.partition_spanning_tree();
            let loop_cnt = loop_j.len()
                + rig
                    .equalities
                    .iter()
                    .filter(|e| !matches!(e, EqualityConstraint::GearCouple { .. }))
                    .count()
                + rig.pistons.len();
            (rig.links.len(), rig.joints.len(), loop_cnt, rig.total_mass())
        } else {
            (0, 0, 0, 0.0)
        };

        let active_clip = self
            .store
            .current
            .active_clip
            .as_ref()
            .and_then(|k| self.store.current.clips.get(k));

        Ok(EvalOutput {
            links,
            joints,
            loops,
            total_mass_kg,
            clip_name: active_clip.map(|c| c.name.clone()),
            clip_frames: active_clip.map(|c| c.num_frames()),
            max_loop_residual_m: active_clip.map(|c| c.max_loop_residual_m),
            exported: exported_paths,
            lint: lint_out,
            skin_refine: self.skin_refine_log.take(),
        })
    }


    pub(crate) fn finalize_val(&self, val: RuntimeVal) -> RuntimeVal {
        match val {
            RuntimeVal::ClipBuilder {
                rig,
                name,
                duration,
                fps,
                looped,
                actuates,
                clip,
                lint_cfg,
            } => {
                let mut final_clip = if let Some(c) = clip {
                    Some(c)
                } else if !actuates.is_empty() {
                    Some(generate_actuate(
                        &rig,
                        name.clone(),
                        duration,
                        fps,
                        looped,
                        &actuates,
                        XpbdConfig::default(),
                    ))
                } else {
                    None
                };
                if let Some(ref mut c) = final_clip {
                    if !rig.cloths.is_empty() && c.cloth_tracks.is_empty() {
                        simulate_cloth_3d(&rig, c, &ClothSim3DConfig::default());
                    }
                    if !rig.grooms.is_empty() && c.groom_tracks.is_empty() {
                        c.groom_tracks = simulate_grooms_3d(&rig, c, &ClothSim3DConfig::default());
                    }
                }
                RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    clip: final_clip,
                    lint_cfg,
                }
            }
            RuntimeVal::ClipBuilder2D { .. } => finalize_clip_builder_2d(val),
            other => other,
        }
    }

    fn commit_val(&mut self, var_name: &str, val: &RuntimeVal, units_scale: f64, ppu_2d: f64) {
        self.store.current.units_scale = units_scale;
        self.store.current.ppu_2d = ppu_2d;
        match val {
            RuntimeVal::Unit => {}
            RuntimeVal::Assembly(parts) => {
                self.store.current.active_domain = SceneDomain::D3;
                let mut map = BTreeMap::new();
                for ap in parts {
                    map.insert(ap.part.name.clone(), Arc::clone(&ap.part.mesh));
                }
                self.store.current.parts = Arc::new(map);
            }
            RuntimeVal::Rig(rig) => {
                self.store.current.active_domain = SceneDomain::D3;
                self.store.current.rig = Some(Arc::new(rig.clone()));
            }
            RuntimeVal::ClipBuilder { rig, clip, .. } => {
                self.store.current.active_domain = SceneDomain::D3;
                self.store.current.rig = Some(Arc::new(rig.clone()));
                if let Some(c) = clip {
                    let mut clips = (*self.store.current.clips).clone();
                    let key = if var_name == "_last" {
                        c.name.clone()
                    } else {
                        var_name.to_string()
                    };
                    clips.insert(key.clone(), Arc::new(c.clone()));
                    self.store.current.clips = Arc::new(clips);
                    self.store.current.active_clip = Some(key);
                }
            }
            RuntimeVal::Assembly2D(parts) => {
                self.store.current.active_domain = SceneDomain::D2;
                let mut map = BTreeMap::new();
                for p in parts {
                    if let Some(ref m) = p.mesh {
                        map.insert(p.name.clone(), Arc::clone(m));
                    }
                }
                self.store.current.parts_2d = Arc::new(map);
            }
            RuntimeVal::Rig2D(rig) => {
                self.store.current.active_domain = SceneDomain::D2;
                self.store.current.rig_2d = Some(Arc::new(rig.clone()));
            }
            RuntimeVal::ClipBuilder2D { rig, clip, .. } => {
                self.store.current.active_domain = SceneDomain::D2;
                self.store.current.rig_2d = Some(Arc::new(rig.clone()));
                if let Some(c) = clip {
                    let mut clips = (*self.store.current.clips_2d).clone();
                    let key = if var_name == "_last" {
                        c.name.clone()
                    } else {
                        var_name.to_string()
                    };
                    clips.insert(key.clone(), Arc::new(c.clone()));
                    self.store.current.clips_2d = Arc::new(clips);
                    self.store.current.active_clip_2d = Some(key);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_pipe(
        &self,
        pipe: &PipeExpr,
        env: &HashMap<String, RuntimeVal>,
        units_scale: &mut f64,
        ppu_2d: &mut f64,
        lint_cfg: &mut LintConfig,
        pending_artifacts: &mut Vec<ExportArtifact>,
        last_tel: &mut Option<LastTelemetry>,
        base_dir: Option<&Path>,
    ) -> Result<RuntimeVal, String> {
        let mut cur = RuntimeVal::Unit;
        for (idx, stage) in pipe.stages.iter().enumerate() {
            if idx == 0 && stage.is_bare_ident {
                cur = env
                    .get(&stage.name)
                    .cloned()
                    .ok_or_else(|| format!("undefined variable '{}'", stage.name))?;
                continue;
            }
            cur = self.eval_call(
                stage,
                cur,
                env,
                units_scale,
                ppu_2d,
                lint_cfg,
                pending_artifacts,
                last_tel,
                base_dir,
            )?;
        }
        Ok(cur)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_call(
        &self,
        call: &CallExpr,
        input: RuntimeVal,
        env: &HashMap<String, RuntimeVal>,
        units_scale: &mut f64,
        ppu_2d: &mut f64,
        lint_cfg: &mut LintConfig,
        pending_artifacts: &mut Vec<ExportArtifact>,
        last_tel: &mut Option<LastTelemetry>,
        base_dir: Option<&Path>,
    ) -> Result<RuntimeVal, String> {
        // Route polymorphic 2D pipeline calls cleanly into `engine_2d`
        if call.name != "units" && is_2d_call(call, &input, env) {
            return eval_call_2d(
                self,
                call,
                input,
                env,
                *units_scale,
                *ppu_2d,
                lint_cfg,
                pending_artifacts,
                base_dir,
            );
        }
        // Auto-detect `load("*.svg")` into 2D vector assembly
        if call.name == "load" {
            if let Some(raw_p) = get_pos_or_kw(&call.args, 0, "path").and_then(|v| v.as_str().ok()) {
                if raw_p.to_ascii_lowercase().ends_with(".svg") {
                    let mut svg_call = call.clone();
                    svg_call.name = "load_svg".into();
                    return eval_call_2d(
                        self,
                        &svg_call,
                        input,
                        env,
                        *units_scale,
                        *ppu_2d,
                        lint_cfg,
                        pending_artifacts,
                        base_dir,
                    );
                }
            }
        }
        let sc = *units_scale;
        match call.name.as_str() {
            "units" => {
                let u = get_pos_or_kw(&call.args, 0, "unit")
                    .ok_or("units() expects \"m\", \"mm\", \"cm\", or \"px\"")?
                    .as_str()?;
                if u == "px" {
                    let ppu = get_kw(&call.args, "ppu")
                        .map(|v| v.as_f64())
                        .transpose()?
                        .unwrap_or(100.0)
                        .max(1.0);
                    *ppu_2d = ppu;
                    *units_scale = 1.0 / ppu;
                } else {
                    *units_scale = match u {
                        "m" => 1.0,
                        "mm" => 1e-3,
                        "cm" => 1e-2,
                        other => return Err(format!("unsupported unit '{other}'")),
                    };
                }
                Ok(RuntimeVal::Unit)
            }
            "assembly" => Ok(RuntimeVal::Assembly(Vec::new())),
            "load" => {
                let raw_path = match get_pos_or_kw(&call.args, 0, "path") {
                    Some(v) => v.as_str()?,
                    None => "-",
                };
                let bytes = self.read_input_bytes(raw_path, base_dir)?;
                let imported = import_glb_bytes(&bytes)?;
                let parts = imported
                    .into_iter()
                    .map(|ip| AssemblyPart {
                        part: PartInput {
                            name: ip.name,
                            mesh: Arc::new(ip.mesh),
                            rest_world: ip.rest_world,
                            tags: Vec::new(),
                        },
                        collision_hulls: ip.collision_hulls.into_iter().map(Arc::new).collect(),
                        lod_meshes: ip
                            .lod_meshes
                            .into_iter()
                            .map(|(lvl, m)| (lvl, Arc::new(m)))
                            .collect(),
                    })
                    .collect();
                Ok(RuntimeVal::Assembly(parts))
            }
            "part_box" => {
                let mut parts = match input {
                    RuntimeVal::Assembly(p) => p,
                    RuntimeVal::Unit => Vec::new(),
                    _ => return Err("part_box() requires an assembly input".into()),
                };
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("part_box() requires name")?
                    .as_str()?
                    .to_string();
                let size = get_kw(&call.args, "size")
                    .ok_or("part_box() requires size=(sx,sy,sz)")?
                    .as_vec3()?
                    * sc;
                let at = get_kw(&call.args, "at")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let rot_deg = get_kw(&call.args, "rot")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let mut mesh = TriMesh::make_box(name.clone(), size.x, size.y, size.z);
                if let Some(c) = get_kw(&call.args, "color").map(|v| v.as_vec3()).transpose()? {
                    mesh = mesh.with_color(c.x as f32, c.y as f32, c.z as f32);
                }
                let tf = Transform::from_pos_rot(
                    at,
                    Quat::from_euler_xyz(
                        rot_deg.x.to_radians(),
                        rot_deg.y.to_radians(),
                        rot_deg.z.to_radians(),
                    ),
                );
                parts.push(AssemblyPart::simple(PartInput { name, mesh: Arc::new(mesh), rest_world: tf, tags: Vec::new() }));
                Ok(RuntimeVal::Assembly(parts))
            }
            "part_cyl" => {
                let mut parts = match input {
                    RuntimeVal::Assembly(p) => p,
                    RuntimeVal::Unit => Vec::new(),
                    _ => return Err("part_cyl() requires an assembly input".into()),
                };
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("part_cyl() requires name")?
                    .as_str()?
                    .to_string();
                let r = get_kw(&call.args, "r").ok_or("part_cyl() requires r")?.as_f64()? * sc;
                let h = get_kw(&call.args, "h").ok_or("part_cyl() requires h")?.as_f64()? * sc;
                let segs = get_kw(&call.args, "segs")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(24.0) as usize;
                let axis = parse_axis(get_kw(&call.args, "axis"))?;
                let at = get_kw(&call.args, "at")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let rot_deg = get_kw(&call.args, "rot")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let mut mesh = TriMesh::make_cylinder(name.clone(), r, h, segs, axis);
                if let Some(c) = get_kw(&call.args, "color").map(|v| v.as_vec3()).transpose()? {
                    mesh = mesh.with_color(c.x as f32, c.y as f32, c.z as f32);
                }
                let tf = Transform::from_pos_rot(
                    at,
                    Quat::from_euler_xyz(
                        rot_deg.x.to_radians(),
                        rot_deg.y.to_radians(),
                        rot_deg.z.to_radians(),
                    ),
                );
                parts.push(AssemblyPart::simple(PartInput { name, mesh: Arc::new(mesh), rest_world: tf, tags: Vec::new() }));
                Ok(RuntimeVal::Assembly(parts))
            }
            "part_gear" => {
                let mut parts = match input {
                    RuntimeVal::Assembly(p) => p,
                    RuntimeVal::Unit => Vec::new(),
                    _ => return Err("part_gear() requires an assembly input".into()),
                };
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("part_gear() requires name")?
                    .as_str()?
                    .to_string();
                let teeth = get_kw(&call.args, "teeth")
                    .ok_or("part_gear() requires teeth")?
                    .as_f64()? as usize;
                let module = get_kw(&call.args, "module")
                    .ok_or("part_gear() requires module")?
                    .as_f64()?
                    * sc;
                let thickness = get_kw(&call.args, "thickness")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.02)
                    * sc;
                let at = get_kw(&call.args, "at")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let rot_deg = get_kw(&call.args, "rot")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let mut mesh = TriMesh::make_gear(name.clone(), teeth, module, thickness);
                if let Some(c) = get_kw(&call.args, "color").map(|v| v.as_vec3()).transpose()? {
                    mesh = mesh.with_color(c.x as f32, c.y as f32, c.z as f32);
                }
                let tf = Transform::from_pos_rot(
                    at,
                    Quat::from_euler_xyz(
                        rot_deg.x.to_radians(),
                        rot_deg.y.to_radians(),
                        rot_deg.z.to_radians(),
                    ),
                );
                parts.push(AssemblyPart::simple(PartInput { name, mesh: Arc::new(mesh), rest_world: tf, tags: Vec::new() }));
                Ok(RuntimeVal::Assembly(parts))
            }
            "part_capsule" => {
                let mut parts = match input {
                    RuntimeVal::Assembly(p) => p,
                    RuntimeVal::Unit => Vec::new(),
                    _ => return Err("part_capsule() requires an assembly input".into()),
                };
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("part_capsule() requires name")?
                    .as_str()?
                    .to_string();
                let r = get_kw(&call.args, "r").ok_or("part_capsule() requires r")?.as_f64()? * sc;
                let len = get_kw(&call.args, "len")
                    .or_else(|| get_kw(&call.args, "h"))
                    .ok_or("part_capsule() requires len")?
                    .as_f64()?
                    * sc;
                let segs = get_kw(&call.args, "segs")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(16.0) as usize;
                let axis = parse_axis(get_kw(&call.args, "axis"))?;
                let at = get_kw(&call.args, "at")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let mut mesh = TriMesh::make_capsule(name.clone(), r, len, segs, 4, axis);
                if let Some(c) = get_kw(&call.args, "color").map(|v| v.as_vec3()).transpose()? {
                    mesh = mesh.with_color(c.x as f32, c.y as f32, c.z as f32);
                }
                parts.push(AssemblyPart::simple(PartInput {
                    name,
                    mesh: Arc::new(mesh),
                    rest_world: Transform::from_pos(at),
                    tags: Vec::new(),
                }));
                Ok(RuntimeVal::Assembly(parts))
            }
            "part_biped" => {
                let mut parts = match input {
                    RuntimeVal::Assembly(p) => p,
                    RuntimeVal::Unit => Vec::new(),
                    _ => return Err("part_biped() requires an assembly input".into()),
                };
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("biped_body")
                    .to_string();
                let mesh = TriMesh::make_biped_proxy(name.clone());
                parts.push(AssemblyPart::simple(PartInput {
                    name,
                    mesh: Arc::new(mesh),
                    rest_world: Transform::IDENTITY,
                    tags: Vec::new(),
                }));
                Ok(RuntimeVal::Assembly(parts))
            }
            "skeleton" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("skeleton");
                Ok(RuntimeVal::Rig(RigGraph::new(name)))
            }
            "bone" => {
                let mut rig = expect_rig(input, "bone()")?;
                let bname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("bone() requires name")?
                    .as_str()?
                    .to_string();
                let parent = match get_kw(&call.args, "parent").map(|v| v.as_str()).transpose()? {
                    Some(pn) => Some(
                        rig.link_id(pn)
                            .ok_or_else(|| format!("bone '{bname}': unknown parent '{pn}'"))?,
                    ),
                    None => None,
                };
                let head = get_kw(&call.args, "head")
                    .ok_or("bone() requires head=(x,y,z)")?
                    .as_vec3()?
                    * sc;
                let tail = get_kw(&call.args, "tail")
                    .ok_or("bone() requires tail=(x,y,z)")?
                    .as_vec3()?
                    * sc;
                let tag = get_kw(&call.args, "tag")
                    .map(|v| v.as_str().map(|s| s.to_string()))
                    .transpose()?;
                rig.add_bone_world(bname, parent, head, tail, tag);
                Ok(RuntimeVal::Rig(rig))
            }
            "humanoid_balance_rig" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("balance_walker");
                Ok(RuntimeVal::Rig(build_humanoid_balance_rig(name)))
            }
            "rope_3d" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("rope");
                let from = get_kw(&call.args, "from")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::new(-1.0, 0.0, 2.0))
                    * sc;
                let to = get_kw(&call.args, "to")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::new(1.0, 0.0, 2.0))
                    * sc;
                let segments = get_kw(&call.args, "segments")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(8.0) as usize;
                let radius = get_kw(&call.args, "radius")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.028)
                    * sc;
                let pin_end = get_kw(&call.args, "pin_end")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(false);
                Ok(RuntimeVal::Rig(build_rope_3d(name, from, to, segments, radius, pin_end)?))
            }
            "prop_chest" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("chest");
                Ok(RuntimeVal::Rig(build_chest_prop_3d(name)?))
            }
            "prop_door" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("door");
                Ok(RuntimeVal::Rig(build_door_prop_3d(name)?))
            }
            "quadruped_rig" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("quadruped");
                Ok(RuntimeVal::Rig(build_quadruped_rig_3d(name)?))
            }
            "load_anim" => {
                let path_s = get_pos_or_kw(&call.args, 0, "path")
                    .ok_or("load_anim() requires path=\"file.glb\"")?
                    .as_str()?;
                let clip_idx = get_kw(&call.args, "clip")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.0) as usize;
                let bytes = self.read_input_bytes(path_s, base_dir)?;
                let (rig, mut clips) = import_glb_animated_bytes(&bytes)?;
                if clips.is_empty() {
                    return Ok(RuntimeVal::Rig(rig));
                }
                let chosen = if clip_idx < clips.len() {
                    clips.remove(clip_idx)
                } else {
                    clips.remove(0)
                };
                let cname = chosen.name.clone();
                let dur = chosen.duration;
                let fps = chosen.fps;
                let looped = chosen.looped;
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name: cname,
                    duration: dur,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(chosen),
                    lint_cfg: LintConfig::default(),
                })
            }
            "load_bvh" => {
                let path_s = get_pos_or_kw(&call.args, 0, "path")
                    .ok_or("load_bvh() requires path=\"file.bvh\"")?
                    .as_str()?;
                let scale = get_kw(&call.args, "scale")
                    .map(|v| v.as_f64())
                    .transpose()?;
                let up_s = get_kw(&call.args, "up")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("y");
                let up_axis = up_s.chars().next().unwrap_or('y');
                let normalize_names = get_kw(&call.args, "normalize_names")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let cname = get_kw(&call.args, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| {
                        Path::new(path_s)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("bvh_mocap")
                            .to_string()
                    });
                let bytes = self.read_input_bytes(path_s, base_dir)?;
                let text = std::str::from_utf8(&bytes)
                    .map_err(|e| format!("BVH file '{path_s}' is not valid UTF-8: {e}"))?;
                let (rig, clip) = import_bvh_str(
                    text,
                    &cname,
                    BvhImportOptions {
                        scale,
                        up_axis,
                        normalize_names,
                    },
                )?;
                let dur = clip.duration;
                let fps = clip.fps;
                let looped = clip.looped;
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name: cname,
                    duration: dur,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(clip),
                    lint_cfg: LintConfig::default(),
                })
            }
            "scale_rig" => {
                let mut rig = expect_rig(input, "scale_rig()")?;
                let factor = get_pos_or_kw(&call.args, 0, "factor")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.0)
                    .clamp(0.15, 5.0);
                for l in &mut rig.links {
                    l.rest_world.pos = l.rest_world.pos * factor;
                    if let Some(ref mut bt) = l.bone_tail_local {
                        *bt = *bt * factor;
                    }
                    if let Some(ref m) = l.mesh {
                        let mut nm = (**m).clone();
                        for p in &mut nm.positions {
                            *p = *p * factor;
                        }
                        l.mesh = Some(Arc::new(nm));
                    }
                }
                for sm in &mut rig.skinned_meshes {
                    sm.rest_world.pos = sm.rest_world.pos * factor;
                    let mut nm = (*sm.mesh).clone();
                    for p in &mut nm.positions {
                        *p = *p * factor;
                    }
                    sm.mesh = Arc::new(nm);
                    for ib in &mut sm.inverse_bind_transforms {
                        ib.pos = ib.pos * factor;
                    }
                    if let Some(ref mut cors) = sm.cor_centers {
                        for c in cors {
                            *c = *c * factor;
                        }
                    }
                }
                for s in &mut rig.sockets {
                    s.local_offset = s.local_offset * factor;
                }
                Ok(RuntimeVal::Rig(rig))
            }
            "equip" => {
                let mut rig = expect_rig(input, "equip()")?;
                let preset = get_pos_or_kw(&call.args, 0, "preset")
                    .ok_or("equip() requires preset (sword, greatsword, axe, staff, shield, rifle)")?
                    .as_str()?;
                let sock_name = get_kw(&call.args, "socket")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("weapon_R")
                    .to_string();
                let prop_name = get_kw(&call.args, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or(preset)
                    .to_string();
                let scale = get_kw(&call.args, "scale")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.0);
                let col_rgb = get_kw(&call.args, "color")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .map(|c| [c.x as f32, c.y as f32, c.z as f32]);
                let extra_off = get_kw(&call.args, "offset")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let extra_rot = get_kw(&call.args, "rot")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .map(|r| Quat::from_euler_xyz(r.x.to_radians(), r.y.to_radians(), r.z.to_radians()))
                    .unwrap_or(Quat::IDENTITY);

                let (parent, base_off, base_rot) = if let Some(s) =
                    rig.sockets.iter().find(|s| s.name == sock_name)
                {
                    (s.parent, s.local_offset, s.local_rot)
                } else {
                    let parent_id = rig
                        .link_id("forearm_R")
                        .or_else(|| rig.link_id("hand_R"))
                        .unwrap_or(rig.root);
                    let tail = rig.links[parent_id.0]
                        .bone_tail_local
                        .unwrap_or(Vec3::new(0.0, 0.0, 0.24));
                    rig.sockets.push(Socket3D {
                        name: sock_name.clone(),
                        parent: parent_id,
                        local_offset: tail,
                        local_rot: Quat::IDENTITY,
                        scale: Vec3::ONE,
                    });
                    (parent_id, tail, Quat::IDENTITY)
                };

                // Check custom assembly/loaded .glb part first, then fall back to procedural weapon presets
                let custom_mesh: Option<Arc<TriMesh>> = env
                    .values()
                    .find_map(|v| match v {
                        RuntimeVal::Assembly(parts) => parts
                            .iter()
                            .find(|ap| ap.part.name == preset)
                            .map(|ap| Arc::clone(&ap.part.mesh)),
                        _ => None,
                    })
                    .or_else(|| self.store.current.parts.get(preset).cloned());

                let (mesh, base_local, tip_local, offhand_grip_local) = if let Some(cm) = custom_mesh {
                    let mut m = (*cm).clone();
                    if (scale - 1.0).abs() > 1e-4 {
                        for p in &mut m.positions {
                            *p = *p * scale;
                        }
                    }
                    if let Some(c) = col_rgb {
                        m.material.base_color = [c[0], c[1], c[2], 1.0];
                    }
                    let bb = m.aabb();
                    let sz = bb.max - bb.min;
                    let (b, t) = if sz.z >= sz.x && sz.z >= sz.y {
                        (Vec3::new(0.0, 0.0, bb.min.z), Vec3::new(0.0, 0.0, bb.max.z))
                    } else if sz.x >= sz.y {
                        (Vec3::new(bb.min.x, 0.0, 0.0), Vec3::new(bb.max.x, 0.0, 0.0))
                    } else {
                        (Vec3::new(0.0, bb.min.y, 0.0), Vec3::new(0.0, bb.max.y, 0.0))
                    };
                    (Arc::new(m), b, t, None)
                } else {
                    build_weapon_prop_3d(preset, &prop_name, scale, col_rgb)?
                };
                rig.equipped_props.retain(|p| p.name != prop_name);
                rig.equipped_props.push(EquippedProp3D {
                    name: prop_name,
                    socket_name: sock_name,
                    parent,
                    local_offset: base_off + extra_off,
                    local_rot: base_rot.mul(extra_rot).normalize(),
                    mesh,
                    base_local,
                    tip_local,
                    offhand_grip_local,
                });
                Ok(RuntimeVal::Rig(rig))
            }
            "socket" => {
                let mut rig = expect_rig(input, "socket()")?;
                let sname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("socket() requires name")?
                    .as_str()?
                    .to_string();
                let parent_name = get_kw(&call.args, "parent")
                    .or_else(|| get_kw(&call.args, "bone"))
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or(&rig.links[rig.root.0].name)
                    .to_string();
                let parent = rig
                    .link_id(&parent_name)
                    .ok_or_else(|| format!("socket '{sname}': unknown parent '{parent_name}'"))?;
                let local_offset = get_kw(&call.args, "at")
                    .or_else(|| get_kw(&call.args, "offset"))
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let local_rot = get_kw(&call.args, "rot")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .map(|r| {
                        Quat::from_euler_xyz(
                            r.x.to_radians(),
                            r.y.to_radians(),
                            r.z.to_radians(),
                        )
                    })
                    .unwrap_or(Quat::IDENTITY);
                let scale = get_kw(&call.args, "scale")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ONE);
                rig.sockets.retain(|s| s.name != sname);
                rig.sockets.push(Socket3D {
                    name: sname,
                    parent,
                    local_offset,
                    local_rot,
                    scale,
                });
                Ok(RuntimeVal::Rig(rig))
            }
            "biped_rig" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("biped");
                let res = get_kw(&call.args, "res")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(36.0) as usize;
                let stiffness = get_kw(&call.args, "stiffness")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.5);
                let compute_cor = get_kw(&call.args, "cor")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let mode = parse_deform_mode(get_kw(&call.args, "mode"))?;
                let cfg = GvbConfig {
                    resolution: res,
                    stiffness,
                    compute_cor,
                    deform_mode: mode,
                };
                let rig = build_standard_biped_rig(name, &cfg)?;
                Ok(RuntimeVal::Rig(rig))
            }
            "tree_rig" => {
                let name = get_pos_or_kw(&call.args, 0, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("rootcause_tree");
                let res = get_kw(&call.args, "res")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(36.0) as usize;
                let stiffness = get_kw(&call.args, "stiffness")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.5);
                let compute_cor = get_kw(&call.args, "cor")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let mode = parse_deform_mode(get_kw(&call.args, "mode"))?;
                let cfg = GvbConfig {
                    resolution: res,
                    stiffness,
                    compute_cor,
                    deform_mode: mode,
                };
                let rig = build_rootcause_tree_rig(name, &cfg)?;
                Ok(RuntimeVal::Rig(rig))
            }
            "bind_skin" => {
                let mut rig = expect_rig(input, "bind_skin()")?;
                let asm_var = get_kw(&call.args, "mesh")
                    .or_else(|| get_pos_or_kw(&call.args, 0, "mesh"))
                    .ok_or("bind_skin() requires mesh=<assembly_var>")?
                    .as_str()?;
                let parts = match env.get(asm_var) {
                    Some(RuntimeVal::Assembly(p)) => p,
                    _ => return Err(format!("bind_skin(): '{}' is not an assembly", asm_var)),
                };
                let res = get_kw(&call.args, "res")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(48.0) as usize;
                let stiffness = get_kw(&call.args, "stiffness")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.5);
                let compute_cor = get_kw(&call.args, "cor")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let mode = parse_deform_mode(get_kw(&call.args, "mode"))?;
                let cfg = GvbConfig {
                    resolution: res,
                    stiffness,
                    compute_cor,
                    deform_mode: mode,
                };
                let bones: Vec<LinkId> = rig.links.iter().map(|l| l.id).collect();
                for ap in parts {
                    let (sm, _) = bind_geodesic_voxel(
                        &rig,
                        Arc::clone(&ap.part.mesh),
                        ap.part.rest_world,
                        &bones,
                        &cfg,
                    )?;
                    rig.skinned_meshes.push(sm);
                }
                Ok(RuntimeVal::Rig(rig))
            }
            "refine_skin" => {
                let mut rig = expect_rig(input, "refine_skin()")?;
                let method = get_kw(&call.args, "method")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("smooth");
                let method = match method {
                    "smooth" => RefineMethod::Smooth,
                    "pis" => RefineMethod::Pis,
                    _ => {
                        return Err(format!(
                            "refine_skin(): unknown method '{method}' (supported: \"smooth\", \"pis\")"
                        ))
                    }
                };
                let gate = get_kw(&call.args, "gate")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let iters = get_kw(&call.args, "iters")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(32.0);
                if !(1.0..=4096.0).contains(&iters) {
                    return Err(format!("refine_skin(): iters={iters} must be in 1..=4096"));
                }
                if rig.skinned_meshes.is_empty() {
                    return Err("refine_skin() requires a skinned rig (run bind_skin() first)".into());
                }
                let cfg = RefineConfig {
                    method,
                    gate,
                    max_iterations: iters as usize,
                    ..RefineConfig::default()
                };
                for i in 0..rig.skinned_meshes.len() {
                    let (sm, rep) = refine_skin(&rig, &rig.skinned_meshes[i], &cfg);
                    rig.skinned_meshes[i] = sm;
                    self.skin_refine_log.borrow_mut().push(SkinRefineSummary {
                        mesh: rep.mesh,
                        applied: rep.applied,
                        iterations: rep.iterations,
                        fragility_reduction_pct: rep.fragility_reduction_pct,
                        arap_reduction_pct: rep.arap_reduction_pct,
                        area_reduction_pct: rep.area_reduction_pct,
                        global_amplitude_ratio: rep.motion.global_amplitude_ratio,
                        high_motion_amplitude_ratio: rep.motion.high_motion_amplitude_ratio,
                        baseline_fragility_reduction_pct: rep.baseline_fragility_reduction_pct,
                        reason: rep.reason,
                    });
                }
                Ok(RuntimeVal::Rig(rig))
            }
            "bake_twist_bones" => {
                let mut rig = expect_rig(input, "bake_twist_bones()")?;
                let limb_name = get_kw(&call.args, "limb")
                    .or_else(|| get_pos_or_kw(&call.args, 0, "limb"))
                    .ok_or("bake_twist_bones() requires limb name")?
                    .as_str()?;
                let limb_link = rig
                    .link_id(limb_name)
                    .ok_or_else(|| format!("unknown limb '{limb_name}'"))?;
                let count = get_kw(&call.args, "count")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(2.0) as usize;
                bake_twist_bones(&mut rig, None, &TwistBakeSpec { limb_link, count })?;
                Ok(RuntimeVal::Rig(rig))
            }
            "rig_from_parts" => {
                let aparts = match input {
                    RuntimeVal::Assembly(p) => p,
                    _ => return Err("rig_from_parts() expects an assembly input".into()),
                };
                let root = get_kw(&call.args, "root").map(|v| v.as_str()).transpose()?;
                let rname = get_kw(&call.args, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("bonedry_rig");
                let density = get_kw(&call.args, "density")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(2700.0);
                let raw_parts: Vec<PartInput> = aparts.iter().map(|a| a.part.clone()).collect();
                let mut rig = bind_rigid_assembly(rname, &raw_parts, root, density)?;
                for (i, ap) in aparts.into_iter().enumerate() {
                    if let Some(link) = rig.links.get_mut(i) {
                        link.collision_hulls = ap.collision_hulls;
                        link.lod_meshes = ap.lod_meshes;
                    }
                }
                Ok(RuntimeVal::Rig(rig))
            }
            "joint" => {
                let mut rig = expect_rig(input, "joint()")?;
                let jname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("joint() requires name")?
                    .as_str()?
                    .to_string();
                let p_name = get_kw(&call.args, "parent")
                    .ok_or("joint() requires parent")?
                    .as_str()?;
                let c_name = get_kw(&call.args, "child")
                    .ok_or("joint() requires child")?
                    .as_str()?;
                let pid = rig
                    .link_id(p_name)
                    .ok_or_else(|| format!("joint '{jname}': unknown parent '{p_name}'"))?;
                let cid = rig
                    .link_id(c_name)
                    .ok_or_else(|| format!("joint '{jname}': unknown child '{c_name}'"))?;
                let jtype = get_kw(&call.args, "type")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("hinge");
                let anchor = get_kw(&call.args, "anchor")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .map(|v| v * sc)
                    .unwrap_or(rig.links[cid.0].rest_world.pos);
                let axis = get_kw(&call.args, "axis")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::Y);
                let damping = get_kw(&call.args, "damping")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.2);

                let kind = match jtype {
                    "fixed" => JointKind::Fixed,
                    "hinge" => {
                        let range = get_kw(&call.args, "range")
                            .map(|v| v.as_pair_f64())
                            .transpose()?
                            .map(|(lo, hi)| (lo.to_radians(), hi.to_radians()));
                        JointKind::Hinge { axis, range }
                    }
                    "slider" => {
                        let range = get_kw(&call.args, "range")
                            .map(|v| v.as_pair_f64())
                            .transpose()?
                            .map(|(lo, hi)| (lo * sc, hi * sc));
                        JointKind::Slider { axis, range }
                    }
                    "ball" => {
                        let swing_limit = get_kw(&call.args, "swing")
                            .map(|v| v.as_f64())
                            .transpose()?
                            .map(|d| d.to_radians());
                        let twist_limit = get_kw(&call.args, "twist")
                            .map(|v| v.as_pair_f64())
                            .transpose()?
                            .map(|(lo, hi)| (lo.to_radians(), hi.to_radians()));
                        JointKind::Ball { swing_limit, twist_limit }
                    }
                    other => return Err(format!("unknown joint type '{other}'")),
                };

                let is_fixed = matches!(kind, JointKind::Fixed);
                let jid = rig.add_joint_world(jname, pid, cid, kind, anchor, axis, damping);
                if is_fixed {
                    // A child rigidly fixed to a moving parent (e.g. an output arm hub mounted onto
                    // a rotating pinion shaft) inherits contact exclusion with the parent's own
                    // parent link (grandparent housing/shaft) so mating bearing surfaces don't
                    // false-trigger solid swept interpenetration.
                    if let Some(gp) = rig.joints.iter().find(|j| j.child == pid).map(|j| j.parent) {
                        rig.add_contact_exclude(gp, cid);
                    }
                }
                if let Some(mt) = get_kw(&call.args, "max_torque")
                    .map(|v| v.as_f64())
                    .transpose()?
                {
                    rig.joints[jid.0].max_torque = Some(mt);
                }
                if let Some(arm) = get_kw(&call.args, "armature")
                    .map(|v| v.as_f64())
                    .transpose()?
                {
                    rig.joints[jid.0].armature = arm;
                }
                Ok(RuntimeVal::Rig(rig))
            }
            "loop_connect" => {
                let mut rig = expect_rig(input, "loop_connect()")?;
                let cname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("loop_connect() requires name")?
                    .as_str()?
                    .to_string();
                let a_name = get_kw(&call.args, "a").ok_or("loop_connect() requires a")?.as_str()?;
                let b_name = get_kw(&call.args, "b").ok_or("loop_connect() requires b")?.as_str()?;
                let la = rig.link_id(a_name).ok_or_else(|| format!("unknown link '{a_name}'"))?;
                let lb = rig.link_id(b_name).ok_or_else(|| format!("unknown link '{b_name}'"))?;
                let (anchor_a, anchor_b) = if let Some(at_val) = get_kw(&call.args, "at") {
                    let world_pin = at_val.as_vec3()? * sc;
                    let aa = rig.links[la.0].rest_world.inverse_rigid().transform_point(world_pin);
                    let ab = rig.links[lb.0].rest_world.inverse_rigid().transform_point(world_pin);
                    (aa, ab)
                } else {
                    let aa = get_kw(&call.args, "anchor_a")
                        .map(|v| v.as_vec3())
                        .transpose()?
                        .unwrap_or(Vec3::ZERO)
                        * sc;
                    let ab = get_kw(&call.args, "anchor_b")
                        .map(|v| v.as_vec3())
                        .transpose()?
                        .unwrap_or(Vec3::ZERO)
                        * sc;
                    (aa, ab)
                };
                let compliance = get_kw(&call.args, "compliance")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.0);
                rig.equalities.push(EqualityConstraint::Connect {
                    name: cname,
                    link_a: la,
                    anchor_a,
                    link_b: lb,
                    anchor_b,
                    compliance,
                });
                rig.add_contact_exclude(la, lb);
                Ok(RuntimeVal::Rig(rig))
            }
            "gear_couple" => {
                let mut rig = expect_rig(input, "gear_couple()")?;
                let gname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("gear_couple() requires name")?
                    .as_str()?
                    .to_string();
                let m_name = get_kw(&call.args, "master")
                    .ok_or("gear_couple() requires master")?
                    .as_str()?;
                let s_name = get_kw(&call.args, "slave")
                    .ok_or("gear_couple() requires slave")?
                    .as_str()?;
                let mj = rig
                    .joint_id(m_name)
                    .ok_or_else(|| format!("unknown master joint '{m_name}'"))?;
                let sj = rig
                    .joint_id(s_name)
                    .ok_or_else(|| format!("unknown slave joint '{s_name}'"))?;
                let ratio = get_kw(&call.args, "ratio")
                    .ok_or("gear_couple() requires ratio")?
                    .as_f64()?;
                let phase = get_kw(&call.args, "phase")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.0)
                    .to_radians();
                rig.equalities.push(EqualityConstraint::GearCouple {
                    name: gname,
                    master_joint: mj,
                    slave_joint: sj,
                    ratio,
                    phase_offset: phase,
                    compliance: 0.0,
                });
                // Meshing gears intentionally touch at their pitch circles; exclude from solid CCD.
                let m_child = rig.joints[mj.0].child;
                let s_child = rig.joints[sj.0].child;
                rig.add_contact_exclude(m_child, s_child);
                Ok(RuntimeVal::Rig(rig))
            }
            "piston" => {
                let mut rig = expect_rig(input, "piston()")?;
                let pname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("piston() requires name")?
                    .as_str()?
                    .to_string();
                let b_name = get_kw(&call.args, "base").ok_or("piston() requires base")?.as_str()?;
                let t_name = get_kw(&call.args, "target")
                    .ok_or("piston() requires target")?
                    .as_str()?;
                let base_link = rig.link_id(b_name).ok_or_else(|| format!("unknown link '{b_name}'"))?;
                let target_link = rig.link_id(t_name).ok_or_else(|| format!("unknown link '{t_name}'"))?;
                let base_anchor = get_kw(&call.args, "base_anchor")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let target_anchor = get_kw(&call.args, "target_anchor")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let (s_lo, s_hi) = get_kw(&call.args, "stroke")
                    .map(|v| v.as_pair_f64())
                    .transpose()?
                    .unwrap_or((0.05, 0.50));
                let stroke_range = (s_lo * sc, s_hi * sc);

                // Create telescoping visual cylinder & rod sub-links automatically
                let p_base = rig.links[base_link.0].rest_world.transform_point(base_anchor);
                let p_target = rig.links[target_link.0].rest_world.transform_point(target_anchor);
                let dir = p_target - p_base;
                let len = dir.length().max(0.05);
                let axis = (dir / len).normalize_or_zero();
                let rot = Quat::from_rotation_arc(Vec3::Z, axis);

                // Size telescoping cylinder barrel & rod so both ends remain locked to their
                // clevis pins while staying coaxially engaged across the full stroke range.
                let part_len = (0.72 * len)
                    .max(0.56 * stroke_range.1)
                    .min(stroke_range.0.max(0.72 * len));
                let cyl_id = LinkId(rig.links.len());
                let cyl_mesh = TriMesh::make_cylinder(
                    format!("{pname}_cyl"),
                    0.016,
                    part_len,
                    20,
                    Axis::Z,
                )
                .with_color(0.22, 0.56, 0.82);
                let cyl_in = bonedry_bind::compute_polyhedral_inertia(&cyl_mesh, 7850.0);
                rig.links.push(Link {
                    id: cyl_id,
                    name: format!("{pname}_cyl"),
                    mesh: Some(Arc::new(cyl_mesh)),
                    collision_hulls: Vec::new(),
                    lod_meshes: Vec::new(),
                    rest_world: Transform::from_pos_rot(p_base + axis * (0.5 * part_len), rot),
                    bone_tail_local: None,
                    inertial: cyl_in,
                    is_static: false,
                    tags: vec!["piston_cylinder".into()],
                    skin: SkinBinding::Rigid { link_id: cyl_id },
                });

                let rod_id = LinkId(rig.links.len());
                let rod_mesh = TriMesh::make_cylinder(
                    format!("{pname}_rod"),
                    0.0095,
                    part_len,
                    20,
                    Axis::Z,
                )
                .with_color(0.86, 0.89, 0.93);
                let rod_in = bonedry_bind::compute_polyhedral_inertia(&rod_mesh, 7850.0);
                rig.links.push(Link {
                    id: rod_id,
                    name: format!("{pname}_rod"),
                    mesh: Some(Arc::new(rod_mesh)),
                    collision_hulls: Vec::new(),
                    lod_meshes: Vec::new(),
                    rest_world: Transform::from_pos_rot(p_target - axis * (0.5 * part_len), rot),
                    bone_tail_local: None,
                    inertial: rod_in,
                    is_static: false,
                    tags: vec!["piston_rod".into()],
                    skin: SkinBinding::Rigid { link_id: rod_id },
                });

                // Exclude piston telescoping self/mount contacts
                rig.add_contact_exclude(cyl_id, rod_id);
                rig.add_contact_exclude(cyl_id, base_link);
                rig.add_contact_exclude(cyl_id, target_link);
                rig.add_contact_exclude(rod_id, base_link);
                rig.add_contact_exclude(rod_id, target_link);

                rig.pistons.push(PistonSpec {
                    name: pname,
                    base_link,
                    base_anchor,
                    target_link,
                    target_anchor,
                    cylinder_link: cyl_id,
                    rod_link: rod_id,
                    stroke_range,
                    compliance: 0.0,
                });
                Ok(RuntimeVal::Rig(rig))
            }
            "tendon" => {
                let mut rig = expect_rig(input, "tendon()")?;
                let tname = get_pos_or_kw(&call.args, 0, "name")
                    .ok_or("tendon() requires name")?
                    .as_str()?
                    .to_string();
                let stiffness = get_kw(&call.args, "stiffness")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(500.0);
                let damping = get_kw(&call.args, "damping")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.0);
                let mut via_sites = Vec::new();
                if let Some(list) = get_kw(&call.args, "via").map(|v| v.as_list()).transpose()? {
                    for item in list {
                        if let Value::Tuple(tup) = item {
                            if tup.len() == 2 {
                                let lname = tup[0].as_str()?;
                                let lid = rig
                                    .link_id(lname)
                                    .ok_or_else(|| format!("tendon unknown link '{lname}'"))?;
                                let pt = tup[1].as_vec3()? * sc;
                                via_sites.push((lid, pt));
                            }
                        }
                    }
                }
                rig.tendons.push(TendonSpec { name: tname, via_sites, stiffness, damping });
                Ok(RuntimeVal::Rig(rig))
            }
            "contact_exclude" => {
                let mut rig = expect_rig(input, "contact_exclude()")?;
                let a = get_pos_or_kw(&call.args, 0, "a")
                    .ok_or("contact_exclude() expects 2 link names")?
                    .as_str()?;
                let b = get_pos_or_kw(&call.args, 1, "b")
                    .ok_or("contact_exclude() expects 2 link names")?
                    .as_str()?;
                let la = rig.link_id(a).ok_or_else(|| format!("unknown link '{a}'"))?;
                let lb = rig.link_id(b).ok_or_else(|| format!("unknown link '{b}'"))?;
                rig.add_contact_exclude(la, lb);
                Ok(RuntimeVal::Rig(rig))
            }
            "auto_inertia" => {
                let mut rig = expect_rig(input, "auto_inertia()")?;
                let density = get_kw(&call.args, "density")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(2700.0);
                recompute_rig_inertia(&mut rig, density);
                Ok(RuntimeVal::Rig(rig))
            }
            "animate" => {
                let (rig, pos_clip_name) = if let RuntimeVal::Rig(r) = input {
                    let cname = get_pos_or_kw(&call.args, 0, "name")
                        .map(|v| v.as_str())
                        .transpose()?
                        .map(|s| s.to_string());
                    (r, cname)
                } else if let Some(arg0) = get_pos_or_kw(&call.args, 0, "rig") {
                    let rname = arg0.as_str()?;
                    let found = env
                        .get(rname)
                        .and_then(|v| match v {
                            RuntimeVal::Rig(r) => Some(r.clone()),
                            _ => None,
                        })
                        .or_else(|| {
                            env.values().find_map(|v| match v {
                                RuntimeVal::Rig(r) if r.name == rname => Some(r.clone()),
                                _ => None,
                            })
                        });
                    match found {
                        Some(r) => (r, None),
                        None => return Err(format!("animate(): '{}' is not a rig", rname)),
                    }
                } else {
                    (expect_rig(input, "animate()")?, None)
                };
                let duration = get_kw(&call.args, "duration")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(2.0);
                let fps = get_kw(&call.args, "fps")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(60.0);
                let looped = get_kw(&call.args, "loop")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let name = get_kw(&call.args, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .map(|s| s.to_string())
                    .or(pos_clip_name)
                    .unwrap_or_else(|| "clip".to_string());
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: None,
                    lint_cfg: LintConfig::default(),
                })
            }
            "actuate" => {
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    mut actuates,
                    lint_cfg: lc,
                    ..
                } = input
                else {
                    return Err("actuate() must follow animate()".into());
                };
                let jname = get_pos_or_kw(&call.args, 0, "joint")
                    .ok_or("actuate() requires joint name")?
                    .as_str()?;
                let jid = rig
                    .joint_id(jname)
                    .ok_or_else(|| format!("actuate(): unknown joint '{jname}'"))?;
                let is_slider = matches!(rig.joints[jid.0].kind, JointKind::Slider { .. });
                let from_raw = get_kw(&call.args, "from")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.0);
                let to_raw = get_kw(&call.args, "to")
                    .ok_or("actuate() requires to=<val>")?
                    .as_f64()?;
                let (from, to) = if is_slider {
                    (from_raw * sc, to_raw * sc)
                } else {
                    (from_raw.to_radians(), to_raw.to_radians())
                };
                let ease = get_kw(&call.args, "ease")
                    .map(|v| v.as_str())
                    .transpose()?
                    .map(EaseMode::parse)
                    .unwrap_or(EaseMode::Cubic);
                let continuous_kw = get_kw(&call.args, "continuous")
                    .map(|v| v.as_bool())
                    .transpose()?;
                let cyclic_kw = get_kw(&call.args, "cyclic")
                    .map(|v| v.as_bool())
                    .transpose()?;
                // Auto-enable continuous constant-velocity spin when looping an exact non-zero
                // integer multiple of 360 deg (e.g. from=0, to=360) and neither flag was forced.
                let delta_deg = (to_raw - from_raw).abs();
                let is_full_turns = !is_slider
                    && delta_deg >= 359.9
                    && ((delta_deg / 360.0) - (delta_deg / 360.0).round()).abs() < 1e-3;
                let continuous = continuous_kw.unwrap_or(
                    looped && cyclic_kw.is_none() && is_full_turns,
                );
                let cyclic = cyclic_kw.unwrap_or(looped && !continuous);

                actuates.push(ActuateTarget {
                    joint_id: jid,
                    from,
                    to,
                    ease,
                    cyclic,
                    continuous,
                });
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    clip: None,
                    lint_cfg: lc,
                })
            }
            "explode" => {
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    lint_cfg: lc,
                    ..
                } = input
                else {
                    return Err("explode() must follow animate()".into());
                };
                let axis = match get_kw(&call.args, "axis").map(|v| v.as_str()).transpose()? {
                    None | Some("auto") => ExplodeAxis::Auto,
                    Some("x") => ExplodeAxis::Axis(Axis::X),
                    Some("y") => ExplodeAxis::Axis(Axis::Y),
                    Some("z") => ExplodeAxis::Axis(Axis::Z),
                    Some(o) => return Err(format!("invalid explode axis '{o}'")),
                };
                let factor = get_kw(&call.args, "factor")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.8);
                let ease = get_kw(&call.args, "ease")
                    .map(|v| v.as_str())
                    .transpose()?
                    .map(EaseMode::parse)
                    .unwrap_or(EaseMode::Smoothstep);
                let clip = generate_explode(&rig, name.clone(), duration, fps, looped, axis, factor, ease);
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(clip),
                    lint_cfg: lc,
                })
            }
            "turntable" => {
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    lint_cfg: lc,
                    ..
                } = input
                else {
                    return Err("turntable() must follow animate()".into());
                };
                let turns = get_kw(&call.args, "turns")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.0);
                let axis = parse_axis(get_kw(&call.args, "axis"))?;
                let clip = generate_turntable(&rig, name.clone(), duration, fps, turns, axis);
                let looped = clip.looped;
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(clip),
                    lint_cfg: lc,
                })
            }
            "policy_rollout" => {
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration: req_dur,
                    fps,
                    lint_cfg: lc,
                    ..
                } = input
                else {
                    return Err("policy_rollout() must follow animate()".into());
                };
                let pol_path = get_pos_or_kw(&call.args, 0, "policy")
                    .ok_or("policy_rollout() requires policy=\"path.bdpol.json\"")?
                    .as_str()?;
                let raw = self.read_input_bytes(pol_path, base_dir)?;
                let pol_str = std::str::from_utf8(&raw)
                    .map_err(|e| format!("policy file is not valid UTF-8: {e}"))?;
                let policy = PolicyMlp::from_json_str(pol_str)?;

                let seed = get_kw(&call.args, "seed")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(42.0) as u64;
                let is_balance_policy = policy.obs_dim == BALANCE_OBS_DIM
                    && policy.act_dim == BALANCE_ACT_DIM
                    && rig.link_id("pelvis").is_some()
                    && rig.link_id("foot_L").is_some();

                if is_balance_policy {
                    let shove_scale = get_kw(&call.args, "shove_scale")
                        .map(|v| v.as_f64())
                        .transpose()?
                        .unwrap_or(0.65);
                    let label = get_kw(&call.args, "label")
                        .map(|v| v.as_str())
                        .transpose()?
                        .unwrap_or("4 Hits");

                    let shoves_4 = vec![
                        ShoveEvent { time_s: 1.10, dv_xy: [1.55 * shove_scale / 0.65, 0.35 * shove_scale / 0.65], strength: shove_scale },
                        ShoveEvent { time_s: 3.10, dv_xy: [-1.45 * shove_scale / 0.65, 0.65 * shove_scale / 0.65], strength: shove_scale },
                        ShoveEvent { time_s: 4.53, dv_xy: [1.30 * shove_scale / 0.65, -0.95 * shove_scale / 0.65], strength: shove_scale },
                        ShoveEvent { time_s: 6.10, dv_xy: [-1.25 * shove_scale / 0.65, -0.85 * shove_scale / 0.65], strength: shove_scale },
                    ];
                    let (mut clip, primary_tel) =
                        rollout_balance_policy(&rig, &policy, label, seed, shove_scale, Some(shoves_4));

                    let shoves_5 = vec![
                        ShoveEvent { time_s: 0.95, dv_xy: [1.35, 0.70], strength: 0.65 },
                        ShoveEvent { time_s: 2.30, dv_xy: [0.85, 1.35], strength: 0.65 },
                        ShoveEvent { time_s: 3.65, dv_xy: [-1.20, 0.95], strength: 0.65 },
                        ShoveEvent { time_s: 5.00, dv_xy: [1.45, 0.40], strength: 0.65 },
                        ShoveEvent { time_s: 6.35, dv_xy: [-0.90, 1.25], strength: 0.65 },
                    ];
                    let shoves_fall = vec![
                        ShoveEvent { time_s: 1.00, dv_xy: [1.75, 0.40], strength: 0.80 },
                        ShoveEvent { time_s: 2.45, dv_xy: [1.85, -0.60], strength: 0.85 },
                        ShoveEvent { time_s: 3.90, dv_xy: [-2.10, 0.95], strength: 0.95 },
                        ShoveEvent { time_s: 5.10, dv_xy: [2.75, 1.35], strength: 1.15 },
                    ];
                    let shoves_heavy = vec![
                        ShoveEvent { time_s: 1.05, dv_xy: [2.20, 0.85], strength: 1.00 },
                        ShoveEvent { time_s: 2.45, dv_xy: [-2.45, 1.10], strength: 1.05 },
                        ShoveEvent { time_s: 3.75, dv_xy: [2.95, -1.35], strength: 1.20 },
                    ];
                    let (_, tel2) = rollout_balance_policy(&rig, &policy, "5 Hits", 123, 0.65, Some(shoves_5));
                    let (_, tel3) = rollout_balance_policy(&rig, &policy, "4 Hits->Fall", 7, 0.85, Some(shoves_fall));
                    let (_, tel4) = rollout_balance_policy(&rig, &policy, "3 Heavy Shoves", 1, 1.05, Some(shoves_heavy));
                    *last_tel = Some(LastTelemetry::Balance(
                        primary_tel.clone(),
                        vec![primary_tel, tel2, tel3, tel4],
                    ));

                    let duration = clip.duration;
                    clip.name = name.clone();
                    Ok(RuntimeVal::ClipBuilder {
                        rig,
                        name,
                        duration,
                        fps,
                        looped: false,
                        actuates: Vec::new(),
                        clip: Some(clip),
                        lint_cfg: lc,
                    })
                } else {
                    let end_effector = get_kw(&call.args, "end_effector")
                        .map(|v| v.as_str().map(|s| s.to_string()))
                        .transpose()?;
                    let task = get_kw(&call.args, "task")
                        .map(|v| v.as_str().map(|s| s.to_string()))
                        .transpose()?;
                    let label = get_kw(&call.args, "label")
                        .map(|v| v.as_str())
                        .transpose()?
                        .unwrap_or("Rig RL")
                        .to_string();
                    let waypoints = parse_vec3_list(get_kw(&call.args, "targets"), sc)?;
                    let cfg = RigRolloutConfig {
                        label: label.clone(),
                        seed,
                        duration: req_dur.max(1.0),
                        fps,
                        end_effector: end_effector.clone(),
                        task: task.clone(),
                        waypoints,
                        q_init: None,
                        dq_init: None,
                    };
                    let (mut clip, primary_tel) = rollout_rig_policy(&rig, &policy, &cfg)?;
                    let mut scenarios = vec![primary_tel.clone()];
                    for (idx, off) in [(2usize, 101u64), (3, 202), (4, 303)] {
                        let sc_cfg = RigRolloutConfig {
                            label: format!("Run #{idx}"),
                            seed: seed.wrapping_add(off),
                            duration: req_dur.max(1.0),
                            fps,
                            end_effector: end_effector.clone(),
                            task: task.clone(),
                            waypoints: Vec::new(),
                            q_init: None,
                            dq_init: None,
                        };
                        if let Ok((_, t)) = rollout_rig_policy(&rig, &policy, &sc_cfg) {
                            scenarios.push(t);
                        }
                    }
                    *last_tel = Some(LastTelemetry::Rig(primary_tel, scenarios));
                    let duration = clip.duration;
                    clip.name = name.clone();
                    Ok(RuntimeVal::ClipBuilder {
                        rig,
                        name,
                        duration,
                        fps,
                        looped: false,
                        actuates: Vec::new(),
                        clip: Some(clip),
                        lint_cfg: lc,
                    })
                }
            }
            "policy_blend" => {
                // Smoothly splice an upstream procedural clip into a live `.bdpol.json` RL policy
                // using Bollo non-overshooting quintic inertialization + warm-start state handoff.
                let finalized = self.finalize_val(input);
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    fps,
                    clip: Some(proc_clip),
                    lint_cfg: lc,
                    ..
                } = finalized
                else {
                    return Err("policy_blend() must follow an animated/procedural clip".into());
                };
                let pol_path = get_pos_or_kw(&call.args, 0, "policy")
                    .ok_or("policy_blend() requires policy=\"path.bdpol.json\"")?
                    .as_str()?;
                let raw = self.read_input_bytes(pol_path, base_dir)?;
                let pol_str = std::str::from_utf8(&raw)
                    .map_err(|e| format!("policy file is not valid UTF-8: {e}"))?;
                let policy = PolicyMlp::from_json_str(pol_str)?;

                let at_t = get_kw(&call.args, "at")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(proc_clip.duration)
                    .clamp(0.05, proc_clip.duration.max(0.05));
                let blend_dur = get_kw(&call.args, "blend")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.25)
                    .max(0.04);
                let rl_dur = get_kw(&call.args, "duration")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(3.0)
                    .max(0.5);
                let seed = get_kw(&call.args, "seed")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(42.0) as u64;
                let return_home = get_kw(&call.args, "return_home")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(false);
                let label = get_kw(&call.args, "label")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("Proc->RL Blend")
                    .to_string();

                let proc_head = slice_clip_head(&proc_clip, at_t, fps);

                let is_balance_policy = policy.obs_dim == BALANCE_OBS_DIM
                    && policy.act_dim == BALANCE_ACT_DIM
                    && rig.link_id("pelvis").is_some()
                    && rig.link_id("foot_L").is_some();

                let merged_clip = if is_balance_policy {
                    let shove_scale = get_kw(&call.args, "shove_scale")
                        .map(|v| v.as_f64())
                        .transpose()?
                        .unwrap_or(0.65);
                    let shoves = vec![
                        ShoveEvent { time_s: 0.45, dv_xy: [1.50 * shove_scale / 0.65, 0.35 * shove_scale / 0.65], strength: shove_scale },
                        ShoveEvent { time_s: 2.10, dv_xy: [-1.40 * shove_scale / 0.65, 0.60 * shove_scale / 0.65], strength: shove_scale },
                    ];
                    let (rl_clip, primary_tel) =
                        rollout_balance_policy(&rig, &policy, &label, seed, shove_scale, Some(shoves));
                    *last_tel = Some(LastTelemetry::Balance(primary_tel.clone(), vec![primary_tel]));
                    transition_inertial_quintic(&proc_head, &rl_clip, blend_dur, name.clone())
                } else {
                    let end_effector = get_kw(&call.args, "end_effector")
                        .map(|v| v.as_str().map(|s| s.to_string()))
                        .transpose()?;
                    let task = get_kw(&call.args, "task")
                        .map(|v| v.as_str().map(|s| s.to_string()))
                        .transpose()?;
                    let waypoints = parse_vec3_list(get_kw(&call.args, "targets"), sc)?;
                    let ee_opt = end_effector.as_deref().or_else(|| {
                        if policy.metadata.end_effector.is_empty() {
                            None
                        } else {
                            Some(policy.metadata.end_effector.as_str())
                        }
                    });
                    let spec = RigRlSpec::from_rig(&rig, ee_opt, task.as_deref())?;
                    let (q_init, dq_init) =
                        extract_joint_state_from_clip(&rig, &spec, &proc_head, proc_head.duration);

                    let cfg = RigRolloutConfig {
                        label: label.clone(),
                        seed,
                        duration: rl_dur,
                        fps,
                        end_effector: end_effector.clone(),
                        task: task.clone(),
                        waypoints,
                        q_init: Some(q_init),
                        dq_init: Some(dq_init),
                    };
                    let (rl_clip, mut primary_tel) = rollout_rig_policy(&rig, &policy, &cfg)?;
                    let mut blended =
                        transition_inertial_quintic(&proc_head, &rl_clip, blend_dur, name.clone());
                    if return_home {
                        let home = build_rest_hold_clip(&rig, 0.9, fps);
                        blended =
                            transition_inertial_quintic(&blended, &home, blend_dur, name.clone());
                    }

                    // Shift primary telemetry timestamps by `proc_head.duration` and mark blend seam
                    let offset = proc_head.duration;
                    for f in &mut primary_tel.frames {
                        f.time_s += offset;
                    }
                    primary_tel.duration_s = blended.duration;
                    primary_tel.blend_time_s = Some(offset);

                    let mut scenarios = vec![primary_tel.clone()];
                    for (idx, off) in [(2usize, 101u64), (3, 202), (4, 303)] {
                        let sc_cfg = RigRolloutConfig {
                            label: format!("Seed #{}", seed.wrapping_add(off)),
                            seed: seed.wrapping_add(off),
                            duration: rl_dur,
                            fps,
                            end_effector: end_effector.clone(),
                            task: task.clone(),
                            waypoints: Vec::new(),
                            q_init: None,
                            dq_init: None,
                        };
                        if let Ok((_, t)) = rollout_rig_policy(&rig, &policy, &sc_cfg) {
                            scenarios.push(t);
                        }
                        let _ = idx;
                    }
                    *last_tel = Some(LastTelemetry::Rig(primary_tel, scenarios));
                    blended
                };

                let total_d = merged_clip.duration;
                let out_fps = merged_clip.fps;
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration: total_d,
                    fps: out_fps,
                    looped: false,
                    actuates: Vec::new(),
                    clip: Some(merged_clip),
                    lint_cfg: lc,
                })
            }
            "walk_cycle" => {
                let RuntimeVal::ClipBuilder { rig, name, fps, lint_cfg: lc, .. } = input else {
                    return Err("walk_cycle() must follow animate()".into());
                };
                let stride = get_kw(&call.args, "stride")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.90)
                    * sc;
                let speed = get_kw(&call.args, "speed")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.20)
                    * sc;
                let step_height = get_kw(&call.args, "step_height")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.11)
                    * sc;
                let lean = get_kw(&call.args, "lean")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.10);
                let bounce = get_kw(&call.args, "bounce")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.032)
                    * sc;
                let sec_hl = get_kw(&call.args, "secondary_halflife")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.09);
                let cfg = StrideWheelConfig {
                    stride_length_m: stride,
                    speed_mps: speed,
                    step_height_m: step_height,
                    lean_gain: lean,
                    bounce_m: bounce,
                    arm_swing_rad: 0.42,
                    secondary_halflife: sec_hl,
                };
                let clip = generate_walk_cycle(&rig, name.clone(), fps, &cfg);
                let duration = clip.duration;
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped: true,
                    actuates: Vec::new(),
                    clip: Some(clip),
                    lint_cfg: lc,
                })
            }
            "wind_sway" => {
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    lint_cfg: lc,
                    ..
                } = input
                else {
                    return Err("wind_sway() must follow animate()".into());
                };
                let direction = get_kw(&call.args, "dir")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::X);
                let speed_mps = get_kw(&call.args, "speed")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(6.0);
                let gust_hz = get_kw(&call.args, "gust_hz")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.0);
                let stiffness = get_kw(&call.args, "stiffness")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(1.0);
                let cfg = WindSwayConfig { direction, speed_mps, gust_hz, stiffness };
                let clip = generate_wind_sway(&rig, name.clone(), duration, fps, looped, &cfg);
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(clip),
                    lint_cfg: lc,
                })
            }
            name if crate::engine_gamedev::is_gamedev_3d_op(name) => {
                self.eval_gamedev_call_3d(call, input, env, sc)
            }

            "secondary_chain" => {
                let finalized = self.finalize_val(input);
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    mut clip,
                    lint_cfg: lc,
                } = finalized
                else {
                    return Err("secondary_chain() must follow a clip stage".into());
                };
                let halflife = get_kw(&call.args, "halflife")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.08);
                let bone_vals = get_kw(&call.args, "bones")
                    .ok_or("secondary_chain() requires bones=[...]")?
                    .as_list()?;
                let mut ids = Vec::with_capacity(bone_vals.len());
                for bv in bone_vals {
                    let bname = bv.as_str()?;
                    ids.push(
                        rig.link_id(bname)
                            .ok_or_else(|| format!("secondary_chain: unknown bone '{bname}'"))?,
                    );
                }
                if let Some(ref mut c) = clip {
                    apply_secondary_chain(&rig, c, &ids, halflife);
                }
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    clip,
                    lint_cfg: lc,
                })
            }
            "transition" => {
                let a_name = get_pos_or_kw(&call.args, 0, "from")
                    .ok_or("transition() requires clip_a")?
                    .as_str()?;
                let b_name = get_pos_or_kw(&call.args, 1, "to")
                    .ok_or("transition() requires clip_b")?
                    .as_str()?;
                let (rig, clip_a) = match env.get(a_name) {
                    Some(RuntimeVal::ClipBuilder { rig, clip: Some(c), .. }) => (rig.clone(), c.clone()),
                    _ => return Err(format!("transition(): '{}' is not a finalized clip", a_name)),
                };
                let clip_b = match env.get(b_name) {
                    Some(RuntimeVal::ClipBuilder { clip: Some(c), .. }) => c.clone(),
                    _ => return Err(format!("transition(): '{}' is not a finalized clip", b_name)),
                };
                let duration = get_kw(&call.args, "duration")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.25);
                let name = get_kw(&call.args, "name")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("transition_clip")
                    .to_string();
                let out_clip = transition_inertial_quintic(&clip_a, &clip_b, duration, name.clone());
                let total_d = out_clip.duration;
                let fps = out_clip.fps;
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration: total_d,
                    fps,
                    looped: false,
                    actuates: Vec::new(),
                    clip: Some(out_clip),
                    lint_cfg: LintConfig::default(),
                })
            }
            "ik_track" => {
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    lint_cfg: lc,
                    ..
                } = input
                else {
                    return Err("ik_track() must follow animate()".into());
                };
                let link_name = get_pos_or_kw(&call.args, 0, "link")
                    .ok_or("ik_track() requires effector link name")?
                    .as_str()?;
                let lid = rig
                    .link_id(link_name)
                    .ok_or_else(|| format!("ik_track(): unknown link '{link_name}'"))?;
                let tip = get_kw(&call.args, "tip")
                    .map(|v| v.as_vec3())
                    .transpose()?
                    .unwrap_or(Vec3::ZERO)
                    * sc;
                let path_vals = get_kw(&call.args, "path")
                    .ok_or("ik_track() requires path=[(x,y,z), ...]")?
                    .as_list()?;
                let mut waypoints = Vec::with_capacity(path_vals.len());
                for pv in path_vals {
                    waypoints.push(pv.as_vec3()? * sc);
                }
                let posture_weight = get_kw(&call.args, "posture_weight")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.05);
                let avoid_col = get_kw(&call.args, "avoid_collisions")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(false);
                let margin = get_kw(&call.args, "margin")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.004)
                    * sc;
                let mut sdls_config = SdlsConfig::default();
                sdls_config.avoid_collisions = avoid_col;
                sdls_config.collision_margin = margin.max(0.0);
                let spec = IkTrackSpec {
                    link_id: lid,
                    local_tip: tip,
                    waypoints,
                    posture_weight,
                    sdls_config,
                };
                let clip = generate_ik_track(&rig, name.clone(), duration, fps, looped, &spec);
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(clip),
                    lint_cfg: lc,
                })
            }
            "avoid_collisions" => {
                // Ultra-fast active self-collision & geometry penetration prevention:
                // - mode="solver": native Müller unilateral GJK/EPA contact projection inside XPBD
                // - mode="project": joint-space FK Jacobian GJK/EPA + swept interval bisection
                // - mode="auto" (default): XPBD unilateral contacts (for actuate) + swept project guard
                let margin = get_kw(&call.args, "margin")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.004)
                    * sc;
                let mode = get_kw(&call.args, "mode")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("auto");
                let swept_guard = get_kw(&call.args, "swept")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                let smooth_passes = get_kw(&call.args, "smooth")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(2.0)
                    .clamp(0.0, 8.0) as usize;

                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    clip,
                    lint_cfg: lc,
                } = input
                else {
                    return Err("avoid_collisions() must follow animate()/actuate()/clip stage".into());
                };

                let base_clip = if let Some(c) = clip {
                    c
                } else if !actuates.is_empty() {
                    let mut xpbd_cfg = XpbdConfig::default();
                    if mode == "solver" || mode == "auto" {
                        xpbd_cfg.avoid_collisions = true;
                        xpbd_cfg.collision_margin = margin.max(0.0);
                        xpbd_cfg.contact_compliance = 0.0;
                    }
                    generate_actuate(&rig, name.clone(), duration, fps, looped, &actuates, xpbd_cfg)
                } else {
                    return Err("avoid_collisions() has no motion clip or actuations to guard".into());
                };

                let resolved_clip = if mode == "solver" {
                    base_clip
                } else {
                    let rcfg = CollisionResolveConfig {
                        margin: margin.max(0.0),
                        max_iters_per_frame: 24,
                        swept_guard,
                        smooth_passes,
                    };
                    let (c_out, _rep) = resolve_clip_collisions(&rig, &base_clip, &rcfg);
                    c_out
                };

                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration: resolved_clip.duration,
                    fps: resolved_clip.fps,
                    looped,
                    actuates: Vec::new(),
                    clip: Some(resolved_clip),
                    lint_cfg: lc,
                })
            }
            "smooth" => {
                let finalized = self.finalize_val(input);
                let RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    clip,
                    lint_cfg: lc,
                } = finalized
                else {
                    return Err("smooth() must follow a clip stage".into());
                };
                let halflife = get_kw(&call.args, "halflife")
                    .map(|v| v.as_f64())
                    .transpose()?
                    .unwrap_or(0.06);
                let smoothed = clip.map(|c| smooth_clip_spring(&c, halflife));
                Ok(RuntimeVal::ClipBuilder {
                    rig,
                    name,
                    duration,
                    fps,
                    looped,
                    actuates,
                    clip: smoothed,
                    lint_cfg: lc,
                })
            }
            "lint" => {
                if let Some(v) = get_kw(&call.args, "swept_collision") {
                    lint_cfg.check_swept_collision = v.as_bool()?;
                }
                if let Some(v) = get_kw(&call.args, "ldlj") {
                    lint_cfg.check_ldlj = v.as_bool()?;
                }
                if let Some(v) = get_kw(&call.args, "loop_closure") {
                    lint_cfg.check_loops = v.as_bool()?;
                }
                if let Some(v) = get_kw(&call.args, "foot_slide") {
                    lint_cfg.check_foot_slide = v.as_bool()?;
                }
                if let Some(v) = get_kw(&call.args, "skin_collapse") {
                    lint_cfg.check_skin_collapse = v.as_bool()?;
                }
                Ok(self.finalize_val(input))
            }
            "export" => {
                let rig = if let Some(arg0) = get_pos_or_kw(&call.args, 0, "rig") {
                    let rname = arg0.as_str()?;
                    match env.get(rname) {
                        Some(RuntimeVal::Rig(r)) => r.clone(),
                        _ => return Err(format!("export(): '{}' is not a rig", rname)),
                    }
                } else {
                    return Err("export() requires rig argument".into());
                };
                let clip_opt = if let Some(arg1) = get_pos_or_kw(&call.args, 1, "clip") {
                    let cname = arg1.as_str()?;
                    match env.get(cname) {
                        Some(RuntimeVal::ClipBuilder { clip, .. }) => clip.clone(),
                        _ => None,
                    }
                } else {
                    None
                };

                let lint_rep =
                    lint_rig_and_clip(&rig, clip_opt.as_ref(), lint_cfg, self.registry.lint_rules());

                let out_list = get_kw(&call.args, "out")
                    .ok_or("export() requires out=[...]")?
                    .as_list()?;
                for ov in out_list {
                    let rel = ov.as_str()?;
                    let p = Path::new(rel);
                    let full = match base_dir {
                        Some(bd) if p.is_relative() => bd.join(p),
                        _ => p.to_path_buf(),
                    };
                    if full.to_string_lossy().ends_with(".telemetry.png") {
                        if let (Some(c), Some(tel)) = (clip_opt.as_ref(), last_tel.as_ref().or(self.last_telemetry.as_ref())) {
                            let bytes = match tel {
                                LastTelemetry::Balance(pt, sc) => {
                                    render_balance_telemetry_sheet_png(&rig, c, pt, sc)
                                }
                                LastTelemetry::Rig(pt, sc) => {
                                    render_rig_telemetry_sheet_png(&rig, c, pt, sc)
                                }
                            };
                            pending_artifacts.push(ExportArtifact {
                                path: full,
                                bytes,
                                mime: "image/png".to_string(),
                            });
                            continue;
                        }
                    }
                    let ctx = ExportContext {
                        rig: &rig,
                        clip: clip_opt.as_ref(),
                        lint: Some(&lint_rep),
                        requested_path: full,
                    };
                    let arts = self.registry.export(&ctx)?;
                    pending_artifacts.extend(arts);
                }
                Ok(RuntimeVal::Unit)
            }
            other => Err(format!("unknown BoneDry-Pipe operation '{other}'")),
        }
    }
}

fn expect_rig(val: RuntimeVal, op: &str) -> Result<RigGraph, String> {
    match val {
        RuntimeVal::Rig(r) => Ok(r),
        _ => Err(format!("{op} requires a rig input")),
    }
}

pub(crate) fn get_kw<'a>(args: &'a [Arg], key: &str) -> Option<&'a Value> {
    args.iter()
        .find(|a| a.key.as_deref() == Some(key))
        .map(|a| &a.value)
}

pub(crate) fn get_pos_or_kw<'a>(args: &'a [Arg], pos: usize, key: &str) -> Option<&'a Value> {
    if let Some(v) = get_kw(args, key) {
        return Some(v);
    }
    args.iter()
        .filter(|a| a.key.is_none())
        .nth(pos)
        .map(|a| &a.value)
}

fn parse_axis(v: Option<&Value>) -> Result<Axis, String> {
    match v.map(|x| x.as_str()).transpose()? {
        None | Some("z") | Some("Z") => Ok(Axis::Z),
        Some("x") | Some("X") => Ok(Axis::X),
        Some("y") | Some("Y") => Ok(Axis::Y),
        Some(other) => Err(format!("invalid axis '{other}' (expected x, y, or z)")),
    }
}

fn parse_deform_mode(v: Option<&Value>) -> Result<DeformMode, String> {
    match v.map(|x| x.as_str()).transpose()? {
        None | Some("cor") => Ok(DeformMode::Cor),
        Some("dqs") => Ok(DeformMode::Dqs),
        Some("lbs") => Ok(DeformMode::Lbs),
        Some(other) => Err(format!("invalid deform mode '{other}' (expected cor, dqs, or lbs)")),
    }
}

fn parse_vec3_list(v: Option<&Value>, scale: f64) -> Result<Vec<Vec3>, String> {
    let Some(val) = v else {
        return Ok(Vec::new());
    };
    let items = val.as_list()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_vec3()? * scale);
    }
    Ok(out)
}

fn slice_clip_head(clip: &Clip, duration: f64, fps: f64) -> Clip {
    let dur = duration.clamp(0.05, clip.duration.max(0.05));
    let fps = fps.max(clip.fps).max(10.0);
    let mut out = Clip::new(format!("{}_head", clip.name), dur, fps, false);
    let n = out.num_frames();
    let mut tracks = Vec::with_capacity(clip.link_tracks.len());
    for tr in &clip.link_tracks {
        let mut positions = Vec::with_capacity(n);
        let mut rotations = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        for &t in &out.times {
            let tf = clip
                .sample_link_pose(tr.link_id, t.min(clip.duration))
                .unwrap_or_default();
            let q = if let Some(&prev) = rotations.last() {
                tf.rot.align_hemisphere(prev)
            } else {
                tf.rot
            };
            positions.push(tf.pos);
            rotations.push(q);
            scales.push(tf.scale);
        }
        tracks.push(LinkTrack {
            link_id: tr.link_id,
            link_name: tr.link_name.clone(),
            positions,
            rotations,
            scales,
        });
    }
    out.link_tracks = tracks;
    out
}

fn build_rest_hold_clip(rig: &RigGraph, duration: f64, fps: f64) -> Clip {
    let mut out = Clip::new("home_hold", duration.max(0.2), fps.max(10.0), false);
    let n = out.num_frames();
    out.link_tracks = rig
        .links
        .iter()
        .map(|l| LinkTrack {
            link_id: l.id,
            link_name: l.name.clone(),
            positions: vec![l.rest_world.pos; n],
            rotations: vec![l.rest_world.rot; n],
            scales: vec![l.rest_world.scale; n],
        })
        .collect();
    out
}
