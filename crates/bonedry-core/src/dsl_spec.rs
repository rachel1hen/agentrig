//! Single-source-of-truth operator registry for `bonedry spec` (progressive topics)
//! and operator-exact `bonedry spec --gbnf` constrained-decoding grammars.

use std::fmt::Write;

/// Topic filter for progressive `bonedry spec` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecTopic {
    /// Default compact core spec (<= 1,000 o200k_base tokens).
    Core,
    /// 2D physics, SVG vector import, 2D IK/skinning, and 2D engine exports.
    D2,
    /// Action/combat clips, weapons, traversal, quadrupeds, cloth, facial, duels, retargeting & state machines.
    Gamedev,
    /// Mechanical linkages, MuJoCo/URDF/OpenUSD, PufferLib RL & active collision avoidance.
    Robotics,
    /// Complete combined reference across all topics.
    Full,
}

impl SpecTopic {
    pub fn from_flag(flag: &str) -> Option<Self> {
        match flag {
            "--core" | "core" => Some(Self::Core),
            "--2d" | "2d" | "d2" => Some(Self::D2),
            "--gamedev" | "gamedev" | "game" => Some(Self::Gamedev),
            "--robotics" | "robotics" | "rl" => Some(Self::Robotics),
            "--full" | "full" | "all" => Some(Self::Full),
            _ => None,
        }
    }
}

/// Complete list of valid BoneDry-Pipe operator names & aliases (3D + 2D), sorted canonically.
/// Every operator dispatched by `engine.rs` and `engine_2d.rs` is registered here so
/// `bonedry spec --gbnf` stays strictly synchronized with the evaluator.
pub const OPERATOR_NAMES: &[&str] = &[
    "actuate",
    "actuate_2d",
    "additive_layer",
    "aim_constraint",
    "animate",
    "animate_2d",
    "assembly",
    "assembly_2d",
    "auto_inertia",
    "avoid_collisions",
    "avoid_collisions_2d",
    "bake_twist_bones",
    "bind_skin",
    "bind_skin_2d",
    "biped_2d",
    "biped_rig",
    "blink_cycle",
    "bone",
    "bone_2d",
    "car_2d",
    "clean_mocap",
    "cloth_cape",
    "cloth_cape_2d",
    "cloth_hair",
    "cloth_hair_2d",
    "cloth_panel",
    "cloth_panel_2d",
    "cloth_sim",
    "cloth_sim_2d",
    "cloth_skirt",
    "cloth_skirt_2d",
    "contact_exclude",
    "crouch_walk",
    "dodge_roll",
    "draw_order",
    "equip",
    "event",
    "explode",
    "export",
    "extrude_3d",
    "foot_lock",
    "gear_couple",
    "groom_curves",
    "ground_plane",
    "hit_react",
    "hitbox",
    "hitstop",
    "humanoid_balance_rig",
    "idle_breathe",
    "ik_2d",
    "ik_constraint",
    "ik_constraint_2d",
    "ik_track",
    "ik_track_2d",
    "jiggle_bone",
    "joint",
    "joint_2d",
    "jump_arc",
    "jump_cycle",
    "jump_cycle_2d",
    "keyframe",
    "keyframe_2d",
    "lint",
    "lint_2d",
    "lip_sync",
    "load",
    "load_anim",
    "load_bvh",
    "load_svg",
    "look_at",
    "loop_connect",
    "loop_pin",
    "loop_pin_2d",
    "loop_weld",
    "mirror_clip",
    "pack_clips",
    "pair_scene",
    "part_biped",
    "part_box",
    "part_capsule",
    "part_capsule_2d",
    "part_circle",
    "part_cyl",
    "part_edge",
    "part_gear",
    "part_gear_2d",
    "part_poly",
    "part_rect",
    "part_rounded_rect",
    "path_constraint",
    "piston",
    "plant_2d",
    "policy_blend",
    "policy_rollout",
    "polish_motion",
    "project_2d",
    "prop_chest",
    "prop_chest_2d",
    "prop_door",
    "prop_sign",
    "prop_sign_2d",
    "quadruped_2d",
    "quadruped_gait",
    "quadruped_rig",
    "ragdoll_2d",
    "ragdoll_death",
    "refine_skin",
    "retarget",
    "rig_2d",
    "rig_from_parts",
    "root_motion",
    "rope_2d",
    "rope_3d",
    "run_cycle",
    "scale_rig",
    "secondary_chain",
    "secondary_chain_2d",
    "shutter",
    "simulate",
    "simulate_2d",
    "skeleton",
    "skeleton_2d",
    "smooth",
    "socket",
    "squash_stretch",
    "state_machine",
    "stepped",
    "strafe_pack",
    "swap_slot",
    "swing_attack",
    "tendon",
    "transform_constraint",
    "transition",
    "transition_2d",
    "tree_rig",
    "turntable",
    "two_hand_grip",
    "units",
    "walk_cycle",
    "walk_cycle_2d",
    "wind_sway",
    "wind_sway_2d",
];

/// Compact default Core DSL reference (kept strictly <= 1,000 `o200k_base` tokens).
pub const SPEC_CORE: &str = r#"# BoneDry-Pipe Core (3D: Z-up m, deg; 2D: Y-up m, CCW deg)
Syntax: `name = expr | op | op` (multi-line `|`, math `+ - * / sin cos sqrt abs pi`).
Topics: `bonedry spec --2d | --gamedev | --robotics | --full | --gbnf`

Pipeline:
  asm  = load("-")                          // or load("a.glb"), assembly(), assembly_2d(), load_svg("a.svg")
  rig  = asm | rig_from_parts(root="base", name="r") | joint(...) | ...
  clip = rig | animate(name="c", duration=2.0, fps=30, loop=true) | actuate(...) | lint(...)

Sources & Presets:
  units("m"|"mm"|"px", ppu=100) | load("a.glb") | load("-")
  assembly() | part_box("n", size=(x,y,z), at=(x,y,z), rot=(rx,ry,rz), color=(r,g,b))
             | part_cyl("n", r=R, h=H, axis=z, at=...) | part_gear("n", teeth=Z, module=M, thickness=T)
             | part_capsule("n", r=R, len=L, axis=z) | part_biped("n")
  biped_rig("hero", res=32, mode="cor") | quadruped_rig("wolf") | tree_rig("oak")
  biped_2d("hero") | quadruped_2d("dog") | ragdoll_2d("doll") | car_2d("buggy") | plant_2d("fern")

Rigging & Constraints (world coords):
  rig_from_parts(root="base", name="r", density=2700) | auto_inertia(density=2700)
  skeleton("r") | bone("n", parent="p", head=(x,y,z), tail=(x,y,z), tag="leg_L")
  bind_skin(mesh="p", res=48, mode="cor"|"dqs"|"lbs") | bake_twist_bones(limb="forearm_L", count=2) | refine_skin(gate=true)
  joint("j", parent="a", child="b", type="hinge"|"slider"|"ball"|"fixed", anchor=(x,y,z), axis=(0,0,1), range=(lo,hi))
  loop_connect("c", a="l1", b="l2", at=(x,y,z)) | piston("p", base="a", base_anchor=..., target="b", target_anchor=..., stroke=(lo,hi))
  gear_couple("g", master="j1", slave="j2", ratio=-2.0) | tendon("t", via=[("l",(x,y,z)),...]) | contact_exclude("a","b")

Motion & Lint:
  animate(name="c", duration=2.0, fps=30, loop=true)
  actuate("j", from=0, to=90, ease="cubic"|"linear"|"smoothstep", cyclic=true, continuous=false)
  ik_track("link", tip=(x,y,z), path=[(x,y,z),...], solver="sdls"|"2bone"|"fabrik", avoid_collisions=false)
  walk_cycle(stride=0.9, speed=1.2) | wind_sway(dir=(1,0,0), speed=6.0) | secondary_chain(bones=[...], halflife=0.08)
  transition(a, b, duration=0.25) | explode(factor=1.8) | turntable(turns=1) | smooth(halflife=0.06)
  avoid_collisions(margin=0.004, swept=true) | lint(swept_collision=true, ldlj=true, foot_slide=true, skin_collapse=true)

Exports (`--out` or `export(rig, clip, out=[...])`):
  3D: .png, .telemetry.png, .glb, .godot.glb, .godot.tscn, .unity.glb, .ue.glb, .ue.usda, .usda, .mjcf, .urdf, .puffer.py
  2D: .png, .spritesheet.png, .svg, .anim.svg, .spine.json, .godot2d.tscn, .unity2d.json, .puffer2d.py, .bd2d.json
"#;

/// Focused 2D physics, SVG vector rigging, IK/skinning & 2D engine export reference.
pub const SPEC_2D: &str = r#"# BoneDry-Pipe 2D Reference (Y-up meters or `units("px", ppu=100)`, CCW degrees)
Sources & Presets:
  load_svg("art.svg", ppu=100)
  assembly_2d() | part_rect("n", size=(w,h), at=(x,y), angle=deg, z_order=0, static=false, restitution=0.2, friction=0.5, color=(r,g,b))
                | part_circle("n", r=R, at=(x,y)) | part_capsule("n", r=R, len=L, vertical=false)
                | part_gear_2d("n", teeth=Z, module=M) | part_poly("n", pts=[(x,y),...], refine=0.05) | part_edge("floor", pts=[(x,y),...], closed=false)
  rig_2d(root="n", name="rig", density=100, gravity=(0,-9.81), ground_y=0.0, ppu=100)
  skeleton_2d(name="rig") | bone("n", parent="p", head=(x,y), tail=(x,y), z_order=0, tag="leg_L")
  biped_2d("hero", height=1.75, style="side"|"front") | quadruped_2d("dog") | ragdoll_2d("doll") | car_2d("buggy") | plant_2d("fern")
  bind_skin_2d(mesh="part", method="geodesic"|"harmonic", res=64, stiffness=0.5, mode="cor"|"dqs"|"lbs")

2D Constraints & Physics:
  joint("j", parent="a", child="b", type="revolute"|"prismatic"|"distance"|"spring"|"wheel"|"weld"|"fixed", at=(x,y), axis=(ax,ay), range=(lo,hi), stiffness=K, damping=D)
  loop_pin("c", a="l1", b="l2", at=(x,y)) | gear_couple("g", master="j1", slave="j2", ratio=-2.0) | piston("p", ...)
  ik_constraint("ik", bones=["b1","b2"], target=(x,y), bend=1|-1, soft=0.04, stretch=false, max_stretch=1.3)
  path_constraint("pc", bones=[...], pts=[(x,y),...], closed=false) | aim_constraint("ac", bone="b", target="t", mix=1.0)

2D Motion, Cloth & Bridges:
  simulate_2d(substeps=8) | actuate(...) | ik_track("link", tip=(x,y), path=[(x,y),...], bend=1, soft=0.04, solver="2bone"|"fabrik"|"sdls")
  walk_cycle(...) | jump_cycle(...) | wind_sway(...) | secondary_chain(...) | squash_stretch(bones=[...], amount=0.15)
  keyframe(time=0.5, link="b", at=(x,y), angle=deg, scale=(sx,sy), shear=(shx,shy)) | draw_order(time=0.5, order=[...])
  cloth_cape(...) | cloth_skirt(...) | cloth_panel(...) | cloth_hair(...) | cloth_sim(wind=(wx,wy), gust=0.5, substeps=8)
  extrude_3d(depth=0.05) | project_2d(plane="xz"|"xy")
  Exports: .png, .telemetry.png, .spritesheet.png, .svg, .anim.svg, .spine.json, .godot2d.tscn, .unity2d.json, .puffer2d.py, .bd2d.json
"#;

/// Focused Gamedev character pack, combat, weapons, cloth, traversal, duels & retargeting reference.
pub const SPEC_GAMEDEV: &str = r#"# BoneDry-Pipe Gamedev Reference (3D & 2D polymorphic)
Sockets, Weapons & Cloth:
  socket("weapon_R", parent="forearm_R", at=(x,y,z), rot=(rx,ry,rz))
  equip("sword"|"greatsword"|"axe"|"staff"|"shield"|"rifle"|"<custom_part>", socket="weapon_R", scale=1.0)
  cloth_cape("cape", attach="chest", width_top=0.38, width_bottom=0.66, length=0.90, cols=6, rows=8, color=(r,g,b))
  cloth_skirt(...) | cloth_panel(...) | cloth_hair("hair", attach="head", width=0.14, length=0.40, cols=3, rows=6)
  cloth_sim(wind=(wx,wy,wz), gust=0.5, substeps=8, iterations=6, collide_body=true)

Combat, Layering, Traversal & Cleanliness:
  idle_breathe(amp=1.0) | run_cycle(speed=3.2, stride=1.25) | swing_attack(arm="right"|"left", damage=30, radius=0.24)
  hit_react(dir=(-1,0,0), strength=1.0) | mirror_clip(name="...") | additive_layer(overlay, mask=["spine","chest","head","upper_arm_R","forearm_R"], weight=1.0)
  two_hand_grip(arm="left") | look_at(target=(x,y,z), weight=1.0) | foot_lock(thresh=0.05) | polish_motion(passes=4)
  jump_arc(height=0.65, forward=0.6) | dodge_roll(dir=(1,0,0), distance=1.35) | crouch_walk(speed=0.9) | strafe_pack(eight_way=false)
  quadruped_rig("wolf") | quadruped_gait("trot"|"gallop", speed=4.2) | scale_rig(0.65)

Ragdoll, Synced Duels, Facial, Props & Engine Packs:
  ragdoll_death(at=0.15, duration=0.85, impulse=(-3.0,0.2,1.5))
  pair_scene(clip_a, clip_b, offset_a=(-0.6,0,0), yaw_a=0, offset_b=(0.7,0,0), yaw_b=180, sync_hitbox=true)
  blink_cycle(interval=2.6, duration=0.18) | lip_sync("Hold the line!", at=0.05, cps=12)
  event("vfx_slash", at=0.28, value="impact") | hitbox("slash", bone="forearm_R", from=0.18, to=0.35, radius=0.22, damage=30, kind="hitbox"|"hurtbox"|"iframe")
  swap_slot("slot_head", at=0.16, attachment="battle_cry") | root_motion("extract"|"in_place") | pack_clips([slash, idle, walk, run])
  state_machine(entry="idle", transitions=[("idle","run",0.15,"speed>0.5")])
  load_anim("mocap.glb") | load_bvh("walk.bvh", scale=0.01, up="y") | clean_mocap(denoise=2, foot_lock=true, ground_z=0) | retarget(src_clip, foot_lock=true)
  stepped(fps=12, keep_root_smooth=true) | squash_stretch(amount=0.22, at=0.35) | hitstop(at=0.28, frames=3, shake=0.015) | jiggle_bone("chest", stiffness=75, damping=5.5)
  groom_curves("hair_groom", attach="head", guides=8, strands=48, length=0.42, clump=0.45) | shutter(subframes=3, open=-0.25, close=0.25)
  rope_3d("r", from=..., to=..., segments=8, pin_end=false) | rope_2d(...) | prop_chest("c") | prop_chest_2d("c") | prop_door("d") | prop_sign("s")
  VFX USD Exports: .usda (points + velocities + accelerations + UsdGeomBasisCurves) | .layered.usda (root + _rig/_anim/_cfx subLayers)
"#;

/// Focused Robotics, MuJoCo/URDF/OpenUSD & PufferLib RL reference.
pub const SPEC_ROBOTICS: &str = r#"# BoneDry-Pipe Robotics & RL Reference
Closed-Loop Mechanisms & Inertia:
  rig_from_parts(root="base", name="gearbox", density=7850) | auto_inertia(density=7850)
  joint("j", parent="a", child="b", type="hinge"|"slider"|"ball"|"fixed", anchor=(x,y,z), axis=(ax,ay,az), range=(lo,hi), damping=0.5, max_torque=T)
  loop_connect("pin", a="l1", b="l2", at=(x,y,z)) | gear_couple("mesh", master="j1", slave="j2", ratio=-2.0)
  piston("hyd", base="a", base_anchor=..., target="b", target_anchor=..., stroke=(lo,hi)) | tendon("t", via=[("l",(x,y,z)),...], stiffness=500)
  avoid_collisions(margin=0.004, mode="auto"|"solver"|"project", swept=true, smooth=2)

PufferLib C-ABI RL & Bollo Quintic Policy Blend:
  humanoid_balance_rig(name="walker")
  policy_rollout("policy.bdpol.json", seed=42, end_effector="wrist_tool", targets=[(x,y,z),...], shove_scale=0.65, label="RL")
  policy_blend("policy.bdpol.json", duration=3.0, blend=0.25, at=0.8, return_home=false, seed=42)
  Exports: .mjcf (lossless MuJoCo), .urdf (+ .export_loss_report.json), .usda (UsdPhysics + mjcPhysics), .puffer.py / .puffer2d.py, .telemetry.png
"#;

/// Render the requested progressive DSL specification topic.
#[must_use]
pub fn render_spec(topic: SpecTopic) -> String {
    match topic {
        SpecTopic::Core => SPEC_CORE.to_string(),
        SpecTopic::D2 => SPEC_2D.to_string(),
        SpecTopic::Gamedev => SPEC_GAMEDEV.to_string(),
        SpecTopic::Robotics => SPEC_ROBOTICS.to_string(),
        SpecTopic::Full => format!("{SPEC_CORE}\n{SPEC_2D}\n{SPEC_GAMEDEV}\n{SPEC_ROBOTICS}"),
    }
}

/// Generate an operator-exact GBNF grammar directly from [`OPERATOR_NAMES`] so constrained
/// decoding cannot hallucinate unknown operators and never drifts from the evaluator.
#[must_use]
pub fn render_gbnf() -> String {
    let mut s = String::with_capacity(2400);
    s.push_str(
        "root        ::= ws stmt*\n\
         stmt        ::= assign | expr_stmt\n\
         assign      ::= ident ws \"=\" ws pipe_expr nl\n\
         expr_stmt   ::= pipe_expr nl\n\
         pipe_expr   ::= stage (ws \"|\" ws stage)*\n\
         stage       ::= op_call | ident\n\
         op_call     ::= op_name ws \"(\" ws arg_list? ws \")\"\n\
         arg_list    ::= arg (ws \",\" ws arg)* (ws \",\")?\n\
         arg         ::= ident ws \"=\" ws value | value\n\
         value       ::= tuple | list | string | bool | num_expr | ident\n\
         tuple       ::= \"(\" ws value (ws \",\" ws value)+ ws \")\"\n\
         list        ::= \"[\" ws (value (ws \",\" ws value)* (ws \",\")?)? ws \"]\"\n\
         num_expr    ::= term (ws (\"+\" | \"-\") ws term)*\n\
         term        ::= factor (ws (\"*\" | \"/\") ws factor)*\n\
         factor      ::= \"-\" factor | \"(\" ws num_expr ws \")\" | math_call | number | ident\n\
         math_call   ::= (\"sin\"|\"cos\"|\"sqrt\"|\"abs\"|\"min\"|\"max\") ws \"(\" ws num_expr (ws \",\" ws num_expr)* ws \")\"\n\
         string      ::= \"\\\"\" [^\"\\\\\\n]* \"\\\"\"\n\
         bool        ::= \"true\" | \"false\"\n\
         number      ::= [0-9]+ (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n\
         ident       ::= [a-zA-Z_] [a-zA-Z0-9_]*\n\
         ws          ::= ([ \\t\\r\\n] | \"//\" [^\\n]*)*\n\
         nl          ::= ([ \\t]* (\"\\n\" | \";\") ws) | ws\n\
         op_name     ::= ",
    );
    for (i, op) in OPERATOR_NAMES.iter().enumerate() {
        if i > 0 {
            s.push_str(" | ");
        }
        let _ = write!(s, "\"{op}\"");
    }
    s.push('\n');
    s
}
