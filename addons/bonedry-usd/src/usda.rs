use bonedry_core::{
    Clip, EqualityConstraint, ExportArtifact, ExportContext, ExporterAddon, JointKind, LinkId,
    Quat, RigGraph, Transform, TriMesh, Vec3,
};
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone)]
pub struct UsdExportOptions {
    /// Meters per USD unit (`1.0` for Isaac Lab / Newton / standard USD; `0.01` for Unreal Engine 5 cm).
    pub meters_per_unit: f64,
    /// Multiply linear positions by this factor (`1.0` for meters, `100.0` for cm).
    pub length_scale: f64,
    /// Emit `UsdPhysics` & `mjcPhysics` API schemas on rigid assemblies.
    pub include_physics: bool,
    /// Emit `UsdSkel` `SkelRoot` / `Skeleton` / `SkelAnimation` on skinned rigs.
    pub include_skel: bool,
    /// Sub-frame shutter samples per frame (`1` = integer frames only; `3` = `[open, 0, close]`).
    /// Overridden automatically when `clip.shutter` is set.
    pub subframes: usize,
    /// Shutter open offset in frames (e.g. `-0.25`).
    pub shutter_open: f64,
    /// Shutter close offset in frames (e.g. `+0.25`).
    pub shutter_close: f64,
    /// Emit analytical `velocities` & `accelerations` timeSamples on deforming cloth & groom curves.
    pub include_velocities: bool,
}

impl Default for UsdExportOptions {
    fn default() -> Self {
        Self {
            meters_per_unit: 1.0,
            length_scale: 1.0,
            include_physics: true,
            include_skel: true,
            subframes: 1,
            shutter_open: -0.25,
            shutter_close: 0.25,
            include_velocities: true,
        }
    }
}

/// Build the sorted list of `(usd_time_code, clip_time_seconds)` sample points honoring sub-frame shutter.
fn build_shutter_samples(clip: &Clip, opts: &UsdExportOptions) -> Vec<(f64, f64)> {
    let n_frames = clip.num_frames();
    if n_frames == 0 {
        return Vec::new();
    }
    let (subframes, s_open, s_close) = clip
        .shutter
        .unwrap_or((opts.subframes, opts.shutter_open, opts.shutter_close));
    let sub = subframes.clamp(1, 9);
    if sub == 1 || n_frames == 1 {
        return (0..n_frames).map(|fi| (fi as f64, clip.times[fi])).collect();
    }
    let dt = (clip.duration / ((n_frames - 1) as f64)).max(1e-6);
    let mut out = Vec::with_capacity(n_frames * sub);
    for fi in 0..n_frames {
        for si in 0..sub {
            let u = (si as f64) / ((sub - 1) as f64);
            let off = s_open + (s_close - s_open) * u;
            let tc = (fi as f64) + off;
            let t = (clip.times[fi] + off * dt).clamp(0.0, clip.duration);
            if tc >= 0.0 && tc <= ((n_frames - 1) as f64) + 1e-6 {
                out.push((tc, t));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-4);
    out
}

fn fmt_timecode(tc: f64) -> String {
    if (tc - tc.round()).abs() < 1e-5 {
        format!("{}", tc.round() as i64)
    } else {
        format!("{tc:.3}")
    }
}

/// Compute analytical central-difference per-vertex velocity (`units/s`) and acceleration (`units/s^2`)
/// arrays across a sequence of point frames.
fn compute_point_vel_acc(
    frames: &[Vec<Vec3>],
    dt: f64,
    looped: bool,
    scale: f64,
) -> (Vec<Vec<Vec3>>, Vec<Vec<Vec3>>) {
    let nf = frames.len();
    if nf == 0 {
        return (Vec::new(), Vec::new());
    }
    let dt = dt.max(1e-5);
    let nv = frames[0].len();
    let mut vels = Vec::with_capacity(nf);
    let mut accs = Vec::with_capacity(nf);

    for fi in 0..nf {
        let im1 = if fi > 0 {
            fi - 1
        } else if looped && nf > 2 {
            nf - 2
        } else {
            0
        };
        let ip1 = if fi + 1 < nf {
            fi + 1
        } else if looped && nf > 2 {
            1
        } else {
            nf - 1
        };
        let span = if im1 == ip1 {
            dt
        } else if fi == 0 || fi == nf - 1 {
            if looped && nf > 2 {
                2.0 * dt
            } else {
                dt
            }
        } else {
            2.0 * dt
        };
        let mut vf = Vec::with_capacity(nv);
        let mut af = Vec::with_capacity(nv);
        for vi in 0..nv {
            let p_prev = frames[im1][vi] * scale;
            let p_cur = frames[fi][vi] * scale;
            let p_next = frames[ip1][vi] * scale;
            vf.push((p_next - p_prev) / span);
            af.push((p_next - p_cur * 2.0 + p_prev) / (dt * dt));
        }
        vels.push(vf);
        accs.push(af);
    }
    (vels, accs)
}

/// Emit CFX cloth meshes and guide-driven `UsdGeomBasisCurves` groom prims into `out`.
fn write_cfx_prims(
    out: &mut String,
    indent: &str,
    rig: &RigGraph,
    clip: Option<&Clip>,
    opts: &UsdExportOptions,
) {
    let sc = opts.length_scale;
    // 1. 3D XPBD cloth garments with time-sampled points + velocities + accelerations
    for cloth in &rig.cloths {
        let cname = usd_token(&cloth.name);
        let counts: Vec<&str> = cloth.triangles.iter().map(|_| "3").collect();
        let indices: Vec<String> = cloth
            .triangles
            .iter()
            .flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()])
            .collect();
        let _ = writeln!(out, "{indent}def Mesh \"cloth_{cname}\" {{");
        let _ = writeln!(out, "{indent}    uniform bool doubleSided = 1");
        let _ = writeln!(out, "{indent}    int[] faceVertexCounts = [{}]", counts.join(", "));
        let _ = writeln!(out, "{indent}    int[] faceVertexIndices = [{}]", indices.join(", "));
        let _ = writeln!(
            out,
            "{indent}    color3f[] primvars:displayColor = [({:.4}, {:.4}, {:.4})]",
            cloth.color[0], cloth.color[1], cloth.color[2]
        );
        if let Some(c) = clip {
            if let Some(track) = c.cloth_tracks.iter().find(|ct| ct.garment_name == cloth.name) {
                let shutter_samples = build_shutter_samples(c, opts);
                let mut samples = Vec::with_capacity(shutter_samples.len());
                for &(tc, t) in &shutter_samples {
                    if let Some(frame) = c.sample_cloth_positions(&cloth.name, t) {
                        let pts: Vec<String> = frame.iter().map(|&p| fmt_vec3(p * sc)).collect();
                        samples.push(format!("{indent}        {}: [{}],", fmt_timecode(tc), pts.join(", ")));
                    }
                }
                let _ = writeln!(
                    out,
                    "{indent}    point3f[] points.timeSamples = {{\n{}\n{indent}    }}",
                    samples.join("\n")
                );
                if opts.include_velocities && track.frames.len() >= 2 {
                    let dt = (c.duration / ((track.frames.len() - 1) as f64)).max(1e-5);
                    let (vels, accs) = compute_point_vel_acc(&track.frames, dt, c.looped, sc);
                    let mut v_samples = Vec::with_capacity(vels.len());
                    let mut a_samples = Vec::with_capacity(accs.len());
                    for (fi, (vf, af)) in vels.iter().zip(accs.iter()).enumerate() {
                        let vs: Vec<String> = vf.iter().map(|&v| fmt_vec3(v)).collect();
                        let as_: Vec<String> = af.iter().map(|&a| fmt_vec3(a)).collect();
                        v_samples.push(format!("{indent}        {fi}: [{}],", vs.join(", ")));
                        a_samples.push(format!("{indent}        {fi}: [{}],", as_.join(", ")));
                    }
                    let _ = writeln!(
                        out,
                        "{indent}    vector3f[] velocities.timeSamples = {{\n{}\n{indent}    }}",
                        v_samples.join("\n")
                    );
                    let _ = writeln!(
                        out,
                        "{indent}    vector3f[] accelerations.timeSamples = {{\n{}\n{indent}    }}",
                        a_samples.join("\n")
                    );
                }
            } else {
                let pts: Vec<String> = cloth.rest_positions.iter().map(|&p| fmt_vec3(p * sc)).collect();
                let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));
            }
        } else {
            let pts: Vec<String> = cloth.rest_positions.iter().map(|&p| fmt_vec3(p * sc)).collect();
            let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));
        }
        let _ = writeln!(out, "{indent}}}");
    }

    // 2. Guide-driven 3D groom curves exported as native UsdGeomBasisCurves (Catmull-Rom cubic)
    for groom in &rig.grooms {
        let gname = usd_token(&groom.name);
        let cvs = groom.cvs_per_strand;
        let track_opt = clip.and_then(|c| c.groom_tracks.iter().find(|gt| gt.groom_name == groom.name));
        let n_strands = track_opt
            .map(|gt| gt.num_strands)
            .unwrap_or(groom.guide_rest_cvs.len());
        let counts: Vec<String> = vec![cvs.to_string(); n_strands];
        let mut widths = Vec::with_capacity(n_strands * cvs);
        for _ in 0..n_strands {
            for k in 0..cvs {
                let u = if cvs > 1 { (k as f64) / ((cvs - 1) as f64) } else { 0.0 };
                let w = (groom.width_root + (groom.width_tip - groom.width_root) * u) * sc;
                widths.push(format!("{:.6}", w));
            }
        }
        let _ = writeln!(out, "{indent}def BasisCurves \"groom_{gname}\" {{");
        let _ = writeln!(out, "{indent}    uniform token type = \"cubic\"");
        let _ = writeln!(out, "{indent}    uniform token basis = \"catmullRom\"");
        let _ = writeln!(out, "{indent}    uniform token wrap = \"pinned\"");
        let _ = writeln!(out, "{indent}    int[] curveVertexCounts = [{}]", counts.join(", "));
        let _ = writeln!(
            out,
            "{indent}    float[] widths = [{}] (\n{indent}        interpolation = \"vertex\"\n{indent}    )",
            widths.join(", ")
        );
        let _ = writeln!(
            out,
            "{indent}    color3f[] primvars:displayColor = [({:.4}, {:.4}, {:.4})]",
            groom.color[0], groom.color[1], groom.color[2]
        );
        if let (Some(c), Some(track)) = (clip, track_opt) {
            if !track.frames.is_empty() {
                let mut samples = Vec::with_capacity(track.frames.len());
                for (fi, frame) in track.frames.iter().enumerate() {
                    let pts: Vec<String> = frame.iter().map(|&p| fmt_vec3(p * sc)).collect();
                    samples.push(format!("{indent}        {fi}: [{}],", pts.join(", ")));
                }
                let _ = writeln!(
                    out,
                    "{indent}    point3f[] points.timeSamples = {{\n{}\n{indent}    }}",
                    samples.join("\n")
                );
                if opts.include_velocities && track.frames.len() >= 2 {
                    let dt = (c.duration / ((track.frames.len() - 1) as f64)).max(1e-5);
                    let (vels, accs) = compute_point_vel_acc(&track.frames, dt, c.looped, sc);
                    let mut v_samples = Vec::with_capacity(vels.len());
                    let mut a_samples = Vec::with_capacity(accs.len());
                    for (fi, (vf, af)) in vels.iter().zip(accs.iter()).enumerate() {
                        let vs: Vec<String> = vf.iter().map(|&v| fmt_vec3(v)).collect();
                        let as_: Vec<String> = af.iter().map(|&a| fmt_vec3(a)).collect();
                        v_samples.push(format!("{indent}        {fi}: [{}],", vs.join(", ")));
                        a_samples.push(format!("{indent}        {fi}: [{}],", as_.join(", ")));
                    }
                    let _ = writeln!(
                        out,
                        "{indent}    vector3f[] velocities.timeSamples = {{\n{}\n{indent}    }}",
                        v_samples.join("\n")
                    );
                    let _ = writeln!(
                        out,
                        "{indent}    vector3f[] accelerations.timeSamples = {{\n{}\n{indent}    }}",
                        a_samples.join("\n")
                    );
                }
            }
        } else {
            let pts: Vec<String> = groom
                .guide_rest_cvs
                .iter()
                .flat_map(|s| s.iter().map(|&p| fmt_vec3(p * sc)))
                .collect();
            let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));
        }
        let _ = writeln!(out, "{indent}}}");
    }
}

/// Sanitize arbitrary link/joint names into valid USD SdfPath tokens (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn usd_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for (i, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "prim".into()
    } else {
        out
    }
}

#[inline]
fn clean0(x: f64) -> f64 {
    if x.abs() < 5e-7 { 0.0 } else { x }
}

fn fmt_vec3(v: Vec3) -> String {
    format!("({:.6}, {:.6}, {:.6})", clean0(v.x), clean0(v.y), clean0(v.z))
}

fn fmt_quatf(q: Quat) -> String {
    let q = q.normalize();
    // USD quatf is (real, i, j, k) = (w, x, y, z)
    format!(
        "({:.6}, {:.6}, {:.6}, {:.6})",
        clean0(q.w),
        clean0(q.x),
        clean0(q.y),
        clean0(q.z)
    )
}

/// Format a Transform as a USD row-vector 4x4 matrix4d (translation in row 3).
fn fmt_matrix4d(tf: &Transform, scale_len: f64) -> String {
    let r = tf.rot.to_mat3();
    let p = tf.pos * scale_len;
    let s = tf.scale;
    // USD uses row-vector convention: p' = p * M, so rotation basis vectors are rows 0..2 and translation is row 3.
    let r0 = Vec3::new(r.get(0, 0), r.get(1, 0), r.get(2, 0)) * s.x;
    let r1 = Vec3::new(r.get(0, 1), r.get(1, 1), r.get(2, 1)) * s.y;
    let r2 = Vec3::new(r.get(0, 2), r.get(1, 2), r.get(2, 2)) * s.z;
    format!(
        "( ({:.6}, {:.6}, {:.6}, 0), ({:.6}, {:.6}, {:.6}, 0), ({:.6}, {:.6}, {:.6}, 0), ({:.6}, {:.6}, {:.6}, 1) )",
        r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, p.x, p.y, p.z
    )
}

fn write_mesh_prim(
    out: &mut String,
    indent: &str,
    prim_name: &str,
    mesh: &TriMesh,
    scale_len: f64,
    extra_api: Option<&str>,
    extra_body: Option<&str>,
) {
    let _ = writeln!(out, "{indent}def Mesh \"{prim_name}\" (");
    if let Some(api) = extra_api {
        let _ = writeln!(out, "{indent}    prepend apiSchemas = [{api}]");
    }
    let _ = writeln!(out, "{indent}) {{");
    let counts: Vec<&str> = vec!["3"; mesh.indices.len()];
    let _ = writeln!(
        out,
        "{indent}    int[] faceVertexCounts = [{}]",
        counts.join(", ")
    );
    let idx_strs: Vec<String> = mesh
        .indices
        .iter()
        .map(|t| format!("{}, {}, {}", t[0], t[1], t[2]))
        .collect();
    let _ = writeln!(
        out,
        "{indent}    int[] faceVertexIndices = [{}]",
        idx_strs.join(", ")
    );
    let pts: Vec<String> = mesh
        .positions
        .iter()
        .map(|&p| fmt_vec3(p * scale_len))
        .collect();
    let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));
    let c = mesh.material.base_color;
    let _ = writeln!(
        out,
        "{indent}    color3f[] primvars:displayColor = [({:.3}, {:.3}, {:.3})]",
        c[0], c[1], c[2]
    );
    if let Some(body) = extra_body {
        out.push_str(body);
    }
    let _ = writeln!(out, "{indent}}}");
}

/// Build hierarchical USD joint token paths (e.g., `"pelvis"`, `"pelvis/spine"`, `"pelvis/spine/chest"`)
/// in topological parent-before-child order required by `UsdSkel`.
fn build_skel_paths(rig: &RigGraph, joint_links: &[LinkId]) -> (Vec<String>, Vec<Option<LinkId>>) {
    let mut parent_map: HashMap<LinkId, LinkId> = HashMap::new();
    let (tree_joints, _) = rig.partition_spanning_tree();
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        parent_map.insert(j.child, j.parent);
    }

    let mut paths = Vec::with_capacity(joint_links.len());
    let mut parents = Vec::with_capacity(joint_links.len());

    for &lid in joint_links {
        let mut chain = Vec::new();
        let mut cur = lid;
        let mut guard = 0;
        loop {
            chain.push(usd_token(&rig.links[cur.0].name));
            if let Some(&p) = parent_map.get(&cur) {
                cur = p;
                guard += 1;
                if guard > rig.links.len() {
                    break;
                }
            } else {
                break;
            }
        }
        chain.reverse();
        paths.push(chain.join("/"));
        parents.push(parent_map.get(&lid).copied());
    }
    (paths, parents)
}

/// Emit a complete OpenUSD `.usda` file containing `UsdPhysics` + `mjcPhysics` for rigid mechanisms
/// and `UsdSkel` (`SkelRoot`, `Skeleton`, `SkelAnimation`, `SkelBindingAPI`) for organic skinned rigs.
pub fn emit_usda(rig: &RigGraph, clip: Option<&Clip>, opts: &UsdExportOptions) -> String {
    let mut out = String::with_capacity(8192);
    let root_tok = usd_token(&rig.name);
    let fps = clip.map(|c| c.fps).unwrap_or(60.0);
    let end_frame = clip.map(|c| c.num_frames().saturating_sub(1)).unwrap_or(0);
    let sc = opts.length_scale;

    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    defaultPrim = \"{root_tok}\"");
    let _ = writeln!(
        out,
        "    doc = \"Generated by BoneDry {} (OpenUSD UsdPhysics + mjcPhysics + UsdSkel)\"",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(out, "    metersPerUnit = {:.6}", opts.meters_per_unit);
    let _ = writeln!(out, "    upAxis = \"Z\"");
    let _ = writeln!(out, "    startTimeCode = 0");
    let _ = writeln!(out, "    endTimeCode = {end_frame}");
    let _ = writeln!(out, "    timeCodesPerSecond = {:.3}", fps);
    let _ = writeln!(out, ")\n");

    let has_skel = opts.include_skel && !rig.skinned_meshes.is_empty();
    let root_type = if has_skel { "SkelRoot" } else { "Xform" };

    let _ = writeln!(out, "def {root_type} \"{root_tok}\" {{");

    // -------------------------------------------------------------------------
    // A. UsdSkel Section (Organic Skinned Characters)
    // -------------------------------------------------------------------------
    if has_skel {
        for (si, sm) in rig.skinned_meshes.iter().enumerate() {
            let skel_name = format!("Skeleton_{si}");
            let anim_name = format!("Anim_{si}");
            let (joint_paths, joint_parents) = build_skel_paths(rig, &sm.joint_links);

            let _ = writeln!(out, "    def Skeleton \"{skel_name}\" {{");
            let j_tokens: Vec<String> = joint_paths.iter().map(|p| format!("\"{p}\"")).collect();
            let _ = writeln!(out, "        uniform token[] joints = [{}]", j_tokens.join(", "));

            // bindTransforms (world space in SkelRoot) & restTransforms (parent-local)
            let mut bind_mats = Vec::with_capacity(sm.joint_links.len());
            let mut rest_mats = Vec::with_capacity(sm.joint_links.len());
            for (ji, &lid) in sm.joint_links.iter().enumerate() {
                let w_tf = rig.links[lid.0].rest_world;
                bind_mats.push(fmt_matrix4d(&w_tf, sc));
                let local_tf = if let Some(pid) = joint_parents[ji] {
                    rig.links[pid.0].rest_world.inverse_rigid().compose(&w_tf)
                } else {
                    w_tf
                };
                rest_mats.push(fmt_matrix4d(&local_tf, sc));
            }
            let _ = writeln!(
                out,
                "        uniform matrix4d[] bindTransforms = [\n            {}\n        ]",
                bind_mats.join(",\n            ")
            );
            let _ = writeln!(
                out,
                "        uniform matrix4d[] restTransforms = [\n            {}\n        ]",
                rest_mats.join(",\n            ")
            );

            // Optional SkelAnimation
            if let Some(c) = clip {
                let _ = writeln!(out, "        rel skel:animationSource = </{root_tok}/{skel_name}/{anim_name}>");
                let _ = writeln!(out, "        def SkelAnimation \"{anim_name}\" {{");
                let _ = writeln!(out, "            uniform token[] joints = [{}]", j_tokens.join(", "));

                let shutter_samples = build_shutter_samples(c, opts);
                let mut t_samples = Vec::with_capacity(shutter_samples.len());
                let mut r_samples = Vec::with_capacity(shutter_samples.len());
                let mut s_samples = Vec::with_capacity(shutter_samples.len());

                for &(tc, t) in &shutter_samples {
                    let world_poses = c.sample_all_links(rig, t);
                    let mut frame_t = Vec::with_capacity(sm.joint_links.len());
                    let mut frame_r = Vec::with_capacity(sm.joint_links.len());
                    let mut frame_s = Vec::with_capacity(sm.joint_links.len());

                    for (ji, &lid) in sm.joint_links.iter().enumerate() {
                        let w_tf = world_poses[lid.0];
                        let loc = if let Some(pid) = joint_parents[ji] {
                            world_poses[pid.0].inverse_rigid().compose(&w_tf)
                        } else {
                            w_tf
                        };
                        frame_t.push(fmt_vec3(loc.pos * sc));
                        frame_r.push(fmt_quatf(loc.rot));
                        frame_s.push(fmt_vec3(loc.scale));
                    }
                    let tc_s = fmt_timecode(tc);
                    t_samples.push(format!("                {tc_s}: [{}],", frame_t.join(", ")));
                    r_samples.push(format!("                {tc_s}: [{}],", frame_r.join(", ")));
                    s_samples.push(format!("                {tc_s}: [{}],", frame_s.join(", ")));
                }
                let _ = writeln!(out, "            float3[] translations.timeSamples = {{\n{}\n            }}", t_samples.join("\n"));
                let _ = writeln!(out, "            quatf[] rotations.timeSamples = {{\n{}\n            }}", r_samples.join("\n"));
                let _ = writeln!(out, "            half3[] scales.timeSamples = {{\n{}\n            }}", s_samples.join("\n"));
                let _ = writeln!(out, "        }}");
            }
            let _ = writeln!(out, "    }}");

            // Skinned Mesh with SkelBindingAPI
            let mut extra = String::new();
            let _ = writeln!(extra, "        rel skel:skeleton = </{root_tok}/{skel_name}>");
            let j_flat: Vec<String> = sm
                .joints
                .iter()
                .map(|j| format!("{}, {}, {}, {}", j[0], j[1], j[2], j[3]))
                .collect();
            let w_flat: Vec<String> = sm
                .weights
                .iter()
                .map(|w| format!("{:.5}, {:.5}, {:.5}, {:.5}", w[0], w[1], w[2], w[3]))
                .collect();
            let _ = writeln!(
                extra,
                "        int[] primvars:skel:jointIndices = [{}] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )",
                j_flat.join(", ")
            );
            let _ = writeln!(
                extra,
                "        float[] primvars:skel:jointWeights = [{}] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )",
                w_flat.join(", ")
            );
            let _ = writeln!(
                extra,
                "        matrix4d primvars:skel:geomBindTransform = {}",
                fmt_matrix4d(&sm.rest_world, sc)
            );
            let sm_tok = usd_token(&sm.name);
            write_mesh_prim(
                &mut out,
                "    ",
                &sm_tok,
                &sm.mesh,
                sc,
                Some("\"SkelBindingAPI\""),
                Some(&extra),
            );
        }
    }

    // -------------------------------------------------------------------------
    // B. UsdPhysics + mjcPhysics Section (Rigid Mechanical & Robotics)
    // -------------------------------------------------------------------------
    if opts.include_physics && rig.skinned_meshes.is_empty() {
        let _ = writeln!(out, "    def PhysicsScene \"PhysicsScene\" {{");
        let _ = writeln!(out, "        vector3f physics:gravityDirection = (0, 0, -1)");
        let _ = writeln!(out, "        float physics:gravityMagnitude = 9.81");
        let _ = writeln!(out, "    }}");

        // Rigid links
        for link in &rig.links {
            let ltok = usd_token(&link.name);
            let mp = &link.inertial;
            let _ = writeln!(out, "    def Xform \"{ltok}\" (");
            let _ = writeln!(
                out,
                "        prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]"
            );
            let _ = writeln!(out, "    ) {{");
            let _ = writeln!(out, "        bool physics:kinematicEnabled = {}", link.is_static);
            let _ = writeln!(out, "        float physics:mass = {:.6}", mp.mass.max(1e-6));
            let _ = writeln!(
                out,
                "        point3f physics:centerOfMass = {}",
                fmt_vec3(mp.com_local * sc)
            );
            let sc2 = sc * sc;
            let _ = writeln!(
                out,
                "        float3 physics:diagonalInertia = {}",
                fmt_vec3(mp.diag_inertia * sc2)
            );
            let _ = writeln!(
                out,
                "        quatf physics:principalAxes = {}",
                fmt_quatf(mp.principal_quat)
            );

            // Rest or time-sampled transform
            let _ = writeln!(
                out,
                "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
            );
            if let Some(c) = clip {
                if c.link_tracks.iter().any(|t| t.link_id == link.id) {
                    let shutter_samples = build_shutter_samples(c, opts);
                    let mut t_s = Vec::with_capacity(shutter_samples.len());
                    let mut r_s = Vec::with_capacity(shutter_samples.len());
                    for &(tc, t) in &shutter_samples {
                        let tf = c.sample_link_pose(link.id, t).unwrap_or(link.rest_world);
                        let tc_s = fmt_timecode(tc);
                        t_s.push(format!("            {tc_s}: {},", fmt_vec3(tf.pos * sc)));
                        r_s.push(format!("            {tc_s}: {},", fmt_quatf(tf.rot)));
                    }
                    let _ = writeln!(out, "        double3 xformOp:translate.timeSamples = {{\n{}\n        }}", t_s.join("\n"));
                    let _ = writeln!(out, "        quatf xformOp:orient.timeSamples = {{\n{}\n        }}", r_s.join("\n"));
                } else {
                    let _ = writeln!(out, "        double3 xformOp:translate = {}", fmt_vec3(link.rest_world.pos * sc));
                    let _ = writeln!(out, "        quatf xformOp:orient = {}", fmt_quatf(link.rest_world.rot));
                }
            } else {
                let _ = writeln!(out, "        double3 xformOp:translate = {}", fmt_vec3(link.rest_world.pos * sc));
                let _ = writeln!(out, "        quatf xformOp:orient = {}", fmt_quatf(link.rest_world.rot));
            }

            if let Some(ref mesh) = link.mesh {
                if link.collision_hulls.is_empty() {
                    write_mesh_prim(
                        &mut out,
                        "        ",
                        &format!("mesh_{ltok}"),
                        mesh,
                        sc,
                        Some("\"PhysicsCollisionAPI\""),
                        None,
                    );
                } else {
                    // Pure visual mesh + explicit Hullyeah UCX_* convex hull collision prims
                    write_mesh_prim(
                        &mut out,
                        "        ",
                        &format!("mesh_{ltok}"),
                        mesh,
                        sc,
                        None,
                        None,
                    );
                    for (hi, hull) in link.collision_hulls.iter().enumerate() {
                        let extra = "            uniform token physics:approximation = \"convexHull\"\n            uniform token purpose = \"guide\"\n";
                        write_mesh_prim(
                            &mut out,
                            "        ",
                            &format!("UCX_{ltok}_{hi:02}"),
                            hull,
                            sc,
                            Some("\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\""),
                            Some(extra),
                        );
                    }
                }
            }
            let _ = writeln!(out, "    }}");
        }

        // Joints (including closed-loop joints — natively supported by UsdPhysics!)
        let _ = writeln!(out, "    def Scope \"Joints\" {{");
        for j in &rig.joints {
            let jtok = usd_token(&j.name);
            let p_tok = usd_token(&rig.links[j.parent.0].name);
            let c_tok = usd_token(&rig.links[j.child.0].name);

            let (usd_jtype, axis_tok, limits) = match j.kind {
                JointKind::Fixed => ("PhysicsFixedJoint", None, None),
                JointKind::Hinge { axis, range } => {
                    let ax = dominant_axis_token(axis);
                    (
                        "PhysicsRevoluteJoint",
                        Some(ax),
                        range.map(|(lo, hi)| (lo.to_degrees(), hi.to_degrees())),
                    )
                }
                JointKind::Slider { axis, range } => {
                    let ax = dominant_axis_token(axis);
                    (
                        "PhysicsPrismaticJoint",
                        Some(ax),
                        range.map(|(lo, hi)| (lo * sc, hi * sc)),
                    )
                }
                JointKind::Ball { swing_limit, .. } => (
                    "PhysicsSphericalJoint",
                    Some("Z"),
                    swing_limit.map(|s| (-s.to_degrees(), s.to_degrees())),
                ),
            };

            let _ = writeln!(out, "        def {usd_jtype} \"{jtok}\" {{");
            let _ = writeln!(out, "            rel physics:body0 = </{root_tok}/{p_tok}>");
            let _ = writeln!(out, "            rel physics:body1 = </{root_tok}/{c_tok}>");
            let _ = writeln!(
                out,
                "            point3f physics:localPos0 = {}",
                fmt_vec3(j.anchor_parent * sc)
            );
            let _ = writeln!(
                out,
                "            point3f physics:localPos1 = {}",
                fmt_vec3(j.anchor_child * sc)
            );
            if let Some(ax) = axis_tok {
                let _ = writeln!(out, "            uniform token physics:axis = \"{ax}\"");
            }
            if let Some((lo, hi)) = limits {
                let _ = writeln!(out, "            float physics:lowerLimit = {:.6}", lo);
                let _ = writeln!(out, "            float physics:upperLimit = {:.6}", hi);
            }
            let _ = writeln!(out, "            custom float mjc:damping = {:.4}", j.damping);
            if j.armature > 0.0 {
                let _ = writeln!(out, "            custom float mjc:armature = {:.6}", j.armature);
            }
            if j.is_loop_closure {
                let _ = writeln!(out, "            custom bool bonedry:isLoopClosure = true");
            }
            let _ = writeln!(out, "        }}");
        }

        // Equality constraints & mjcPhysics gear ratios / closed-loop connects
        for eq in &rig.equalities {
            match eq {
                EqualityConstraint::Connect { name, link_a, anchor_a, link_b, anchor_b, .. } => {
                    let etok = usd_token(name);
                    let atok = usd_token(&rig.links[link_a.0].name);
                    let btok = usd_token(&rig.links[link_b.0].name);
                    let _ = writeln!(out, "        def PhysicsSphericalJoint \"eq_{etok}\" {{");
                    let _ = writeln!(out, "            rel physics:body0 = </{root_tok}/{atok}>");
                    let _ = writeln!(out, "            rel physics:body1 = </{root_tok}/{btok}>");
                    let _ = writeln!(out, "            point3f physics:localPos0 = {}", fmt_vec3(*anchor_a * sc));
                    let _ = writeln!(out, "            point3f physics:localPos1 = {}", fmt_vec3(*anchor_b * sc));
                    let _ = writeln!(out, "            custom bool bonedry:isLoopClosure = true");
                    let _ = writeln!(out, "        }}");
                }
                EqualityConstraint::Weld { name, link_a, anchor_a, link_b, anchor_b, .. } => {
                    let etok = usd_token(name);
                    let atok = usd_token(&rig.links[link_a.0].name);
                    let btok = usd_token(&rig.links[link_b.0].name);
                    let _ = writeln!(out, "        def PhysicsFixedJoint \"eq_{etok}\" {{");
                    let _ = writeln!(out, "            rel physics:body0 = </{root_tok}/{atok}>");
                    let _ = writeln!(out, "            rel physics:body1 = </{root_tok}/{btok}>");
                    let _ = writeln!(out, "            point3f physics:localPos0 = {}", fmt_vec3(*anchor_a * sc));
                    let _ = writeln!(out, "            point3f physics:localPos1 = {}", fmt_vec3(*anchor_b * sc));
                    let _ = writeln!(out, "        }}");
                }
                EqualityConstraint::GearCouple {
                    name,
                    master_joint,
                    slave_joint,
                    ratio,
                    phase_offset,
                    ..
                } => {
                    let etok = usd_token(name);
                    let mtok = usd_token(&rig.joints[master_joint.0].name);
                    let stok = usd_token(&rig.joints[slave_joint.0].name);
                    let _ = writeln!(out, "        def \"mjc_gear_{etok}\" {{");
                    let _ = writeln!(out, "            rel mjc:masterJoint = </{root_tok}/Joints/{mtok}>");
                    let _ = writeln!(out, "            rel mjc:slaveJoint = </{root_tok}/Joints/{stok}>");
                    let _ = writeln!(out, "            custom float mjc:gearRatio = {:.6}", ratio);
                    let _ = writeln!(out, "            custom float mjc:phaseOffset = {:.6}", phase_offset);
                    let _ = writeln!(out, "        }}");
                }
            }
        }

        // Spatial tendons (mjcPhysics)
        for td in &rig.tendons {
            let ttok = usd_token(&td.name);
            let via_bodies: Vec<String> = td
                .via_sites
                .iter()
                .map(|(lid, _)| format!("</{root_tok}/{}>", usd_token(&rig.links[lid.0].name)))
                .collect();
            let _ = writeln!(out, "        def \"mjc_tendon_{ttok}\" {{");
            let _ = writeln!(out, "            rel mjc:tendon:viaBodies = [{}]", via_bodies.join(", "));
            let _ = writeln!(out, "            custom float mjc:stiffness = {:.4}", td.stiffness);
            let _ = writeln!(out, "            custom float mjc:damping = {:.4}", td.damping);
            let _ = writeln!(out, "        }}");
        }
        let _ = writeln!(out, "    }}");
    }

    // Export 3D XPBD cloth garments & guide-driven groom BasisCurves with motion-blur velocities
    write_cfx_prims(&mut out, "    ", rig, clip, opts);

    let _ = writeln!(out, "}}");
    out
}

/// Emit Pixar-AOUSD-style modular layered USD composition (`(root_usda, rig_usda, anim_usda, cfx_usda)`):
/// - `rig_usda`: static Skeleton + bound meshes / UsdPhysics rigid bodies & joints
/// - `anim_usda`: sparse `over` overrides for `SkelAnimation` or rigid `xformOp.timeSamples`
/// - `cfx_usda`: `over` overrides for XPBD cloth `Mesh` & `UsdGeomBasisCurves` groom with velocities
/// - `root_usda`: assembly root referencing `[cfx, anim, rig]` via `subLayers`
pub fn emit_layered_usda(
    rig: &RigGraph,
    clip: Option<&Clip>,
    stem_filename: &str,
    opts: &UsdExportOptions,
) -> (String, String, String, String) {
    let root_tok = usd_token(&rig.name);
    let fps = clip.map(|c| c.fps).unwrap_or(60.0);
    let end_frame = clip.map(|c| c.num_frames().saturating_sub(1)).unwrap_or(0);
    let sc = opts.length_scale;

    // 1. Static rig layer (no clip animation, no CFX)
    let mut rig_only = rig.clone();
    rig_only.cloths.clear();
    rig_only.grooms.clear();
    let rig_usda = emit_usda(&rig_only, None, opts);

    // 2. Sparse animation override layer
    let mut anim_usda = String::with_capacity(4096);
    let _ = writeln!(anim_usda, "#usda 1.0");
    let _ = writeln!(anim_usda, "(");
    let _ = writeln!(anim_usda, "    defaultPrim = \"{root_tok}\"");
    let _ = writeln!(anim_usda, "    doc = \"BoneDry USD Animation Layer (sparse overrides)\"");
    let _ = writeln!(anim_usda, "    metersPerUnit = {:.6}", opts.meters_per_unit);
    let _ = writeln!(anim_usda, "    upAxis = \"Z\"");
    let _ = writeln!(anim_usda, "    startTimeCode = 0");
    let _ = writeln!(anim_usda, "    endTimeCode = {end_frame}");
    let _ = writeln!(anim_usda, "    timeCodesPerSecond = {:.3}", fps);
    let _ = writeln!(anim_usda, ")\n");
    let _ = writeln!(anim_usda, "over \"{root_tok}\" {{");
    if let Some(c) = clip {
        let shutter_samples = build_shutter_samples(c, opts);
        if opts.include_skel && !rig.skinned_meshes.is_empty() {
            for (si, sm) in rig.skinned_meshes.iter().enumerate() {
                let skel_name = format!("Skeleton_{si}");
                let anim_name = format!("Anim_{si}");
                let (joint_paths, joint_parents) = build_skel_paths(rig, &sm.joint_links);
                let j_tokens: Vec<String> = joint_paths.iter().map(|p| format!("\"{p}\"")).collect();
                let _ = writeln!(anim_usda, "    over \"{skel_name}\" {{");
                let _ = writeln!(anim_usda, "        rel skel:animationSource = </{root_tok}/{skel_name}/{anim_name}>");
                let _ = writeln!(anim_usda, "        def SkelAnimation \"{anim_name}\" {{");
                let _ = writeln!(anim_usda, "            uniform token[] joints = [{}]", j_tokens.join(", "));
                let mut t_samples = Vec::with_capacity(shutter_samples.len());
                let mut r_samples = Vec::with_capacity(shutter_samples.len());
                let mut s_samples = Vec::with_capacity(shutter_samples.len());
                for &(tc, t) in &shutter_samples {
                    let world_poses = c.sample_all_links(rig, t);
                    let mut ft = Vec::with_capacity(sm.joint_links.len());
                    let mut fr = Vec::with_capacity(sm.joint_links.len());
                    let mut fs = Vec::with_capacity(sm.joint_links.len());
                    for (ji, &lid) in sm.joint_links.iter().enumerate() {
                        let w_tf = world_poses[lid.0];
                        let loc = if let Some(pid) = joint_parents[ji] {
                            world_poses[pid.0].inverse_rigid().compose(&w_tf)
                        } else {
                            w_tf
                        };
                        ft.push(fmt_vec3(loc.pos * sc));
                        fr.push(fmt_quatf(loc.rot));
                        fs.push(fmt_vec3(loc.scale));
                    }
                    let tc_s = fmt_timecode(tc);
                    t_samples.push(format!("                {tc_s}: [{}],", ft.join(", ")));
                    r_samples.push(format!("                {tc_s}: [{}],", fr.join(", ")));
                    s_samples.push(format!("                {tc_s}: [{}],", fs.join(", ")));
                }
                let _ = writeln!(anim_usda, "            float3[] translations.timeSamples = {{\n{}\n            }}", t_samples.join("\n"));
                let _ = writeln!(anim_usda, "            quatf[] rotations.timeSamples = {{\n{}\n            }}", r_samples.join("\n"));
                let _ = writeln!(anim_usda, "            half3[] scales.timeSamples = {{\n{}\n            }}", s_samples.join("\n"));
                let _ = writeln!(anim_usda, "        }}");
                let _ = writeln!(anim_usda, "    }}");
            }
        } else {
            for link in &rig.links {
                if !c.link_tracks.iter().any(|t| t.link_id == link.id) {
                    continue;
                }
                let ltok = usd_token(&link.name);
                let _ = writeln!(anim_usda, "    over \"{ltok}\" {{");
                let mut t_s = Vec::with_capacity(shutter_samples.len());
                let mut r_s = Vec::with_capacity(shutter_samples.len());
                for &(tc, t) in &shutter_samples {
                    let tf = c.sample_link_pose(link.id, t).unwrap_or(link.rest_world);
                    let tc_s = fmt_timecode(tc);
                    t_s.push(format!("            {tc_s}: {},", fmt_vec3(tf.pos * sc)));
                    r_s.push(format!("            {tc_s}: {},", fmt_quatf(tf.rot)));
                }
                let _ = writeln!(anim_usda, "        double3 xformOp:translate.timeSamples = {{\n{}\n        }}", t_s.join("\n"));
                let _ = writeln!(anim_usda, "        quatf xformOp:orient.timeSamples = {{\n{}\n        }}", r_s.join("\n"));
                let _ = writeln!(anim_usda, "    }}");
            }
        }
    }
    let _ = writeln!(anim_usda, "}}");

    // 3. CFX override layer (XPBD cloth + UsdGeomBasisCurves groom + velocities/accelerations)
    let mut cfx_usda = String::with_capacity(4096);
    let _ = writeln!(cfx_usda, "#usda 1.0");
    let _ = writeln!(cfx_usda, "(");
    let _ = writeln!(cfx_usda, "    defaultPrim = \"{root_tok}\"");
    let _ = writeln!(cfx_usda, "    doc = \"BoneDry USD CFX Layer (cloth, groom curves & motion-blur velocities)\"");
    let _ = writeln!(cfx_usda, "    metersPerUnit = {:.6}", opts.meters_per_unit);
    let _ = writeln!(cfx_usda, "    upAxis = \"Z\"");
    let _ = writeln!(cfx_usda, "    startTimeCode = 0");
    let _ = writeln!(cfx_usda, "    endTimeCode = {end_frame}");
    let _ = writeln!(cfx_usda, "    timeCodesPerSecond = {:.3}", fps);
    let _ = writeln!(cfx_usda, ")\n");
    let _ = writeln!(cfx_usda, "over \"{root_tok}\" {{");
    write_cfx_prims(&mut cfx_usda, "    ", rig, clip, opts);
    let _ = writeln!(cfx_usda, "}}");

    // 4. Root assembly layer composing subLayers in strongest-to-weakest LIVRPS order
    let mut root_usda = String::with_capacity(512);
    let _ = writeln!(root_usda, "#usda 1.0");
    let _ = writeln!(root_usda, "(");
    let _ = writeln!(root_usda, "    defaultPrim = \"{root_tok}\"");
    let _ = writeln!(root_usda, "    doc = \"BoneDry Layered OpenUSD Shot Composition (cfx > anim > rig)\"");
    let _ = writeln!(root_usda, "    metersPerUnit = {:.6}", opts.meters_per_unit);
    let _ = writeln!(root_usda, "    upAxis = \"Z\"");
    let _ = writeln!(root_usda, "    startTimeCode = 0");
    let _ = writeln!(root_usda, "    endTimeCode = {end_frame}");
    let _ = writeln!(root_usda, "    timeCodesPerSecond = {:.3}", fps);
    let _ = writeln!(root_usda, "    subLayers = [");
    let _ = writeln!(root_usda, "        @./{stem_filename}_cfx.usda@,");
    let _ = writeln!(root_usda, "        @./{stem_filename}_anim.usda@,");
    let _ = writeln!(root_usda, "        @./{stem_filename}_rig.usda@");
    let _ = writeln!(root_usda, "    ]");
    let _ = writeln!(root_usda, ")");

    (root_usda, rig_usda, anim_usda, cfx_usda)
}

fn dominant_axis_token(axis: Vec3) -> &'static str {
    let a = axis.abs();
    if a.x >= a.y && a.x >= a.z {
        "X"
    } else if a.y >= a.z {
        "Y"
    } else {
        "Z"
    }
}

pub struct UsdaExporter;

impl ExporterAddon for UsdaExporter {
    fn id(&self) -> &str {
        "usd.usda"
    }

    fn extensions(&self) -> &[&str] {
        &[".usda", ".usd"]
    }

    fn export(&self, ctx: &ExportContext<'_>) -> Result<Vec<ExportArtifact>, String> {
        let usda = emit_usda(ctx.rig, ctx.clip, &UsdExportOptions::default());
        Ok(vec![ExportArtifact {
            path: ctx.requested_path.clone(),
            bytes: usda.into_bytes(),
            mime: "text/plain".into(),
        }])
    }
}

/// Modular Pixar-AOUSD-style layered USD exporter emitting `<stem>.layered.usda` +
/// `<stem>_rig.usda`, `<stem>_anim.usda`, and `<stem>_cfx.usda` sublayers.
pub struct LayeredUsdaExporter;

impl ExporterAddon for LayeredUsdaExporter {
    fn id(&self) -> &str {
        "usd.layered"
    }

    fn extensions(&self) -> &[&str] {
        &[".layered.usda"]
    }

    fn export(&self, ctx: &ExportContext<'_>) -> Result<Vec<ExportArtifact>, String> {
        let req_str = ctx.requested_path.to_string_lossy();
        let base_path = req_str.strip_suffix(".layered.usda").unwrap_or(&req_str);
        let stem_filename = base_path
            .rsplit(['/', '\\'])
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("shot");
        let (root_usda, rig_usda, anim_usda, cfx_usda) =
            emit_layered_usda(ctx.rig, ctx.clip, stem_filename, &UsdExportOptions::default());
        Ok(vec![
            ExportArtifact {
                path: ctx.requested_path.clone(),
                bytes: root_usda.into_bytes(),
                mime: "text/plain".into(),
            },
            ExportArtifact {
                path: std::path::PathBuf::from(format!("{base_path}_rig.usda")),
                bytes: rig_usda.into_bytes(),
                mime: "text/plain".into(),
            },
            ExportArtifact {
                path: std::path::PathBuf::from(format!("{base_path}_anim.usda")),
                bytes: anim_usda.into_bytes(),
                mime: "text/plain".into(),
            },
            ExportArtifact {
                path: std::path::PathBuf::from(format!("{base_path}_cfx.usda")),
                bytes: cfx_usda.into_bytes(),
                mime: "text/plain".into(),
            },
        ])
    }
}
