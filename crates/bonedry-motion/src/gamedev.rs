//! 3D Gamedev Action, Combat, Pose-Mirroring, Upper-Body Layering & Root-Motion Generators.
//!
//! LOCAL PATCH (agentrig fork) - see `LOCAL_PATCHES.md` at the repo root. `eval_tree_world_3d`
//! in this file diverges from upstream `wrong-nebula/bonedry` and must stay in sync with the
//! copy in `traversal.rs`. Do not open a pull request against the upstream repository.

use crate::locomotion::{generate_walk_cycle, StrideWheelConfig};
use bonedry_core::{
    AnimEvent, Clip, HitboxKind, HitboxWindow3D, LinkId, LinkTrack, Quat, RigGraph,
    RootMotionMode, SmearArc3D, Transform, Vec3,
};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

fn smoothstep5(s: f64) -> f64 {
    let x = s.clamp(0.0, 1.0);
    x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
}

fn eval_tree_world_3d(rig: &RigGraph, local_deltas: &HashMap<LinkId, (Vec3, Quat)>) -> Vec<Transform> {
    let (tree_joints, _) = rig.partition_spanning_tree();
    let mut parent_of: HashMap<LinkId, LinkId> = HashMap::new();
    let mut children_of: HashMap<LinkId, Vec<LinkId>> = HashMap::new();
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        parent_of.insert(j.child, j.parent);
        children_of.entry(j.parent).or_default().push(j.child);
    }

    let mut poses: Vec<Transform> = rig.links.iter().map(|l| l.rest_world).collect();
    let mut stack = vec![rig.root];
    let mut visited = vec![false; rig.links.len()];
    if !rig.links.is_empty() {
        visited[rig.root.0] = true;
    }
    while let Some(lid) = stack.pop() {
        let rest_w = rig.links[lid.0].rest_world;
        let (dp, dq) = local_deltas
            .get(&lid)
            .copied()
            .unwrap_or((Vec3::ZERO, Quat::IDENTITY));
        let cur_w = if let Some(&pid) = parent_of.get(&lid) {
            let parent_rest = rig.links[pid.0].rest_world;
            let rest_local = parent_rest.inverse_rigid().compose(&rest_w);
            // Apply world-space rotation delta `dq` around the joint's rest pivot by
            // conjugating into the parent rest frame and pre-multiplying onto `rest_local.rot`.
            // Post-multiplying in the child's local frame inverts world Y/Z axes on downward-
            // hanging limb bones (whose rest rotation is ~150-180 deg around X), causing
            // forward swings (`-Y` pitch) to slash backward behind the shoulder.
            let dq_in_parent = parent_rest.rot.conjugate().mul(dq).mul(parent_rest.rot);
            // LOCAL PATCH (agentrig fork) - the translation delta is authored in the same
            // character/world frame as the rotation delta, so it gets the same conjugation.
            // Without it the two halves of the delta would be read in different frames and
            // a link under a rotated parent would drift sideways instead of forward.
            let dp_in_parent = parent_rest.rot.conjugate().rotate_vec3(dp);
            let mod_local = Transform {
                pos: rest_local.pos + dp_in_parent,
                rot: dq_in_parent.mul(rest_local.rot).normalize(),
                scale: rest_local.scale,
            };
            poses[pid.0].compose(&mod_local)
        } else {
            Transform {
                pos: rest_w.pos + dp,
                rot: dq.mul(rest_w.rot).normalize(),
                scale: rest_w.scale,
            }
        };
        poses[lid.0] = cur_w;
        if let Some(ch) = children_of.get(&lid) {
            for &c in ch {
                if !visited[c.0] {
                    visited[c.0] = true;
                    stack.push(c);
                }
            }
        }
    }
    poses
}

fn push_poses_3d(tracks: &mut [LinkTrack], poses: &[Transform]) {
    for (tr, tf) in tracks.iter_mut().zip(poses.iter()) {
        tr.positions.push(tf.pos);
        tr.rotations.push(tf.rot);
        tr.scales.push(tf.scale);
    }
}

fn init_tracks_3d(rig: &RigGraph, n: usize) -> Vec<LinkTrack> {
    rig.links
        .iter()
        .map(|l| LinkTrack {
            link_id: l.id,
            link_name: l.name.clone(),
            positions: Vec::with_capacity(n),
            rotations: Vec::with_capacity(n),
            scales: Vec::with_capacity(n),
        })
        .collect()
}

/// Generate a seamless looping 3D organic breathing & micro-sway idle clip.
#[must_use]
pub fn generate_idle_breathe_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    duration: f64,
    fps: f64,
    amplitude: f64,
) -> Clip {
    let mut clip = Clip::new(name, duration.max(0.5), fps, true);
    let n = clip.num_frames();
    let mut tracks = init_tracks_3d(rig, n);
    let amp = amplitude.clamp(0.1, 3.0);

    let pelvis = rig.link_id("pelvis").unwrap_or(rig.root);
    let spine = rig.link_id("spine");
    let chest = rig.link_id("chest");
    let head = rig.link_id("head");
    let arm_l = rig.link_id("upper_arm_L");
    let arm_r = rig.link_id("upper_arm_R");

    for fi in 0..n {
        let u = (fi as f64) / ((n - 1).max(1) as f64);
        let th = 2.0 * PI * u;
        let breath = th.sin();
        let sway = (th * 0.5).sin();
        let mut d: HashMap<LinkId, (Vec3, Quat)> = HashMap::new();
        d.insert(
            pelvis,
            (
                Vec3::new(0.0, 0.008 * amp * sway, 0.010 * amp * breath),
                Quat::from_axis_angle(Vec3::X, 0.018 * amp * sway),
            ),
        );
        if let Some(s) = spine {
            d.insert(s, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -0.028 * amp * breath)));
        }
        if let Some(c) = chest {
            d.insert(
                c,
                (
                    Vec3::new(0.0, 0.0, 0.006 * amp * breath),
                    Quat::from_axis_angle(Vec3::Y, -0.032 * amp * breath),
                ),
            );
        }
        if let Some(h) = head {
            d.insert(h, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.045 * amp * breath)));
        }
        if let Some(al) = arm_l {
            d.insert(al, (Vec3::ZERO, Quat::from_axis_angle(Vec3::X, -0.04 * amp * breath)));
        }
        if let Some(ar) = arm_r {
            d.insert(ar, (Vec3::ZERO, Quat::from_axis_angle(Vec3::X, 0.04 * amp * breath)));
        }
        let poses = eval_tree_world_3d(rig, &d);
        push_poses_3d(&mut tracks, &poses);
    }

    clip.link_tracks = tracks;
    crate::polish::apply_foot_lock_3d(rig, &mut clip, 0.12);
    crate::polish::apply_motion_polish_3d(rig, &mut clip, 2);
    crate::polish::apply_foot_lock_3d(rig, &mut clip, 0.12);
    clip
}

/// Generate an athletic 3D run cycle with forward lean and automatic footstep gameplay events.
#[must_use]
pub fn generate_run_cycle_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    fps: f64,
    speed: f64,
    stride: f64,
) -> Clip {
    let mut clip = generate_walk_cycle(
        rig,
        name,
        fps,
        &StrideWheelConfig {
            speed_mps: speed.max(1.5),
            stride_length_m: stride.max(0.8),
            step_height_m: 0.16,
            bounce_m: 0.055,
            lean_gain: 0.14,
            arm_swing_rad: 0.78,
            ..StrideWheelConfig::default()
        },
    );
    clip.events.push(AnimEvent {
        time: clip.duration * 0.25,
        name: "footstep_L".into(),
        value: Some("run".into()),
    });
    clip.events.push(AnimEvent {
        time: clip.duration * 0.75,
        name: "footstep_R".into(),
        value: Some("run".into()),
    });
    clip
}

/// Generate a 4-beat 3D melee swing attack (anticipation -> active strike -> hitstop -> recovery)
/// with automatic gameplay events, active weapon hitbox window, and weapon smear ribbon.
#[must_use]
pub fn generate_swing_attack_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    duration: f64,
    fps: f64,
    arm: &str,
    damage: f64,
    reach_radius: f64,
) -> Clip {
    let dur = duration.max(0.35);
    let mut clip = Clip::new(name, dur, fps, false);
    let n = clip.num_frames();
    let mut tracks = init_tracks_3d(rig, n);

    let is_left = arm.eq_ignore_ascii_case("left") || arm.eq_ignore_ascii_case("l");
    let sign = if is_left { -1.0 } else { 1.0 };
    let strike_uarm = rig.link_id(if is_left { "upper_arm_L" } else { "upper_arm_R" });
    let strike_farm = rig.link_id(if is_left { "forearm_L" } else { "forearm_R" });
    let off_uarm = rig.link_id(if is_left { "upper_arm_R" } else { "upper_arm_L" });
    let spine = rig.link_id("spine");
    let chest = rig.link_id("chest");
    let head = rig.link_id("head");
    let pelvis = rig.link_id("pelvis").unwrap_or(rig.root);

    let t_wind = 0.24;
    let t_strike = 0.54;
    let t_hitstop = 0.64;

    for fi in 0..n {
        let u = (fi as f64) / ((n - 1).max(1) as f64);
        // Swing scalar s in [-1.0 (full windup), +1.15 (full strike follow-through), 0.0 (ready)]
        let (swing, lunge) = if u < t_wind {
            let k = smoothstep5(u / t_wind);
            (-k, -0.35 * k)
        } else if u < t_strike {
            let k = smoothstep5((u - t_wind) / (t_strike - t_wind));
            (-1.0 + 2.15 * k, -0.35 + 1.35 * k)
        } else if u < t_hitstop {
            let k = smoothstep5((u - t_strike) / (t_hitstop - t_strike));
            (1.15 + 0.04 * k, 1.0 - 0.05 * k)
        } else {
            let k = smoothstep5((u - t_hitstop) / (1.0 - t_hitstop));
            (1.19 * (1.0 - k), 0.95 * (1.0 - k))
        };

        let mut d: HashMap<LinkId, (Vec3, Quat)> = HashMap::new();
        let lunge_mag = (lunge * lunge + 0.02).sqrt() - (0.02_f64).sqrt();
        d.insert(
            pelvis,
            (
                Vec3::new(0.08 * lunge, 0.0, -0.04 * lunge_mag),
                Quat::from_axis_angle(Vec3::Z, sign * 0.24 * swing),
            ),
        );
        if let Some(s) = spine {
            d.insert(
                s,
                (
                    Vec3::ZERO,
                    Quat::from_axis_angle(Vec3::Z, sign * 0.28 * swing)
                        .mul(Quat::from_axis_angle(Vec3::Y, 0.14 * lunge)),
                ),
            );
        }
        if let Some(c) = chest {
            d.insert(
                c,
                (
                    Vec3::ZERO,
                    Quat::from_axis_angle(Vec3::Z, sign * 0.34 * swing)
                        .mul(Quat::from_axis_angle(Vec3::Y, 0.12 * lunge)),
                ),
            );
        }
        if let Some(h) = head {
            d.insert(h, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Z, -sign * 0.52 * swing)));
        }
        if let Some(ua) = strike_uarm {
            let pitch = -1.20 * swing - 0.35;
            let yaw = sign * (0.55 * swing);
            d.insert(
                ua,
                (
                    Vec3::ZERO,
                    Quat::from_axis_angle(Vec3::Y, pitch)
                        .mul(Quat::from_axis_angle(Vec3::Z, yaw)),
                ),
            );
        }
        if let Some(fa) = strike_farm {
            let elbow = -0.70 * (1.0 - smoothstep5(swing)) - 0.20;
            d.insert(fa, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, elbow)));
        }
        if let Some(oa) = off_uarm {
            d.insert(
                oa,
                (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.45 * swing)),
            );
        }
        let poses = eval_tree_world_3d(rig, &d);
        push_poses_3d(&mut tracks, &poses);
    }

    clip.link_tracks = tracks;
    crate::polish::apply_foot_lock_3d(rig, &mut clip, 0.12);
    crate::polish::apply_motion_polish_3d(rig, &mut clip, 2);
    crate::polish::apply_foot_lock_3d(rig, &mut clip, 0.12);
    clip.events.push(AnimEvent {
        time: dur * t_wind,
        name: "sfx_swing".into(),
        value: Some(arm.to_string()),
    });
    clip.events.push(AnimEvent {
        time: dur * t_strike,
        name: "vfx_slash".into(),
        value: Some("impact".into()),
    });
    clip.events.push(AnimEvent {
        time: dur * 0.72,
        name: "cancel_window".into(),
        value: None,
    });
    if let Some(fa) = strike_farm {
        let (hb_off, hb_rad, sm_base, sm_tip) = if let Some(prop) =
            rig.equipped_props.iter().find(|p| p.parent == fa)
        {
            let p_tf = Transform::from_pos_rot(prop.local_offset, prop.local_rot);
            let b = p_tf.transform_point(prop.base_local);
            let tip = p_tf.transform_point(prop.tip_local);
            let mid = (b + tip) * 0.5;
            let rad = ((tip - b).length() * 0.32).max(reach_radius).max(0.14);
            (mid, rad, b, tip)
        } else {
            let tip = rig.links[fa.0].bone_tail_local.unwrap_or(Vec3::new(0.0, 0.0, 0.25));
            (tip * 1.4, reach_radius.max(0.10), tip * 0.4, tip * 2.2)
        };
        clip.hitboxes.push(HitboxWindow3D {
            name: "weapon_slash".into(),
            bone: fa,
            start_time: dur * t_wind,
            end_time: dur * t_hitstop,
            local_offset: hb_off,
            radius: hb_rad,
            damage: damage.max(1.0),
            kind: HitboxKind::Hitbox,
        });
        clip.smear_arcs.push(SmearArc3D {
            name: "slash_smear".into(),
            bone: fa,
            start_time: dur * t_wind,
            end_time: dur * t_strike,
            base_local: sm_base,
            tip_local: sm_tip,
            color: [1.0, 0.72, 0.24, 0.65],
        });
    }
    clip
}

/// Generate a directional 3D hit-reaction stagger with damped recovery and i-frame metadata.
#[must_use]
pub fn generate_hit_react_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    duration: f64,
    fps: f64,
    dir: Vec3,
    strength: f64,
) -> Clip {
    let dur = duration.max(0.30);
    let mut clip = Clip::new(name, dur, fps, false);
    let n = clip.num_frames();
    let mut tracks = init_tracks_3d(rig, n);
    let d_xy = Vec3::new(dir.x, dir.y, 0.0).normalize_or_zero();
    let dir_u = if d_xy.length_sq() > 1e-6 { d_xy } else { Vec3::new(-1.0, 0.0, 0.0) };
    let str_clamped = strength.clamp(0.1, 2.5);

    let pelvis = rig.link_id("pelvis").unwrap_or(rig.root);
    let spine = rig.link_id("spine");
    let chest = rig.link_id("chest");
    let head = rig.link_id("head");
    let arm_l = rig.link_id("upper_arm_L");
    let arm_r = rig.link_id("upper_arm_R");

    for fi in 0..n {
        let u = (fi as f64) / ((n - 1).max(1) as f64);
        // Fast recoil peaking at u=0.22 then damped recovery
        let env = if u < 0.22 {
            smoothstep5(u / 0.22)
        } else {
            let r = (u - 0.22) / 0.78;
            (1.0 - smoothstep5(r)) * (1.0 + 0.12 * (r * 2.0 * PI).sin())
        };
        let mag = env * str_clamped;
        let tilt_axis = Vec3::Z.cross(dir_u).normalize_or_zero();
        let axis = if tilt_axis.length_sq() > 1e-6 { tilt_axis } else { Vec3::Y };

        let mut d: HashMap<LinkId, (Vec3, Quat)> = HashMap::new();
        d.insert(
            pelvis,
            (
                dir_u * (0.14 * mag) + Vec3::new(0.0, 0.0, -0.05 * mag),
                Quat::from_axis_angle(axis, 0.18 * mag),
            ),
        );
        if let Some(s) = spine {
            d.insert(s, (Vec3::ZERO, Quat::from_axis_angle(axis, 0.26 * mag)));
        }
        if let Some(c) = chest {
            d.insert(c, (Vec3::ZERO, Quat::from_axis_angle(axis, 0.30 * mag)));
        }
        if let Some(h) = head {
            d.insert(h, (Vec3::ZERO, Quat::from_axis_angle(axis, 0.42 * mag)));
        }
        if let Some(al) = arm_l {
            d.insert(al, (Vec3::ZERO, Quat::from_axis_angle(Vec3::X, -0.55 * mag)));
        }
        if let Some(ar) = arm_r {
            d.insert(ar, (Vec3::ZERO, Quat::from_axis_angle(Vec3::X, 0.55 * mag)));
        }
        let poses = eval_tree_world_3d(rig, &d);
        push_poses_3d(&mut tracks, &poses);
    }

    clip.link_tracks = tracks;
    crate::polish::apply_foot_lock_3d(rig, &mut clip, 0.12);
    crate::polish::apply_motion_polish_3d(rig, &mut clip, 2);
    crate::polish::apply_foot_lock_3d(rig, &mut clip, 0.12);
    clip.events.push(AnimEvent {
        time: 0.0,
        name: "sfx_hit".into(),
        value: None,
    });
    clip.hitboxes.push(HitboxWindow3D {
        name: "hit_iframes".into(),
        bone: pelvis,
        start_time: 0.0,
        end_time: dur * 0.55,
        local_offset: Vec3::ZERO,
        radius: 0.25,
        damage: 0.0,
        kind: HitboxKind::IFrame,
    });
    clip
}

/// Mirror a 3D clip laterally across the XZ plane (`+Y` <-> `-Y`), swapping `*_L` <-> `*_R` tracks.
#[must_use]
pub fn mirror_clip_3d(rig: &RigGraph, clip: &Clip, name: impl Into<String>) -> Clip {
    let mut out = clip.clone();
    out.name = name.into();
    let mirror_pos = |p: Vec3| Vec3::new(p.x, -p.y, p.z);
    let mirror_quat = |q: Quat| Quat::from_xyzw(-q.x, q.y, -q.z, q.w).normalize();

    let src_by_id: HashMap<LinkId, &LinkTrack> =
        clip.link_tracks.iter().map(|t| (t.link_id, t)).collect();

    for tr in &mut out.link_tracks {
        let partner_name = if let Some(stem) = tr.link_name.strip_suffix("_L") {
            format!("{stem}_R")
        } else if let Some(stem) = tr.link_name.strip_suffix("_R") {
            format!("{stem}_L")
        } else {
            tr.link_name.clone()
        };
        let src_id = rig.link_id(&partner_name).unwrap_or(tr.link_id);
        if let Some(src) = src_by_id.get(&src_id) {
            tr.positions = src.positions.iter().map(|&p| mirror_pos(p)).collect();
            tr.rotations = src.rotations.iter().map(|&q| mirror_quat(q)).collect();
            tr.scales = src.scales.clone();
        }
    }
    out
}

/// Blend an `overlay` clip (e.g. sword swing or aim) onto a `base` clip (e.g. run cycle) for `mask_links`,
/// preserving hierarchical parent-to-child FK continuity across the masked subtree boundary!
#[must_use]
pub fn apply_additive_layer_3d(
    rig: &RigGraph,
    base: &Clip,
    overlay: &Clip,
    mask_links: &[LinkId],
    weight: f64,
    name: impl Into<String>,
) -> Clip {
    let w = weight.clamp(0.0, 1.0);
    let mask: HashSet<LinkId> = mask_links.iter().copied().collect();
    let (tree_joints, _) = rig.partition_spanning_tree();
    let mut parent_of: HashMap<LinkId, LinkId> = HashMap::new();
    let mut children_of: HashMap<LinkId, Vec<LinkId>> = HashMap::new();
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        parent_of.insert(j.child, j.parent);
        children_of.entry(j.parent).or_default().push(j.child);
    }

    let mut out = base.clone();
    out.name = name.into();
    let n = out.num_frames();
    let mut new_tracks = init_tracks_3d(rig, n);

    for fi in 0..n {
        let t = out.times[fi];
        let u = if out.duration > 1e-9 { t / out.duration } else { 0.0 };
        let t_ov = u * overlay.duration;
        let base_poses = base.sample_all_links(rig, t);
        let ov_poses = overlay.sample_all_links(rig, t_ov);

        let mut blended = base_poses.clone();
        // BFS top-down so masked children inherit their parent's blended world transform
        let mut q = std::collections::VecDeque::new();
        q.push_back(rig.root);
        let mut vis = vec![false; rig.links.len()];
        if !rig.links.is_empty() {
            vis[rig.root.0] = true;
        }
        while let Some(lid) = q.pop_front() {
            if mask.contains(&lid) {
                if let Some(&pid) = parent_of.get(&lid) {
                    let b_loc = base_poses[pid.0].inverse_rigid().compose(&base_poses[lid.0]);
                    let o_loc = ov_poses[pid.0].inverse_rigid().compose(&ov_poses[lid.0]);
                    let loc = Transform {
                        pos: b_loc.pos.lerp(o_loc.pos, w),
                        rot: b_loc.rot.slerp(o_loc.rot, w),
                        scale: b_loc.scale.lerp(o_loc.scale, w),
                    };
                    blended[lid.0] = blended[pid.0].compose(&loc);
                } else {
                    blended[lid.0] = Transform {
                        pos: base_poses[lid.0].pos.lerp(ov_poses[lid.0].pos, w),
                        rot: base_poses[lid.0].rot.slerp(ov_poses[lid.0].rot, w),
                        scale: base_poses[lid.0].scale.lerp(ov_poses[lid.0].scale, w),
                    };
                }
            }
            if let Some(ch) = children_of.get(&lid) {
                for &c in ch {
                    if !vis[c.0] {
                        vis[c.0] = true;
                        q.push_back(c);
                    }
                }
            }
        }
        push_poses_3d(&mut new_tracks, &blended);
    }

    out.link_tracks = new_tracks;
    out.events.extend(overlay.events.iter().cloned());
    out.hitboxes.extend(overlay.hitboxes.iter().cloned());
    out.smear_arcs.extend(overlay.smear_arcs.iter().cloned());
    out
}

/// Apply game-engine root-motion mode (`Extract` bakes world travel onto all links; `InPlace` locks XY drift).
pub fn apply_root_motion_3d(rig: &RigGraph, clip: &mut Clip, mode: RootMotionMode) {
    clip.root_motion_mode = mode;
    let n = clip.num_frames();
    if n == 0 || clip.link_tracks.is_empty() {
        return;
    }
    match mode {
        RootMotionMode::None => {}
        RootMotionMode::Extract => {
            let speed = clip.declared_speed_mps.unwrap_or(0.0);
            if speed.abs() > 1e-6 {
                for tr in &mut clip.link_tracks {
                    for (fi, pos) in tr.positions.iter_mut().enumerate() {
                        pos.x += speed * clip.times[fi];
                    }
                }
                for ct in &mut clip.cloth_tracks {
                    for (fi, frame) in ct.frames.iter_mut().enumerate() {
                        let dx = speed * clip.times[fi];
                        for p in frame {
                            p.x += dx;
                        }
                    }
                }
                clip.looped = false;
            }
        }
        RootMotionMode::InPlace => {
            let Some(root_tr) = clip.link_tracks.iter().find(|t| t.link_id == rig.root) else {
                return;
            };
            let p0 = root_tr.positions[0];
            let deltas: Vec<Vec3> = root_tr
                .positions
                .iter()
                .map(|&p| Vec3::new(p.x - p0.x, p.y - p0.y, 0.0))
                .collect();
            for tr in &mut clip.link_tracks {
                for (fi, pos) in tr.positions.iter_mut().enumerate() {
                    *pos -= deltas[fi];
                }
            }
            for ct in &mut clip.cloth_tracks {
                for (fi, frame) in ct.frames.iter_mut().enumerate() {
                    let d = deltas[fi];
                    for p in frame {
                        *p -= d;
                    }
                }
            }
        }
    }
}

/// Apply weighted 3D spine/chest/head Look-At aiming toward `target_world` across every frame.
pub fn apply_look_at_3d(rig: &RigGraph, clip: &mut Clip, target_world: Vec3, weight: f64) {
    let w = weight.clamp(0.0, 1.0);
    if w < 1e-4 || clip.times.is_empty() {
        return;
    }
    let chain: &[(&str, f64)] = &[("spine", 0.20), ("chest", 0.30), ("head", 0.65)];
    let n = clip.num_frames();
    // Build parent-to-children map so rotating spine/chest carries descendant links cleanly
    let mut children: HashMap<LinkId, Vec<LinkId>> = HashMap::new();
    for j in &rig.joints {
        if !j.is_loop_closure {
            children.entry(j.parent).or_default().push(j.child);
        }
    }
    let collect_desc = |root: LinkId| -> Vec<LinkId> {
        let mut out = Vec::new();
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if let Some(ch) = children.get(&u) {
                for &c in ch {
                    out.push(c);
                    stack.push(c);
                }
            }
        }
        out
    };

    for &(bname, share) in chain {
        let Some(bid) = rig.link_id(bname) else { continue };
        let desc = collect_desc(bid);
        let Some(bi_idx) = clip.link_tracks.iter().position(|t| t.link_id == bid) else {
            continue;
        };
        for fi in 0..n {
            let pos = clip.link_tracks[bi_idx].positions[fi];
            let rot = clip.link_tracks[bi_idx].rotations[fi];
            let fwd = rot.rotate_vec3(Vec3::X).normalize_or_zero();
            let to_t = (target_world - pos).normalize_or_zero();
            if to_t.length_sq() < 1e-6 || fwd.length_sq() < 1e-6 {
                continue;
            }
            let mut full_dq = Quat::from_rotation_arc(fwd, to_t).normalize();
            if full_dq.w < 0.0 {
                full_dq = Quat::from_xyzw(-full_dq.x, -full_dq.y, -full_dq.z, -full_dq.w);
            }
            let v = Vec3::new(full_dq.x, full_dq.y, full_dq.z);
            let s = v.length();
            let (axis, mut ang) = if s > 1e-8 {
                (v / s, 2.0 * s.atan2(full_dq.w))
            } else {
                (Vec3::Z, 0.0)
            };
            ang = (ang * w * share).clamp(-1.05, 1.05);
            let dq = Quat::from_axis_angle(axis, ang).normalize();
            clip.link_tracks[bi_idx].rotations[fi] = dq.mul(rot).normalize();
            for &cid in &desc {
                if let Some(ci) = clip.link_tracks.iter().position(|t| t.link_id == cid) {
                    let dp = clip.link_tracks[ci].positions[fi] - pos;
                    clip.link_tracks[ci].positions[fi] = pos + dq.rotate_vec3(dp);
                    clip.link_tracks[ci].rotations[fi] =
                        dq.mul(clip.link_tracks[ci].rotations[fi]).normalize();
                }
            }
        }
    }
}

/// Lock the off-hand 2-bone arm (`upper_arm_L`/`forearm_L` or `_R`) onto an equipped 3D weapon's
/// `offhand_grip_local` via analytic 2-bone IK on every frame of `clip`.
pub fn apply_two_hand_grip_3d(
    rig: &RigGraph,
    clip: &mut Clip,
    prop_name: Option<&str>,
    offhand_arm: &str,
) {
    let prop = match prop_name {
        Some(nm) => rig.equipped_props.iter().find(|p| p.name == nm),
        None => rig.equipped_props.iter().find(|p| p.offhand_grip_local.is_some()),
    };
    let Some(prop) = prop else { return };
    let Some(grip_local) = prop.offhand_grip_local else { return };

    let is_right = offhand_arm.eq_ignore_ascii_case("right") || offhand_arm.eq_ignore_ascii_case("r");
    let Some(ua_id) = rig.link_id(if is_right { "upper_arm_R" } else { "upper_arm_L" }) else {
        return;
    };
    let Some(fa_id) = rig.link_id(if is_right { "forearm_R" } else { "forearm_L" }) else {
        return;
    };
    let Some(ua_ti) = clip.link_tracks.iter().position(|t| t.link_id == ua_id) else { return };
    let Some(fa_ti) = clip.link_tracks.iter().position(|t| t.link_id == fa_id) else { return };
    let Some(wp_ti) = clip.link_tracks.iter().position(|t| t.link_id == prop.parent) else { return };

    let l1 = (rig.links[fa_id.0].rest_world.pos - rig.links[ua_id.0].rest_world.pos)
        .length()
        .max(0.18);
    let fa_tail_local = rig.links[fa_id.0]
        .bone_tail_local
        .unwrap_or(Vec3::new(0.0, 0.0, 0.26));
    let l2 = fa_tail_local.length().max(0.18);
    let ua_axis_rest = rig.links[ua_id.0]
        .rest_world
        .rot
        .conjugate()
        .rotate_vec3((rig.links[fa_id.0].rest_world.pos - rig.links[ua_id.0].rest_world.pos).normalize_or_zero());
    let ua_axis = if ua_axis_rest.length_sq() > 0.25 { ua_axis_rest } else { Vec3::Z };
    let fa_axis = fa_tail_local.normalize_or_zero();
    let fa_axis = if fa_axis.length_sq() > 0.25 { fa_axis } else { Vec3::Z };

    let prop_local_tf = Transform::from_pos_rot(prop.local_offset, prop.local_rot);
    let n = clip.num_frames();
    for fi in 0..n {
        let wp_tf = Transform::from_pos_rot(
            clip.link_tracks[wp_ti].positions[fi],
            clip.link_tracks[wp_ti].rotations[fi],
        );
        let target = wp_tf.compose(&prop_local_tf).transform_point(grip_local);
        let shoulder = clip.link_tracks[ua_ti].positions[fi];
        let to_t = target - shoulder;
        let dist = to_t.length().clamp((l1 - l2).abs() + 1e-3, (l1 + l2) * 0.995);
        let dir = to_t.normalize_or_zero();
        if dir.length_sq() < 1e-6 {
            continue;
        }
        // Law of cosines for elbow bend; pole points outward & slightly down/back
        let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
        let pole_hint = Vec3::new(-0.35, if is_right { -1.0 } else { 1.0 }, -0.45);
        let pole = (pole_hint - dir * pole_hint.dot(dir)).normalize_or_zero();
        let pole = if pole.length_sq() > 1e-4 { pole } else { dir.any_orthogonal() };
        let elbow = shoulder + dir * (l1 * cos_a) + pole * (l1 * sin_a);

        let u_dir = (elbow - shoulder).normalize_or_zero();
        let f_dir = (target - elbow).normalize_or_zero();
        clip.link_tracks[ua_ti].rotations[fi] = Quat::from_rotation_arc(ua_axis, u_dir).normalize();
        clip.link_tracks[fa_ti].positions[fi] = elbow;
        clip.link_tracks[fa_ti].rotations[fi] = Quat::from_rotation_arc(fa_axis, f_dir).normalize();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use bonedry_core::{JointKind, Link, MassProperties, SkinBinding};

    fn make_biped_with_hanging_right_arm() -> RigGraph {
        let mut rig = RigGraph::new("test_knight");
        let add_link = |rig: &mut RigGraph, name: &str, pos: Vec3, rot: Quat| -> LinkId {
            let id = LinkId(rig.links.len());
            rig.links.push(Link {
                id,
                name: name.into(),
                rest_world: Transform::from_pos_rot(pos, rot),
                inertial: MassProperties::default(),
                mesh: None,
                collision_hulls: Vec::new(),
                lod_meshes: Vec::new(),
                is_static: false,
                bone_tail_local: None,
                tags: Vec::new(),
                skin: SkinBinding::Rigid { link_id: id },
            });
            id
        };

        // Mirrors biped_v12/v13 rest pose: Z-up, +X forward, -Y right, downward-hanging arm bones
        // whose local +Z points down-outward (~150 deg around +X).
        let hanging_rot = Quat::from_axis_angle(Vec3::X, 2.60);
        let pelvis = add_link(&mut rig, "pelvis", Vec3::new(0.0, 0.0, 0.95), Quat::IDENTITY);
        let spine = add_link(&mut rig, "spine", Vec3::new(0.0, 0.0, 1.15), Quat::IDENTITY);
        let chest = add_link(&mut rig, "chest", Vec3::new(0.0, 0.0, 1.38), Quat::IDENTITY);
        let head = add_link(&mut rig, "head", Vec3::new(0.0, 0.0, 1.62), Quat::IDENTITY);
        let ua_r = add_link(&mut rig, "upper_arm_R", Vec3::new(0.0, -0.22, 1.42), hanging_rot);
        let fa_r = add_link(&mut rig, "forearm_R", Vec3::new(0.0, -0.34, 1.14), hanging_rot);
        let hand_r = add_link(&mut rig, "hand_R", Vec3::new(0.0, -0.44, 0.88), hanging_rot);
        let ua_l = add_link(
            &mut rig,
            "upper_arm_L",
            Vec3::new(0.0, 0.22, 1.42),
            Quat::from_axis_angle(Vec3::X, -2.60),
        );

        rig.root = pelvis;
        let ball = JointKind::Ball { swing_limit: Some(2.5), twist_limit: None };
        rig.add_joint_world("j_spine", pelvis, spine, ball.clone(), Vec3::new(0.0, 0.0, 1.05), Vec3::Z, 0.1);
        rig.add_joint_world("j_chest", spine, chest, ball.clone(), Vec3::new(0.0, 0.0, 1.26), Vec3::Z, 0.1);
        rig.add_joint_world("j_head", chest, head, ball.clone(), Vec3::new(0.0, 0.0, 1.52), Vec3::Z, 0.1);
        rig.add_joint_world("j_sh_r", chest, ua_r, ball.clone(), Vec3::new(0.0, -0.22, 1.42), Vec3::Z, 0.1);
        rig.add_joint_world("j_el_r", ua_r, fa_r, ball.clone(), Vec3::new(0.0, -0.34, 1.14), Vec3::Z, 0.1);
        rig.add_joint_world("j_wr_r", fa_r, hand_r, ball.clone(), Vec3::new(0.0, -0.44, 0.88), Vec3::Z, 0.1);
        rig.add_joint_world("j_sh_l", chest, ua_l, ball, Vec3::new(0.0, 0.22, 1.42), Vec3::Z, 0.1);
        rig
    }

    #[test]
    fn swing_attack_slashes_forward_not_backward_on_hanging_arm() {
        let rig = make_biped_with_hanging_right_arm();
        let clip = generate_swing_attack_3d(&rig, "slash", 0.8, 30.0, "right", 25.0, 1.1);
        let ua_track = clip.link_tracks.iter().find(|t| t.link_name == "upper_arm_R").unwrap();
        let hand_track = clip.link_tracks.iter().find(|t| t.link_name == "hand_R").unwrap();
        let n = clip.num_frames();
        let windup_fi = ((n - 1) as f64 * 0.24).round() as usize;
        let strike_fi = ((n - 1) as f64 * 0.54).round() as usize;

        let windup_dx = hand_track.positions[windup_fi].x - ua_track.positions[windup_fi].x;
        let strike_dx = hand_track.positions[strike_fi].x - ua_track.positions[strike_fi].x;

        assert!(
            windup_dx < -0.15,
            "windup should coil behind shoulder (-X), got hand_dx={windup_dx:.3}"
        );
        assert!(
            strike_dx > 0.20,
            "active strike must slash FORWARD (+X) in front of the character, got hand_dx={strike_dx:.3}"
        );
    }
}
