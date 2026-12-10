use bonedry_core::{
    EqualityConstraint, ExportArtifact, ExportContext, ExporterAddon, JointKind, LinkId, Quat,
    RigGraph, Transform, Vec3,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossEntry {
    pub kind: String,
    pub name: String,
    pub links: Vec<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrdfLossReport {
    pub source_rig: String,
    pub target_format: String,
    pub lossless: bool,
    pub dropped_features: Vec<LossEntry>,
    pub approximated_features: Vec<LossEntry>,
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn quat_to_rpy(q: Quat) -> (f64, f64, f64) {
    let q = q.normalize();
    let sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
    let cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
    let roll = sinr_cosp.atan2(cosr_cosp);

    let sinp = (2.0 * (q.w * q.y - q.z * q.x)).clamp(-1.0, 1.0);
    let pitch = sinp.asin();

    let siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    let cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    let yaw = siny_cosp.atan2(cosy_cosp);
    (roll, pitch, yaw)
}

/// Shortest round-trip decimal for `x`: the parser reads back the exact same f64.
fn fmt_f(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else {
        format!("{x}")
    }
}

fn fmt_vec3(v: Vec3) -> String {
    format!("{} {} {}", fmt_f(v.x), fmt_f(v.y), fmt_f(v.z))
}

/// URDF link frame for `link`.
///
/// URDF rotates a joint about the origin of its child link frame, so every
/// non-root link frame sits at its incoming joint's anchor, keeping the
/// link's rest orientation. The root keeps its rest pose. Inertial, visual and
/// collision origins are shifted by `-anchor_child` to compensate.
fn urdf_link_frame(rig: &RigGraph, link: LinkId, incoming_anchor: &[Option<Vec3>]) -> Transform {
    let rw = rig.links[link.0].rest_world;
    match incoming_anchor[link.0] {
        Some(anchor_child) => Transform::from_pos_rot(rw.transform_point(anchor_child), rw.rot),
        None => Transform::from_pos_rot(rw.pos, rw.rot),
    }
}

/// Emit ROS 2 `.urdf` spanning tree + explicit `UrdfLossReport` documenting every dropped or
/// approximated feature from BoneDry's MJCF-superset IR.
pub fn emit_urdf_with_loss_report(rig: &RigGraph) -> (String, UrdfLossReport) {
    let mut xml = String::with_capacity(4096);
    let mut dropped = Vec::new();
    let mut approximated = Vec::new();

    let _ = writeln!(xml, "<?xml version=\"1.0\"?>");
    let _ = writeln!(xml, "<robot name=\"{}\">", xml_escape(&rig.name));

    let (tree_joints, loop_joints) = rig.partition_spanning_tree();
    let mut incoming_anchor: Vec<Option<Vec3>> = vec![None; rig.links.len()];
    for &jid in &tree_joints {
        let j = &rig.joints[jid.0];
        incoming_anchor[j.child.0] = Some(j.anchor_child);
    }

    // 1. Links with exact symmetric 3x3 inertia tensor about CoM
    for (li, link) in rig.links.iter().enumerate() {
        let shift = -incoming_anchor[li].unwrap_or(Vec3::ZERO);
        let mp = &link.inertial;
        let i = mp.inertia_com;
        let _ = writeln!(xml, "  <link name=\"{}\">", xml_escape(&link.name));
        let _ = writeln!(xml, "    <inertial>");
        let _ = writeln!(
            xml,
            "      <origin xyz=\"{}\" rpy=\"0 0 0\"/>",
            fmt_vec3(mp.com_local + shift)
        );
        let _ = writeln!(xml, "      <mass value=\"{:.6}\"/>", mp.mass.max(1e-6));
        let _ = writeln!(
            xml,
            "      <inertia ixx=\"{:.8}\" ixy=\"{:.8}\" ixz=\"{:.8}\" iyy=\"{:.8}\" iyz=\"{:.8}\" izz=\"{:.8}\"/>",
            i.get(0, 0),
            i.get(0, 1),
            i.get(0, 2),
            i.get(1, 1),
            i.get(1, 2),
            i.get(2, 2)
        );
        let _ = writeln!(xml, "    </inertial>");
        if let Some(ref mesh) = link.mesh {
            let ext = mesh.aabb().extents().max(Vec3::splat(1e-4));
            let ctr = mesh.aabb().center() + shift;
            let c = mesh.material.base_color;
            let _ = writeln!(xml, "    <visual>");
            let _ = writeln!(xml, "      <origin xyz=\"{}\" rpy=\"0 0 0\"/>", fmt_vec3(ctr));
            let _ = writeln!(
                xml,
                "      <geometry><box size=\"{}\"/></geometry>",
                fmt_vec3(ext)
            );
            let _ = writeln!(
                xml,
                "      <material name=\"mat_{}\"><color rgba=\"{:.3} {:.3} {:.3} {:.3}\"/></material>",
                xml_escape(&link.name),
                c[0], c[1], c[2], c[3]
            );
            let _ = writeln!(xml, "    </visual>");
            if link.collision_hulls.is_empty() {
                let _ = writeln!(xml, "    <collision>");
                let _ = writeln!(xml, "      <origin xyz=\"{}\" rpy=\"0 0 0\"/>", fmt_vec3(ctr));
                let _ = writeln!(
                    xml,
                    "      <geometry><box size=\"{}\"/></geometry>",
                    fmt_vec3(ext)
                );
                let _ = writeln!(xml, "    </collision>");
            } else {
                for (hi, hull) in link.collision_hulls.iter().enumerate() {
                    let h_ext = hull.aabb().extents().max(Vec3::splat(1e-4));
                    let h_ctr = hull.aabb().center() + shift;
                    let _ = writeln!(
                        xml,
                        "    <collision name=\"UCX_{}_{:02}\">",
                        xml_escape(&link.name),
                        hi
                    );
                    let _ = writeln!(xml, "      <origin xyz=\"{}\" rpy=\"0 0 0\"/>", fmt_vec3(h_ctr));
                    let _ = writeln!(
                        xml,
                        "      <geometry><box size=\"{}\"/></geometry>",
                        fmt_vec3(h_ext)
                    );
                    let _ = writeln!(xml, "    </collision>");
                }
            }
        }
        let _ = writeln!(xml, "  </link>");
    }

    // Collect gear couples so we can emit URDF <mimic> tags for slave joints
    let mut mimic_map: HashMap<usize, (String, f64, f64, String)> = HashMap::new();
    for eq in &rig.equalities {
        match eq {
            EqualityConstraint::GearCouple {
                name,
                master_joint,
                slave_joint,
                ratio,
                phase_offset,
                ..
            } => {
                let mname = rig.joints[master_joint.0].name.clone();
                mimic_map.insert(slave_joint.0, (mname, *ratio, *phase_offset, name.clone()));
                approximated.push(LossEntry {
                    kind: "gear_couple_as_mimic".into(),
                    name: name.clone(),
                    links: vec![
                        rig.links[rig.joints[master_joint.0].child.0].name.clone(),
                        rig.links[rig.joints[slave_joint.0].child.0].name.clone(),
                    ],
                    reason: "Exported as URDF <mimic> tag (kinematic coupling only; MuJoCo compliance/dynamics omitted).".into(),
                });
            }
            EqualityConstraint::Connect { name, link_a, link_b, .. }
            | EqualityConstraint::Weld { name, link_a, link_b, .. } => {
                dropped.push(LossEntry {
                    kind: "closed_loop_constraint".into(),
                    name: name.clone(),
                    links: vec![
                        rig.links[link_a.0].name.clone(),
                        rig.links[link_b.0].name.clone(),
                    ],
                    reason: "URDF enforces a strict kinematic tree and cannot represent closed-loop connect/weld constraints; use MuJoCo .mjcf for lossless closed loops.".into(),
                });
            }
        }
    }

    // 2. Spanning-tree joints
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        let p = &rig.links[j.parent.0];
        let c = &rig.links[j.child.0];
        let rel = urdf_link_frame(rig, j.parent, &incoming_anchor)
            .inverse_rigid()
            .compose(&urdf_link_frame(rig, j.child, &incoming_anchor));
        let (rr, rp, ry) = quat_to_rpy(rel.rot);

        let urdf_type = match j.kind {
            JointKind::Fixed => "fixed",
            JointKind::Hinge { range: Some(_), .. } => "revolute",
            JointKind::Hinge { range: None, .. } => "continuous",
            JointKind::Slider { .. } => "prismatic",
            JointKind::Ball { .. } => {
                approximated.push(LossEntry {
                    kind: "ball_joint_approximated".into(),
                    name: j.name.clone(),
                    links: vec![p.name.clone(), c.name.clone()],
                    reason: "URDF has no native spherical ball joint; approximated as 'continuous' hinge along primary axis.".into(),
                });
                "continuous"
            }
        };

        let _ = writeln!(
            xml,
            "  <joint name=\"{}\" type=\"{urdf_type}\">",
            xml_escape(&j.name)
        );
        let _ = writeln!(xml, "    <parent link=\"{}\"/>", xml_escape(&p.name));
        let _ = writeln!(xml, "    <child link=\"{}\"/>", xml_escape(&c.name));
        let _ = writeln!(
            xml,
            "    <origin xyz=\"{}\" rpy=\"{} {} {}\"/>",
            fmt_vec3(rel.pos),
            fmt_f(rr),
            fmt_f(rp),
            fmt_f(ry)
        );
        if urdf_type != "fixed" {
            let _ = writeln!(xml, "    <axis xyz=\"{}\"/>", fmt_vec3(j.axis_child));
        }
        match j.kind {
            JointKind::Hinge { range: Some((lo, hi)), .. }
            | JointKind::Slider { range: Some((lo, hi)), .. } => {
                let eff = j.max_torque.unwrap_or(100.0);
                let _ = writeln!(
                    xml,
                    "    <limit lower=\"{}\" upper=\"{}\" effort=\"{:.3}\" velocity=\"10.0\"/>",
                    fmt_f(lo), fmt_f(hi), eff
                );
            }
            _ => {}
        }
        if j.damping > 0.0 {
            let _ = writeln!(xml, "    <dynamics damping=\"{:.4}\"/>", j.damping);
        }
        if j.armature > 0.0 {
            dropped.push(LossEntry {
                kind: "joint_armature".into(),
                name: j.name.clone(),
                links: vec![p.name.clone(), c.name.clone()],
                reason: "URDF has no rotor inertia <armature> tag.".into(),
            });
        }
        if let Some((mname, ratio, offset, _)) = mimic_map.get(&jid.0) {
            let _ = writeln!(
                xml,
                "    <mimic joint=\"{}\" multiplier=\"{:.6}\" offset=\"{:.6}\"/>",
                xml_escape(mname),
                ratio,
                offset
            );
        }
        let _ = writeln!(xml, "  </joint>");
    }

    // 3. Report dropped loop-closure joints, tendons, pistons
    for jid in loop_joints {
        let j = &rig.joints[jid.0];
        dropped.push(LossEntry {
            kind: "closed_loop_joint".into(),
            name: j.name.clone(),
            links: vec![
                rig.links[j.parent.0].name.clone(),
                rig.links[j.child.0].name.clone(),
            ],
            reason: "Loop-closing joint omitted from URDF spanning tree.".into(),
        });
    }
    for td in &rig.tendons {
        dropped.push(LossEntry {
            kind: "tendon".into(),
            name: td.name.clone(),
            links: td
                .via_sites
                .iter()
                .map(|(lid, _)| rig.links[lid.0].name.clone())
                .collect(),
            reason: "URDF does not support spatial tendons.".into(),
        });
    }
    for ps in &rig.pistons {
        dropped.push(LossEntry {
            kind: "closed_loop_piston".into(),
            name: ps.name.clone(),
            links: vec![
                rig.links[ps.base_link.0].name.clone(),
                rig.links[ps.target_link.0].name.clone(),
            ],
            reason: "Hydraulic piston forms a closed loop; URDF cannot enforce dual-mount telescoping loop constraints.".into(),
        });
    }

    let _ = writeln!(xml, "</robot>");

    let lossless = dropped.is_empty() && approximated.is_empty();
    let report = UrdfLossReport {
        source_rig: rig.name.clone(),
        target_format: "urdf".into(),
        lossless,
        dropped_features: dropped,
        approximated_features: approximated,
    };

    (xml, report)
}

pub struct UrdfExporter;

impl ExporterAddon for UrdfExporter {
    fn id(&self) -> &str {
        "robotics.urdf"
    }

    fn extensions(&self) -> &[&str] {
        &[".urdf"]
    }

    fn export(&self, ctx: &ExportContext<'_>) -> Result<Vec<ExportArtifact>, String> {
        let (xml, report) = emit_urdf_with_loss_report(ctx.rig);
        let report_json = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;

        // Emit sibling `export_loss_report.json` alongside `<name>.urdf`
        let loss_path = {
            let mut p = ctx.requested_path.clone();
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("robot")
                .to_string();
            p.set_file_name(format!("{stem}.export_loss_report.json"));
            PathBuf::from(p)
        };

        Ok(vec![
            ExportArtifact {
                path: ctx.requested_path.clone(),
                bytes: xml.into_bytes(),
                mime: "application/xml".into(),
            },
            ExportArtifact {
                path: loss_path,
                bytes: report_json,
                mime: "application/json".into(),
            },
        ])
    }
}
