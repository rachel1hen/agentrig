use bonedry_core::{
    EqualityConstraint, ExportArtifact, ExportContext, ExporterAddon, JointId, JointKind, LinkId,
    RigGraph, Transform, Vec3,
};
use std::collections::HashMap;
use std::fmt::Write;

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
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

fn fmt_quat_wxyz(q: bonedry_core::Quat) -> String {
    let q = q.normalize();
    format!("{} {} {} {}", fmt_f(q.w), fmt_f(q.x), fmt_f(q.y), fmt_f(q.z))
}

/// Emit a complete MuJoCo MJCF `.xml` from BoneDry's canonical Z-up MJCF-superset `RigGraph`.
pub fn emit_mjcf_xml(rig: &RigGraph) -> String {
    let mut xml = String::with_capacity(4096);
    let _ = writeln!(xml, "<mujoco model=\"{}\">", xml_escape(&rig.name));
    let _ = writeln!(xml, "  <compiler angle=\"radian\" coordinate=\"local\" inertiafromgeom=\"false\"/>");
    let _ = writeln!(xml, "  <option timestep=\"0.002\" integrator=\"implicitfast\"/>");

    // Assets: inline vertex/face mesh data (or box geom proxy)
    let _ = writeln!(xml, "  <asset>");
    for link in &rig.links {
        if let Some(ref mesh) = link.mesh {
            let verts: Vec<String> = mesh
                .positions
                .iter()
                .map(|p| format!("{:.5} {:.5} {:.5}", p.x, p.y, p.z))
                .collect();
            let faces: Vec<String> = mesh
                .indices
                .iter()
                .map(|t| format!("{} {} {}", t[0], t[1], t[2]))
                .collect();
            let _ = writeln!(
                xml,
                "    <mesh name=\"mesh_{}\" vertex=\"{}\" face=\"{}\"/>",
                xml_escape(&link.name),
                verts.join(" "),
                faces.join(" ")
            );
        }
        for (hi, hull) in link.collision_hulls.iter().enumerate() {
            let verts: Vec<String> = hull
                .positions
                .iter()
                .map(|p| format!("{:.5} {:.5} {:.5}", p.x, p.y, p.z))
                .collect();
            let faces: Vec<String> = hull
                .indices
                .iter()
                .map(|t| format!("{} {} {}", t[0], t[1], t[2]))
                .collect();
            let _ = writeln!(
                xml,
                "    <mesh name=\"ucx_{}_{:02}\" vertex=\"{}\" face=\"{}\"/>",
                xml_escape(&link.name),
                hi,
                verts.join(" "),
                faces.join(" ")
            );
        }
    }
    let _ = writeln!(xml, "  </asset>");

    // Build spanning tree adjacency for nested <body> emission
    let (tree_joints, loop_joints) = rig.partition_spanning_tree();
    let mut children_map: HashMap<LinkId, Vec<(LinkId, JointId)>> = HashMap::new();
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        children_map.entry(j.parent).or_default().push((j.child, jid));
    }

    let _ = writeln!(xml, "  <worldbody>");
    if !rig.links.is_empty() {
        emit_body_rec(
            &mut xml,
            rig,
            rig.root,
            None,
            &Transform::IDENTITY,
            &children_map,
            2,
        );
    }
    let _ = writeln!(xml, "  </worldbody>");

    // Equality constraints: closed-loop joints + Connect/Weld + GearCouple
    let has_eq = !loop_joints.is_empty() || !rig.equalities.is_empty();
    if has_eq {
        let _ = writeln!(xml, "  <equality>");
        for jid in &loop_joints {
            let j = &rig.joints[jid.0];
            let la = &rig.links[j.parent.0].name;
            let lb = &rig.links[j.child.0].name;
            let _ = writeln!(
                xml,
                "    <connect name=\"{}\" body1=\"{}\" body2=\"{}\" anchor=\"{}\"/>",
                xml_escape(&j.name),
                xml_escape(la),
                xml_escape(lb),
                fmt_vec3(j.anchor_parent)
            );
        }
        for eq in &rig.equalities {
            match eq {
                EqualityConstraint::Connect { name, link_a, anchor_a, link_b, .. } => {
                    let _ = writeln!(
                        xml,
                        "    <connect name=\"{}\" body1=\"{}\" body2=\"{}\" anchor=\"{}\"/>",
                        xml_escape(name),
                        xml_escape(&rig.links[link_a.0].name),
                        xml_escape(&rig.links[link_b.0].name),
                        fmt_vec3(*anchor_a)
                    );
                }
                EqualityConstraint::Weld { name, link_a, link_b, .. } => {
                    let _ = writeln!(
                        xml,
                        "    <weld name=\"{}\" body1=\"{}\" body2=\"{}\"/>",
                        xml_escape(name),
                        xml_escape(&rig.links[link_a.0].name),
                        xml_escape(&rig.links[link_b.0].name)
                    );
                }
                EqualityConstraint::GearCouple {
                    name,
                    master_joint,
                    slave_joint,
                    ratio,
                    phase_offset,
                    ..
                } => {
                    let mj = &rig.joints[master_joint.0].name;
                    let sj = &rig.joints[slave_joint.0].name;
                    // MuJoCo joint equality: q1 = polycoef[0] + polycoef[1] * q2
                    let _ = writeln!(
                        xml,
                        "    <joint name=\"{}\" joint1=\"{}\" joint2=\"{}\" polycoef=\"{:.6} {:.6} 0 0 0\"/>",
                        xml_escape(name),
                        xml_escape(sj),
                        xml_escape(mj),
                        phase_offset,
                        ratio
                    );
                }
            }
        }
        let _ = writeln!(xml, "  </equality>");
    }

    // Tendons
    if !rig.tendons.is_empty() {
        let _ = writeln!(xml, "  <tendon>");
        for td in &rig.tendons {
            let _ = writeln!(
                xml,
                "    <spatial name=\"{}\" stiffness=\"{:.4}\" damping=\"{:.4}\">",
                xml_escape(&td.name),
                td.stiffness,
                td.damping
            );
            for (idx, (lid, _)) in td.via_sites.iter().enumerate() {
                let _ = writeln!(
                    xml,
                    "      <site site=\"{}_site_{}_{}\"/>",
                    xml_escape(&td.name),
                    xml_escape(&rig.links[lid.0].name),
                    idx
                );
            }
            let _ = writeln!(xml, "    </spatial>");
        }
        let _ = writeln!(xml, "  </tendon>");
    }

    // Actuators
    let _ = writeln!(xml, "  <actuator>");
    if !rig.actuators.is_empty() {
        for act in &rig.actuators {
            let jname = &rig.joints[act.joint.0].name;
            let ctrl = act
                .ctrl_range
                .map(|(lo, hi)| format!(" ctrlrange=\"{:.6} {:.6}\"", lo, hi))
                .unwrap_or_default();
            let _ = writeln!(
                xml,
                "    <position name=\"{}\" joint=\"{}\" kp=\"{:.3}\" gear=\"{:.4}\"{}/>",
                xml_escape(&act.name),
                xml_escape(jname),
                act.kp,
                act.gear,
                ctrl
            );
        }
    } else {
        for j in &rig.joints {
            if !j.is_loop_closure && matches!(j.kind, JointKind::Hinge { .. } | JointKind::Slider { .. }) {
                let _ = writeln!(
                    xml,
                    "    <motor name=\"act_{}\" joint=\"{}\" gear=\"1\"/>",
                    xml_escape(&j.name),
                    xml_escape(&j.name)
                );
            }
        }
    }
    let _ = writeln!(xml, "  </actuator>");

    // Parent/child & explicit contact exclusions
    if !rig.contact_excludes.is_empty() {
        let _ = writeln!(xml, "  <contact>");
        for &(a, b) in &rig.contact_excludes {
            let _ = writeln!(
                xml,
                "    <exclude body1=\"{}\" body2=\"{}\"/>",
                xml_escape(&rig.links[a.0].name),
                xml_escape(&rig.links[b.0].name)
            );
        }
        let _ = writeln!(xml, "  </contact>");
    }

    let _ = writeln!(xml, "</mujoco>");
    xml
}

fn emit_body_rec(
    xml: &mut String,
    rig: &RigGraph,
    link_id: LinkId,
    incoming_joint: Option<JointId>,
    parent_world: &Transform,
    children_map: &HashMap<LinkId, Vec<(LinkId, JointId)>>,
    depth: usize,
) {
    let ind = "  ".repeat(depth);
    let link = &rig.links[link_id.0];
    let local_tf = parent_world.inverse_rigid().compose(&link.rest_world);

    let _ = writeln!(
        xml,
        "{ind}<body name=\"{}\" pos=\"{}\" quat=\"{}\">",
        xml_escape(&link.name),
        fmt_vec3(local_tf.pos),
        fmt_quat_wxyz(local_tf.rot)
    );

    let mp = &link.inertial;
    let _ = writeln!(
        xml,
        "{ind}  <inertial pos=\"{}\" quat=\"{}\" mass=\"{:.6}\" diaginertia=\"{}\"/>",
        fmt_vec3(mp.com_local),
        fmt_quat_wxyz(mp.principal_quat),
        mp.mass.max(1e-6),
        fmt_vec3(mp.diag_inertia)
    );

    if let Some(jid) = incoming_joint {
        let j = &rig.joints[jid.0];
        let j_pos = fmt_vec3(j.anchor_child);
        let j_axis = fmt_vec3(j.axis_child);
        let arm = if j.armature > 0.0 {
            format!(" armature=\"{:.6}\"", j.armature)
        } else {
            String::new()
        };
        let damp = format!(" damping=\"{:.4}\"", j.damping);
        match j.kind {
            JointKind::Fixed => {}
            JointKind::Hinge { range, .. } => {
                let lim = range
                    .map(|(lo, hi)| format!(" limited=\"true\" range=\"{} {}\"", fmt_f(lo), fmt_f(hi)))
                    .unwrap_or_default();
                let _ = writeln!(
                    xml,
                    "{ind}  <joint name=\"{}\" type=\"hinge\" pos=\"{j_pos}\" axis=\"{j_axis}\"{lim}{damp}{arm}/>",
                    xml_escape(&j.name)
                );
            }
            JointKind::Slider { range, .. } => {
                let lim = range
                    .map(|(lo, hi)| format!(" limited=\"true\" range=\"{} {}\"", fmt_f(lo), fmt_f(hi)))
                    .unwrap_or_default();
                let _ = writeln!(
                    xml,
                    "{ind}  <joint name=\"{}\" type=\"slide\" pos=\"{j_pos}\" axis=\"{j_axis}\"{lim}{damp}{arm}/>",
                    xml_escape(&j.name)
                );
            }
            JointKind::Ball { swing_limit, .. } => {
                let lim = swing_limit
                    .map(|s| format!(" limited=\"true\" range=\"0 {:.6}\"", s))
                    .unwrap_or_default();
                let _ = writeln!(
                    xml,
                    "{ind}  <joint name=\"{}\" type=\"ball\" pos=\"{j_pos}\"{lim}{damp}{arm}/>",
                    xml_escape(&j.name)
                );
            }
        }
    }

    if let Some(ref mesh) = link.mesh {
        let c = mesh.material.base_color;
        if link.collision_hulls.is_empty() {
            let _ = writeln!(
                xml,
                "{ind}  <geom name=\"geom_{}\" type=\"mesh\" mesh=\"mesh_{}\" rgba=\"{:.3} {:.3} {:.3} {:.3}\"/>",
                xml_escape(&link.name),
                xml_escape(&link.name),
                c[0], c[1], c[2], c[3]
            );
        } else {
            // Visual-only mesh geom; collision delegated to per-part convex UCX_* hulls
            let _ = writeln!(
                xml,
                "{ind}  <geom name=\"geom_{}\" type=\"mesh\" mesh=\"mesh_{}\" contype=\"0\" conaffinity=\"0\" group=\"1\" rgba=\"{:.3} {:.3} {:.3} {:.3}\"/>",
                xml_escape(&link.name),
                xml_escape(&link.name),
                c[0], c[1], c[2], c[3]
            );
            for hi in 0..link.collision_hulls.len() {
                let _ = writeln!(
                    xml,
                    "{ind}  <geom name=\"col_{}_{:02}\" type=\"mesh\" mesh=\"ucx_{}_{:02}\" group=\"3\" rgba=\"0.200 0.800 0.250 0.250\"/>",
                    xml_escape(&link.name),
                    hi,
                    xml_escape(&link.name),
                    hi
                );
            }
        }
    }

    // Emit tendon via sites attached to this link
    for td in &rig.tendons {
        for (idx, (lid, local_pt)) in td.via_sites.iter().enumerate() {
            if *lid == link_id {
                let _ = writeln!(
                    xml,
                    "{ind}  <site name=\"{}_site_{}_{}\" pos=\"{}\" size=\"0.005\"/>",
                    xml_escape(&td.name),
                    xml_escape(&link.name),
                    idx,
                    fmt_vec3(*local_pt)
                );
            }
        }
    }

    if let Some(children) = children_map.get(&link_id) {
        for &(cid, jid) in children {
            emit_body_rec(xml, rig, cid, Some(jid), &link.rest_world, children_map, depth + 1);
        }
    }

    let _ = writeln!(xml, "{ind}</body>");
}

pub struct MjcfExporter;

impl ExporterAddon for MjcfExporter {
    fn id(&self) -> &str {
        "robotics.mjcf"
    }

    fn extensions(&self) -> &[&str] {
        &[".mjcf", ".xml"]
    }

    fn export(&self, ctx: &ExportContext<'_>) -> Result<Vec<ExportArtifact>, String> {
        let xml = emit_mjcf_xml(ctx.rig);
        Ok(vec![ExportArtifact {
            path: ctx.requested_path.clone(),
            bytes: xml.into_bytes(),
            mime: "application/xml".into(),
        }])
    }
}
