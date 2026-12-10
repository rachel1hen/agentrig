//! Position Jacobian and Yoshikawa (1985) manipulability for a point on a rig link.
//!
//! Yoshikawa, "Manipulability of Robotic Mechanisms", IJRR 4(2), 1985,
//! <https://doi.org/10.1177/027836498500400201>. The measure is
//! `w = sqrt(det(J Jᵀ)) = Π σᵢ`, the product of the singular values of the
//! task Jacobian. It is zero exactly at a singularity and grows with distance
//! from one. The singular values come from [`DMat::svd_thin`].

use crate::fk::evaluate_fk_chain;
use bonedry_core::{DMat, JointId, JointKind, LinkId, RigGraph, Vec3};

/// Linear (3 x n) Jacobian of `local_tip` on `link_id`, columns in [`active_dofs`] order.
#[derive(Debug, Clone)]
pub struct PositionJacobian {
    pub joints: Vec<JointId>,
    /// 3 x n, world-frame linear velocity of the tip per unit joint velocity.
    pub j: DMat,
    pub tip_world: Vec3,
}

/// Yoshikawa manipulability and the singular values it is built from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Manipulability {
    /// `w = Π σᵢ = sqrt(det(J Jᵀ))`.
    pub w: f64,
    pub sigma_max: f64,
    pub sigma_min: f64,
    /// `σ_min / σ_max` (inverse condition number), in `[0, 1]`.
    pub inverse_condition: f64,
}

/// Movable spanning-tree DOFs (hinge and slider), in the order `solve_sdls_ik` uses.
pub fn active_dofs(rig: &RigGraph) -> Vec<JointId> {
    let (tree_joints, _) = rig.partition_spanning_tree();
    tree_joints
        .into_iter()
        .filter(|jid| {
            matches!(
                rig.joints[jid.0].kind,
                JointKind::Hinge { .. } | JointKind::Slider { .. }
            )
        })
        .collect()
}

fn ancestor_joints(rig: &RigGraph, target: LinkId) -> Vec<JointId> {
    let (tree_joints, _) = rig.partition_spanning_tree();
    let mut parent_edge = vec![None; rig.links.len()];
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        parent_edge[j.child.0] = Some((j.parent, jid));
    }
    let mut out = Vec::new();
    let mut cur = target;
    while let Some((p, jid)) = parent_edge[cur.0] {
        out.push(jid);
        cur = p;
        if out.len() > rig.links.len() {
            break;
        }
    }
    out
}

/// Geometric position Jacobian of `local_tip` (in `link_id` coordinates) at `joint_values`.
///
/// Hinge column: `aⱼ × (p_tip − p_anchor)`; slider column: `aⱼ`. Same formula
/// as the SDLS solver, with unit weight and no error clamping.
pub fn position_jacobian(
    rig: &RigGraph,
    joint_values: &[f64],
    link_id: LinkId,
    local_tip: Vec3,
) -> PositionJacobian {
    let joints = active_dofs(rig);
    let tfs = evaluate_fk_chain(rig, joint_values);
    let tip = tfs[link_id.0].transform_point(local_tip);
    let anc = ancestor_joints(rig, link_id);
    let mut j = DMat::zeros(3, joints.len());
    for (col, &jid) in joints.iter().enumerate() {
        if !anc.contains(&jid) {
            continue;
        }
        let jt = &rig.joints[jid.0];
        let p_tf = &tfs[jt.parent.0];
        let axis = p_tf.transform_dir(jt.axis_parent).normalize_or_zero();
        let c = match jt.kind {
            JointKind::Hinge { .. } => axis.cross(tip - p_tf.transform_point(jt.anchor_parent)),
            JointKind::Slider { .. } => axis,
            _ => Vec3::ZERO,
        };
        j.set(0, col, c.x);
        j.set(1, col, c.y);
        j.set(2, col, c.z);
    }
    PositionJacobian {
        joints,
        j,
        tip_world: tip,
    }
}

/// Yoshikawa manipulability of a Jacobian via its singular values.
///
/// For a wide or square `m x n` Jacobian (`m <= n`) the thin SVD yields `m`
/// singular values and `w = Π σᵢ`. If `n < m` the arm cannot span the task
/// space and `w = 0`.
pub fn yoshikawa(j: &DMat) -> Manipulability {
    let svd = j.svd_thin();
    if svd.s.is_empty() || j.cols < j.rows {
        let smax = svd.s.first().copied().unwrap_or(0.0);
        return Manipulability {
            w: 0.0,
            sigma_max: smax,
            sigma_min: 0.0,
            inverse_condition: 0.0,
        };
    }
    let w = svd.s.iter().product::<f64>();
    let sigma_max = svd.s.iter().copied().fold(0.0f64, f64::max);
    let sigma_min = svd.s.iter().copied().fold(f64::INFINITY, f64::min);
    let inverse_condition = if sigma_max > 0.0 {
        sigma_min / sigma_max
    } else {
        0.0
    };
    Manipulability {
        w,
        sigma_max,
        sigma_min,
        inverse_condition,
    }
}

/// Position manipulability of `local_tip` on `link_id` at `joint_values`.
pub fn position_manipulability(
    rig: &RigGraph,
    joint_values: &[f64],
    link_id: LinkId,
    local_tip: Vec3,
) -> Manipulability {
    yoshikawa(&position_jacobian(rig, joint_values, link_id, local_tip).j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yoshikawa_equals_abs_det_for_square_matrix() {
        let mut m = DMat::zeros(3, 3);
        let vals = [0.3, -0.1, 0.2, 0.05, 0.4, -0.3, 0.1, 0.0, 0.25];
        for (i, v) in vals.iter().enumerate() {
            m.set(i / 3, i % 3, *v);
        }
        let det: f64 = 0.3 * (0.4 * 0.25 - (-0.3) * 0.0) - (-0.1) * (0.05 * 0.25 - (-0.3) * 0.1)
            + 0.2 * (0.05 * 0.0 - 0.4 * 0.1);
        let r = yoshikawa(&m);
        assert!((r.w - det.abs()).abs() < 1e-12, "w={} det={}", r.w, det);
        assert!(r.sigma_min <= r.sigma_max);
    }

    #[test]
    fn rank_deficient_jacobian_has_zero_manipulability() {
        let mut m = DMat::zeros(3, 3);
        for c in 0..3 {
            m.set(0, c, 1.0 + c as f64);
            m.set(1, c, 2.0 * (1.0 + c as f64));
        }
        assert!(yoshikawa(&m).w < 1e-12);
    }
}
