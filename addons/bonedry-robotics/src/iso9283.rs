//! ISO 9283:1998 pose test, position part only.
//!
//! ISO 9283 (<https://www.iso.org/standard/22244.html>) places a cube in the
//! workspace, puts five poses on its diagonal plane C1–C2–C7–C8, and visits
//! them for 30 cycles. It reports pose accuracy (AP) and pose repeatability (RP).
//! BoneDry IK targets are position-only, so only the position measures apply:
//!
//! * `AP_P = ‖x̄ − x_c‖`: distance from the mean attained position to the commanded one.
//! * `RP_l = l̄ + 3·S_l`, with `l_j = ‖x_j − x̄‖` and `S_l` the sample standard deviation of `l_j`.
//!
//! Orientation accuracy and repeatability (AP_a/b/c, RP_a/b/c) are not computed.

use bonedry_core::Vec3;
use serde::{Deserialize, Serialize};

/// The ISO pose sequence: start at P1, then P5 → P4 → P3 → P2, repeated each cycle.
pub const ISO_CYCLE_ORDER: [usize; 5] = [0, 4, 3, 2, 1];
/// ISO 9283 default cycle count.
pub const ISO_CYCLES: usize = 30;
/// P2–P5 sit on the plane diagonals, this fraction of the diagonal in from their corner.
pub const ISO_CORNER_INSET: f64 = 0.10;

/// Axis-aligned test cube (edges parallel to the base frame, as ISO 9283 requires).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct IsoCube {
    pub center: [f64; 3],
    pub side: f64,
}

impl IsoCube {
    pub fn new(center: Vec3, side: f64) -> Self {
        Self {
            center: [center.x, center.y, center.z],
            side,
        }
    }

    pub fn center(&self) -> Vec3 {
        Vec3::new(self.center[0], self.center[1], self.center[2])
    }

    /// Corners C1, C2, C7, C8 that span the inclined diagonal test plane.
    ///
    /// BoneDry convention: C1–C2 is the bottom edge on the +X face and C7–C8 the
    /// top edge on the −X face, so the plane rises as it moves away from +X.
    pub fn plane_corners(&self) -> [Vec3; 4] {
        let c = self.center();
        let h = 0.5 * self.side;
        [
            c + Vec3::new(h, -h, -h), // C1
            c + Vec3::new(h, h, -h),  // C2
            c + Vec3::new(-h, h, h),  // C7
            c + Vec3::new(-h, -h, h), // C8
        ]
    }

    /// The five ISO test positions `[P1, P2, P3, P4, P5]`.
    ///
    /// P1 is the cube centre. P2..P5 lie on the plane diagonals C1–C7 and
    /// C2–C8, inset `ISO_CORNER_INSET` of the diagonal length from C1, C2, C7
    /// and C8 respectively.
    pub fn test_positions(&self) -> [Vec3; 5] {
        let [c1, c2, c7, c8] = self.plane_corners();
        let k = ISO_CORNER_INSET;
        let lerp = |a: Vec3, b: Vec3| a + (b - a) * k;
        [
            self.center(),
            lerp(c1, c7),
            lerp(c2, c8),
            lerp(c7, c1),
            lerp(c8, c2),
        ]
    }
}

/// Position accuracy and repeatability for one commanded pose.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionPoseStats {
    pub commanded: [f64; 3],
    pub mean_attained: [f64; 3],
    pub n: usize,
    /// `AP_P`, metres.
    pub ap_p_m: f64,
    /// `RP_l = l̄ + 3·S_l`, metres.
    pub rp_l_m: f64,
    pub l_mean_m: f64,
    pub l_std_m: f64,
    /// Per-axis signed mean offsets `x̄ − x_c` (AP_x, AP_y, AP_z), metres.
    pub ap_xyz_m: [f64; 3],
}

impl PositionPoseStats {
    /// ISO 9283 §7.2.1 (AP_P) and §7.2.2 (RP_l) from `n` attained positions.
    pub fn from_attained(commanded: Vec3, attained: &[Vec3]) -> Self {
        let n = attained.len();
        assert!(n >= 2, "ISO 9283 statistics need at least two cycles");
        let nf = n as f64;
        let mean = attained.iter().fold(Vec3::ZERO, |a, &p| a + p) * (1.0 / nf);
        let d = mean - commanded;
        let ls: Vec<f64> = attained.iter().map(|&p| (p - mean).length()).collect();
        let l_mean = ls.iter().sum::<f64>() / nf;
        let l_var = ls.iter().map(|l| (l - l_mean).powi(2)).sum::<f64>() / (nf - 1.0);
        let l_std = l_var.sqrt();
        Self {
            commanded: [commanded.x, commanded.y, commanded.z],
            mean_attained: [mean.x, mean.y, mean.z],
            n,
            ap_p_m: d.length(),
            rp_l_m: l_mean + 3.0 * l_std,
            l_mean_m: l_mean,
            l_std_m: l_std,
            ap_xyz_m: [d.x, d.y, d.z],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_positions_lie_on_diagonal_plane_and_inside_cube() {
        let cube = IsoCube::new(Vec3::new(0.3, 0.0, 0.3), 0.1);
        let ps = cube.test_positions();
        let [c1, c2, c7, _] = cube.plane_corners();
        let n = (c2 - c1).cross(c7 - c1).normalize_or_zero();
        for p in ps {
            assert!((p - c1).dot(n).abs() < 1e-12, "P off plane");
            for (a, b) in [(p.x, 0.3), (p.y, 0.0), (p.z, 0.3)] {
                assert!((a - b).abs() <= 0.05 + 1e-12);
            }
        }
        // Inset: |P2 − C1| = 10 % of diagonal |C1 − C7| = 0.1·√3·side.
        let diag = (c7 - c1).length();
        assert!(((ps[1] - c1).length() - 0.1 * diag).abs() < 1e-12);
        assert!((diag - 0.1 * 3f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn stats_match_hand_computation() {
        let c = Vec3::new(1.0, 0.0, 0.0);
        let pts = [Vec3::new(1.001, 0.0, 0.0), Vec3::new(1.003, 0.0, 0.0)];
        let s = PositionPoseStats::from_attained(c, &pts);
        assert!((s.ap_p_m - 0.002).abs() < 1e-12);
        // l = [0.001, 0.001], S_l = 0 → RP = 0.001
        assert!((s.rp_l_m - 0.001).abs() < 1e-12);
    }

    #[test]
    fn identical_attained_positions_have_zero_repeatability() {
        let c = Vec3::new(0.0, 0.0, 1.0);
        let pts = vec![Vec3::new(0.0, 0.0, 1.0 + 1e-4); 30];
        let s = PositionPoseStats::from_attained(c, &pts);
        assert!((s.ap_p_m - 1e-4).abs() < 1e-12);
        assert!(s.rp_l_m.abs() < 1e-15);
    }
}
