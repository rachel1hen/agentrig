//! ISO 9283 cube test + Yoshikawa manipulability map on `examples/ik_robot_arm.bd`.
//!
//! * ISO 9283 pose test (position part only, since IK targets are position-only):
//!   largest axis-aligned cube in the arm's workspace, five poses on its
//!   C1–C2–C7–C8 diagonal plane, 30 cycles of P1 → P5 → P4 → P3 → P2 with
//!   `solve_sdls_ik` warm-started from the previous pose. Reports AP_P and RP_l.
//! * Manipulability map: `w = Π σᵢ` of the 3x3 position Jacobian (existing
//!   one-sided Jacobi SVD) over a 3-D grid of reachable targets, plus a y = 0 slice.
//!   Every target is also solved by `solve_sdls_ik` from a fixed ready pose. The
//!   gate: IK failures must rise as `w` falls.
//!
//! The closed-form oracle used to decide reachability is checked against
//! `evaluate_fk_chain` to 1e-12 m on every target, so it cannot drift from the rig.
//!
//! The full experiment (ISO results, map, FK/Jacobian samples for Pinocchio and
//! MuJoCo) is written as JSON to `$BONEDRY_ISO9283_OUT`, or to
//! `$CARGO_TARGET_TMPDIR/iso9283_experiment.json`. `bench/verify_iso9283.py`
//! reruns this test, then recomputes FK and Jacobians from the URDF and MJCF exports.

use bonedry_cli::BoneDryEngine;
use bonedry_core::{JointId, JointKind, LinkId, RigGraph, Vec3};
use bonedry_robotics::{IsoCube, PositionPoseStats, ISO_CYCLES, ISO_CYCLE_ORDER};
use bonedry_solve::{
    active_dofs, evaluate_fk_chain, position_jacobian, solve_sdls_ik, yoshikawa, EffectorTarget,
    SdlsConfig,
};
use serde_json::{json, Value};
use std::f64::consts::PI;
use std::path::PathBuf;

const TIP_LOCAL: Vec3 = Vec3 {
    x: 0.07,
    y: 0.0,
    z: 0.0,
};
/// Ready pose for every map solve and the start of ISO cycle 1: yaw 0°, pitch −30°, wrist 60°.
const READY_DEG: [f64; 3] = [0.0, -30.0, 60.0];
/// Full resolution in release (what `bench/verify_iso9283.py` runs); coarser in debug `cargo test`.
const GRID_STEP_M: f64 = if cfg!(debug_assertions) { 0.05 } else { 0.025 };
const SLICE_STEP_M: f64 = if cfg!(debug_assertions) { 0.03 } else { 0.01 };
/// Joint-space distance of the "local" start from the exact solution, radians.
const LOCAL_START_RAD: f64 = 0.25;
const CUBE_SEARCH_STEP_M: f64 = if cfg!(debug_assertions) { 0.01 } else { 0.005 };
/// Cubes within this much of the largest side count as tied.
const CUBE_TIE_M: f64 = 0.001;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_arm() -> RigGraph {
    let root = repo_root();
    let path = root.join("examples/ik_robot_arm.bd");
    let code = std::fs::read_to_string(&path).unwrap();
    let mut engine = BoneDryEngine::new_in_memory();
    engine
        .eval_script(&code, false, &[], Some(&root.join("examples")))
        .expect("ik_robot_arm.bd evaluates");
    engine.store.current.rig.as_deref().unwrap().clone()
}

/// Closed-form position IK for the yaw–pitch–wrist arm, used only as an oracle.
struct ArmOracle {
    yaw: JointId,
    pitch: JointId,
    wrist: JointId,
    tip_link: LinkId,
    p0: Vec3,
    l1: f64,
    l2: f64,
    pitch_lim: (f64, f64),
    wrist_lim: (f64, f64),
    n_joints: usize,
}

fn hinge_range(rig: &RigGraph, j: JointId) -> Option<(f64, f64)> {
    match rig.joints[j.0].kind {
        JointKind::Hinge { range, .. } => range,
        _ => panic!("expected hinge"),
    }
}

fn anchor_world(rig: &RigGraph, j: JointId) -> Vec3 {
    let jt = &rig.joints[j.0];
    rig.links[jt.parent.0]
        .rest_world
        .transform_point(jt.anchor_parent)
}

fn axis_world(rig: &RigGraph, j: JointId) -> Vec3 {
    let jt = &rig.joints[j.0];
    rig.links[jt.parent.0]
        .rest_world
        .transform_dir(jt.axis_parent)
        .normalize_or_zero()
}

fn wrap_pi(a: f64) -> f64 {
    let mut a = (a + PI).rem_euclid(2.0 * PI) - PI;
    if a <= -PI {
        a += 2.0 * PI;
    }
    a
}

impl ArmOracle {
    fn new(rig: &RigGraph) -> Self {
        let yaw = rig.joint_id("j_yaw").unwrap();
        let pitch = rig.joint_id("j_pitch").unwrap();
        let wrist = rig.joint_id("j_wrist").unwrap();
        let tip_link = rig.link_id("wrist").unwrap();
        let p0 = anchor_world(rig, pitch);
        let w0 = anchor_world(rig, wrist);
        let t0 = rig.links[tip_link.0].rest_world.transform_point(TIP_LOCAL);
        // The closed form below assumes this structure; assert it instead of trusting it.
        assert!((axis_world(rig, yaw) - Vec3::Z).length() < 1e-12);
        assert!((axis_world(rig, pitch) - Vec3::Y).length() < 1e-12);
        assert!((axis_world(rig, wrist) - Vec3::Y).length() < 1e-12);
        let yaw_a = anchor_world(rig, yaw);
        assert!(
            yaw_a.x.abs() < 1e-12 && yaw_a.y.abs() < 1e-12,
            "yaw axis through origin"
        );
        assert!(
            p0.x.abs() < 1e-12 && p0.y.abs() < 1e-12,
            "pitch pivot on yaw axis"
        );
        for p in [w0, t0] {
            assert!(
                (p.y).abs() < 1e-12 && (p.z - p0.z).abs() < 1e-12,
                "rest arm along +X"
            );
        }
        assert!(hinge_range(rig, yaw).is_none(), "yaw is continuous");
        Self {
            yaw,
            pitch,
            wrist,
            tip_link,
            p0,
            l1: (w0 - p0).length(),
            l2: (t0 - w0).length(),
            pitch_lim: hinge_range(rig, pitch).unwrap(),
            wrist_lim: hinge_range(rig, wrist).unwrap(),
            n_joints: rig.joints.len(),
        }
    }

    fn q(&self, yaw: f64, pitch: f64, wrist: f64) -> Vec<f64> {
        let mut q = vec![0.0; self.n_joints];
        q[self.yaw.0] = yaw;
        q[self.pitch.0] = pitch;
        q[self.wrist.0] = wrist;
        q
    }

    /// All in-limit joint solutions reaching `p` (up to 4: yaw flip × elbow up/down).
    fn solutions(&self, p: Vec3) -> Vec<Vec<f64>> {
        let rho = (p.x * p.x + p.y * p.y).sqrt();
        let phi = if rho > 1e-15 { p.y.atan2(p.x) } else { 0.0 };
        let w = -(p.z - self.p0.z); // pitch about +Y moves +X toward −Z
        let mut out = Vec::new();
        for (yaw, u) in [(phi, rho), (wrap_pi(phi + PI), -rho)] {
            let c2 =
                (u * u + w * w - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2);
            if !(-1.0..=1.0).contains(&c2) {
                continue;
            }
            let base = c2.acos();
            for t2 in [base, -base] {
                let t1 =
                    wrap_pi(w.atan2(u) - (self.l2 * t2.sin()).atan2(self.l1 + self.l2 * t2.cos()));
                let ok_p = t1 >= self.pitch_lim.0 && t1 <= self.pitch_lim.1;
                let ok_w = t2 >= self.wrist_lim.0 && t2 <= self.wrist_lim.1;
                if ok_p && ok_w {
                    out.push(self.q(yaw, t1, t2));
                }
                if base == 0.0 {
                    break;
                }
            }
            if rho <= 1e-15 {
                break;
            }
        }
        out
    }

    /// Smallest distance (rad) from the limited joints to a limit, best over solutions.
    fn limit_margin(&self, sols: &[Vec<f64>]) -> f64 {
        sols.iter()
            .map(|q| {
                let a = q[self.pitch.0];
                let b = q[self.wrist.0];
                (a - self.pitch_lim.0)
                    .min(self.pitch_lim.1 - a)
                    .min(b - self.wrist_lim.0)
                    .min(self.wrist_lim.1 - b)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn analytic_w(&self, q: &[f64]) -> f64 {
        let t1 = q[self.pitch.0];
        let t2 = q[self.wrist.0];
        let reach = self.l1 * t1.cos() + self.l2 * (t1 + t2).cos();
        self.l1 * self.l2 * t2.sin().abs() * reach.abs()
    }
}

fn tip_of(rig: &RigGraph, o: &ArmOracle, q: &[f64]) -> Vec3 {
    evaluate_fk_chain(rig, q)[o.tip_link.0].transform_point(TIP_LOCAL)
}

/// ISO 9283 test cube: the largest axis-aligned cube (centre on y = 0 by yaw
/// symmetry) whose 9³ lattice is reachable.
///
/// The arm's workspace is a spherical shell, so many centres give the same side.
/// Ties (within `CUBE_TIE_M`) go to the cube whose five test poses have the
/// largest minimum manipulability. Without this the scan order decides, and the
/// first tied cube found puts P1 exactly on the yaw axis (a shoulder singularity).
fn largest_cube(rig: &RigGraph, o: &ArmOracle) -> IsoCube {
    let reach = |p: Vec3| !o.solutions(p).is_empty();
    let lattice_ok = |c: Vec3, s: f64| {
        let n = 8;
        for i in 0..=n {
            for j in 0..=n {
                for k in 0..=n {
                    let f = |t: usize| (t as f64 / n as f64 - 0.5) * s;
                    if !reach(c + Vec3::new(f(i), f(j), f(k))) {
                        return false;
                    }
                }
            }
        }
        true
    };
    let bisect = |c: Vec3, lo: f64| {
        let (mut lo, mut hi) = (lo, 2.0 * (o.l1 + o.l2));
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if lattice_ok(c, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let mut centres = Vec::new();
    let mut cx = 0.0;
    while cx <= o.l1 + o.l2 {
        let mut cz = o.p0.z - (o.l1 + o.l2);
        while cz <= o.p0.z + o.l1 + o.l2 {
            centres.push(Vec3::new(cx, 0.0, cz));
            cz += CUBE_SEARCH_STEP_M;
        }
        cx += CUBE_SEARCH_STEP_M;
    }
    // Pass 1: the largest side.
    let mut max_side = 0.0;
    for &c in &centres {
        if lattice_ok(c, max_side + 0.5 * CUBE_TIE_M) {
            max_side = bisect(c, max_side + 0.5 * CUBE_TIE_M);
        }
    }
    // Pass 2: among tied centres, the best-conditioned five test poses.
    let tied_side = max_side - CUBE_TIE_M;
    let min_w = |cube: &IsoCube| {
        cube.test_positions()
            .iter()
            .map(|&p| {
                let q = &o.solutions(p)[0];
                yoshikawa(&position_jacobian(rig, q, o.tip_link, TIP_LOCAL).j).w
            })
            .fold(f64::INFINITY, f64::min)
    };
    let (mut best_c, mut best_w) = (o.p0, f64::NEG_INFINITY);
    for &c in &centres {
        if lattice_ok(c, tied_side) {
            let w = min_w(&IsoCube::new(c, tied_side));
            if w > best_w {
                best_w = w;
                best_c = c;
            }
        }
    }
    IsoCube::new(best_c, bisect(best_c, tied_side))
}

fn ready_q(o: &ArmOracle) -> Vec<f64> {
    o.q(
        READY_DEG[0].to_radians(),
        READY_DEG[1].to_radians(),
        READY_DEG[2].to_radians(),
    )
}

fn solve(rig: &RigGraph, o: &ArmOracle, q0: &[f64], target: Vec3) -> bonedry_solve::SdlsResult {
    let targets = [EffectorTarget {
        link_id: o.tip_link,
        local_tip: TIP_LOCAL,
        target_world: target,
        weight: 1.0,
    }];
    solve_sdls_ik(rig, q0, &targets, None, &SdlsConfig::default())
}

fn v3(v: Vec3) -> Value {
    json!([v.x, v.y, v.z])
}

/// FK + Jacobian record for the external Pinocchio / MuJoCo check.
fn kin_sample(rig: &RigGraph, o: &ArmOracle, q: &[f64], tag: &str) -> Value {
    let tfs = evaluate_fk_chain(rig, q);
    let pj = position_jacobian(rig, q, o.tip_link, TIP_LOCAL);
    let m = yoshikawa(&pj.j);
    let links: serde_json::Map<String, Value> = rig
        .links
        .iter()
        .zip(&tfs)
        .map(|(l, t)| {
            (
                l.name.clone(),
                json!({"pos": v3(t.pos), "quat_wxyz": [t.rot.w, t.rot.x, t.rot.y, t.rot.z]}),
            )
        })
        .collect();
    let qmap: serde_json::Map<String, Value> = rig
        .joints
        .iter()
        .enumerate()
        .map(|(i, j)| (j.name.clone(), json!(q[i])))
        .collect();
    let cols: Vec<String> = pj
        .joints
        .iter()
        .map(|j| rig.joints[j.0].name.clone())
        .collect();
    let jac: Vec<Vec<f64>> = (0..3)
        .map(|r| (0..cols.len()).map(|c| pj.j.get(r, c)).collect())
        .collect();
    json!({
        "tag": tag, "q": qmap, "links": links, "tip": v3(pj.tip_world),
        "jac_cols": cols, "jac": jac, "w": m.w,
    })
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

#[derive(Clone, Copy)]
struct Solve {
    converged: bool,
    err: f64,
    iters: usize,
}

#[derive(Clone)]
struct MapPoint {
    p: Vec3,
    w: f64,
    margin: f64,
    /// From the fixed ready pose: mixes conditioning with distance to travel.
    global: Solve,
    /// From the exact solution moved `LOCAL_START_RAD` in a seeded random joint
    /// direction: same distance everywhere, so only conditioning varies.
    local: Solve,
    /// Closed-form (yaw, pitch, wrist) reaching `p`.
    q: [f64; 3],
}

fn local_start(o: &ArmOracle, q: &[f64], p: Vec3) -> Vec<f64> {
    let seed = (p.x.to_bits() ^ p.y.to_bits().rotate_left(21) ^ p.z.to_bits().rotate_left(42)) | 1;
    let mut rng = Lcg(seed);
    let d = loop {
        let v = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        let l = v.length();
        if l > 0.1 && l <= 1.0 {
            break v * (LOCAL_START_RAD / l);
        }
    };
    let mut s = q.to_vec();
    s[o.yaw.0] += d.x;
    s[o.pitch.0] = (s[o.pitch.0] + d.y).clamp(o.pitch_lim.0, o.pitch_lim.1);
    s[o.wrist.0] = (s[o.wrist.0] + d.z).clamp(o.wrist_lim.0, o.wrist_lim.1);
    s
}

fn map_point(
    rig: &RigGraph,
    o: &ArmOracle,
    p: Vec3,
    q_ready: &[f64],
) -> Option<(MapPoint, Vec<f64>)> {
    let sols = o.solutions(p);
    if sols.is_empty() {
        return None;
    }
    for q in &sols {
        let e = (tip_of(rig, o, q) - p).length();
        assert!(
            e < 1e-12,
            "closed-form oracle disagrees with evaluate_fk_chain by {e:e} m at {p:?}"
        );
    }
    let m = yoshikawa(&position_jacobian(rig, &sols[0], o.tip_link, TIP_LOCAL).j);
    let wa = o.analytic_w(&sols[0]);
    assert!(
        (m.w - wa).abs() <= 1e-12 + 1e-9 * wa,
        "SVD w {} vs analytic {}",
        m.w,
        wa
    );
    let to_solve = |r: bonedry_solve::SdlsResult| Solve {
        converged: r.converged,
        err: r.final_error_m,
        iters: r.iterations,
    };
    let global = to_solve(solve(rig, o, q_ready, p));
    let local = to_solve(solve(rig, o, &local_start(o, &sols[0], p), p));
    Some((
        MapPoint {
            p,
            w: m.w,
            margin: o.limit_margin(&sols),
            global,
            local,
            q: [sols[0][o.yaw.0], sols[0][o.pitch.0], sols[0][o.wrist.0]],
        },
        sols[0].clone(),
    ))
}

type Pick = fn(&MapPoint) -> Solve;

fn rate(pts: &[&MapPoint], pick: Pick) -> f64 {
    if pts.is_empty() {
        return f64::NAN;
    }
    pts.iter().filter(|p| !pick(p).converged).count() as f64 / pts.len() as f64
}

fn decile_mean_iterations(pts: &[&MapPoint], pick: Pick) -> Vec<f64> {
    let mut s: Vec<&MapPoint> = pts.to_vec();
    s.sort_by(|a, b| a.w.partial_cmp(&b.w).unwrap());
    let n = s.len();
    (0..10)
        .map(|d| {
            let c = &s[d * n / 10..(d + 1) * n / 10];
            c.iter().map(|p| pick(p).iters as f64).sum::<f64>() / c.len().max(1) as f64
        })
        .collect()
}

/// Fraction of IK failures per `w` decile (index 0 = most singular).
fn decile_failure_rates(pts: &[&MapPoint], pick: Pick) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    let mut s: Vec<&MapPoint> = pts.to_vec();
    s.sort_by(|a, b| a.w.partial_cmp(&b.w).unwrap());
    let n = s.len();
    let (mut rates, mut edges, mut counts) = (Vec::new(), Vec::new(), Vec::new());
    for d in 0..10 {
        let chunk = &s[d * n / 10..(d + 1) * n / 10];
        rates.push(rate(chunk, pick));
        edges.push(chunk.last().map(|p| p.w).unwrap_or(f64::NAN));
        counts.push(chunk.len());
    }
    (rates, edges, counts)
}

/// Spearman rank correlation (average ranks for ties).
fn spearman(x: &[f64], y: &[f64]) -> f64 {
    fn ranks(v: &[f64]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
        let mut r = vec![0.0; v.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            let avg = (i + j) as f64 / 2.0 + 1.0;
            for k in i..=j {
                r[idx[k]] = avg;
            }
            i = j + 1;
        }
        r
    }
    let (rx, ry) = (ranks(x), ranks(y));
    let n = x.len() as f64;
    let (mx, my) = (rx.iter().sum::<f64>() / n, ry.iter().sum::<f64>() / n);
    let cov: f64 = rx.iter().zip(&ry).map(|(a, b)| (a - mx) * (b - my)).sum();
    let vx: f64 = rx.iter().map(|a| (a - mx).powi(2)).sum();
    let vy: f64 = ry.iter().map(|b| (b - my).powi(2)).sum();
    cov / (vx * vy).sqrt()
}

#[test]
fn iso9283_cube_and_manipulability_map() {
    let rig = load_arm();
    let o = ArmOracle::new(&rig);
    assert_eq!(active_dofs(&rig).len(), 3);
    let q_ready = ready_q(&o);
    let mut samples = vec![kin_sample(&rig, &o, &vec![0.0; rig.joints.len()], "rest")];

    // ── ISO 9283 cube test ──────────────────────────────────────────────
    let cube = largest_cube(&rig, &o);
    println!(
        "ISO cube: centre ({:.3}, {:.3}, {:.3}) m, side {:.4} m",
        cube.center[0], cube.center[1], cube.center[2], cube.side
    );
    assert!(cube.side > 0.05, "workspace cube too small: {}", cube.side);
    let poses = cube.test_positions();
    let mut attained: Vec<Vec<Vec3>> = vec![Vec::new(); 5];
    let mut errs: Vec<Vec<f64>> = vec![Vec::new(); 5];
    let mut fails = [0usize; 5];
    let mut iters = [0usize; 5];
    let mut last_q: Vec<Vec<f64>> = vec![Vec::new(); 5];
    let mut q = q_ready.clone();
    for cycle in 0..ISO_CYCLES {
        for &pi in &ISO_CYCLE_ORDER {
            let r = solve(&rig, &o, &q, poses[pi]);
            let tip = tip_of(&rig, &o, &r.joint_values);
            attained[pi].push(tip);
            errs[pi].push(r.final_error_m);
            iters[pi] += r.iterations;
            if !r.converged {
                fails[pi] += 1;
            }
            q = r.joint_values.clone();
            last_q[pi] = q.clone();
            samples.push(kin_sample(
                &rig,
                &o,
                &q,
                &format!("iso_c{cycle:02}_P{}", pi + 1),
            ));
        }
    }
    let mut iso_rows = Vec::new();
    for pi in 0..5 {
        let st = PositionPoseStats::from_attained(poses[pi], &attained[pi]);
        let w_cmd = yoshikawa(
            &position_jacobian(&rig, &o.solutions(poses[pi])[0], o.tip_link, TIP_LOCAL).j,
        )
        .w;
        println!(
            "ISO P{}: AP_P = {:.3e} m  RP_l = {:.3e} m  fails {}/{}  mean iters {:.1}  w = {:.4e}",
            pi + 1,
            st.ap_p_m,
            st.rp_l_m,
            fails[pi],
            ISO_CYCLES,
            iters[pi] as f64 / ISO_CYCLES as f64,
            w_cmd
        );
        iso_rows.push(json!({
            "pose": format!("P{}", pi + 1), "stats": st, "ik_failures": fails[pi],
            "cycles": ISO_CYCLES, "mean_iterations": iters[pi] as f64 / ISO_CYCLES as f64,
            "max_final_error_m": errs[pi].iter().copied().fold(0.0, f64::max),
            "manipulability_w": w_cmd,
            "attained": attained[pi].iter().map(|&p| v3(p)).collect::<Vec<_>>(),
        }));
        // Every ISO pose is reachable; a well-behaved solver must hold 1 mm here.
        assert!(st.ap_p_m < 1e-3, "P{} AP_P {} m", pi + 1, st.ap_p_m);
    }

    // ── Manipulability map ─────────────────────────────────────────────
    let reach_r = o.l1 + o.l2;
    let mut grid = Vec::new();
    let n = (reach_r / GRID_STEP_M).ceil() as i64;
    let mut kin_every = 0usize;
    for ix in -n..=n {
        for iy in -n..=n {
            for iz in -n..=n {
                let p = o.p0 + Vec3::new(ix as f64, iy as f64, iz as f64) * GRID_STEP_M;
                if let Some((mp, qs)) = map_point(&rig, &o, p, &q_ready) {
                    kin_every += 1;
                    if kin_every.is_multiple_of(40) {
                        samples.push(kin_sample(&rig, &o, &qs, "map_closed_form"));
                    }
                    grid.push(mp);
                }
            }
        }
    }
    let mut slice = Vec::new();
    let ns = (reach_r / SLICE_STEP_M).ceil() as i64;
    for ix in -ns..=ns {
        for iz in -ns..=ns {
            let p = o.p0 + Vec3::new(ix as f64 * SLICE_STEP_M, 0.0, iz as f64 * SLICE_STEP_M);
            if let Some((mp, _)) = map_point(&rig, &o, p, &q_ready) {
                slice.push(mp);
            }
        }
    }

    // Random and deliberately singular configurations for the external FK check.
    let mut rng = Lcg(0x0150_9283);
    for i in 0..200 {
        let yaw = rng.range(-3.0 * PI, 3.0 * PI); // continuous joint: exercise wrap-around
        let p = rng.range(o.pitch_lim.0, o.pitch_lim.1);
        let w = rng.range(o.wrist_lim.0, o.wrist_lim.1);
        samples.push(kin_sample(
            &rig,
            &o,
            &o.q(yaw, p, w),
            &format!("random_{i:03}"),
        ));
    }
    for (i, &(p, w)) in [(0.0, 0.0), (0.7, 0.0), (-1.2, 0.0), (-PI / 2.0, 0.0)]
        .iter()
        .enumerate()
    {
        samples.push(kin_sample(
            &rig,
            &o,
            &o.q(0.4 * i as f64, p, w),
            &format!("singular_stretched_{i}"),
        ));
    }
    // Shoulder singularity: tip on the yaw axis (reach = l1 cos t1 + l2 cos(t1+t2) = 0).
    let t1 = -1.2f64;
    let t2 = (-(o.l1 * t1.cos()) / o.l2).acos() - t1;
    samples.push(kin_sample(
        &rig,
        &o,
        &o.q(0.3, t1, t2),
        "singular_on_yaw_axis",
    ));

    // ── Gate: IK failures rise near singularities ─────────────────────
    // Ready-pose start (the gate): the failure rate in the lowest-w decile is
    // above the mean of the top five deciles and at least 2x it;
    // Spearman(w, failed) < 0; and the lowest decile still beats the highest
    // >10° from every joint limit.
    // Local start (control): starting distance is the same everywhere, so it shows
    // what conditioning alone does. SDLS does not fail there within 60 iterations;
    // the check is that iterations rise as w falls.
    let analyse = |name: &str, pick: Pick| -> (Value, bool, bool) {
        let all: Vec<&MapPoint> = grid.iter().collect();
        let (rates, edges, counts) = decile_failure_rates(&all, pick);
        let away: Vec<&MapPoint> = grid
            .iter()
            .filter(|p| p.margin > 10f64.to_radians())
            .collect();
        let (rates_nl, _, _) = decile_failure_rates(&away, pick);
        let ws: Vec<f64> = grid.iter().map(|p| p.w).collect();
        let failed: Vec<f64> = grid
            .iter()
            .map(|p| if pick(p).converged { 0.0 } else { 1.0 })
            .collect();
        let errs_m: Vec<f64> = grid.iter().map(|p| pick(p).err).collect();
        let its: Vec<f64> = grid.iter().map(|p| pick(p).iters as f64).collect();
        let rho_fail = spearman(&ws, &failed);
        let rho_err = spearman(&ws, &errs_m);
        let rho_it = spearman(&ws, &its);
        let total = rate(&all, pick);
        let iters_dec = decile_mean_iterations(&all, pick);
        println!(
            "map [{name}]: {} reachable targets, IK failure rate {:.3}",
            grid.len(),
            total
        );
        for d in 0..10 {
            println!(
                "  w decile {d} (w ≤ {:.3e}, n={}): failure {:.3}   [>10° from limits: {:.3}]",
                edges[d], counts[d], rates[d], rates_nl[d]
            );
        }
        println!(
            "  mean iterations by decile: {}",
            iters_dec
                .iter()
                .map(|x| format!("{x:.1}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!("  Spearman(w, ·): failed {rho_fail:.3}, final_error {rho_err:.3}, iterations {rho_it:.3}");
        let high = rates[5..].iter().sum::<f64>() / 5.0;
        let fail_pass = total > 0.0
            && rates[0] > high
            && rates[0] >= 2.0 * high
            && rho_fail < 0.0
            && rates_nl[0] > rates_nl[9];
        let iter_pass = rho_it < 0.0 && iters_dec[0] > iters_dec[9];
        (
            json!({
                "failure_rate": total, "decile_upper_w": edges, "decile_counts": counts,
                "decile_failure_rate": rates, "decile_failure_rate_away_from_limits": rates_nl,
                "decile_mean_iterations": iters_dec,
                "spearman_w_failed": if rho_fail.is_nan() { Value::Null } else { json!(rho_fail) },
                "spearman_w_final_error": rho_err, "spearman_w_iterations": rho_it,
                "failures_rise": fail_pass, "iterations_rise": iter_pass,
            }),
            fail_pass,
            iter_pass,
        )
    };
    let (global_json, global_pass, _) = analyse("ready-pose start", |p| p.global);
    let (local_json, _, local_iter_pass) = analyse("local start", |p| p.local);
    let gate_pass = global_pass && local_iter_pass;

    let out = json!({
        "rig": rig.name,
        "root_link": rig.links[rig.root.0].name,
        "effector": {"link": "wrist", "local_tip": v3(TIP_LOCAL)},
        "ready_q_deg": READY_DEG,
        "sdls": {"max_iterations": SdlsConfig::default().max_iterations, "tolerance_m": SdlsConfig::default().tolerance_m},
        "oracle": {"l1": o.l1, "l2": o.l2, "pitch_pivot": v3(o.p0)},
        "iso9283": {
            "cube": cube, "plane_corners_C1_C2_C7_C8": cube.plane_corners().iter().map(|&c| v3(c)).collect::<Vec<_>>(),
            "cycle_order": ["P1", "P5", "P4", "P3", "P2"],
            "poses": iso_rows,
        },
        "map": {
            "release_resolution": !cfg!(debug_assertions),
            "grid_step_m": GRID_STEP_M,
            "n_reachable": grid.len(),
            "local_start_rad": LOCAL_START_RAD,
            "ready_start": global_json,
            "local_start": local_json,
            "gate": {
                "rule": "ready-pose start: fail(lowest w decile) > mean fail(top 5 deciles) and >= 2x, Spearman(w, failed) < 0, lowest > highest decile >10 deg from joint limits; local start: Spearman(w, iterations) < 0 and lowest-w decile needs more iterations than highest",
                "failures_rise_ready_start": global_pass,
                "iterations_rise_local_start": local_iter_pass,
                "pass": gate_pass,
            },
            "q_columns": ["j_yaw", "j_pitch", "j_wrist"],
            "points_columns": ["x", "y", "z", "w", "limit_margin_rad", "converged", "final_error_m", "iterations", "j_yaw", "j_pitch", "j_wrist", "local_converged", "local_final_error_m", "local_iterations"],
            "points": grid.iter().map(|p| json!([p.p.x, p.p.y, p.p.z, p.w, p.margin, p.global.converged as u8, p.global.err, p.global.iters, p.q[0], p.q[1], p.q[2], p.local.converged as u8, p.local.err, p.local.iters])).collect::<Vec<_>>(),
            "slice_step_m": SLICE_STEP_M,
            "slice_columns": ["x", "z", "w", "limit_margin_rad", "converged", "final_error_m", "iterations", "j_yaw", "j_pitch", "j_wrist", "local_converged", "local_final_error_m", "local_iterations"],
            "slice_y0": slice.iter().map(|p| json!([p.p.x, p.p.z, p.w, p.margin, p.global.converged as u8, p.global.err, p.global.iters, p.q[0], p.q[1], p.q[2], p.local.converged as u8, p.local.err, p.local.iters])).collect::<Vec<_>>(),
        },
        "kinematic_samples": samples,
    });
    let path = std::env::var_os("BONEDRY_ISO9283_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("iso9283_experiment.json")
        });
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(&path, serde_json::to_vec(&out).unwrap()).unwrap();
    println!("wrote {}", path.display());

    assert!(
        global_pass,
        "ready-pose start: IK failures do not rise near singularities (see deciles above)"
    );
    assert!(
        local_iter_pass,
        "local start: SDLS iterations do not rise near singularities (see deciles above)"
    );
}
