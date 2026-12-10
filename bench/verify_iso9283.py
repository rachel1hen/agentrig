#!/usr/bin/env python3
"""ISO 9283 cube test + manipulability map: outside check with Pinocchio and MuJoCo.

Zero BoneDry code is imported here. The script:

1. Runs the Rust experiment (`crates/bonedry-cli/tests/iso9283_manipulability.rs`),
   which writes BoneDry's FK, Jacobians, ISO 9283 results and manipulability map as JSON.
2. Exports `examples/ik_robot_arm.bd` with `bonedry eval --format urdf` and `--format mjcf`.
3. Loads the exports into Pinocchio (URDF and MJCF) and MuJoCo (MJCF and URDF),
   recomputes forward kinematics, tip Jacobians and Yoshikawa manipulability at
   every sampled configuration, and compares them with BoneDry's.
4. Re-runs the singularity analysis with the *external* manipulability values and
   BoneDry's IK convergence flags.

It fails if any link or tip position differs by more than 1e-9 m, a Jacobian entry by
more than 1e-9, or if IK failures do not rise toward singularities.

Run (uv installs the engines into a throwaway environment):

    uv run --no-project --python 3.12 --with pin --with mujoco --with numpy --with matplotlib \\
        python -I bench/verify_iso9283.py

Links (each a URDF link or MJCF body) are compared after a rest-pose (q = 0)
calibration with two parts: one world-frame mount pose for the root link (URDF
cannot place its root in the world), and one constant offset per link in that
link's own frame (URDF link frames sit at the joint anchor, BoneDry's at the
part centre). Every other sample then tests motion: a joint that rotates about
the wrong pivot or axis shows up as an error. MJCF bodies must equal BoneDry
link frames with no calibration at all; that is checked separately.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "bonedry"
SCRIPT = ROOT / "examples" / "ik_robot_arm.bd"
RESULTS = ROOT / "bench" / "results"
FK_TOL_M = 1e-9
JAC_TOL = 1e-9
W_REL_TOL = 1e-7


# ── small SE(3) helpers (R, p) ────────────────────────────────────────────
def quat_wxyz_to_R(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def se3_inv(T):
    R, p = T
    return (R.T, -R.T @ p)


def se3_mul(A, B):
    return (A[0] @ B[0], A[0] @ B[1] + A[1])


def rot_angle(Ra, Rb):
    """Geodesic angle between rotations; 2·asin(‖Ra − Rb‖_F / 2√2) keeps precision near 0."""
    d = float(np.linalg.norm(Ra - Rb)) / (2.0 * math.sqrt(2.0))
    return 2.0 * math.asin(min(1.0, d))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ── engine adapters ───────────────────────────────────────────────────────
class PinocchioEngine:
    def __init__(self, label, model):
        import pinocchio as pin

        self.pin = pin
        self.label = label
        self.model = model
        self.data = model.createData()
        self.joint_names = [n for n in model.names[1:]]

    @classmethod
    def from_urdf(cls, urdf: str):
        import pinocchio as pin

        return cls("pinocchio/urdf", pin.buildModelFromXML(urdf))

    @classmethod
    def from_mjcf(cls, path: Path):
        import pinocchio as pin

        return cls("pinocchio/mjcf", pin.buildModelFromMJCF(str(path)))

    def set_q(self, qmap):
        pin, m = self.pin, self.model
        q = pin.neutral(m)
        for jid in range(1, m.njoints):
            name = m.names[jid]
            j = m.joints[jid]
            val = qmap[name]
            if j.nq == 2:  # continuous joint: (cos, sin)
                q[j.idx_q], q[j.idx_q + 1] = math.cos(val), math.sin(val)
            elif j.nq == 1:
                q[j.idx_q] = val
            else:
                raise RuntimeError(f"{self.label}: unexpected nq={j.nq} for {name}")
        pin.forwardKinematics(m, self.data, q)
        pin.updateFramePlacements(m, self.data)
        pin.computeJointJacobians(m, self.data, q)
        self._q = q

    def _fid(self, link):
        m = self.model
        for i, f in enumerate(m.frames):
            if f.name == link and f.type == self.pin.FrameType.BODY:
                return i
        raise KeyError(f"{self.label}: no body frame {link!r}")

    def link_pose(self, link):
        M = self.data.oMf[self._fid(link)]
        return (np.array(M.rotation), np.array(M.translation))

    def point_jac(self, link, p_world, cols):
        pin = self.pin
        fid = self._fid(link)
        J6 = pin.getFrameJacobian(self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        r = p_world - np.array(self.data.oMf[fid].translation)
        Jp = J6[:3, :] - skew(r) @ J6[3:, :]
        out = np.zeros((3, len(cols)))
        for c, name in enumerate(cols):
            jid = self.model.getJointId(name)
            out[:, c] = Jp[:, self.model.joints[jid].idx_v]
        return out


class MujocoEngine:
    def __init__(self, label, model, root=None):
        import mujoco

        self.mj = mujoco
        self.label = label
        self.model = model
        self.data = mujoco.MjData(model)
        self.root = root

    @classmethod
    def from_xml(cls, label, xml: str, root=None):
        """`root`: URDF root link, which MuJoCo's URDF import fuses into the world body."""
        import mujoco

        return cls(label, mujoco.MjModel.from_xml_string(xml), root)

    def set_q(self, qmap):
        mj, m, d = self.mj, self.model, self.data
        d.qpos[:] = 0.0
        for name, val in qmap.items():
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise KeyError(f"{self.label}: no joint {name!r}")
            d.qpos[m.jnt_qposadr[jid]] = val
        mj.mj_forward(m, d)

    def _bid(self, link):
        bid = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, link)
        if bid < 0 and link == self.root:
            return 0
        if bid < 0:
            raise KeyError(f"{self.label}: no body {link!r}")
        return bid

    def link_pose(self, link):
        b = self._bid(link)
        return (self.data.xmat[b].reshape(3, 3).copy(), self.data.xpos[b].copy())

    def point_jac(self, link, p_world, cols):
        mj, m = self.mj, self.model
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mj.mj_jac(m, self.data, jacp, jacr, np.asarray(p_world, dtype=float), self._bid(link))
        out = np.zeros((3, len(cols)))
        for c, name in enumerate(cols):
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            out[:, c] = jacp[:, m.jnt_dofadr[jid]]
        return out


# ── comparison ────────────────────────────────────────────────────────────
def bd_pose(sample, link):
    L = sample["links"][link]
    return (quat_wxyz_to_R(L["quat_wxyz"]), np.array(L["pos"]))


def compare_engine(eng, exp, strict_identity: bool):
    samples = exp["kinematic_samples"]
    rest = next(s for s in samples if s["tag"] == "rest")
    links = list(rest["links"].keys())
    eff = exp["effector"]
    tip_local = np.array(eff["local_tip"])

    root = exp["root_link"]
    eng.set_q(rest["q"])
    # Mount: one world-frame pose placing the engine's root where BoneDry's is
    # (URDF has no way to express it). Then one constant offset per link, in
    # that link's own frame (URDF frames sit at joint anchors, BoneDry's at part centres).
    mount = se3_mul(bd_pose(rest, root), se3_inv(eng.link_pose(root)))
    offsets = {L: se3_mul(se3_inv(se3_mul(mount, eng.link_pose(L))), bd_pose(rest, L)) for L in links}
    offset_report = {
        "mount": {"translation_m": mount[1].tolist(), "rotation_rad": rot_angle(np.eye(3), mount[0])},
        "links": {
            L: {"translation_m": offsets[L][1].tolist(), "rotation_rad": rot_angle(np.eye(3), offsets[L][0])}
            for L in links
        },
    }
    mount_inv = se3_inv(mount)

    worst = {"link_pos_m": 0.0, "link_rot_rad": 0.0, "tip_m": 0.0, "jac": 0.0, "w_rel": 0.0}
    worst_tag = {k: None for k in worst}
    uncal = 0.0
    for s in samples:
        eng.set_q(s["q"])
        for L in links:
            Te = eng.link_pose(L)
            Tb = bd_pose(s, L)
            Tp = se3_mul(se3_mul(mount, Te), offsets[L])
            dp = float(np.linalg.norm(Tp[1] - Tb[1]))
            dr = rot_angle(Tp[0], Tb[0])
            if strict_identity:
                uncal = max(uncal, float(np.linalg.norm(Te[1] - Tb[1])), rot_angle(Te[0], Tb[0]))
            if dp > worst["link_pos_m"]:
                worst["link_pos_m"], worst_tag["link_pos_m"] = dp, f"{s['tag']}:{L}"
            if dr > worst["link_rot_rad"]:
                worst["link_rot_rad"], worst_tag["link_rot_rad"] = dr, f"{s['tag']}:{L}"
        Tw = se3_mul(se3_mul(mount, eng.link_pose(eff["link"])), offsets[eff["link"]])
        tip = Tw[0] @ tip_local + Tw[1]
        dt = float(np.linalg.norm(tip - np.array(s["tip"])))
        if dt > worst["tip_m"]:
            worst["tip_m"], worst_tag["tip_m"] = dt, s["tag"]
        tip_eng = mount_inv[0] @ tip + mount_inv[1]
        J = mount[0] @ eng.point_jac(eff["link"], tip_eng, s["jac_cols"])
        dj = float(np.max(np.abs(J - np.array(s["jac"]))))
        if dj > worst["jac"]:
            worst["jac"], worst_tag["jac"] = dj, s["tag"]
        sv = np.linalg.svd(J, compute_uv=False)
        w_ext = float(np.prod(sv))
        dw = abs(w_ext - s["w"]) / max(abs(s["w"]), 1e-6)
        if dw > worst["w_rel"]:
            worst["w_rel"], worst_tag["w_rel"] = dw, s["tag"]

    fk_ok = worst["link_pos_m"] <= FK_TOL_M and worst["tip_m"] <= FK_TOL_M and worst["link_rot_rad"] <= FK_TOL_M
    jac_ok = worst["jac"] <= JAC_TOL
    res = {
        "engine": eng.label,
        "samples": len(samples),
        "max_error": worst,
        "worst_sample": worst_tag,
        "fk_pass": fk_ok,
        "jacobian_pass": jac_ok,
        "rest_calibration": offset_report,
    }
    if strict_identity:
        # MJCF bodies must *be* BoneDry link frames: after the mount, every link offset is identity.
        link_off = max(
            max(float(np.linalg.norm(o["translation_m"])), o["rotation_rad"])
            for o in offset_report["links"].values()
        )
        res["link_offset_max"] = link_off
        res["uncalibrated_max_error"] = uncal
        res["uncalibrated_pass"] = link_off <= FK_TOL_M
    return res


def external_map(eng, exp):
    """Recompute w at every map target's closed-form configuration with `eng`."""
    eff = exp["effector"]
    tip_local = np.array(eff["local_tip"])
    rest = next(s for s in exp["kinematic_samples"] if s["tag"] == "rest")
    eng.set_q(rest["q"])
    root = exp["root_link"]
    mount = se3_mul(bd_pose(rest, root), se3_inv(eng.link_pose(root)))
    mount_inv = se3_inv(mount)
    off = se3_mul(se3_inv(se3_mul(mount, eng.link_pose(eff["link"]))), bd_pose(rest, eff["link"]))
    cols = rest["jac_cols"]
    names = exp["map"]["q_columns"]

    def w_at(qvals):
        qmap = dict(rest["q"])
        qmap.update(dict(zip(names, qvals)))
        eng.set_q(qmap)
        Tw = se3_mul(se3_mul(mount, eng.link_pose(eff["link"])), off)
        tip = Tw[0] @ tip_local + Tw[1]
        J = mount[0] @ eng.point_jac(eff["link"], mount_inv[0] @ tip + mount_inv[1], cols)
        return float(np.prod(np.linalg.svd(J, compute_uv=False))), tip

    grid_w, max_tip = [], 0.0
    for row in exp["map"]["points"]:
        w, tip = w_at(row[8:11])
        max_tip = max(max_tip, float(np.linalg.norm(tip - np.array(row[0:3]))))
        grid_w.append(w)
    slice_w = [w_at(row[7:10])[0] for row in exp["map"]["slice_y0"]]
    return np.array(grid_w), np.array(slice_w), max_tip


def spearman(x, y):
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i : j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def deciles(w, v):
    order = np.argsort(w, kind="mergesort")
    n = len(order)
    return [float(v[order[d * n // 10 : (d + 1) * n // 10]].mean()) for d in range(10)]


def singularity_gate(w, failed, margin, local_iters):
    """Same rule as the Rust test, but on externally computed manipulability.

    Ready-pose start: failures in the lowest-w decile exceed the mean of the top five
    deciles and are at least 2x it, Spearman(w, failed) < 0, and the lowest decile still
    beats the highest >10° from every joint limit.
    Local start (control): mean SDLS iterations rise as w falls.
    """
    dec = deciles(w, failed)
    keep = margin > math.radians(10.0)
    dec2 = deciles(w[keep], failed[keep])
    rho = spearman(w, failed)
    high = float(np.mean(dec[5:]))
    fail_ok = dec[0] > high and dec[0] >= 2 * high and rho < 0 and dec2[0] > dec2[9] and failed.sum() > 0
    it_dec = deciles(w, local_iters)
    rho_it = spearman(w, local_iters)
    iter_ok = rho_it < 0 and it_dec[0] > it_dec[9]
    return {
        "decile_failure_rate": dec,
        "decile_failure_rate_away_from_limits": dec2,
        "spearman_w_failed": rho,
        "failures_rise_ready_start": bool(fail_ok),
        "local_start_decile_mean_iterations": it_dec,
        "local_start_spearman_w_iterations": rho_it,
        "iterations_rise_local_start": bool(iter_ok),
        "pass": bool(fail_ok and iter_ok),
    }


def plot(exp, slice_w_ext, gate, out_png: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    sl = np.array([[r[0], r[1], r[4], r[5]] for r in exp["map"]["slice_y0"]], dtype=float)
    x, z, conv, err = sl[:, 0], sl[:, 1], sl[:, 2], sl[:, 3]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    step = exp["map"]["slice_step_m"]

    ax = axes[0]
    wpos = np.maximum(slice_w_ext, 1e-6)
    sc = ax.scatter(x, z, c=wpos, s=9, marker="s", cmap="viridis", norm=LogNorm(vmin=1e-4, vmax=wpos.max()))
    fig.colorbar(sc, ax=ax, label="Yoshikawa w = σ₁σ₂σ₃ (MuJoCo Jacobian)")
    ax.set_title("Manipulability, y = 0 slice")

    ax = axes[1]
    sc = ax.scatter(x, z, c=np.maximum(err, 1e-12), s=9, marker="s", cmap="magma", norm=LogNorm(vmin=1e-9, vmax=1e-1))
    bad = conv < 0.5
    ax.scatter(x[bad], z[bad], s=10, facecolors="none", edgecolors="#00e5ff", linewidths=0.6, label="IK not converged")
    fig.colorbar(sc, ax=ax, label="SDLS final error (m), 60 iters, ready-pose start")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("solve_sdls_ik from ready pose")

    iso = exp["iso9283"]
    c = np.array(iso["cube"]["center"])
    h = iso["cube"]["side"] / 2
    for a in axes[:2]:
        a.add_patch(plt.Rectangle((c[0] - h, c[2] - h), 2 * h, 2 * h, fill=False, ec="white", lw=1.2, ls="--"))
        # P2/P3 and P4/P5 differ only in y, so they share a spot in the y = 0 projection.
        spots: dict[tuple, list[str]] = {}
        for p in iso["poses"]:
            pc = p["stats"]["commanded"]
            spots.setdefault((round(pc[0], 6), round(pc[2], 6)), []).append(p["pose"])
        for (px, pz), names in spots.items():
            a.plot(px, pz, "o", ms=4, mfc="white", mec="black")
            right = px > c[0]  # keep labels inside the axes near the outer edge
            a.annotate(
                "/".join(names), (px, pz), xytext=(-4 if right else 4, 4), textcoords="offset points",
                ha="right" if right else "left", fontsize=7, color="white",
            )
        a.set_aspect("equal")
        a.set_xlabel("x (m)")
        a.set_ylabel("z (m)")
        a.set_facecolor("#1a1a1a")
        a.set_xlim(x.min() - step, x.max() + step)
        a.set_ylim(z.min() - step, z.max() + step)

    ax = axes[2]
    d = np.arange(10)
    ax.bar(d - 0.2, gate["decile_failure_rate"], width=0.4, label="all reachable targets")
    ax.bar(d + 0.2, gate["decile_failure_rate_away_from_limits"], width=0.4, label=">10° from joint limits")
    ax.set_xticks(d)
    ax.set_xlabel("manipulability decile (0 = nearest singularity)")
    ax.set_ylabel("IK failure rate, ready-pose start")
    ax.set_title(f"IK failures vs w  (Spearman ρ = {gate['spearman_w_failed']:.2f})")
    ax2 = ax.twinx()
    ax2.plot(d, gate["local_start_decile_mean_iterations"], "k.-", label="mean iterations, local start (0 failures)")
    ax2.set_ylabel("SDLS iterations, local start")
    ax2.set_ylim(0, max(gate["local_start_decile_mean_iterations"]) * 1.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.suptitle("BoneDry ik_robot_arm: ISO 9283 cube and manipulability map", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def bonedry_export(fmt: str) -> str:
    return subprocess.check_output(
        [str(BIN), "eval", str(SCRIPT), "--format", fmt, "--out", "-"], cwd=ROOT
    ).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", type=Path, help="reuse an existing experiment JSON instead of running cargo")
    ap.add_argument("--no-write", action="store_true", help="do not write bench/results artifacts")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="bonedry_iso9283_"))
    exp_path = args.experiment or tmp / "experiment.json"
    if not args.experiment:
        env = dict(os.environ, BONEDRY_ISO9283_OUT=str(exp_path))
        subprocess.run(
            ["cargo", "test", "--release", "-p", "bonedry-cli", "--test", "iso9283_manipulability", "--", "--nocapture"],
            cwd=ROOT, env=env, check=False,
        )
        if not exp_path.exists():
            print("experiment JSON was not written", file=sys.stderr)
            return 2
    if not BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "bonedry-cli"], cwd=ROOT, check=True)
    exp = json.loads(exp_path.read_text())

    urdf = bonedry_export("urdf")
    mjcf = bonedry_export("mjcf")
    mjcf_path = tmp / "arm.xml"
    mjcf_path.write_text(mjcf)

    import mujoco
    import pinocchio

    engines = [
        (PinocchioEngine.from_urdf(urdf), False),
        (MujocoEngine.from_xml("mujoco/mjcf", mjcf), True),
        (PinocchioEngine.from_mjcf(mjcf_path), True),
        (MujocoEngine.from_xml("mujoco/urdf", urdf, root=exp["root_link"]), False),
    ]
    failures: list[str] = []
    reports = []
    for eng, strict in engines:
        r = compare_engine(eng, exp, strict)
        reports.append(r)
        e = r["max_error"]
        print(
            f"{r['engine']:15s} {r['samples']} configs  link {e['link_pos_m']:.2e} m / {e['link_rot_rad']:.2e} rad"
            f"  tip {e['tip_m']:.2e} m  J {e['jac']:.2e}  w rel {e['w_rel']:.2e}"
            + (f"  link offsets {r['link_offset_max']:.1e}, mount {r['rest_calibration']['mount']['translation_m']}" if strict else "")
        )
        if not r["fk_pass"]:
            failures.append(f"{r['engine']}: FK differs by {max(e['link_pos_m'], e['tip_m']):.3e} m (> {FK_TOL_M:g}) at {r['worst_sample']}")
        if not r["jacobian_pass"]:
            failures.append(f"{r['engine']}: Jacobian differs by {e['jac']:.3e} (> {JAC_TOL:g}) at {r['worst_sample']['jac']}")
        if e["w_rel"] > W_REL_TOL:
            failures.append(f"{r['engine']}: manipulability rel. error {e['w_rel']:.3e} (> {W_REL_TOL:g})")
        if strict and not r["uncalibrated_pass"]:
            failures.append(f"{r['engine']}: MJCF body frames are not BoneDry link frames ({r['link_offset_max']:.3e})")

    mj_eng = engines[1][0]
    grid_w, slice_w, map_tip = external_map(mj_eng, exp)
    pts = np.array([r[:8] for r in exp["map"]["points"]], dtype=float)
    bd_w = pts[:, 3]
    map_w_rel = float(np.max(np.abs(grid_w - bd_w) / np.maximum(bd_w, 1e-6)))
    failed = 1.0 - pts[:, 5]
    local = np.array([r[11:14] for r in exp["map"]["points"]], dtype=float)
    gate = singularity_gate(grid_w, failed, pts[:, 4], local[:, 2])
    gate["local_start_failure_rate"] = float(1.0 - local[:, 0].mean())
    print(f"map: {len(pts)} targets, MuJoCo w vs BoneDry w max rel {map_w_rel:.2e}, closed-form tip {map_tip:.2e} m")
    print("IK failure rate by MuJoCo-w decile:", " ".join(f"{x:.3f}" for x in gate["decile_failure_rate"]))
    print("  >10° from limits:                ", " ".join(f"{x:.3f}" for x in gate["decile_failure_rate_away_from_limits"]))
    print(f"  Spearman(w, failed) = {gate['spearman_w_failed']:.3f}")
    print(
        f"local start: failure rate {gate['local_start_failure_rate']:.3f}, mean iterations by decile",
        " ".join(f"{x:.1f}" for x in gate["local_start_decile_mean_iterations"]),
        f"Spearman(w, iterations) = {gate['local_start_spearman_w_iterations']:.3f}",
    )
    print(f"singularity gate {'PASS' if gate['pass'] else 'FAIL'}")
    # Which singularity: shoulder (tip near the yaw axis) or wrist (arm stretched, sin θ_wrist ≈ 0).
    rho = np.hypot(pts[:, 0], pts[:, 1])
    qcols = np.array([r[8:11] for r in exp["map"]["points"]], dtype=float)
    near_shoulder = rho < 0.03
    near_wrist = np.abs(qcols[:, 2]) < math.radians(15.0)
    neither = ~near_shoulder & ~near_wrist
    by_kind = {
        "shoulder_rho_lt_3cm": {"n": int(near_shoulder.sum()), "failure_rate": float(failed[near_shoulder].mean())},
        "wrist_lt_15deg": {"n": int(near_wrist.sum()), "failure_rate": float(failed[near_wrist].mean())},
        "neither": {"n": int(neither.sum()), "failure_rate": float(failed[neither].mean())},
    }
    for k, m in [("shoulder_rho_lt_3cm", near_shoulder), ("wrist_lt_15deg", near_wrist), ("neither", neither)]:
        by_kind[k]["local_start_mean_iterations"] = float(local[m, 2].mean())
    gate["by_singularity_kind"] = by_kind
    print(
        "  by kind:",
        ", ".join(
            f"{k} fail {v['failure_rate']:.3f} / local iters {v['local_start_mean_iterations']:.1f} (n={v['n']})"
            for k, v in by_kind.items()
        ),
    )
    if map_tip > FK_TOL_M:
        failures.append(f"mujoco/mjcf: closed-form map configurations miss their targets by {map_tip:.3e} m")
    if map_w_rel > W_REL_TOL:
        failures.append(f"mujoco/mjcf: map manipulability rel. error {map_w_rel:.3e}")
    if not gate["pass"]:
        failures.append("IK failures do not rise near singularities (external manipulability)")

    iso_rows = [
        {
            "pose": p["pose"],
            "commanded_m": p["stats"]["commanded"],
            "AP_P_m": p["stats"]["ap_p_m"],
            "RP_l_m": p["stats"]["rp_l_m"],
            "ik_failures": p["ik_failures"],
            "cycles": p["cycles"],
            "mean_iterations": p["mean_iterations"],
            "w": p["manipulability_w"],
        }
        for p in exp["iso9283"]["poses"]
    ]
    for r in iso_rows:
        print(f"ISO {r['pose']}: AP_P {r['AP_P_m']:.3e} m  RP_l {r['RP_l_m']:.3e} m  failures {r['ik_failures']}/{r['cycles']}  w {r['w']:.3e}")

    summary = {
        "rig": exp["rig"],
        "engines": {"pinocchio": pinocchio.__version__, "mujoco": mujoco.__version__, "numpy": np.__version__},
        "tolerances": {"fk_m": FK_TOL_M, "jacobian": JAC_TOL, "w_rel": W_REL_TOL},
        "iso9283": {"cube": exp["iso9283"]["cube"], "cycle_order": exp["iso9283"]["cycle_order"], "poses": iso_rows},
        "fk_jacobian": reports,
        "manipulability_map": {
            "n_reachable_targets": len(pts),
            "grid_step_m": exp["map"]["grid_step_m"],
            "overall_ik_failure_rate": float(failed.mean()),
            "mujoco_vs_bonedry_w_max_rel": map_w_rel,
            "singularity_gate": gate,
            "bonedry_internal_gate": exp["map"]["gate"],
        },
        "failures": failures,
        "pass": not failures,
    }
    if not args.no_write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "iso9283_manipulability.json").write_text(json.dumps(summary, indent=2) + "\n")
        plot(exp, slice_w, gate, RESULTS / "iso9283_manipulability.png")
        print(f"wrote {RESULTS / 'iso9283_manipulability.json'} and .png")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
