# Local patches to vendored upstream

`crates/` is a vendored copy of the upstream engine
[`wrong-nebula/bonedry`](https://github.com/wrong-nebula/bonedry) (MIT OR Apache-2.0).
This file records every place where **our fork diverges from upstream**.

**Policy (owner decision, 2026-12-16):** a defect in the engine is fixed **here**, in this
fork. We do **not** open pull requests against `wrong-nebula/bonedry`, and we do not push
anything to it. The upstream remote exists for *reading* (tracking new upstream releases),
not for writing.

## How to spot a divergence

```bash
git diff upstream/main -- crates/          # everything that is ours, not upstream's
git log --oneline upstream/main -- crates/ # upstream's own history for the same files
```

Every file listed below carries a `LOCAL PATCH (agentrig fork)` header comment pointing
back here. Keep that comment at the top of the file (not next to the changed lines) so an
upstream rebase does not collide with it.

## `crates/bonedry-motion/src/gamedev.rs` and `crates/bonedry-motion/src/traversal.rs`

**Upstream behaviour.** Each of those files carries its own private copy of
`eval_tree_world_3d()`, and upstream's two copies did not agree with each other:

| copy | upstream composition | delta frame |
|---|---|---|
| `gamedev.rs` | `rest_local.rot.mul(dq)` | the **child's** local frame |
| `traversal.rs` | `dr.mul(rel_rest.rot)` | the **parent's** frame (unconjugated) |

Every generator in the crate authors its deltas in **character/world axes** - e.g.
`Quat::from_axis_angle(Vec3::Y, elbow)` for an elbow, `Vec3::new(0.08 * lunge, 0, ..)` for a
forward lunge. Under upstream's child-local composition, a delta applied to a bone whose
rest rotation is large (a downward-hanging arm or forearm, rest rotation ~150-180 deg around
X) is reinterpreted in the bone's own axes, so the swing goes the wrong way.

**The fix (this fork).** Both copies now read the delta as character-frame and conjugate it
into the parent's rest frame before composing:

```rust
let dq_in_parent = parent_rest.rot.conjugate().mul(dq).mul(parent_rest.rot);
let dp_in_parent = parent_rest.rot.conjugate().rotate_vec3(dp);
```

The rotation half landed upstream-side in PR #22 (`8acaaad`, "forward sword slash"). This
change extends it to the second copy (`traversal.rs`, so jump / dodge roll / strafe blendspace
/ quadruped gait read deltas the same way) and to the translation half (so a link under a
rotated parent does not drift sideways instead of forward).

**Why it matters.** With two disagreeing copies in one crate, the same authored delta meant
two different things depending on which generator produced the clip - a rig animated by both
a swing attack and a walk cycle was internally inconsistent.

**Guard.** `crates/bonedry-motion/src/traversal.rs` carries
`eval_tree_keeps_deltas_in_the_character_frame_under_a_rotated_parent`, and
`gamedev.rs` carries `swing_attack_slashes_forward_not_backward_on_hanging_arm`. Both run in
the `engine-tests` CI job (`cargo test -p bonedry-motion`).

**Rebasing onto a newer upstream.** Take upstream's version of both files, then re-apply the
delta-frame convention to *both* copies at once - never to one. If upstream ever adopts the
same convention upstream-side, drop this file's entry for these two files.

## Not patched on purpose

- `crates/bonedry-motion/src/d2/` (the 2D layer) keeps upstream's child-local angle
  composition. The 2D generators compensate for it explicitly in their own comments, and the
  2D rigs are planar, so the two 2D copies already agree with each other. Changing them would
  be a behaviour change with no defect behind it.
- Upstream's swing-attack **timing** constants (`t_wind`, `t_strike`, `t_hitstop`, the pitch /
  yaw amplitudes and the elbow easing) were retuned in PR #22. Those are taste, not a fix;
  they live in the fork until upstream's own numbers change.
