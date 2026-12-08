"""Runs INSIDE Blender. Import rig/animation exports and prove they load.

For each .glb: import, count objects/meshes/armatures/actions, verify every
vertex is finite, then step the timeline and record transforms to prove the
animation actually came through rather than just the static bind pose.

Two rig representations are accepted, because this engine emits both:
  * skinned  — an ARMATURE plus a mesh with JOINTS_0/WEIGHTS_0
  * rigid    — a node hierarchy where each bone carries its own mesh and the
               animation drives node transforms; Blender imports no armature
               for these, so motion is sampled from the mesh objects instead.

Invoked by verify/run_local_import.py as:

    blender -b --factory-startup --python blender_import_check.py -- <files...>

Emits one line: BLENDER_JSON:{...}
"""

import json
import math
import sys

import bpy  # noqa: F401  (provided by Blender)

FRAMES = (1, 8, 16)


def check(path):
    rec = {"file": path.split("\\")[-1].split("/")[-1], "ok": True, "errors": []}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=path)

        objs = list(bpy.data.objects)
        meshes = [o for o in objs if o.type == "MESH"]
        arms = [o for o in objs if o.type == "ARMATURE"]
        acts = list(bpy.data.actions)

        rec.update(objs=len(objs), meshes=len(meshes), armatures=len(arms),
                   actions=len(acts),
                   shape_key_meshes=sum(1 for m in meshes if m.data.shape_keys is not None))

        if not meshes:
            rec["ok"] = False
            rec["errors"].append("0 meshes imported")
        if not acts:
            rec["ok"] = False
            rec["errors"].append("0 actions imported (no animation)")

        rigid = bool(not arms and acts and meshes)
        rec["rig_mode"] = "rigid" if rigid else "skinned"
        if not arms and not rigid:
            rec["ok"] = False
            rec["errors"].append("0 armatures and no animation (not a rig)")

        for m in meshes:
            if len(m.data.vertices) == 0:
                rec["ok"] = False
                rec["errors"].append(f"mesh {m.name} has 0 verts")
            for v in m.data.vertices:
                if not all(math.isfinite(c) for c in v.co):
                    rec["ok"] = False
                    rec["errors"].append(f"mesh {m.name} non-finite vertex")
                    break

        scene = bpy.context.scene
        frame_trace = []
        sample_error = None

        if arms or rigid:
            for fr in FRAMES:
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                positions = []
                if rigid:
                    # Each bone is its own mesh object; its world matrix is the
                    # animated channel.
                    for o in meshes:
                        t = o.matrix_world.translation
                        r = o.matrix_world.to_euler()
                        positions.append((tuple(round(c, 6) for c in t),
                                          tuple(round(c, 6) for c in r)))
                else:
                    arm = arms[0]
                    world = arm.matrix_world
                    for bone in arm.pose.bones:
                        # Record both head and tail. A bone rotated about its
                        # own origin has a stationary head, so measuring only
                        # the head reports "no animation" for any rig whose
                        # clips are mostly rotation.
                        head = tuple(round(c, 6) for c in (world @ bone.head))
                        tail = tuple(round(c, 6) for c in (world @ bone.tail))
                        positions.append((head, tail))
                frame_trace.append(positions)

        if len(frame_trace) == 3 and all(frame_trace):
            moved = 0
            total = 0
            for i in range(len(frame_trace[0])):
                for j in (1, 2):
                    total += 1
                    if frame_trace[0][i] != frame_trace[j][i]:
                        moved += 1
            rec["bone_samples"] = len(frame_trace[0])
            rec["bone_changes"] = moved
            rec["bone_changes_possible"] = total
            if moved == 0:
                rec["ok"] = False
                rec["errors"].append(
                    "nothing moved between frames 1, 8 and 16 - animation did not import"
                )
        else:
            rec["errors"].append("could not evaluate motion (no armature/action)")

    except Exception as e:  # noqa: BLE001
        rec["ok"] = False
        rec["errors"].append(str(e))
    return rec


def main():
    paths = sys.argv[sys.argv.index("--") + 1:]
    results = [check(p) for p in paths]
    print("BLENDER_JSON:" + json.dumps(results))
    sys.stdout.flush()


main()