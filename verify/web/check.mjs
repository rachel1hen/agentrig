// Runs inside headless Chromium. Loads a GLB with three.js's GLTFLoader and
// proves it is a usable game rig, not merely a parseable file:
//
//   * geometry exists and every vertex is finite
//   * the rig representation matches what the recipe manifest declares
//     (rig_mode) -- a skinned recipe that exports rigid is a real defect
//   * animations exist, and sampling them moves bones actually move
//
// Both representations this engine emits are handled, same as the Blender
// oracle: skinned (THREE.Bone + SkinnedMesh) and rigid (node hierarchy where
// each bone carries its own mesh).
//
// Query: ?glb=<url>&rig=<skinned|rigid|any>
// Result lands on window.__AGENTRIG_RESULT__ = {ok, ...} or {ok:false, error}.

import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

const params = new URLSearchParams(location.search);
const url = params.get('glb');
const expected = params.get('rig') || 'any';
const SAMPLES = 5;

function say(msg) {
  document.getElementById('log').textContent += '\n' + msg;
}

// A channel is a bone (skinned) or a mesh object (rigid). Position AND
// orientation: a bone rotating about its own origin keeps a stationary
// position, so position alone reports "no motion" for rotation-only clips.
function channelsOf(root, skinned) {
  const bones = new Set();
  const meshes = [];
  root.traverse((o) => {
    if (skinned) {
      if (o.isBone) bones.add(o);
      if (o.isSkinnedMesh && o.skeleton) o.skeleton.bones.forEach((b) => bones.add(b));
    } else if (o.isMesh) {
      meshes.push(o);
    }
  });
  return skinned ? [...bones] : meshes;
}

function snapshot(channels) {
  return channels.map((c) => {
    c.updateWorldMatrix(true, false);
    const p = new THREE.Vector3().setFromMatrixPosition(c.matrixWorld);
    const q = new THREE.Quaternion().setFromRotationMatrix(c.matrixWorld);
    return [p.x, p.y, p.z, q.x, q.y, q.z, q.w];
  });
}

function movedCount(a, b) {
  let moved = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    for (let k = 0; k < 7; k++) {
      if (Math.abs(a[i][k] - b[i][k]) > 1e-6) { moved++; break; }
    }
  }
  return moved;
}

function finiteGeometry(root, errors) {
  let meshes = 0;
  let nonFinite = 0;
  root.traverse((o) => {
    if (!o.isMesh) return;
    meshes++;
    const pos = o.geometry?.attributes?.position;
    if (!pos) { errors.push(`mesh ${o.name || o.id} has no position attribute`); return; }
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        nonFinite++;
        break;
      }
    }
    const bb = new THREE.Box3().setFromObject(o);
    if (!Number.isFinite(bb.min.x) || !Number.isFinite(bb.max.x)) {
      errors.push(`mesh ${o.name || o.id} has a non-finite bounding box`);
    }
  });
  return { meshes, nonFinite };
}

async function run() {
  const result = { ok: false, errors: [] };
  if (!url) { result.errors.push('no ?glb= parameter'); return result; }

  let gltf;
  try {
    gltf = await new GLTFLoader().loadAsync(url);
  } catch (e) {
    result.errors.push(`three.js GLTFLoader failed: ${e && e.message ? e.message : e}`);
    return result;
  }

  const root = gltf.scene || gltf.scenes[0];
  if (!root) { result.errors.push('glb loaded but has no scene'); return result; }

  const skinned = [];
  let meshes = 0;
  root.traverse((o) => {
    if (o.isSkinnedMesh) skinned.push(o);
    if (o.isMesh) meshes++;
  });
  const skins = root.traverse ? skinned.length : 0;
  const boneCount = new Set();
  skinned.forEach((m) => { if (m.skeleton) m.skeleton.bones.forEach((b) => boneCount.add(b)); });
  root.traverse((o) => { if (o.isBone) boneCount.add(o); });

  const mode = skinned.length > 0 ? 'skinned' : 'rigid';
  result.rig_mode = mode;
  result.objects = root.children.length;
  result.skinned_meshes = skinned.length;
  result.bones = boneCount.size;
  result.animations = (gltf.animations || []).map((a) => ({ name: a.name, duration: a.duration }));
  result.clip_count = result.animations.length;

  const geo = finiteGeometry(root, result.errors);
  result.meshes = geo.meshes;
  if (geo.meshes === 0) result.errors.push('0 meshes loaded');
  if (geo.nonFinite) result.errors.push(`${geo.nonFinite} mesh(es) with non-finite vertices`);
  if (result.clip_count === 0) result.errors.push('0 animations loaded');

  if (expected !== 'any' && expected !== mode) {
    result.errors.push(`manifest declares rig_mode ${expected} but the export is ${mode}`);
  }
  if (mode === 'skinned' && boneCount.size < 2) {
    result.errors.push(`skinned export carries only ${boneCount.size} bone(s)`);
  }

  const channels = channelsOf(root, mode === 'skinned');
  result.bone_samples = channels.length;

  const mixer = new THREE.AnimationMixer(root);
  const perClip = [];
  let totalPossible = 0;
  let totalMoved = 0;
  for (const clip of gltf.animations || []) {
    if (clip.duration <= 0) { perClip.push({ name: clip.name, note: 'zero-duration clip skipped' }); continue; }
    const action = mixer.clipAction(clip);
    action.reset().play();
    const times = Array.from({ length: SAMPLES }, (_, i) => (clip.duration * i) / (SAMPLES - 1));
    const frames = times.map((t) => { mixer.setTime(t); root.updateWorldMatrix(true, true); return snapshot(channels); });
    action.stop();
    let moved = 0;
    let possible = 0;
    for (let i = 1; i < frames.length; i++) {
      possible += Math.min(frames[0].length, frames[i].length);
      moved += movedCount(frames[0], frames[i]);
    }
    totalPossible += possible;
    totalMoved += moved;
    perClip.push({
      name: clip.name,
      duration: clip.duration,
      moved,
      possible,
      ok: moved > 0,
    });
    if (moved === 0) {
      result.errors.push(`clip ${clip.name}: no bone moved across ${SAMPLES} samples`);
    }
  }
  result.clips = perClip;
  result.bone_changes = totalMoved;
  result.bone_changes_possible = totalPossible;

  result.ok = result.errors.length === 0;
  return result;
}

run().then((r) => {
  window.__AGENTRIG_RESULT__ = r;
  say(r.ok ? `PASS ${JSON.stringify(r.rig_mode)}` : `FAIL ${r.errors.join('; ')}`);
}).catch((e) => {
  window.__AGENTRIG_RESULT__ = { ok: false, errors: [String(e && e.stack ? e.stack : e)] };
  say('FAIL ' + e);
});