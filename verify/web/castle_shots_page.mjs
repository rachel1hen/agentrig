// Capture named views of an imported castle for the vision judge.
//
// The engine's own contact sheet is a single exterior render, so a judge could
// never see the interior. This page loads the exported glb in three.js, moves a
// camera through it, and returns one PNG per named viewpoint plus a labelled
// contact sheet. Labels matter: the NVIDIA vision model has been observed
// reading "F, R, T, ISO" off a render, so each tile is annotated with the view
// name and the sheet is what the judge is asked about.
//
// Views are placed relative to the model's own bounding box, so the same page
// works for any structure without knowing its dimensions in advance.

import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

// A small equirectangular studio gradient: warm from above, cool from below. It
// gives the metals something to reflect, which is the whole reason it exists.
function _studioGradient() {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const t = y / (size - 1);
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const sky = 0.55 + 0.45 * t;
      data[i] = Math.round(255 * (0.30 + 0.65 * sky));
      data[i + 1] = Math.round(255 * (0.34 + 0.60 * sky));
      data[i + 2] = Math.round(255 * (0.40 + 0.50 * t));
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.needsUpdate = true;
  return tex;
}

const params = new URLSearchParams(location.search);
const bbox = new THREE.Box3();
const size = new THREE.Vector3();
const centre = new THREE.Vector3();
const shots = [];

// Pick the open candidate spot with maximum clearance to scene meshes so an
// interior camera never ends up embedded inside a keep pillar or wall.
function pickClearInteriorPoint(scene, candidates, fallback) {
  const ray = new THREE.Raycaster();
  const dirs = [
    new THREE.Vector3(1, 0, 0), new THREE.Vector3(-1, 0, 0),
    new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, -1),
    new THREE.Vector3(0, 1, 0),
  ];
  let best = fallback;
  let bestClearance = -1;
  for (const pt of candidates) {
    const origin = new THREE.Vector3(...pt);
    let minD = Infinity;
    for (const d of dirs) {
      ray.set(origin, d);
      const hits = ray.intersectObject(scene, true);
      if (hits.length > 0 && hits[0].distance < minD) minD = hits[0].distance;
    }
    if (minD > bestClearance) {
      bestClearance = minD;
      best = pt;
    }
  }
  return best;
}

const loader = new GLTFLoader();
loader.load(params.get('glb') || '/glb', (gltf) => {
  const scene = gltf.scene;
  scene.updateMatrixWorld(true);
  bbox.setFromObject(scene);
  bbox.getSize(size);
  bbox.getCenter(centre);
  const radius = Math.max(size.x, size.y, size.z) / 2 || 1;
  const yFloor = bbox.min.y;

  const W = 960;
  const H = 640;
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H);
  renderer.setClearColor(0x1b2130, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  document.body.appendChild(renderer.domElement);

  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy ? renderer.capabilities.getMaxAnisotropy() : 1);
  scene.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat) continue;
      for (const val of Object.values(mat)) {
        if (val && val.isTexture) {
          val.anisotropy = maxAniso;
          val.needsUpdate = true;
        }
      }
    }
  });

  // The engine's exports carry their own PBR materials, so the page must supply
  // an environment, not just lights. Without one, three.js renders every
  // metallic surface as flat grey — measured on the knight, whose 26 parts
  // export metallicFactor 0.35 and came out a uniform clay silhouette while the
  // non-metal v1 reference (metallic 0.08) looked correct. That was the capture,
  // not the export.
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(_studioGradient()).texture;
  scene.environmentIntensity = 0.9;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  // A neutral three-point rig on top, the same for every attempt, so
  // shot-to-shot comparison stays fair.
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));
  const key = new THREE.DirectionalLight(0xffffff, 1.25);
  key.position.set(radius * 1.4, yFloor + size.y * 2.0, radius * 1.2);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xaaccff, 0.45);
  fill.position.set(-radius, yFloor + size.y * 0.6, -radius * 0.6);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffddaa, 0.35);
  rim.position.set(0.0, yFloor + size.y * 0.3, -radius * 1.6);
  scene.add(rim);

  const camera = new THREE.PerspectiveCamera(45, W / H, 0.05, radius * 40);

  const v = (n, x, y, z, tx, ty, tz) => ({ name: n, pos: [x, y, z], target: [tx, ty, tz] });
  const eyeY = yFloor + Math.min(2.2, Math.max(0.6, size.y * 0.22));
  const orbitY = yFloor + size.y * 0.58;
  const views = [];
  for (let i = 0; i < 8; i += 1) {
    const a = (i * Math.PI) / 4;
    views.push(v(`orbit_${i + 1}`,
      centre.x + Math.cos(a) * radius * 2.35,
      orbitY,
      centre.z + Math.sin(a) * radius * 2.35,
      centre.x, yFloor + size.y * 0.38, centre.z));
  }
  views.push(v('gate',
    centre.x, eyeY, centre.z + radius * 1.35,
    centre.x, eyeY, centre.z));
  const courtPos = pickClearInteriorPoint(scene, [
    [centre.x + radius * 0.35, eyeY, centre.z + radius * 0.35],
    [centre.x - radius * 0.35, eyeY, centre.z + radius * 0.35],
    [centre.x, eyeY, centre.z + radius * 0.45],
  ], [centre.x + radius * 0.35, eyeY, centre.z + radius * 0.35]);
  views.push(v('courtyard',
    courtPos[0], courtPos[1], courtPos[2],
    centre.x, yFloor + size.y * 0.28, centre.z));
  const hallPos = pickClearInteriorPoint(scene, [
    [centre.x, eyeY, centre.z],
    [centre.x + size.x * 0.15, eyeY, centre.z],
    [centre.x - size.x * 0.15, eyeY, centre.z],
    [centre.x, eyeY, centre.z + size.z * 0.15],
    [centre.x, eyeY, centre.z - size.z * 0.15],
  ], [centre.x, eyeY, centre.z]);
  views.push(v('great_hall',
    hallPos[0], hallPos[1], hallPos[2],
    hallPos[0] + radius * 0.6, eyeY + size.y * 0.05, hallPos[2] + radius * 0.6));
  views.push(v('keep_top',
    centre.x + radius * 1.15, yFloor + size.y * 1.45, centre.z + radius * 1.15,
    centre.x, yFloor + size.y * 0.35, centre.z));

  const tile = document.createElement('canvas');
  const COLS = 4, TW = 640, TH = 420, LABEL_H = 26;
  tile.width = COLS * TW;
  tile.height = Math.ceil(views.length / COLS) * TH;
  const ctx = tile.getContext('2d');
  ctx.fillStyle = '#0d1118';
  ctx.fillRect(0, 0, tile.width, tile.height);

  const imgH = TH - LABEL_H - 2;
  const scale = Math.min((TW - 4) / W, imgH / H);
  const drawW = Math.round(W * scale);
  const drawH = Math.round(H * scale);
  const padX = Math.floor((TW - drawW) / 2);

  views.forEach((view, i) => {
    camera.position.set(...view.pos);
    camera.lookAt(...view.target);
    renderer.render(scene, camera);
    shots.push({ name: view.name, data: renderer.domElement.toDataURL('image/png') });
    const col = i % COLS, row = Math.floor(i / COLS);
    ctx.drawImage(renderer.domElement, col * TW + padX, row * TH + 2, drawW, drawH);
    ctx.fillStyle = '#0d1118';
    ctx.fillRect(col * TW, row * TH + TH - LABEL_H, TW, LABEL_H);
    ctx.fillStyle = '#cfd8e8';
    ctx.font = 'bold 18px monospace';
    ctx.fillText(`${i + 1} ${view.name}`, col * TW + 10, row * TH + TH - 7);
  });

  window.__CASTLE_SHOTS__ = {
    ok: true,
    count: shots.length,
    size: [size.x, size.y, size.z],
    centre: [centre.x, centre.y, centre.z],
    shots,
    sheet: tile.toDataURL('image/png'),
  };
}, undefined, (err) => {
  window.__CASTLE_SHOTS__ = { ok: false, error: String(err && err.message ? err.message : err) };
});