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
import {
  resolveFxConfig,
  enhancePbrMaterials,
  createCascadedShadowRig,
  createVolumetricAtmosphere,
  createInstancedFloraAndPetals,
  createFxPostPipeline,
} from './fx_pipeline.mjs';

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

  // 2x supersampling: the WebGL drawing buffer is 1280x840 (>= 1280px wide) for a
  // 640x420 frame, so `toDataURL` captures carry twice the sample density and the
  // contact-sheet tiles downscale cleanly instead of stretching raw pixels.
  const W = 1280;
  const H = 840;
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H);
  renderer.setClearColor(0x1b2130, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Remove the browser's default 8px body margin so the canvas sits flush and the
  // viewport (set 1:1 in castle_shots.mjs) maps exactly onto the drawing buffer.
  document.body.style.margin = '0';
  document.body.style.background = '#1b2130';
  document.body.appendChild(renderer.domElement);

  const fx = resolveFxConfig(params.get('fx'), 'castle');
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(_studioGradient()).texture;
  scene.environmentIntensity = 0.95;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;
  const shadowRig = createCascadedShadowRig(scene, centre, size, maxDim, fx, {
    sunX: radius * 1.4,
    sunY: size.y * 2.0,
    sunZ: radius * 1.2,
    hemiIntensity: 0.52,
    fillIntensity: 0.52,
    rimIntensity: 0.95,
  });
  const pbrFx = enhancePbrMaterials(scene, renderer, fx, { sunDir: shadowRig.sunDir });
  const atmoFx = createVolumetricAtmosphere(scene, centre, size, maxDim, shadowRig.sunDir, fx, {
    fogColor: 0x1b2436,
    fogDensity: Math.min(0.012, 0.14 / Math.max(maxDim, 4.0)),
    rayOpacity: 0.055,
  });
  const instFx = createInstancedFloraAndPetals(scene, bbox, centre, size, maxDim, yFloor, fx, {
    scatterGroundTufts: false,
    petalCount: 110,
  });

  const camera = new THREE.PerspectiveCamera(58, W / H, 0.05, radius * 40);
  const postFx = createFxPostPipeline(renderer, scene, camera, W, H, fx);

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

  // Tile geometry matches the 1280x840 capture frames exactly (480x315 image
  // area = 0.375 scale, plus a 24px label strip), so contain-fit never squashes
  // or letterboxes a correctly-sized shot.
  const tile = document.createElement('canvas');
  const COLS = 4, TW = 480, LABEL_H = 24;
  const imgH = Math.round(TW * H / W); // 480 * 840/1280 = 315
  const TH = imgH + LABEL_H;
  tile.width = COLS * TW;
  tile.height = Math.ceil(views.length / COLS) * TH;
  const ctx = tile.getContext('2d');
  ctx.fillStyle = '#0d1118';
  ctx.fillRect(0, 0, tile.width, tile.height);

  // High-quality downscale: halve on an offscreen canvas while the source is at
  // least 2x the target (box filter per step), then one smooth fit-resize. For a
  // 1280x840 frame into a 480px tile this is one 2x halve + one 0.75 scale.
  const scratch = document.createElement('canvas');
  const sctx = scratch.getContext('2d');
  const downscale = (src0, targetW, targetH) => {
    let src = src0;
    while (src.width >= targetW * 2 && src.height >= targetH * 2) {
      scratch.width = Math.max(1, src.width >> 1);
      scratch.height = Math.max(1, src.height >> 1);
      sctx.imageSmoothingEnabled = true;
      sctx.imageSmoothingQuality = 'high';
      sctx.clearRect(0, 0, scratch.width, scratch.height);
      sctx.drawImage(src, 0, 0, scratch.width, scratch.height);
      const step = document.createElement('canvas');
      step.width = scratch.width;
      step.height = scratch.height;
      step.getContext('2d').drawImage(scratch, 0, 0);
      src = step;
    }
    return src;
  };

  views.forEach((view, i) => {
    const t = 0.35 + i * 0.22;
    pbrFx.update(t);
    atmoFx.update(t);
    instFx.update(t);
    camera.position.set(...view.pos);
    camera.lookAt(...view.target);
    shadowRig.focusNearTarget(new THREE.Vector3(...view.target));
    postFx.render(0.0);
    shots.push({ name: view.name, data: renderer.domElement.toDataURL('image/png') });
    const col = i % COLS, row = Math.floor(i / COLS);
    // Aspect-preserving contain-fit, centred: never squash, never letterbox.
    const fitted = downscale(renderer.domElement, TW, imgH);
    const scale = Math.min(TW / fitted.width, imgH / fitted.height);
    const drawW = Math.max(1, Math.round(fitted.width * scale));
    const drawH = Math.max(1, Math.round(fitted.height * scale));
    const drawX = col * TW + Math.floor((TW - drawW) / 2);
    const drawY = row * TH + Math.floor((imgH - drawH) / 2);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(fitted, drawX, drawY, drawW, drawH);
    ctx.fillStyle = '#000';
    ctx.fillRect(col * TW, row * TH + imgH, TW, LABEL_H);
    ctx.fillStyle = '#fff';
    ctx.font = '14px monospace';
    ctx.fillText(`${i + 1} ${view.name}`, col * TW + 8, row * TH + TH - 8);
  });

  window.__CASTLE_SHOTS__ = {
    ok: true,
    fx,
    fx_stats: {
      cascades: shadowRig.cascadeCount,
      petals: instFx.petalInstances,
      tufts: instFx.tuftInstances,
      god_ray_shafts: atmoFx.shafts,
      post_fx_active: postFx.active,
      ...pbrFx.stats,
    },
    count: shots.length,
    size: [size.x, size.y, size.z],
    centre: [centre.x, centre.y, centre.z],
    shots,
    sheet: tile.toDataURL('image/png'),
  };
}, undefined, (err) => {
  window.__CASTLE_SHOTS__ = { ok: false, error: String(err && err.message ? err.message : err) };
});