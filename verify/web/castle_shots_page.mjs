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

const params = new URLSearchParams(location.search);
const size = new THREE.Vector3();
const centre = new THREE.Vector3();
const shots = [];

const loader = new GLTFLoader();
loader.load(params.get('glb') || '/glb', (gltf) => {
  const scene = gltf.scene;
  new THREE.Box3().setFromObject(scene).getSize(size);
  new THREE.Box3().setFromObject(scene).getCenter(centre);
  const radius = Math.max(size.x, size.y, size.z) / 2;

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(640, 420);
  renderer.setClearColor(0x1b2130, 1);
  document.body.appendChild(renderer.domElement);

  // The engine's exports carry their own colours but no lights, so the page
  // supplies a neutral three-point rig — the same one for every attempt, which
  // is what makes shot-to-shot comparison fair.
  scene.add(new THREE.AmbientLight(0xffffff, 0.55));
  const key = new THREE.DirectionalLight(0xffffff, 1.35);
  key.position.set(radius * 1.4, radius * 2.0, radius * 1.2);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xaaccff, 0.5);
  fill.position.set(-radius, radius * 0.4, -radius * 0.6);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffddaa, 0.35);
  rim.position.set(0.0, -radius * 0.5, -radius * 1.6);
  scene.add(rim);

  const camera = new THREE.PerspectiveCamera(55, 640 / 420, 0.05, radius * 40);

  const v = (n, x, y, z, tx, ty, tz) => ({ name: n, pos: [x, y, z], target: [tx, ty, tz] });
  const y0 = centre.y;
  const views = [];
  for (let i = 0; i < 8; i += 1) {
    const a = (i * Math.PI) / 4;
    views.push(v(`orbit_${i + 1}`,
      centre.x + Math.cos(a) * radius * 2.4,
      y0 + size.y * 0.45,
      centre.z + Math.sin(a) * radius * 2.4,
      centre.x, y0 + size.y * 0.2, centre.z));
  }
  views.push(v('gate',
    centre.x, y0 + size.y * 0.05, centre.z + radius * 1.35,
    centre.x, y0 + size.y * 0.05, centre.z));
  views.push(v('courtyard',
    centre.x + radius * 0.5, y0 + size.y * 0.08, centre.z + radius * 0.4,
    centre.x + radius * 1.4, y0 + size.y * 0.05, centre.z + radius * 1.4));
  views.push(v('great_hall',
    centre.x, y0 + size.y * 0.12, centre.z,
    centre.x + radius * 0.7, y0 + size.y * 0.10, centre.z + radius * 0.7));
  views.push(v('keep_top',
    centre.x + radius * 0.9, y0 + size.y * 1.25, centre.z + radius * 0.9,
    centre.x, y0 + size.y * 0.3, centre.z));

  const tile = document.createElement('canvas');
  const COLS = 4, TW = 480, TH = 300;
  tile.width = COLS * TW;
  tile.height = Math.ceil(views.length / COLS) * TH;
  const ctx = tile.getContext('2d');

  views.forEach((view, i) => {
    camera.position.set(...view.pos);
    camera.lookAt(...view.target);
    renderer.render(scene, camera);
    shots.push({ name: view.name, data: renderer.domElement.toDataURL('image/png') });
    const col = i % COLS, row = Math.floor(i / COLS);
    ctx.drawImage(renderer.domElement, col * TW + 2, row * TH + 2, TW - 4, TH - 22);
    ctx.fillStyle = '#000';
    ctx.fillRect(col * TW, row * TH + TH - 20, TW, 20);
    ctx.fillStyle = '#fff';
    ctx.font = '16px monospace';
    ctx.fillText(`${i + 1} ${view.name}`, col * TW + 8, row * TH + TH - 6);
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