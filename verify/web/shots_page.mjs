// Bone-free 3D PBR studio turnaround & clip-pose renderer in three.js.
// Exposes `window.__STUDIO__ = { ready, views, clips, size, render(i) }` so Playwright
// captures each view natively via compositor screenshots (`page.screenshot`) rather
// than calling `gl.ReadPixels` (`toDataURL`), avoiding ANGLE/SwiftShader context loss.

import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

function _studioGradient() {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const t = y / (size - 1);
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const u = x / (size - 1);
      // Bright studio softbox bands near horizon so brushed metals reflect silvery highlights.
      const band = Math.exp(-Math.pow((t - 0.56) * 4.2, 2)) * (0.65 + 0.35 * Math.cos(u * Math.PI * 4));
      const sky = 0.44 + 0.48 * t + 0.44 * band;
      data[i] = Math.min(255, Math.round(255 * Math.min(1.0, 0.38 + 0.62 * sky)));
      data[i + 1] = Math.min(255, Math.round(255 * Math.min(1.0, 0.42 + 0.58 * sky)));
      data[i + 2] = Math.min(255, Math.round(255 * Math.min(1.0, 0.48 + 0.52 * sky)));
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.needsUpdate = true;
  return tex;
}

const params = new URLSearchParams(location.search);
const glbUrl = params.get('glb') || '/glb';

const loader = new GLTFLoader();
loader.load(glbUrl, (gltf) => {
  const scene = gltf.scene || gltf.scenes[0];
  scene.traverse((obj) => {
    if (obj.isMesh) obj.frustumCulled = false;
  });
  scene.updateMatrixWorld(true);

  const bbox = new THREE.Box3().setFromObject(scene);
  const size = new THREE.Vector3();
  const centre = new THREE.Vector3();
  bbox.getSize(size);
  bbox.getCenter(centre);
  const maxDim = Math.max(size.x, size.y, size.z) || 1.0;
  const radius = 0.5 * maxDim;
  const yFloor = bbox.min.y;

  const W = 480;
  const H = 360;
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(W, H);
  renderer.setClearColor(0x161c28, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.28;
  renderer.domElement.style.display = 'block';
  document.body.appendChild(renderer.domElement);

  const rootScene = new THREE.Scene();
  rootScene.background = new THREE.Color(0x161c28);
  rootScene.add(scene);

  const pmrem = new THREE.PMREMGenerator(renderer);
  rootScene.environment = pmrem.fromEquirectangular(_studioGradient()).texture;
  rootScene.environmentIntensity = 1.55;

  // Subtle dark slate studio plinth beneath feet/base.
  const plinthGeo = new THREE.CylinderGeometry(radius * 1.25, radius * 1.32, Math.max(0.025, radius * 0.03), 36);
  const plinthMat = new THREE.MeshStandardMaterial({ color: 0x202738, roughness: 0.85, metalness: 0.12 });
  const plinth = new THREE.Mesh(plinthGeo, plinthMat);
  plinth.position.set(centre.x, yFloor - Math.max(0.015, radius * 0.015), centre.z);
  rootScene.add(plinth);

  rootScene.add(new THREE.HemisphereLight(0xeef4ff, 0x3b4459, 0.85));
  const key = new THREE.DirectionalLight(0xfff6ea, 1.85);
  key.position.set(centre.x + maxDim * 1.6, yFloor + maxDim * 2.1, centre.z + maxDim * 1.3);
  rootScene.add(key);

  const fill = new THREE.DirectionalLight(0x9fc2ff, 0.95);
  fill.position.set(centre.x - maxDim * 1.2, yFloor + maxDim * 0.9, centre.z - maxDim * 1.3);
  rootScene.add(fill);

  const rim = new THREE.DirectionalLight(0xffe0b2, 1.05);
  rim.position.set(centre.x - maxDim * 1.7, yFloor + maxDim * 1.3, centre.z + maxDim * 0.6);
  rootScene.add(rim);

  const clips = gltf.animations || [];
  const mixer = new THREE.AnimationMixer(scene);
  const findClip = (names) => {
    for (const pat of names) {
      const m = clips.find((c) => c.name.toLowerCase().includes(pat));
      if (m) return m;
    }
    return clips[0] || null;
  };
  const idleClip = findClip(['idle']);
  const walkClip = findClip(['walk', 'trot']);
  const actClip = findClip(['slash', 'gallop', 'attack', 'run']);

  const camera = new THREE.PerspectiveCamera(42, W / H, 0.04, maxDim * 30);
  const d = (radius / Math.tan((42 * Math.PI) / 360)) * 1.30;
  const cx = centre.x;
  const cy = yFloor + size.y * 0.50;
  const cz = centre.z;

  // BoneDry Z-up (+X forward, +Y left) -> glTF Y-up (+X forward, -Z left, +Z right).
  const viewSpecs = [
    { name: 'three_quarter', pos: [cx + d * 0.78, yFloor + size.y * 0.64, cz + d * 0.62], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'front', pos: [cx + d * 1.02, cy + size.y * 0.04, cz], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'side_profile', pos: [cx, cy + size.y * 0.04, cz + d * 1.02], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'back', pos: [cx - d * 0.98, yFloor + size.y * 0.62, cz + d * 0.18], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'upper_closeup', pos: [cx + d * 0.46, yFloor + size.y * 0.78, cz + d * 0.32], target: [cx, yFloor + size.y * 0.70, cz], clip: idleClip, frac: 0.0 },
    { name: 'pose_walk', pos: [cx + d * 0.66, yFloor + size.y * 0.56, cz + d * 0.75], target: [cx, cy, cz], clip: walkClip, frac: 0.35 },
    { name: 'pose_action', pos: [cx + d * 0.80, yFloor + size.y * 0.62, cz - d * 0.58], target: [cx, cy, cz], clip: actClip, frac: 0.45 },
    { name: 'opposite_three_quarter', pos: [cx + d * 0.72, yFloor + size.y * 0.60, cz - d * 0.68], target: [cx, cy, cz], clip: idleClip, frac: 0.5 },
  ];

  window.__STUDIO__ = {
    ready: true,
    ok: true,
    size: [size.x, size.y, size.z],
    clips: clips.map((c) => c.name),
    views: viewSpecs.map((v) => ({ name: v.name, clip: v.clip ? v.clip.name : '' })),
    render(idx) {
      const vs = viewSpecs[idx];
      if (!vs) return false;
      mixer.stopAllAction();
      if (vs.clip && vs.clip.duration > 0) {
        const action = mixer.clipAction(vs.clip);
        action.reset().play();
        mixer.setTime(vs.clip.duration * vs.frac);
      }
      rootScene.updateMatrixWorld(true);
      camera.position.set(...vs.pos);
      camera.lookAt(...vs.target);
      renderer.render(rootScene, camera);
      return true;
    },
  };
}, undefined, (err) => {
  window.__STUDIO__ = {
    ready: true,
    ok: false,
    error: String(err && err.message ? err.message : err),
  };
});
