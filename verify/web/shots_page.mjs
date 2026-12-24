// Bone-free 3D PBR studio turnaround & clip-pose renderer in three.js.
// Exposes `window.__STUDIO__ = { ready, views, clips, size, render(i) }` so Playwright
// captures each view natively via compositor screenshots (`page.screenshot`) rather
// than calling `gl.ReadPixels` (`toDataURL`), avoiding ANGLE/SwiftShader context loss.

import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

function _studioGradient() {
  const w = 128;
  const h = 64;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const t = y / (h - 1);
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const u = x / (w - 1);
      // High-contrast studio softbox bands over a dark floor so metals show crisp specular edges.
      const horizonBand = Math.exp(-Math.pow((t - 0.56) * 5.2, 2)) * (0.52 + 0.48 * Math.cos(u * Math.PI * 4));
      const keySoftbox = Math.exp(-Math.pow((t - 0.78) * 5.0, 2)) * (0.55 + 0.45 * Math.cos((u - 0.18) * Math.PI * 2));
      const base = t < 0.42 ? (0.10 + 0.16 * (t / 0.42)) : (0.18 + 0.44 * ((t - 0.42) / 0.58));
      const lum = Math.min(1.0, base + 0.56 * horizonBand + 0.34 * keySoftbox);
      data[i] = Math.min(255, Math.round(255 * Math.min(1.0, lum * 0.98 + 0.02)));
      data[i + 1] = Math.min(255, Math.round(255 * Math.min(1.0, lum * 1.0 + 0.02)));
      data[i + 2] = Math.min(255, Math.round(255 * Math.min(1.0, lum * 1.04 + 0.03)));
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.needsUpdate = true;
  return tex;
}

const params = new URLSearchParams(location.search);
const glbUrl = params.get('glb') || '/glb';

const loader = new GLTFLoader();
loader.load(glbUrl, (gltf) => {
  const scene = gltf.scene || gltf.scenes[0];

  // 2x supersampling: the WebGL drawing buffer is 1280x960 (>= 1280px wide) for a
  // 640x480 4:3 frame, so tile sheets downscale cleanly and text/edges stay crisp
  // after the compositor screenshot is halved.
  const VIEW_W = 640;
  const VIEW_H = 480;
  const SS = 2;
  const W = VIEW_W * SS;
  const H = VIEW_H * SS;
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H);
  // Pin the page to the canvas exactly: removing the browser's default 8px body
  // margin lets the Playwright viewport screenshot map 1:1 onto the WebGL buffer.
  document.body.style.margin = '0';
  document.body.style.background = '#161c28';
  renderer.setClearColor(0x161c28, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.14;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.style.display = 'block';
  document.body.appendChild(renderer.domElement);

  // Enable texture anisotropy (capped to the hardware maximum) so PBR maps reads
  // crisply at the steep grazing angles the turnaround cameras hit.
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  scene.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.frustumCulled = false;
    obj.castShadow = true;
    obj.receiveShadow = true;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat) continue;
      let touched = false;
      for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
        const tex = mat[key];
        if (tex && tex.anisotropy < maxAniso) {
          tex.anisotropy = maxAniso;
          tex.needsUpdate = true;
          touched = true;
        }
      }
      if (touched) mat.needsUpdate = true;
    }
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

  const rootScene = new THREE.Scene();
  rootScene.background = new THREE.Color(0x161c28);
  rootScene.add(scene);

  const pmrem = new THREE.PMREMGenerator(renderer);
  rootScene.environment = pmrem.fromEquirectangular(_studioGradient()).texture;
  rootScene.environmentIntensity = 1.15;

  // Sleek dark subtle shadow disc beneath feet/base (never an oversized grey saucer).
  const isWide = Math.max(size.x, size.z) > size.y * 1.25;
  const horizR = 0.5 * Math.hypot(size.x, size.z);
  const plinthR = isWide
    ? radius * 1.04
    : Math.min(radius * 1.04, Math.max(horizR * 1.14, radius * 0.74));
  const plinthH = Math.max(0.015, radius * 0.015);
  const plinthGeo = new THREE.CylinderGeometry(plinthR * 0.985, plinthR, plinthH, 64);
  const plinthMat = new THREE.MeshStandardMaterial({
    color: 0x1b2130,
    roughness: 0.94,
    metalness: 0.04,
    envMapIntensity: 0.35,
  });
  const plinth = new THREE.Mesh(plinthGeo, plinthMat);
  plinth.position.set(centre.x, yFloor - plinthH * 0.5, centre.z);
  plinth.receiveShadow = true;
  plinth.castShadow = false;
  rootScene.add(plinth);

  rootScene.add(new THREE.HemisphereLight(0xeef4ff, 0x222938, 0.58));
  const key = new THREE.DirectionalLight(0xfff6ea, 2.35);
  key.position.set(centre.x + maxDim * 1.5, yFloor + maxDim * 2.1, centre.z + maxDim * 1.25);
  key.target.position.copy(centre);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  const shadowSpan = Math.max(maxDim * 0.95, 0.5);
  key.shadow.camera.near = Math.max(0.04, maxDim * 0.25);
  key.shadow.camera.far = maxDim * 6.5;
  key.shadow.camera.left = -shadowSpan;
  key.shadow.camera.right = shadowSpan;
  key.shadow.camera.top = shadowSpan;
  key.shadow.camera.bottom = -shadowSpan;
  key.shadow.bias = -0.0003;
  key.shadow.normalBias = Math.max(0.0008, maxDim * 0.004);
  key.shadow.radius = 2;
  rootScene.add(key);
  rootScene.add(key.target);

  const fill = new THREE.DirectionalLight(0x8fb8ff, 0.78);
  fill.position.set(centre.x - maxDim * 1.2, yFloor + maxDim * 0.9, centre.z - maxDim * 1.3);
  rootScene.add(fill);

  const rim = new THREE.DirectionalLight(0xffddb0, 1.32);
  rim.position.set(centre.x - maxDim * 1.65, yFloor + maxDim * 1.35, centre.z + maxDim * 0.65);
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

  const fovDeg = 36;
  const near = Math.max(0.02, maxDim * 0.001);
  const camera = new THREE.PerspectiveCamera(fovDeg, W / H, near, maxDim * 30);
  const d = (radius / Math.tan((fovDeg * Math.PI) / 360)) * 1.12;
  const cx = centre.x;
  const cy = yFloor + size.y * 0.50;
  const cz = centre.z;
  const camY34 = isWide ? yFloor + Math.max(size.y * 0.64, maxDim * 0.34) : yFloor + size.y * 0.64;

  // BoneDry Z-up (+X forward, +Y left) -> glTF Y-up (+X forward, -Z left, +Z right).
  const frontFovRad = (fovDeg * Math.PI) / 360;
  const frontSpan = Math.max(size.y, size.z) * 1.15;
  const frontDist = isWide
    ? Math.min(d * 1.02, size.x * 0.5 + (frontSpan * 0.5 / Math.tan(frontFovRad)) * 1.35)
    : d * 1.02;
  const viewSpecs = [
    { name: 'three_quarter', pos: [cx + d * 0.78, camY34, cz + d * 0.62], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'front', pos: [cx + frontDist, cy + (isWide ? Math.min(maxDim * 0.04, size.y * 0.05) : size.y * 0.04), cz], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'side_profile', pos: [cx, cy + (isWide ? 0.0 : size.y * 0.04), cz + d * 1.02], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'back', pos: [cx - d * 0.98, camY34, cz + d * 0.18], target: [cx, cy, cz], clip: idleClip, frac: 0.0 },
    { name: 'upper_closeup', pos: [cx + d * 0.46, yFloor + size.y * 0.78, cz + d * 0.32], target: [cx, yFloor + size.y * 0.70, cz], clip: idleClip, frac: 0.0 },
    { name: 'pose_walk', pos: [cx + d * 0.66, isWide ? camY34 : yFloor + size.y * 0.56, cz + d * 0.75], target: [cx, cy, cz], clip: walkClip, frac: 0.35 },
    { name: 'pose_action', pos: [cx + d * 0.80, isWide ? camY34 : yFloor + size.y * 0.62, cz - d * 0.58], target: [cx, cy, cz], clip: actClip, frac: 0.45 },
    { name: 'opposite_three_quarter', pos: [cx + d * 0.72, isWide ? camY34 : yFloor + size.y * 0.60, cz - d * 0.68], target: [cx, cy, cz], clip: idleClip, frac: 0.5 },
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
