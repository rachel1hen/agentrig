// Browser-side Three.js multi-shot 3D video renderer for `agentrig-video`.
// Drives camera keyframes, skeletal AnimationMixer clips, ARKit morphTargetInfluences
// (viseme lip-sync from Rhubarb/audio_synth), HDRI/studio lighting presets, optical
// DOF vignette/rack-focus styling, and broadcast subtitle overlays.
import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

const HDRI_PRESETS = {
  warm_cafe_hdri: { bg: 0x241c16, key: 0xffe4c4, fill: 0x8bb6e8, rim: 0xff9a52, floor: 0x2d241e },
  studio_softbox: { bg: 0x161b26, key: 0xffffff, fill: 0x99b8ff, rim: 0xffd2a6, floor: 0x1d2331 },
  sunset_rim:     { bg: 0x221726, key: 0xffb36b, fill: 0x6f86d6, rim: 0xff6e7f, floor: 0x281e2c },
  neon_studio:    { bg: 0x0d1321, key: 0x72efdd, fill: 0xb5179e, rim: 0x4cc9f0, floor: 0x141b2d },
};

const lerp = (a, b, u) => a + (b - a) * u;
const easeInOut = (u) => {
  const x = Math.max(0, Math.min(1, u));
  return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
};

async function boot() {
  const params = new URLSearchParams(location.search);
  const glbUrl = params.get('glb') || '/glb';
  const planUrl = params.get('plan') || '/plan.json';
  const lipUrl = params.get('lipsync') || '/lipsync.json';

  const [plan, lipsync] = await Promise.all([
    fetch(planUrl).then((r) => r.json()),
    fetch(lipUrl).then((r) => (r.ok ? r.json() : { mouthCues: [] })).catch(() => ({ mouthCues: [] })),
  ]);

  const width = window.innerWidth || 540;
  const height = window.innerHeight || 960;
  const palette = HDRI_PRESETS[plan.hdri] || HDRI_PRESETS.studio_softbox;

  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: false });
  renderer.setSize(width, height);
  renderer.setPixelRatio(1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.shadowMap.enabled = true;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(palette.bg);
  scene.fog = new THREE.FogExp2(palette.bg, 0.045);

  const camera = new THREE.PerspectiveCamera(38, width / height, 0.05, 120);

  // Three-point + hemisphere studio rig
  scene.add(new THREE.HemisphereLight(palette.key, palette.floor, 0.9));
  const keyLight = new THREE.DirectionalLight(palette.key, 2.2);
  keyLight.position.set(3.2, 5.4, 4.0);
  keyLight.castShadow = true;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(palette.fill, 0.9);
  fillLight.position.set(-3.5, 2.8, 2.2);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(palette.rim, 1.4);
  rimLight.position.set(0.0, 3.6, -4.5);
  scene.add(rimLight);

  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(14, 48),
    new THREE.MeshStandardMaterial({ color: palette.floor, roughness: 0.85, metalness: 0.08 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const loader = new GLTFLoader();
  const gltf = await new Promise((resolve, reject) => loader.load(glbUrl, resolve, undefined, reject));
  const root = gltf.scene;
  scene.add(root);

  // Measure bounds & seat model cleanly at Y=0
  const box = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  root.position.x -= center.x;
  root.position.z -= center.z;
  root.position.y -= box.min.y;

  const radius = Math.max(0.5, Math.max(size.x, size.y, size.z) * 0.55);
  const targetY = Math.max(0.25, size.y * 0.52);

  // Skeletal AnimationMixer + ARKit morph target mesh discovery
  let mixer = null;
  let activeClip = null;
  let activeAction = null;
  let clipDur = 1.0;
  const allClips = gltf.animations || [];
  function selectClip(wantedName) {
    if (!mixer || allClips.length === 0) return;
    const key = String(wantedName || '').trim().toLowerCase();
    let chosen = allClips[0];
    if (key) {
      chosen = allClips.find((c) => (c.name || '').toLowerCase() === key)
        || allClips.find((c) => (c.name || '').toLowerCase().includes(key))
        || allClips[0];
    }
    if (chosen !== activeClip) {
      if (activeAction) activeAction.stop();
      activeClip = chosen;
      clipDur = Math.max(0.1, chosen.duration || 1.0);
      activeAction = mixer.clipAction(chosen);
      activeAction.reset().play();
    }
  }
  if (allClips.length > 0) {
    mixer = new THREE.AnimationMixer(root);
    selectClip('');
  }

  const morphMeshes = [];
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
        morphMeshes.push(obj);
      }
    }
  });

  const captionEl = document.getElementById('caption-bar');
  const dofEl = document.getElementById('dof-vignette');

  function sampleArkit(t) {
    for (const c of lipsync.mouthCues || []) {
      if (t >= c.start && t <= c.end && c.arkit) return c.arkit;
    }
    return { jawOpen: 0.0, mouthClose: 0.8, mouthFunnel: 0.0, mouthPucker: 0.0 };
  }

  function renderAt(t) {
    const shots = plan.shots || [];
    const shot = shots.find((s) => t >= s.start && t <= s.end) || shots[shots.length - 1] || {
      start: 0, end: plan.duration_s || 6,
      camera: { azimuth_deg: 35, elevation_deg: 12, fov_deg: 38, dist_mult: 2.2 },
      camera_end: { azimuth_deg: 20, elevation_deg: 10, fov_deg: 34, dist_mult: 1.7 },
      dof_focus_m: 2.2, dof_focus_end_m: 1.8, f_stop: 2.8, caption: '',
    };

    const span = Math.max(0.1, (shot.end || 2) - (shot.start || 0));
    const u = easeInOut((t - (shot.start || 0)) / span);
    const c0 = shot.camera || { azimuth_deg: 35, elevation_deg: 12, fov_deg: 38, dist_mult: 2.2 };
    const c1 = shot.camera_end || c0;

    const az = THREE.MathUtils.degToRad(lerp(c0.azimuth_deg ?? 35, c1.azimuth_deg ?? 35, u));
    const el = THREE.MathUtils.degToRad(lerp(c0.elevation_deg ?? 12, c1.elevation_deg ?? 12, u));
    const dist = radius * lerp(c0.dist_mult ?? 2.2, c1.dist_mult ?? 2.2, u);
    camera.fov = lerp(c0.fov_deg ?? 38, c1.fov_deg ?? 38, u);
    camera.updateProjectionMatrix();

    camera.position.set(
      Math.sin(az) * Math.cos(el) * dist,
      targetY + Math.sin(el) * dist,
      Math.cos(az) * Math.cos(el) * dist,
    );
    camera.lookAt(0, targetY, 0);

    // Advance skeletal animation cleanly to timestamp `t` (with per-shot clip switching)
    if (mixer) {
      if (shot.clip) selectClip(shot.clip);
      const localT = Math.max(0, t - (shot.start || 0));
      mixer.setTime(localT % clipDur);
    } else {
      // Subtle presenter breathing & head-turn sway when GLB has no skeletal clip
      root.rotation.y = Math.sin(t * 1.4) * 0.14;
      root.position.y = -box.min.y + Math.sin(t * 2.8) * 0.012;
    }

    // Apply ARKit lip-sync blendshapes if present on mesh
    const arkit = sampleArkit(t);
    for (const m of morphMeshes) {
      for (const [k, val] of Object.entries(arkit)) {
        const idx = m.morphTargetDictionary[k];
        if (idx !== undefined) m.morphTargetInfluences[idx] = val;
      }
    }

    // Rack-focus optical bokeh depth cue intensity from f-stop
    const fStop = Math.max(1.2, shot.f_stop || 2.8);
    const bokehAlpha = Math.min(0.45, Math.max(0.12, 0.72 / fStop));
    dofEl.style.background = `radial-gradient(circle at 50% 44%, transparent 52%, rgba(8,10,16,${bokehAlpha.toFixed(2)}) 100%)`;

    if (shot.caption) {
      captionEl.textContent = shot.caption;
      captionEl.style.display = 'block';
    } else {
      captionEl.style.display = 'none';
    }

    renderer.render(scene, camera);
    return { ok: true, t, shot_id: shot.id || 'shot', morph_meshes: morphMeshes.length };
  }

  renderAt(0.2);
  window.__VIDEO_STAGE__ = { ready: true, ok: true, renderAt, clips: (gltf.animations || []).length, morphMeshes: morphMeshes.length };
}

boot().catch((err) => {
  window.__VIDEO_STAGE__ = { ready: true, ok: false, error: String(err && err.message ? err.message : err) };
});
