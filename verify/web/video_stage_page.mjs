// Browser-side Three.js multi-actor & procedural-biome 3D video renderer for `agentrig-video`.
// Drives dynamic tracking cameras, multi-actor skeletal AnimationMixers, world-space
// run/charge/combat choreography, procedural outdoor environments (forest, grassland,
// citadel, volcanic, desert, snow, studio), sword-slash impact VFX, ARKit lip-sync
// blendshapes, and broadcast subtitle overlays.
import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import {
  resolveFxConfig,
  enhancePbrMaterials,
  createVolumetricAtmosphere,
  createInstancedFloraAndPetals,
  createFxPostPipeline,
} from './fx_pipeline.mjs';

const HDRI_PRESETS = {
  warm_cafe_hdri: { bg: 0x241c16, key: 0xffe4c4, fill: 0x8bb6e8, rim: 0xff9a52, floor: 0x2d241e },
  studio_softbox: { bg: 0x161b26, key: 0xffffff, fill: 0x99b8ff, rim: 0xffd2a6, floor: 0x1d2331 },
  sunset_rim:     { bg: 0x221726, key: 0xffb36b, fill: 0x6f86d6, rim: 0xff6e7f, floor: 0x281e2c },
  neon_tech_studio: { bg: 0x0d1321, key: 0x72efdd, fill: 0xb5179e, rim: 0x4cc9f0, floor: 0x141b2d },
};

const lerp = (a, b, u) => a + (b - a) * u;
const easeInOut = (u) => {
  const x = Math.max(0, Math.min(1, u));
  return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
};

function lerpAngleDeg(a, b, u) {
  let diff = ((b - a + 540) % 360) - 180;
  return a + diff * u;
}

function groundHeightAt(x, z, hillAmp, seed) {
  if (!hillAmp || hillAmp <= 0.001) return 0.0;
  const rCenter = Math.hypot(x, z);
  const trailDist = Math.max(0.0, Math.abs(x) - 2.3);
  const clearDist = Math.max(0.0, rCenter - 3.6);
  const blend = Math.min(1.0, Math.min(trailDist, clearDist) / 4.2);
  if (blend <= 0.0) return 0.0;
  const s = (seed % 97) * 0.13;
  const h = Math.sin(x * 0.22 + s) * Math.cos(z * 0.19 - s) * 0.65
    + Math.sin((x + z) * 0.11 + s * 1.7) * 0.35;
  return Math.max(-0.35, h * hillAmp * blend);
}

function detectSoftwareGl() {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const gpu = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function buildProceduralEnvMap(renderer, skyTopHex, skyHorHex, groundHex) {
  try {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    const domeGeo = new THREE.SphereGeometry(12, 16, 12);
    const domeMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        cTop: { value: new THREE.Color(skyTopHex) },
        cHor: { value: new THREE.Color(skyHorHex) },
        cGnd: { value: new THREE.Color(groundHex) },
      },
      vertexShader: 'varying vec3 vPos; void main(){ vPos = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `
        uniform vec3 cTop; uniform vec3 cHor; uniform vec3 cGnd; varying vec3 vPos;
        void main() {
          float y = vPos.y;
          vec3 col = y >= 0.0 ? mix(cHor, cTop, pow(clamp(y, 0.0, 1.0), 0.65))
                              : mix(cHor, cGnd, pow(clamp(-y, 0.0, 1.0), 0.5));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    envScene.add(new THREE.Mesh(domeGeo, domeMat));
    const sunCard = new THREE.Mesh(
      new THREE.SphereGeometry(1.6, 10, 8),
      new THREE.MeshBasicMaterial({ color: 0xfff5dc }),
    );
    sunCard.position.set(5, 7, 4);
    envScene.add(sunCard);
    const tex = pmrem.fromScene(envScene, 0.04).texture;
    domeGeo.dispose(); domeMat.dispose();
    sunCard.geometry.dispose(); sunCard.material.dispose();
    pmrem.dispose();
    return tex;
  } catch {
    return null;
  }
}

function createGroundTexture(pal, biome, maxAniso) {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size; canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = pal.ground_primary || '#385c2b';
  ctx.fillRect(0, 0, size, size);

  let s = 1337;
  const rand = () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
  for (let i = 0; i < 650; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 6 + rand() * 26;
    ctx.fillStyle = i % 2 === 0 ? (pal.ground_secondary || '#4f7537') : (pal.ground_primary || '#385c2b');
    ctx.globalAlpha = 0.22 + rand() * 0.25;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1.0;

  if (biome === 'citadel') {
    ctx.strokeStyle = 'rgba(20,20,24,0.38)';
    ctx.lineWidth = 3;
    const step = 64;
    for (let y = 0; y < size; y += step) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(size, y); ctx.stroke();
      const off = (Math.floor(y / step) % 2) * (step / 2);
      for (let x = off; x < size; x += step) {
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + step); ctx.stroke();
      }
    }
  } else if (biome === 'volcanic') {
    ctx.strokeStyle = '#ff5722';
    ctx.lineWidth = 2.5;
    ctx.globalAlpha = 0.65;
    for (let i = 0; i < 18; i++) {
      ctx.beginPath();
      let x = rand() * size, y = rand() * size;
      ctx.moveTo(x, y);
      for (let k = 0; k < 5; k++) {
        x += (rand() - 0.5) * 90;
        y += (rand() - 0.5) * 90;
        ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;
  } else if (biome === 'forest' || biome === 'grassland' || biome === 'snow') {
    const grad = ctx.createLinearGradient(size * 0.43, 0, size * 0.57, 0);
    grad.addColorStop(0.0, 'rgba(0,0,0,0)');
    grad.addColorStop(0.32, pal.trail_color || '#7b6246');
    grad.addColorStop(0.68, pal.trail_color || '#7b6246');
    grad.addColorStop(1.0, 'rgba(0,0,0,0)');
    ctx.globalAlpha = 0.68;
    ctx.fillStyle = grad;
    ctx.fillRect(size * 0.43, 0, size * 0.14, size);
    ctx.globalAlpha = 1.0;
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = Math.min(8, maxAniso || 1);
  return tex;
}

function createContactShadowTexture() {
  const c = document.createElement('canvas');
  c.width = 128; c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 8, 64, 64, 60);
  g.addColorStop(0, 'rgba(6, 10, 14, 0.58)');
  g.addColorStop(0.55, 'rgba(6, 10, 14, 0.28)');
  g.addColorStop(1, 'rgba(6, 10, 14, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildProceduralEnvironment(scene, envSpec, fallbackPalette, renderer, isSoftwareGl) {
  const biome = (envSpec && envSpec.biome) || 'studio';
  const pal = (envSpec && envSpec.palette) || {};
  const hillAmp = Number(pal.hill_amp || 0);
  const seed = Number((envSpec && envSpec.seed) || 1);

  if (biome === 'studio') {
    scene.background = new THREE.Color(fallbackPalette.bg);
    scene.fog = new THREE.FogExp2(fallbackPalette.bg, 0.042);
    const envTex = buildProceduralEnvMap(renderer, fallbackPalette.key, fallbackPalette.bg, fallbackPalette.floor);
    if (envTex) scene.environment = envTex;
    scene.add(new THREE.HemisphereLight(fallbackPalette.key, fallbackPalette.floor, 0.95));
    const keyLight = new THREE.DirectionalLight(fallbackPalette.key, 2.2);
    keyLight.position.set(3.2, 5.4, 4.0);
    keyLight.castShadow = !isSoftwareGl;
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(fallbackPalette.fill, 0.9);
    fillLight.position.set(-3.5, 2.8, 2.2);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(fallbackPalette.rim, 1.4);
    rimLight.position.set(0.0, 3.6, -4.5);
    scene.add(rimLight);
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(18, 48),
      new THREE.MeshStandardMaterial({ color: fallbackPalette.floor, roughness: 0.85, metalness: 0.08 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);
    return { biome, hillAmp: 0, seed, update: () => {} };
  }

  const skyTop = pal.sky_top || '#2f6fa8';
  const skyHor = pal.sky_horizon || '#c9dfbe';
  const fogCol = pal.fog_color || skyHor;
  scene.background = new THREE.Color(fogCol);
  scene.fog = new THREE.FogExp2(fogCol, Number(pal.fog_density || 0.022));

  const envTex = buildProceduralEnvMap(renderer, skyTop, skyHor, pal.hemi_ground || '#2d4521');
  if (envTex) scene.environment = envTex;

  const skyGeo = new THREE.SphereGeometry(85, 24, 16);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      cTop: { value: new THREE.Color(skyTop) },
      cHor: { value: new THREE.Color(skyHor) },
      cSun: { value: new THREE.Color(pal.key_color || '#fff3d1') },
      sunDir: { value: new THREE.Vector3(0.45, 0.42, -0.78).normalize() },
    },
    vertexShader: 'varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `
      uniform vec3 cTop; uniform vec3 cHor; uniform vec3 cSun; uniform vec3 sunDir;
      varying vec3 vDir;
      void main() {
        float h = clamp(vDir.y, 0.0, 1.0);
        vec3 col = mix(cHor, cTop, pow(h, 0.58));
        float sunAmt = max(dot(normalize(vDir), sunDir), 0.0);
        col += cSun * (pow(sunAmt, 24.0) * 0.45 + pow(sunAmt, 160.0) * 0.9);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  scene.add(new THREE.Mesh(skyGeo, skyMat));

  const hemi = new THREE.HemisphereLight(pal.hemi_sky || '#9ed2ff', pal.hemi_ground || '#2d4521', 1.05);
  scene.add(hemi);
  const keyLight = new THREE.DirectionalLight(pal.key_color || '#fff2cf', Number(pal.key_intensity || 2.4));
  keyLight.position.set(9.0, 14.0, -10.0);
  keyLight.castShadow = !isSoftwareGl;
  if (keyLight.castShadow) {
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.left = -12; keyLight.shadow.camera.right = 12;
    keyLight.shadow.camera.top = 12; keyLight.shadow.camera.bottom = -12;
    keyLight.shadow.bias = -0.0004;
    keyLight.shadow.normalBias = 0.02;
  }
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(pal.hemi_sky || '#9ed2ff', 0.65);
  fillLight.position.set(-8.0, 6.0, 7.0);
  scene.add(fillLight);
  const rimLight = new THREE.DirectionalLight(pal.rim_color || '#d8f0b8', 1.15);
  rimLight.position.set(0.0, 5.5, 9.0);
  scene.add(rimLight);

  const terrainGeo = new THREE.PlaneGeometry(76, 76, 68, 68);
  terrainGeo.rotateX(-Math.PI / 2);
  const posAttr = terrainGeo.attributes.position;
  for (let i = 0; i < posAttr.count; i++) {
    const vx = posAttr.getX(i);
    const vz = posAttr.getZ(i);
    posAttr.setY(i, groundHeightAt(vx, vz, hillAmp, seed));
  }
  terrainGeo.computeVertexNormals();
  const groundTex = createGroundTexture(pal, biome, renderer.capabilities.getMaxAnisotropy());
  const terrainMat = new THREE.MeshStandardMaterial({
    map: groundTex,
    roughness: biome === 'snow' ? 0.68 : 0.92,
    metalness: 0.04,
  });
  const terrain = new THREE.Mesh(terrainGeo, terrainMat);
  terrain.receiveShadow = true;
  scene.add(terrain);

  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();

  const trees = (envSpec && envSpec.trees) || [];
  if (trees.length > 0) {
    const isSnow = pal.tree_style === 'snow_pine';
    const trunkGeo = new THREE.CylinderGeometry(0.14, 0.28, 2.3, 8);
    trunkGeo.translate(0, 1.15, 0);
    const rootGeo = new THREE.CylinderGeometry(0.24, 0.44, 0.45, 7);
    rootGeo.translate(0, 0.2, 0);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5c4028, roughness: 0.94, metalness: 0.02 });
    const rootMat = new THREE.MeshStandardMaterial({ color: 0x4b3320, roughness: 0.96, metalness: 0.02 });

    const tier1Geo = new THREE.ConeGeometry(1.45, 2.2, 8);
    tier1Geo.translate(0, 2.75, 0);
    const tier2Geo = new THREE.ConeGeometry(1.15, 1.95, 8);
    tier2Geo.translate(0, 3.85, 0);
    const tier3Geo = new THREE.ConeGeometry(0.75, 1.55, 8);
    tier3Geo.translate(0, 4.85, 0);

    const leafMat1 = new THREE.MeshStandardMaterial({ color: isSnow ? 0x3b6352 : 0x2e6429, roughness: 0.82, metalness: 0.02 });
    const leafMat2 = new THREE.MeshStandardMaterial({ color: isSnow ? 0x62857a : 0x3f7a32, roughness: 0.78, metalness: 0.02 });
    const leafMat3 = new THREE.MeshStandardMaterial({ color: isSnow ? 0xdbe9f6 : 0x54913b, roughness: 0.72, metalness: 0.02 });

    const mTrunks = new THREE.InstancedMesh(trunkGeo, trunkMat, trees.length);
    const mRoots = new THREE.InstancedMesh(rootGeo, rootMat, trees.length);
    const mT1 = new THREE.InstancedMesh(tier1Geo, leafMat1, trees.length);
    const mT2 = new THREE.InstancedMesh(tier2Geo, leafMat2, trees.length);
    const mT3 = new THREE.InstancedMesh(tier3Geo, leafMat3, trees.length);

    for (let i = 0; i < trees.length; i++) {
      const tr = trees[i];
      dummy.position.set(tr.x, tr.y - 0.05, tr.z);
      dummy.rotation.set(0, tr.yaw || 0, 0);
      dummy.scale.set(tr.scale, tr.scale, tr.scale);
      dummy.updateMatrix();
      mTrunks.setMatrixAt(i, dummy.matrix);
      mRoots.setMatrixAt(i, dummy.matrix);
      mT1.setMatrixAt(i, dummy.matrix);
      mT2.setMatrixAt(i, dummy.matrix);
      mT3.setMatrixAt(i, dummy.matrix);

      const shift = Number(tr.tint_shift || 0);
      tmpColor.setHex(isSnow ? 0x3b6352 : 0x2e6429).offsetHSL(shift * 0.4, shift * 0.5, shift);
      mT1.setColorAt(i, tmpColor);
      tmpColor.setHex(isSnow ? 0x62857a : 0x3f7a32).offsetHSL(shift * 0.35, shift * 0.4, shift);
      mT2.setColorAt(i, tmpColor);
      tmpColor.setHex(isSnow ? 0xdbe9f6 : 0x54913b).offsetHSL(shift * 0.25, shift * 0.3, shift * 0.8);
      mT3.setColorAt(i, tmpColor);
    }
    for (const im of [mTrunks, mRoots, mT1, mT2, mT3]) {
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
      im.computeBoundingSphere();
      im.castShadow = !isSoftwareGl;
      im.receiveShadow = true;
      scene.add(im);
    }
  }

  const grass = (envSpec && envSpec.grass) || [];
  if (grass.length > 0) {
    const bladeGeo = new THREE.ConeGeometry(0.11, 0.55, 4);
    bladeGeo.translate(0, 0.26, 0);
    const bladeMat = new THREE.MeshStandardMaterial({
      color: biome === 'desert' ? 0x9b9248 : 0x558f34,
      roughness: 0.88,
      metalness: 0.02,
    });
    const grassMesh = new THREE.InstancedMesh(bladeGeo, bladeMat, grass.length);
    for (let i = 0; i < grass.length; i++) {
      const g = grass[i];
      dummy.position.set(g.x, g.y - 0.03, g.z);
      dummy.rotation.set(0.08, g.yaw || 0, 0.06);
      dummy.scale.set(g.scale, g.scale, g.scale);
      dummy.updateMatrix();
      grassMesh.setMatrixAt(i, dummy.matrix);
      tmpColor.setHex(biome === 'desert' ? 0x9b9248 : 0x558f34).offsetHSL((g.tint_shift || 0) * 0.3, 0.05, g.tint_shift || 0);
      grassMesh.setColorAt(i, tmpColor);
    }
    grassMesh.instanceMatrix.needsUpdate = true;
    grassMesh.instanceColor.needsUpdate = true;
    grassMesh.computeBoundingSphere();
    grassMesh.receiveShadow = true;
    scene.add(grassMesh);
  }

  const flowers = (envSpec && envSpec.flowers) || [];
  if (flowers.length > 0) {
    const flGeo = new THREE.DodecahedronGeometry(0.075, 0);
    flGeo.translate(0, 0.38, 0);
    const flMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.65, metalness: 0.0 });
    const flMesh = new THREE.InstancedMesh(flGeo, flMat, flowers.length);
    for (let i = 0; i < flowers.length; i++) {
      const f = flowers[i];
      dummy.position.set(f.x, f.y, f.z);
      dummy.rotation.set(0, i * 1.1, 0);
      dummy.scale.setScalar(f.scale || 1.0);
      dummy.updateMatrix();
      flMesh.setMatrixAt(i, dummy.matrix);
      flMesh.setColorAt(i, tmpColor.set(f.color || '#f4d35e'));
    }
    flMesh.instanceMatrix.needsUpdate = true;
    flMesh.instanceColor.needsUpdate = true;
    flMesh.computeBoundingSphere();
    scene.add(flMesh);
  }

  const rocks = (envSpec && envSpec.rocks) || [];
  if (rocks.length > 0) {
    const rkGeo = new THREE.DodecahedronGeometry(0.65, 1);
    const baseRockHex = biome === 'volcanic' ? 0x2c2426 : (biome === 'desert' ? 0xa67746 : 0x676d66);
    const rkMat = new THREE.MeshStandardMaterial({ color: baseRockHex, roughness: 0.9, metalness: 0.06 });
    const rkMesh = new THREE.InstancedMesh(rkGeo, rkMat, rocks.length);
    for (let i = 0; i < rocks.length; i++) {
      const r = rocks[i];
      dummy.position.set(r.x, r.y + (r.sy || 0.5) * 0.22, r.z);
      dummy.rotation.set(0.15, r.yaw || 0, 0.1);
      dummy.scale.set(r.sx || 1, r.sy || 0.6, r.sz || 1);
      dummy.updateMatrix();
      rkMesh.setMatrixAt(i, dummy.matrix);
      tmpColor.setHex(baseRockHex).offsetHSL(0, 0, r.tint_shift || 0);
      rkMesh.setColorAt(i, tmpColor);
    }
    rkMesh.instanceMatrix.needsUpdate = true;
    rkMesh.instanceColor.needsUpdate = true;
    rkMesh.computeBoundingSphere();
    rkMesh.castShadow = !isSoftwareGl;
    rkMesh.receiveShadow = true;
    scene.add(rkMesh);
  }

  const pillars = (envSpec && envSpec.pillars) || [];
  const torchFlames = [];
  if (pillars.length > 0) {
    const stoneMat = new THREE.MeshStandardMaterial({ color: 0x68656b, roughness: 0.84, metalness: 0.08 });
    const trimMat = new THREE.MeshStandardMaterial({ color: 0x47454c, roughness: 0.62, metalness: 0.25 });
    const flameMat = new THREE.MeshBasicMaterial({ color: 0xffa63b });
    for (const p of pillars) {
      const grp = new THREE.Group();
      grp.position.set(p.x, p.y, p.z);
      const h = Number(p.height || 3.8);
      const base = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.45, 0.95), trimMat);
      base.position.y = 0.225;
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.38, h, 8), stoneMat);
      shaft.position.y = 0.45 + h * 0.5;
      const cap = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.3, 0.9), trimMat);
      cap.position.y = 0.45 + h + 0.15;
      grp.add(base, shaft, cap);
      if (p.torch) {
        const bowl = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.16, 0.25, 8), trimMat);
        bowl.position.y = 0.45 + h + 0.42;
        const fl = new THREE.Mesh(new THREE.ConeGeometry(0.2, 0.55, 6), flameMat);
        fl.position.y = 0.45 + h + 0.78;
        grp.add(bowl, fl);
        torchFlames.push(fl);
      }
      scene.add(grp);
    }
  }

  const pCount = Number(pal.particle_count || 0);
  let particles = null;
  let particleBase = null;
  if (pCount > 0) {
    const pGeo = new THREE.BufferGeometry();
    const pos = new Float32Array(pCount * 3);
    particleBase = new Float32Array(pCount * 3);
    let ps = seed + 421;
    const pr = () => { ps = (ps * 48271) % 2147483647; return ps / 2147483647; };
    for (let i = 0; i < pCount; i++) {
      const x = (pr() - 0.5) * 18;
      const y = 0.4 + pr() * 5.2;
      const z = (pr() - 0.5) * 18;
      pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
      particleBase[i * 3] = x; particleBase[i * 3 + 1] = y; particleBase[i * 3 + 2] = z;
    }
    pGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const pMat = new THREE.PointsMaterial({
      color: pal.particle_color || '#f6f0a6',
      size: biome === 'snow' ? 0.08 : 0.065,
      transparent: true,
      opacity: 0.75,
    });
    particles = new THREE.Points(pGeo, pMat);
    scene.add(particles);
  }

  function update(t) {
    if (particles && particleBase) {
      const arr = particles.geometry.attributes.position.array;
      for (let i = 0; i < pCount; i++) {
        const bx = particleBase[i * 3];
        const by = particleBase[i * 3 + 1];
        const bz = particleBase[i * 3 + 2];
        arr[i * 3] = bx + Math.sin(t * 0.9 + i) * 0.35;
        arr[i * 3 + 1] = biome === 'snow'
          ? ((by - t * 0.65) % 5.5 + 5.5) % 5.5 + 0.2
          : by + Math.sin(t * 1.3 + i * 0.7) * 0.25;
        arr[i * 3 + 2] = bz + Math.cos(t * 0.8 + i) * 0.35;
      }
      particles.geometry.attributes.position.needsUpdate = true;
    }
    for (let i = 0; i < torchFlames.length; i++) {
      const f = torchFlames[i];
      const sc = 0.88 + 0.22 * Math.sin(t * 9.0 + i * 1.9);
      f.scale.set(1.0, sc, 1.0);
    }
  }

  return { biome, hillAmp, seed, update };
}

function sampleActorTrack(tracks, t) {
  if (!tracks || tracks.length === 0) {
    return { x: 0, z: 0, yaw_deg: 0, clip: '', state: 'idle' };
  }
  if (t <= tracks[0].t) return tracks[0];
  const last = tracks[tracks.length - 1];
  if (t >= last.t) return last;
  for (let i = 0; i < tracks.length - 1; i++) {
    const a = tracks[i];
    const b = tracks[i + 1];
    if (t >= a.t && t <= b.t) {
      const span = Math.max(0.001, b.t - a.t);
      const u = easeInOut((t - a.t) / span);
      return {
        x: lerp(a.x, b.x, u),
        z: lerp(a.z, b.z, u),
        yaw_deg: lerpAngleDeg(a.yaw_deg || 0, b.yaw_deg || 0, u),
        clip: a.clip || '',
        state: a.state || 'idle',
      };
    }
  }
  return last;
}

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
  const isSoftwareGl = detectSoftwareGl();

  const renderer = new THREE.WebGLRenderer({ antialias: !isSoftwareGl, preserveDrawingBuffer: false });
  renderer.setSize(width, height);
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.shadowMap.enabled = !isSoftwareGl;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 160);

  const fx = resolveFxConfig(params.get('fx') || plan.render_fx, (plan.environment_spec && plan.environment_spec.biome && plan.environment_spec.biome !== 'studio') ? 'cinematic' : 'character');
  const envCtrl = buildProceduralEnvironment(scene, plan.environment_spec || { biome: 'studio' }, palette, renderer, isSoftwareGl);
  const stageCenter = new THREE.Vector3(0, 1.2, 0);
  const stageSize = new THREE.Vector3(12, 6, 12);
  const stageBox = new THREE.Box3(new THREE.Vector3(-6, 0, -6), new THREE.Vector3(6, 6, 6));
  const sunDir = new THREE.Vector3(9.0, 14.0, -10.0).normalize();
  const stageAtmoFx = createVolumetricAtmosphere(scene, stageCenter, stageSize, 14.0, sunDir, fx, {
    fogColor: palette.fog_color || 0x1a2232,
    fogDensity: 0.008,
    rayOpacity: 0.048,
    shaftCount: 4,
  });
  const stagePetalFx = (envCtrl.biome === 'forest' || envCtrl.biome === 'grassland' || envCtrl.biome === 'citadel' || envCtrl.biome === 'ruins')
    ? createInstancedFloraAndPetals(scene, stageBox, stageCenter, stageSize, 12.0, 0.1, { ...fx, gpu_instancing: false, particle_petals: true }, { petalCount: 95 })
    : { update() {} };
  const actorPbrControllers = [];

  const loader = new GLTFLoader();
  const actorDefs = (plan.actors && plan.actors.length > 0)
    ? plan.actors
    : [{ id: 'hero', role: 'hero', glbUrl, scale: 1.0, tracks: [] }];

  const shadowTex = createContactShadowTexture();
  const loadedActors = [];
  const allMorphMeshes = [];

  for (let i = 0; i < actorDefs.length; i++) {
    const def = actorDefs[i];
    const url = def.glbUrl || (i === 0 ? glbUrl : `/actor/${encodeURIComponent(def.id)}.glb`);
    const gltf = await new Promise((resolve, reject) => loader.load(url, resolve, undefined, reject));
    const root = gltf.scene;
    const sc = Number(def.scale || 1.0);
    root.scale.setScalar(sc);

    const box = new THREE.Box3().setFromObject(root);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const group = new THREE.Group();
    root.position.set(-center.x, -box.min.y, -center.z);
    group.add(root);

    const shadowRad = Math.max(0.55, Math.max(size.x, size.z) * 0.65);
    const shadowDisc = new THREE.Mesh(
      new THREE.PlaneGeometry(shadowRad * 2.1, shadowRad * 2.1),
      new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false, opacity: 0.72 }),
    );
    shadowDisc.rotation.x = -Math.PI / 2;
    shadowDisc.position.y = 0.025;
    group.add(shadowDisc);

    const tintCol = def.tint ? new THREE.Color(def.tint) : null;
    root.traverse((obj) => {
      if (obj.isMesh) {
        obj.castShadow = !isSoftwareGl;
        obj.receiveShadow = true;
        if (tintCol && obj.material) {
          const mat = obj.material.clone();
          if (mat.color) mat.color.lerp(tintCol, 0.35);
          obj.material = mat;
        }
        if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
          allMorphMeshes.push(obj);
        }
      }
    });

    actorPbrControllers.push(enhancePbrMaterials(root, renderer, fx, { sunDir }));
    scene.add(group);

    const clips = gltf.animations || [];
    const mixer = clips.length > 0 ? new THREE.AnimationMixer(root) : null;
    const actorObj = {
      id: def.id || `actor_${i}`,
      role: def.role || (i === 0 ? 'hero' : 'enemy'),
      group,
      root,
      size,
      radius: Math.max(0.6, Math.max(size.x, size.y, size.z) * 0.55),
      targetY: Math.max(0.3, size.y * 0.52),
      tracks: def.tracks || [],
      mixer,
      clips,
      activeClip: null,
      activeAction: null,
      clipDur: 1.0,
      clipStartT: 0.0,
    };

    actorObj.selectClip = (wantedName, atT) => {
      if (!actorObj.mixer || actorObj.clips.length === 0) return;
      const key = String(wantedName || '').trim().toLowerCase();
      let chosen = actorObj.clips[0];
      if (key) {
        chosen = actorObj.clips.find((c) => (c.name || '').toLowerCase() === key)
          || actorObj.clips.find((c) => (c.name || '').toLowerCase().includes(key))
          || actorObj.clips[0];
      }
      if (chosen !== actorObj.activeClip) {
        if (actorObj.activeAction) actorObj.activeAction.stop();
        actorObj.activeClip = chosen;
        actorObj.clipDur = Math.max(0.1, chosen.duration || 1.0);
        actorObj.clipStartT = atT || 0;
        actorObj.activeAction = actorObj.mixer.clipAction(chosen);
        actorObj.activeAction.reset().play();
      }
    };
    if (actorObj.mixer) actorObj.selectClip('', 0);
    loadedActors.push(actorObj);
  }

  const hero = loadedActors[0];
  const enemies = loadedActors.filter((a) => a.role === 'enemy');

  const impactVfx = [];
  for (const imp of (plan.impacts || [])) {
    const grp = new THREE.Group();
    grp.position.set(imp.x || 0, imp.y || 1.15, imp.z || 0.35);
    const arcGeo = new THREE.RingGeometry(0.45, 0.92, 24, 1, -0.8, 1.9);
    const arcMat = new THREE.MeshBasicMaterial({
      color: imp.color || '#ffd166',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const arc = new THREE.Mesh(arcGeo, arcMat);
    arc.rotation.set(0.35, 0.25, -0.45);
    grp.add(arc);

    const sparks = [];
    const spGeo = new THREE.OctahedronGeometry(0.06, 0);
    for (let k = 0; k < 10; k++) {
      const spMat = new THREE.MeshBasicMaterial({
        color: k % 2 === 0 ? '#fff3b0' : (imp.color || '#ff9f43'),
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const sp = new THREE.Mesh(spGeo, spMat);
      const a1 = (k / 10) * Math.PI * 2;
      const a2 = (k % 3 - 1) * 0.55;
      sp.userData = { dx: Math.cos(a1) * Math.cos(a2), dy: Math.sin(a2) + 0.35, dz: Math.sin(a1) * Math.cos(a2) };
      grp.add(sp);
      sparks.push(sp);
    }
    grp.visible = false;
    scene.add(grp);
    impactVfx.push({ t: Number(imp.t || 0), grp, arc, arcMat, sparks });
  }

  const captionEl = document.getElementById('caption-bar');
  const dofEl = document.getElementById('dof-vignette');

  function sampleArkit(t) {
    for (const c of lipsync.mouthCues || []) {
      if (t >= c.start && t <= c.end && c.arkit) return c.arkit;
    }
    return { jawOpen: 0.0, mouthClose: 0.8, mouthFunnel: 0.0, mouthPucker: 0.0 };
  }

  const stagePostFx = createFxPostPipeline(renderer, scene, camera, width, height, fx);
  const _lookPos = new THREE.Vector3();

  function renderAt(t) {
    const shots = plan.shots || [];
    const shot = shots.find((s) => t >= s.start && t <= s.end) || shots[shots.length - 1] || {
      start: 0, end: plan.duration_s || 6,
      camera: { azimuth_deg: 35, elevation_deg: 12, fov_deg: 38, dist_mult: 2.2 },
      camera_end: { azimuth_deg: 20, elevation_deg: 10, fov_deg: 34, dist_mult: 1.7 },
      dof_focus_m: 2.2, dof_focus_end_m: 1.8, f_stop: 2.8, caption: '',
    };

    for (const a of loadedActors) {
      const pose = sampleActorTrack(a.tracks, t);
      const gy = groundHeightAt(pose.x, pose.z, envCtrl.hillAmp, envCtrl.seed);
      a.group.position.set(pose.x, gy, pose.z);
      a.group.rotation.y = THREE.MathUtils.degToRad(pose.yaw_deg || 0);

      if (a.role === 'enemy' && pose.state === 'stagger') {
        a.group.rotation.x = -0.22 * Math.sin(Math.min(1, (t % 0.6) / 0.6) * Math.PI);
      } else {
        a.group.rotation.x = 0;
      }

      if (a.mixer) {
        const wantedClip = pose.clip || (a.role === 'hero' ? shot.clip : '');
        if (wantedClip) a.selectClip(wantedClip, t);
        const speed = (pose.state === 'sprint' || pose.state === 'charge') ? 1.25 : 1.0;
        a.mixer.setTime(((Math.max(0, t) * speed) % a.clipDur));
      } else {
        a.group.rotation.y += Math.sin(t * 1.4) * 0.12;
      }
    }

    envCtrl.update(t);

    for (const fx of impactVfx) {
      const dt = t - fx.t;
      if (dt >= -0.05 && dt <= 0.42) {
        fx.grp.visible = true;
        const u = Math.max(0, Math.min(1, (dt + 0.05) / 0.47));
        fx.arcMat.opacity = Math.sin(u * Math.PI) * 0.92;
        fx.arc.scale.setScalar(0.75 + u * 0.85);
        fx.arc.rotation.z = -0.8 + u * 1.6;
        for (const sp of fx.sparks) {
          const d = u * 1.35;
          sp.position.set(sp.userData.dx * d, sp.userData.dy * d - 0.55 * u * u, sp.userData.dz * d);
          sp.material.opacity = (1.0 - u) * 0.95;
          sp.scale.setScalar(1.1 - u * 0.7);
        }
      } else {
        fx.grp.visible = false;
      }
    }

    const span = Math.max(0.1, (shot.end || 2) - (shot.start || 0));
    const u = easeInOut((t - (shot.start || 0)) / span);
    const c0 = shot.camera || { azimuth_deg: 35, elevation_deg: 12, fov_deg: 38, dist_mult: 2.2 };
    const c1 = shot.camera_end || c0;

    _lookPos.set(hero.group.position.x, hero.group.position.y + hero.targetY, hero.group.position.z);
    if (enemies.length > 0) {
      const e0 = enemies[0];
      const distHE = hero.group.position.distanceTo(e0.group.position);
      const clashBlend = Math.max(0.0, Math.min(0.62, 1.0 - (distHE - 1.5) / 5.5));
      if (clashBlend > 0.02 || shot.track_target === 'midpoint') {
        const b = shot.track_target === 'midpoint' ? 0.52 : clashBlend;
        _lookPos.x = lerp(_lookPos.x, e0.group.position.x, b);
        _lookPos.z = lerp(_lookPos.z, e0.group.position.z, b);
      }
    }

    const az = THREE.MathUtils.degToRad(lerp(c0.azimuth_deg ?? 35, c1.azimuth_deg ?? 35, u));
    const el = THREE.MathUtils.degToRad(lerp(c0.elevation_deg ?? 12, c1.elevation_deg ?? 12, u));
    const baseDist = enemies.length > 0 ? Math.max(hero.radius * 1.45, 1.85) : hero.radius;
    const dist = baseDist * lerp(c0.dist_mult ?? 2.3, c1.dist_mult ?? 2.2, u);
    camera.fov = lerp(c0.fov_deg ?? 40, c1.fov_deg ?? 40, u);
    camera.updateProjectionMatrix();

    const camX = _lookPos.x + Math.sin(az) * Math.cos(el) * dist;
    const camZ = _lookPos.z + Math.cos(az) * Math.cos(el) * dist;
    const camGround = groundHeightAt(camX, camZ, envCtrl.hillAmp, envCtrl.seed);
    const camY = Math.max(camGround + 0.55, _lookPos.y + Math.sin(el) * dist);
    camera.position.set(camX, camY, camZ);
    camera.lookAt(_lookPos);

    const arkit = sampleArkit(t);
    for (const m of allMorphMeshes) {
      for (const [k, val] of Object.entries(arkit)) {
        const idx = m.morphTargetDictionary[k];
        if (idx !== undefined) m.morphTargetInfluences[idx] = val;
      }
    }

    const fStop = Math.max(1.2, shot.f_stop || 2.8);
    const bokehAlpha = Math.min(0.38, Math.max(0.1, 0.65 / fStop));
    dofEl.style.background = `radial-gradient(circle at 50% 44%, transparent 55%, rgba(8,10,16,${bokehAlpha.toFixed(2)}) 100%)`;

    if (shot.caption) {
      captionEl.textContent = shot.caption;
      captionEl.style.display = 'block';
    } else {
      captionEl.style.display = 'none';
    }

    for (const ac of actorPbrControllers) ac.update(t);
    stageAtmoFx.update(t);
    stagePetalFx.update(t);
    stagePostFx.render(t > 0.25 ? 0.55 : 0.0);
    return {
      ok: true,
      t,
      shot_id: shot.id || 'shot',
      actors: loadedActors.length,
      biome: envCtrl.biome,
      morph_meshes: allMorphMeshes.length,
    };
  }

  renderAt(0.2);
  window.__VIDEO_STAGE__ = {
    ready: true,
    ok: true,
    renderAt,
    actors: loadedActors.length,
    biome: envCtrl.biome,
    clips: hero.clips.length,
    morphMeshes: allMorphMeshes.length,
  };
}

boot().catch((err) => {
  window.__VIDEO_STAGE__ = { ready: true, ok: false, error: String(err && err.message ? err.message : err) };
});
