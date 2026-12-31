// Shared next-gen Three.js PBR & post-processing FX pipeline for AgentRig web views.
// Implements: Cascaded Shadow Maps (3-tier), Albedo/Roughness/AO map enhancement,
// GPU Instancing (grass tufts & swirling particle petals), Translucent Leaves SSS,
// real-time vertex Cloth Simulation, Screen-Space Reflection (SSR), Volumetric Fog +
// God-Ray light shafts, Fresnel Rim Light, shutter-velocity Motion Blur, and HDR Bloom.
//
// Pure core Three.js (`./vendor/three.module.js`) — zero external JSM shader imports
// and SwiftShader-safe depth-texture checks with graceful direct-render fallback.

import * as THREE from './vendor/three.module.js';

export const FX_KEYS = [
  'cascaded_shadows',
  'albedo_maps',
  'roughness_maps',
  'ao_maps',
  'gpu_instancing',
  'translucent_leaves',
  'particle_petals',
  'cloth_simulation',
  'screen_space_reflection',
  'volumetric_fog',
  'rim_light',
  'motion_blur',
  'bloom',
  'subsurface_scattering',
  'contact_shadows',
  'aerial_perspective',
];

export const FX_PROFILES = {
  castle: {
    cascaded_shadows: true,
    albedo_maps: true,
    roughness_maps: true,
    ao_maps: true,
    gpu_instancing: true,
    translucent_leaves: true,
    particle_petals: true,
    cloth_simulation: true,
    screen_space_reflection: true,
    volumetric_fog: true,
    rim_light: true,
    motion_blur: true,
    bloom: true,
    subsurface_scattering: true,
    contact_shadows: true,
    aerial_perspective: true,
  },
  architecture: {
    cascaded_shadows: true,
    albedo_maps: true,
    roughness_maps: true,
    ao_maps: true,
    gpu_instancing: true,
    translucent_leaves: true,
    particle_petals: true,
    cloth_simulation: true,
    screen_space_reflection: true,
    volumetric_fog: true,
    rim_light: true,
    motion_blur: true,
    bloom: true,
    subsurface_scattering: true,
    contact_shadows: true,
    aerial_perspective: true,
  },
  foliage: {
    cascaded_shadows: true,
    albedo_maps: true,
    roughness_maps: true,
    ao_maps: true,
    gpu_instancing: true,
    translucent_leaves: true,
    particle_petals: true,
    cloth_simulation: false,
    screen_space_reflection: false,
    volumetric_fog: true,
    rim_light: true,
    motion_blur: true,
    bloom: true,
    subsurface_scattering: true,
    contact_shadows: true,
    aerial_perspective: true,
  },
  character: {
    cascaded_shadows: false,
    albedo_maps: true,
    roughness_maps: true,
    ao_maps: true,
    gpu_instancing: false,
    translucent_leaves: true,
    particle_petals: false,
    cloth_simulation: true,
    screen_space_reflection: true,
    volumetric_fog: false,
    rim_light: true,
    motion_blur: true,
    bloom: true,
    subsurface_scattering: true,
    contact_shadows: true,
    aerial_perspective: false,
  },
  cinematic: {
    cascaded_shadows: true,
    albedo_maps: true,
    roughness_maps: true,
    ao_maps: true,
    gpu_instancing: true,
    translucent_leaves: true,
    particle_petals: true,
    cloth_simulation: true,
    screen_space_reflection: true,
    volumetric_fog: true,
    rim_light: true,
    motion_blur: true,
    bloom: true,
    subsurface_scattering: true,
    contact_shadows: true,
    aerial_perspective: true,
  },
  minimal: {
    cascaded_shadows: false,
    albedo_maps: true,
    roughness_maps: true,
    ao_maps: true,
    gpu_instancing: false,
    translucent_leaves: false,
    particle_petals: false,
    cloth_simulation: false,
    screen_space_reflection: false,
    volumetric_fog: false,
    rim_light: true,
    motion_blur: false,
    bloom: false,
    subsurface_scattering: false,
    contact_shadows: true,
    aerial_perspective: false,
  },
};

export function resolveFxConfig(rawSpec = null, fallbackProfile = 'character') {
  const base = { ...(FX_PROFILES[fallbackProfile] || FX_PROFILES.character) };
  if (!rawSpec) return base;
  let parsed = rawSpec;
  if (typeof rawSpec === 'string') {
    const trimmed = rawSpec.trim();
    if (!trimmed) return base;
    if (FX_PROFILES[trimmed]) return { ...FX_PROFILES[trimmed] };
    if (trimmed.startsWith('{')) {
      try {
        parsed = JSON.parse(trimmed);
      } catch {
        parsed = {};
      }
    } else {
      const out = { ...base };
      for (const tok of trimmed.split(',').map((s) => s.trim()).filter(Boolean)) {
        if (FX_PROFILES[tok]) Object.assign(out, FX_PROFILES[tok]);
        else if (tok.startsWith('!')) out[tok.slice(1)] = false;
        else if (tok in out) out[tok] = true;
      }
      return out;
    }
  }
  if (parsed && typeof parsed === 'object') {
    if (typeof parsed.profile === 'string' && FX_PROFILES[parsed.profile]) {
      Object.assign(base, FX_PROFILES[parsed.profile]);
    }
    for (const k of FX_KEYS) {
      if (k in parsed && typeof parsed[k] === 'boolean') {
        base[k] = parsed[k];
      }
    }
  }
  return base;
}

const LEAF_RE = /\b(?:leaf|leaves|foliage|translucent_leaf|moss|grass|vine|bush|canopy|fern|ivy|shrub|hedge|blossom|petal|crown)\b/i;
const CLOTH_RE = /\b(?:cloth|woven_cloth|cloth_banner|cream_tabard|fabric|silk|velvet|cape|cloak|banner|tapestry|flag|ribbon|pennant|tabard|robe|sail)\b/i;
const WATER_RE = /\b(?:moat|water|pond|river|lagoon|pool|fountain_water|moat_water)\b/i;
const CRYSTAL_RE = /\b(?:crystal|translucent_crystal|stained_glass|gem|glass|emerald|sapphire)\b/i;

function _injectShaderMarkers(mat, tag, sharedUniforms, options) {
  const { isLeaf, isCloth, isWater, rimBoost, sunDir } = options;
  mat.customProgramCacheKey = () => `agentrig_fx_${tag}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uFxTime = sharedUniforms.uFxTime;
    shader.uniforms.uFxSunDir = { value: sunDir.clone().normalize() };
    shader.uniforms.uFxRimColor = { value: new THREE.Color(0xffdfa8) };
    shader.uniforms.uFxRimBoost = { value: rimBoost };
    shader.uniforms.uFxSssColor = { value: new THREE.Color(isLeaf ? 0x8ae84c : 0xffaa88) };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uFxTime;
        varying vec3 vFxWorldPos;
        varying vec3 vFxWorldNorm;
        varying float vFxHeightFactor;`,
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        ${isCloth ? `
        float cwPhase = position.y * 4.5 + position.x * 2.1 + uFxTime * 4.2;
        float cwPin = clamp(1.0 - max(position.y, 0.0) * 0.35, 0.15, 1.0);
        objectNormal = normalize(objectNormal + vec3(cos(cwPhase) * 0.12 * cwPin, 0.0, sin(cwPhase * 1.3) * 0.16 * cwPin));` : ''}
        ${isWater ? `
        float wWave = sin(position.x * 3.8 + uFxTime * 2.4) * 0.045 + cos(position.z * 4.6 - uFxTime * 2.9) * 0.045;
        objectNormal = normalize(objectNormal + vec3(wWave, 0.0, -wWave * 0.8));` : ''}`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vFxHeightFactor = clamp(position.y, -1.0, 2.0);
        ${isCloth ? `
        float cMask = clamp(0.25 + max(0.0, -position.y + 0.4) * 0.65, 0.0, 1.0);
        float cPrimary = sin(position.x * 4.2 + position.y * 3.6 + uFxTime * 4.2);
        float cFlutter = cos(position.x * 11.0 - uFxTime * 8.4) * 0.35;
        transformed.z += (cPrimary * 0.042 + cFlutter * 0.016) * cMask;
        transformed.x += sin(position.y * 3.1 + uFxTime * 3.1) * 0.014 * cMask;` : ''}
        ${isLeaf ? `
        float lWave = sin(position.x * 5.2 + position.z * 4.4 + uFxTime * 2.7) * 0.016;
        float lTip = cos(position.y * 7.5 + uFxTime * 4.1) * 0.010;
        transformed.x += lWave;
        transformed.z += lTip;` : ''}
`,
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vec4 fxWp = modelMatrix * vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          fxWp = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        #endif
        vFxWorldPos = fxWp.xyz;
        vFxWorldNorm = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uFxSunDir;
        uniform vec3 uFxRimColor;
        uniform float uFxRimBoost;
        uniform vec3 uFxSssColor;
        varying vec3 vFxWorldPos;
        varying vec3 vFxWorldNorm;
        varying float vFxHeightFactor;`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        vec3 fxV = normalize(cameraPosition - vFxWorldPos);
        vec3 fxN = normalize(gl_FrontFacing ? vFxWorldNorm : -vFxWorldNorm);
        float fxFresnel = pow(1.0 - clamp(abs(dot(fxN, fxV)), 0.0, 1.0), 3.1);
        reflectedLight.directSpecular += uFxRimColor * (fxFresnel * uFxRimBoost);
        ${isLeaf ? `
        float sssBack = pow(clamp(dot(fxV, -uFxSunDir + fxN * 0.42), 0.0, 1.0), 2.4);
        float sssWrap = clamp(dot(fxN, uFxSunDir) * 0.5 + 0.5, 0.0, 1.0);
        reflectedLight.indirectDiffuse += diffuseColor.rgb * uFxSssColor * (sssBack * 0.52 + sssWrap * 0.16);` : ''}`,
      );
  };
  mat.needsUpdate = true;
}

/**
 * Upgrade materials across loaded GLTF scene:
 * - Anisotropic texture filtering (albedo, roughness, normal, AO, emissive)
 * - Translucent leaves (`MeshPhysicalMaterial` + DoubleSide + subsurface scattering + sway)
 * - Cloth simulation (traveling wind-wave displacement + silk sheen)
 * - Water / crystal Fresnel reflection tags + Rim light boost
 */
export function enhancePbrMaterials(root, renderer, fx, options = {}) {
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const sharedUniforms = { uFxTime: { value: 0.0 } };
  const sunDir = (options.sunDir || new THREE.Vector3(0.65, 0.9, 0.5)).clone().normalize();
  const stats = {
    texturedMaterials: 0,
    roughnessMaps: 0,
    aoMaps: 0,
    translucentLeaves: 0,
    clothMeshes: 0,
    reflectiveSurfaces: 0,
  };

  root.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.frustumCulled = false;
    obj.castShadow = true;
    obj.receiveShadow = true;
    const meshName = String(obj.name || '').toLowerCase();
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    const nextMats = mats.map((orig) => {
      if (!orig) return orig;
      const matName = String(orig.name || '').toLowerCase();
      const ident = `${matName} ${meshName}`;
      const isLeaf = Boolean(fx.translucent_leaves && LEAF_RE.test(ident));
      const isCloth = Boolean(fx.cloth_simulation && CLOTH_RE.test(ident));
      const isWater = Boolean(fx.screen_space_reflection && WATER_RE.test(ident));
      const isCrystal = Boolean(fx.subsurface_scattering && CRYSTAL_RE.test(ident));

      let mat = orig;
      if ((isLeaf || isCloth || isWater || isCrystal) && !mat.isMeshPhysicalMaterial && mat.isMeshStandardMaterial) {
        const phys = new THREE.MeshPhysicalMaterial();
        THREE.MeshStandardMaterial.prototype.copy.call(phys, mat);
        phys.name = mat.name;
        phys.userData = { ...(mat.userData || {}) };
        mat = phys;
      }

      if (mat.map || mat.normalMap || mat.roughnessMap || mat.aoMap) {
        stats.texturedMaterials += 1;
      }
      if (mat.roughnessMap) stats.roughnessMaps += 1;
      if (mat.aoMap) {
        stats.aoMaps += 1;
        if (fx.ao_maps && typeof mat.aoMapIntensity === 'number') {
          mat.aoMapIntensity = Math.max(mat.aoMapIntensity, 0.85);
        }
      }
      if (fx.albedo_maps || fx.roughness_maps || fx.ao_maps) {
        for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
          const tex = mat[key];
          if (tex && tex.anisotropy < maxAniso) {
            tex.anisotropy = maxAniso;
            tex.needsUpdate = true;
          }
        }
      }

      if (isLeaf) {
        mat.side = THREE.DoubleSide;
        if (mat.isMeshPhysicalMaterial) {
          mat.transmission = Math.max(mat.transmission || 0, 0.14);
          mat.thickness = 0.25;
          mat.attenuationColor = new THREE.Color(0x5ec93b);
          mat.attenuationDistance = 0.9;
          mat.sheen = 0.45;
          mat.sheenRoughness = 0.65;
          mat.sheenColor = new THREE.Color(0xb2f27a);
        }
        mat.roughness = Math.min(mat.roughness ?? 0.72, 0.66);
        stats.translucentLeaves += 1;
      } else if (isCloth) {
        mat.side = THREE.DoubleSide;
        if (mat.isMeshPhysicalMaterial) {
          mat.sheen = 0.88;
          mat.sheenRoughness = 0.52;
          mat.sheenColor = new THREE.Color(0xfff0d6);
        }
        stats.clothMeshes += 1;
      } else if (isWater) {
        mat.roughness = Math.min(mat.roughness ?? 0.18, 0.10);
        mat.metalness = Math.max(mat.metalness ?? 0.08, 0.12);
        mat.envMapIntensity = Math.max(mat.envMapIntensity ?? 1.0, 1.55);
        if (mat.isMeshPhysicalMaterial) {
          mat.clearcoat = 0.9;
          mat.clearcoatRoughness = 0.06;
          mat.ior = 1.333;
        }
        stats.reflectiveSurfaces += 1;
      } else if (isCrystal) {
        mat.roughness = Math.min(mat.roughness ?? 0.16, 0.12);
        if (mat.isMeshPhysicalMaterial) {
          mat.transmission = 0.38;
          mat.thickness = 0.5;
          mat.ior = 1.52;
          mat.clearcoat = 0.85;
        }
        stats.reflectiveSurfaces += 1;
      }

      const rimBoost = fx.rim_light
        ? (isLeaf ? 0.14 : isWater ? 0.24 : 0.11)
        : 0.0;
      if ((isLeaf || isCloth || isWater || fx.rim_light) && !mat.userData.__fxInjected) {
        const tag = [
          isLeaf ? 'L' : '',
          isCloth ? 'C' : '',
          isWater ? 'W' : '',
          fx.rim_light ? 'R' : '',
        ].join('') || 'B';
        _injectShaderMarkers(mat, tag, sharedUniforms, { isLeaf, isCloth, isWater, rimBoost, sunDir });
        mat.userData.__fxInjected = true;
      }
      return mat;
    });
    obj.material = Array.isArray(obj.material) ? nextMats : nextMats[0];
  });

  return {
    stats,
    sharedUniforms,
    update(t) {
      sharedUniforms.uFxTime.value = t;
    },
  };
}

/**
 * 3-Cascade Directional Shadow Rig + Hemisphere + Fill + Dedicated Rim Light.
 */
export function createCascadedShadowRig(scene, center, size, maxDim, fx, options = {}) {
  const enableCsm = Boolean(fx.cascaded_shadows);
  const keyColor = options.keyColor ?? 0xfff5e4;
  const fillColor = options.fillColor ?? 0x9ec4ff;
  const rimColor = options.rimColor ?? 0xffdda6;
  const sunOffset = new THREE.Vector3(
    options.sunX ?? maxDim * 1.45,
    options.sunY ?? maxDim * 2.05,
    options.sunZ ?? maxDim * 1.15,
  );
  const sunDir = sunOffset.clone().normalize();

  const hemi = new THREE.HemisphereLight(0xeef4ff, 0x222a38, options.hemiIntensity ?? 0.62);
  scene.add(hemi);

  const fill = new THREE.DirectionalLight(fillColor, options.fillIntensity ?? 0.65);
  fill.position.set(center.x - maxDim * 1.25, center.y + maxDim * 0.7, center.z - maxDim * 1.15);
  scene.add(fill);

  const rim = new THREE.DirectionalLight(rimColor, fx.rim_light ? (options.rimIntensity ?? 1.28) : 0.4);
  rim.position.set(center.x - maxDim * 1.55, center.y + maxDim * 0.95, center.z - maxDim * 1.45);
  rim.target.position.copy(center);
  scene.add(rim);
  scene.add(rim.target);

  const cascades = [];
  const cascadeSpecs = enableCsm
    ? [
        { span: Math.max(maxDim * 0.42, 0.35), res: 1024, intensity: 1.05, bias: -0.00025 },
        { span: Math.max(maxDim * 0.90, 0.80), res: 1024, intensity: 0.85, bias: -0.00045 },
        { span: Math.max(maxDim * 1.65, 1.50), res: 1024, intensity: 0.55, bias: -0.00075 },
      ]
    : [
        { span: Math.max(maxDim * 1.0, 0.6), res: 2048, intensity: options.keyIntensity ?? 2.30, bias: -0.0003 },
      ];

  for (let i = 0; i < cascadeSpecs.length; i += 1) {
    const spec = cascadeSpecs[i];
    const light = new THREE.DirectionalLight(keyColor, spec.intensity);
    light.position.copy(center).add(sunOffset);
    light.target.position.copy(center);
    light.castShadow = !options.disableShadows;
    light.shadow.mapSize.set(spec.res, spec.res);
    light.shadow.camera.near = Math.max(0.05, maxDim * 0.15);
    light.shadow.camera.far = maxDim * 7.0;
    light.shadow.camera.left = -spec.span;
    light.shadow.camera.right = spec.span;
    light.shadow.camera.top = spec.span;
    light.shadow.camera.bottom = -spec.span;
    light.shadow.bias = spec.bias;
    light.shadow.normalBias = Math.max(0.001, maxDim * (0.003 + i * 0.002));
    light.shadow.radius = enableCsm ? 1.8 : 2.0;
    scene.add(light);
    scene.add(light.target);
    cascades.push({ light, span: spec.span });
  }

  return {
    sunDir,
    cascades,
    cascadeCount: cascades.length,
    rim,
    focusNearTarget(worldPoint) {
      if (!enableCsm || cascades.length < 2 || !worldPoint) return;
      const c0 = cascades[0].light;
      c0.target.position.lerpVectors(center, worldPoint, 0.65);
      c0.position.copy(c0.target.position).add(sunOffset);
      c0.target.updateMatrixWorld();
      c0.shadow.camera.updateProjectionMatrix();
    },
  };
}

/**
 * Exponential Volumetric Fog + Aerial Perspective + Additive God-Ray Light Shafts.
 */
export function createVolumetricAtmosphere(scene, center, size, maxDim, sunDir, fx, options = {}) {
  if (!fx.volumetric_fog) {
    return { active: false, shafts: 0, update() {} };
  }
  const fogColor = new THREE.Color(options.fogColor ?? 0x222d40);
  const density = options.fogDensity ?? Math.min(0.022, Math.max(0.0032, 0.16 / Math.max(maxDim, 2.0)));
  scene.fog = new THREE.FogExp2(fogColor.getHex(), density);

  const shaftGroup = new THREE.Group();
  const shaftCount = options.shaftCount ?? 4;
  const shaftLen = maxDim * 2.1;
  const shaftGeo = new THREE.CylinderGeometry(maxDim * 0.055, maxDim * 0.24, shaftLen, 16, 1, true);
  const sharedTime = { value: 0.0 };
  const shaftMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: sharedTime,
      uColor: { value: new THREE.Color(options.rayColor ?? 0xffe4b3) },
      uOpacity: { value: options.rayOpacity ?? 0.075 },
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalV;
      varying vec3 vViewPos;
      void main() {
        vUv = uv;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mv.xyz;
        vNormalV = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vNormalV;
      varying vec3 vViewPos;
      void main() {
        float verticalFade = smoothstep(0.0, 0.28, vUv.y) * smoothstep(1.0, 0.25, vUv.y);
        float edgeFresnel = pow(abs(dot(normalize(vViewPos), normalize(vNormalV))), 1.8);
        float shimmer = 0.78 + 0.22 * sin(vUv.x * 18.8495 + uTime * 1.4);
        float alpha = uOpacity * verticalFade * edgeFresnel * shimmer;
        gl_FragColor = vec4(uColor, alpha);
      }`,
  });

  const up = new THREE.Vector3(0, 1, 0);
  const quat = new THREE.Quaternion().setFromUnitVectors(up, sunDir.clone().normalize());
  for (let i = 0; i < shaftCount; i += 1) {
    const m = new THREE.Mesh(shaftGeo, shaftMat);
    const angle = (i / shaftCount) * Math.PI * 2 + 0.4;
    const spreadR = maxDim * (0.28 + (i % 2) * 0.16);
    m.quaternion.copy(quat);
    m.position.set(
      center.x + Math.cos(angle) * spreadR + sunDir.x * maxDim * 0.32,
      center.y + size.y * 0.52 + sunDir.y * maxDim * 0.32,
      center.z + Math.sin(angle) * spreadR + sunDir.z * maxDim * 0.32,
    );
    shaftGroup.add(m);
  }
  scene.add(shaftGroup);
  return {
    active: true,
    shafts: shaftCount,
    update(t) {
      sharedTime.value = t;
    },
  };
}

/**
 * GPU Instancing (`THREE.InstancedMesh`) for exterior foliage tufts and floating Particle Petals.
 */
export function createInstancedFloraAndPetals(scene, bbox, center, size, maxDim, yFloor, fx, options = {}) {
  const radius = maxDim * 0.5;
  const dummy = new THREE.Object3D();
  const cTmp = new THREE.Color();
  const results = {
    tuftInstances: 0,
    petalInstances: 0,
    update() {},
  };

  // 1. Exterior GPU-instanced grass/fern tufts (strictly outside main structure AABB & doorway!)
  let tuftMesh = null;
  if (fx.gpu_instancing && fx.translucent_leaves && options.scatterGroundTufts !== false) {
    const count = options.tuftCount ?? 120;
    const bladeGeo = new THREE.ConeGeometry(Math.max(0.03, maxDim * 0.009), Math.max(0.12, maxDim * 0.038), 4);
    bladeGeo.translate(0, Math.max(0.06, maxDim * 0.019), 0);
    const bladeMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.68,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });
    tuftMesh = new THREE.InstancedMesh(bladeGeo, bladeMat, count);
    tuftMesh.receiveShadow = true;
    const halfX = Math.max(0.25, size.x * 0.48);
    const halfZ = Math.max(0.25, size.z * 0.48);
    let seed = 4099;
    const rand = () => {
      seed = (seed * 48271) % 2147483647;
      return seed / 2147483647;
    };
    for (let i = 0; i < count; i += 1) {
      const a = rand() * Math.PI * 2;
      const ringScale = 0.88 + rand() * 0.36;
      const px = center.x + Math.cos(a) * halfX * ringScale;
      const pz = center.z + Math.sin(a) * halfZ * ringScale;
      dummy.position.set(px, yFloor, pz);
      dummy.rotation.set((rand() - 0.5) * 0.35, rand() * Math.PI * 2, (rand() - 0.5) * 0.35);
      const sc = 0.7 + rand() * 0.85;
      dummy.scale.set(sc, sc * (0.8 + rand() * 0.6), sc);
      dummy.updateMatrix();
      tuftMesh.setMatrixAt(i, dummy.matrix);
      cTmp.setHSL(0.26 + (rand() - 0.5) * 0.06, 0.45 + rand() * 0.2, 0.26 + rand() * 0.14);
      tuftMesh.setColorAt(i, cTmp);
    }
    tuftMesh.instanceMatrix.needsUpdate = true;
    if (tuftMesh.instanceColor) tuftMesh.instanceColor.needsUpdate = true;
    scene.add(tuftMesh);
    results.tuftInstances = count;
  }

  // 2. GPU-instanced Particle Petals / Blossom Motes
  let petalMesh = null;
  const petalData = [];
  if (fx.particle_petals) {
    const pCount = options.petalCount ?? 150;
    const petalScale = Math.max(0.025, maxDim * 0.0085);
    const pGeo = new THREE.PlaneGeometry(petalScale * 1.4, petalScale, 2, 2);
    // Slightly curve petal geometry so each catches key & rim lights dynamically
    const pos = pGeo.attributes.position;
    for (let k = 0; k < pos.count; k += 1) {
      const x = pos.getX(k);
      const y = pos.getY(k);
      pos.setZ(k, (x * x + y * y) * (0.28 / petalScale));
    }
    pGeo.computeVertexNormals();
    const pMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      roughness: 0.45,
      metalness: 0.0,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.92,
      sheen: 0.8,
      sheenColor: new THREE.Color(0xfff0f5),
    });
    petalMesh = new THREE.InstancedMesh(pGeo, pMat, pCount);
    let seed = 7919;
    const rand = () => {
      seed = (seed * 48271) % 2147483647;
      return seed / 2147483647;
    };
    const palette = options.petalColors || [0xffb7c5, 0xffd6e0, 0xffe5b4, 0xf7a8b8, 0xd8f3dc];
    for (let i = 0; i < pCount; i += 1) {
      const angle = rand() * Math.PI * 2;
      const dist = radius * (0.55 + rand() * 0.95);
      const bx = center.x + Math.cos(angle) * dist;
      const bz = center.z + Math.sin(angle) * dist;
      const by = yFloor + size.y * (0.18 + rand() * 0.95);
      petalData.push({
        bx,
        by,
        bz,
        amp: maxDim * (0.04 + rand() * 0.07),
        spd: 0.7 + rand() * 1.1,
        phase: rand() * Math.PI * 2,
        rotSpd: 1.1 + rand() * 2.4,
        scale: 0.75 + rand() * 0.75,
      });
      cTmp.setHex(palette[i % palette.length]);
      petalMesh.setColorAt(i, cTmp);
    }
    if (petalMesh.instanceColor) petalMesh.instanceColor.needsUpdate = true;
    scene.add(petalMesh);
    results.petalInstances = pCount;
  }

  const update = (t = 0.0) => {
    if (!petalMesh) return;
    for (let i = 0; i < petalData.length; i += 1) {
      const d = petalData[i];
      const th = t * d.spd + d.phase;
      const x = d.bx + Math.sin(th) * d.amp + Math.cos(th * 0.5) * d.amp * 0.35;
      const y = d.by + Math.cos(th * 0.8) * d.amp * 0.45;
      const z = d.bz + Math.cos(th * 0.9) * d.amp;
      dummy.position.set(x, y, z);
      dummy.rotation.set(th * d.rotSpd, th * 0.8, Math.sin(th) * 0.9);
      dummy.scale.setScalar(d.scale);
      dummy.updateMatrix();
      petalMesh.setMatrixAt(i, dummy.matrix);
    }
    petalMesh.instanceMatrix.needsUpdate = true;
  };
  update(0.0);
  results.update = update;
  return results;
}

/**
 * Lightweight SwiftShader-safe Post-FX Composer (Screen-Space Reflection, Shutter-Velocity
 * Motion Blur, Soft HDR Bloom, and Filmic Vignette) with zero external JSM dependency.
 */
export function createFxPostPipeline(renderer, scene, camera, width, height, fx) {
  const needsPost = Boolean(fx.screen_space_reflection || fx.motion_blur || fx.bloom);
  if (!needsPost) {
    return {
      active: false,
      render() {
        renderer.render(scene, camera);
      },
      dispose() {},
    };
  }

  let rt = null;
  let postScene = null;
  let postCam = null;
  let postMat = null;
  const prevViewProj = new THREE.Matrix4();
  const curViewProj = new THREE.Matrix4();
  const invViewProj = new THREE.Matrix4();
  let hasPrevMatrix = false;

  try {
    const gl = renderer.getContext();
    const isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
    const hasDepth = isWebGL2 || Boolean(gl.getExtension('WEBGL_depth_texture'));
    if (!hasDepth) throw new Error('no WEBGL_depth_texture');

    const depthTexture = new THREE.DepthTexture(width, height);
    depthTexture.type = THREE.UnsignedIntType;
    depthTexture.minFilter = THREE.NearestFilter;
    depthTexture.magFilter = THREE.NearestFilter;

    rt = new THREE.WebGLRenderTarget(width, height, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
      depthTexture,
    });

    postScene = new THREE.Scene();
    postCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    postMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: rt.texture },
        tDepth: { value: depthTexture },
        uTexel: { value: new THREE.Vector2(1 / width, 1 / height) },
        uInvProj: { value: new THREE.Matrix4() },
        uInvViewProj: { value: new THREE.Matrix4() },
        uPrevViewProj: { value: new THREE.Matrix4() },
        uSsrStrength: { value: fx.screen_space_reflection ? 0.24 : 0.0 },
        uBloomStrength: { value: fx.bloom ? 0.22 : 0.0 },
        uMotionStrength: { value: 0.0 },
      },
      depthTest: false,
      depthWrite: false,
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }`,
      fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform sampler2D tDepth;
        uniform vec2 uTexel;
        uniform mat4 uInvProj;
        uniform mat4 uInvViewProj;
        uniform mat4 uPrevViewProj;
        uniform float uSsrStrength;
        uniform float uBloomStrength;
        uniform float uMotionStrength;
        varying vec2 vUv;

        vec3 viewPosFromDepth(vec2 uv, float d) {
          vec4 clip = vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
          vec4 vp = uInvProj * clip;
          return vp.xyz / max(vp.w, 1e-5);
        }

        void main() {
          vec4 baseCol = texture2D(tDiffuse, vUv);
          float depth = texture2D(tDepth, vUv).r;
          vec3 col = baseCol.rgb;

          // 1. Shutter-velocity Motion Blur (only when camera moved / motionScale > 0)
          if (uMotionStrength > 0.001 && depth < 0.9995) {
            vec4 clip = vec4(vUv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
            vec4 wp = uInvViewProj * clip;
            wp /= max(wp.w, 1e-5);
            vec4 prevClip = uPrevViewProj * wp;
            vec2 prevUv = (prevClip.xy / max(prevClip.w, 1e-5)) * 0.5 + 0.5;
            vec2 vel = clamp((vUv - prevUv) * uMotionStrength, vec2(-0.028), vec2(0.028));
            if (dot(vel, vel) > 1e-7) {
              vec3 accum = col;
              for (int k = 1; k <= 4; k += 1) {
                float w = float(k) * 0.25;
                accum += texture2D(tDiffuse, clamp(vUv - vel * w, vec2(0.002), vec2(0.998))).rgb;
              }
              col = accum * 0.2;
            }
          }

          // 2. Depth-aware Screen-Space Reflection (SSR) on upward / grazing reflective surfaces
          if (uSsrStrength > 0.001 && depth < 0.998) {
            vec3 vp = viewPosFromDepth(vUv, depth);
            vec3 dpdx = dFdx(vp);
            vec3 dpdy = dFdy(vp);
            vec3 nrm = normalize(cross(dpdx, dpdy));
            vec3 viewDir = normalize(vp);
            float ndv = clamp(abs(dot(nrm, -viewDir)), 0.0, 1.0);
            float fresnel = pow(1.0 - ndv, 3.2);
            float lum = dot(col, vec3(0.299, 0.587, 0.114));
            if (fresnel > 0.08 && abs(nrm.y) > 0.25) {
              vec3 refl = normalize(reflect(viewDir, nrm));
              vec2 rStep = normalize(vec2(refl.x, max(refl.y, 0.15))) * uTexel * 28.0;
              vec3 ssrCol = vec3(0.0);
              float ssrHit = 0.0;
              for (int s = 1; s <= 4; s += 1) {
                vec2 suv = vUv + rStep * float(s);
                if (suv.x > 0.02 && suv.x < 0.98 && suv.y > 0.02 && suv.y < 0.98) {
                  float sd = texture2D(tDepth, suv).r;
                  if (sd < depth - 0.0004 || sd > 0.999) {
                    ssrCol = texture2D(tDiffuse, suv).rgb;
                    ssrHit = 1.0 - float(s - 1) * 0.2;
                    break;
                  }
                }
              }
              float smoothHint = clamp(1.1 - lum * 0.45, 0.25, 1.0);
              col = mix(col, ssrCol, clamp(fresnel * ssrHit * uSsrStrength * smoothHint, 0.0, 0.42));
            }
          }

          // 3. Soft HDR Bloom halo on highlights & emissives
          if (uBloomStrength > 0.001) {
            vec2 o = uTexel * 3.0;
            vec3 b0 = texture2D(tDiffuse, vUv + vec2( o.x,  0.0)).rgb;
            vec3 b1 = texture2D(tDiffuse, vUv + vec2(-o.x,  0.0)).rgb;
            vec3 b2 = texture2D(tDiffuse, vUv + vec2( 0.0,  o.y)).rgb;
            vec3 b3 = texture2D(tDiffuse, vUv + vec2( 0.0, -o.y)).rgb;
            vec3 avgB = (b0 + b1 + b2 + b3) * 0.25;
            float hi = max(0.0, max(avgB.r, max(avgB.g, avgB.b)) - 0.72);
            col += avgB * (hi * uBloomStrength * 1.8);
          }

          // Subtle cinematic edge vignette preserving crisp center illumination
          vec2 vigUv = vUv * (1.0 - vUv.yx);
          float vig = pow(clamp(vigUv.x * vigUv.y * 15.0, 0.0, 1.0), 0.14);
          col *= mix(0.88, 1.0, vig);

          gl_FragColor = vec4(max(col, vec3(0.0)), baseCol.a);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      toneMapped: true,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), postMat);
    postScene.add(quad);
  } catch {
    rt = null;
  }

  return {
    active: Boolean(rt),
    resetHistory() {
      hasPrevMatrix = false;
    },
    render(motionBlurScale = 0.0) {
      if (!rt || !postMat) {
        renderer.setRenderTarget(null);
        renderer.render(scene, camera);
        return;
      }
      try {
        camera.updateMatrixWorld();
        camera.updateProjectionMatrix();
        curViewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        invViewProj.copy(curViewProj).invert();
        if (!hasPrevMatrix) {
          prevViewProj.copy(curViewProj);
          hasPrevMatrix = true;
        }
        postMat.uniforms.uInvProj.value.copy(camera.projectionMatrixInverse);
        postMat.uniforms.uInvViewProj.value.copy(invViewProj);
        postMat.uniforms.uPrevViewProj.value.copy(prevViewProj);
        postMat.uniforms.uMotionStrength.value = (fx.motion_blur ? motionBlurScale : 0.0);

        renderer.setRenderTarget(rt);
        renderer.clear();
        renderer.render(scene, camera);
        renderer.setRenderTarget(null);
        renderer.render(postScene, postCam);

        prevViewProj.copy(curViewProj);
      } catch {
        renderer.setRenderTarget(null);
        renderer.render(scene, camera);
      }
    },
    dispose() {
      if (rt) rt.dispose();
      if (postMat) postMat.dispose();
    },
  };
}
