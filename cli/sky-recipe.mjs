/**
 * Sky recipe, keyword prompt parser & share URLs for the CLI and MCP server (Node ESM, zero dependencies).
 * Time presets, weather formations and URL keys must stay in sync with src/sky/SkyRecipe.ts
 * and src/weather/WeatherSystem.ts.
 */

export const DEMO_URL = 'https://michalogene.github.io/cloud-atlas/';

export const TIME_PRESETS = {
  dawn: { id: 'dawn', label: 'Dawn', timeOfDay: 6.32, sunElevation: 4.3, sunAzimuth: 146 },
  morning: { id: 'morning', label: 'Morning', timeOfDay: 9.25, sunElevation: 31.0, sunAzimuth: 158 },
  midday: { id: 'midday', label: 'Midday', timeOfDay: 12.6, sunElevation: 54.0, sunAzimuth: 172 },
  golden: { id: 'golden', label: 'Golden Hour', timeOfDay: 18.24, sunElevation: 10.2, sunAzimuth: 192 },
  dusk: { id: 'dusk', label: 'Dusk', timeOfDay: 18.85, sunElevation: 2.0, sunAzimuth: 194 },
  bluehour: { id: 'bluehour', label: 'Blue Hour', timeOfDay: 19.48, sunElevation: -3.0, sunAzimuth: 198 },
};

export const WEATHER_REGIMES = {
  fair: { id: 'fair', label: 'Fair Cumulus', coverage: 0.36, breaks: 0.14, cloudType: 0.88, density: 2.85, detail: 0.64 },
  broken: { id: 'broken', label: 'Broken Holes', coverage: 0.82, breaks: 0.76, cloudType: 0.68, density: 2.85, detail: 0.64 },
  overcast: { id: 'overcast', label: 'Overcast', coverage: 1.00, breaks: 0.00, cloudType: 0.36, density: 2.85, detail: 0.64 },
  storm: { id: 'storm', label: 'Storm Front', coverage: 0.88, breaks: 0.34, cloudType: 0.82, density: 3.20, detail: 0.64 },
};

export const DEFAULT_SKY_RECIPE = {
  seed: 42017,
  timeOfDay: 15.8,
  sunElevation: 26.5,
  sunAzimuth: 182,
  manualSun: false,
  regime: 'fair',
  coverage: 0.46,
  breaks: 0.24,
  cloudType: 0.88,
  density: 2.85,
  detail: 0.64,
  windSpeed: 0.65,
  altitudeKm: 0.42,
  yawDeg: 6,
  pitchDeg: 13,
  fov: 60,
};

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function normalizeSeed(seed) {
  if (typeof seed === 'number' && Number.isFinite(seed)) {
    const n = Math.abs(Math.floor(seed)) % 999999;
    return n === 0 ? 1 : n;
  }
  if (typeof seed === 'string' && seed.trim().length > 0) {
    const asNum = Number(seed);
    if (Number.isFinite(asNum)) {
      const n = Math.abs(Math.floor(asNum)) % 999999;
      return n === 0 ? 1 : n;
    }
    let h = 2166136261 >>> 0;
    for (let i = 0; i < seed.length; i++) {
      h ^= seed.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return (h % 999998) + 1;
  }
  return DEFAULT_SKY_RECIPE.seed;
}

export function createSeededRng(seed) {
  let a = (normalizeSeed(seed) * 2654435761) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeSolarAngles(timeOfDay) {
  const wrapped = ((timeOfDay % 24) + 24) % 24;
  const dayPhase = ((wrapped - 6.0) / 13.0) * Math.PI;
  const rawSin = Math.sin(dayPhase);
  const sunElevation = rawSin >= 0 ? rawSin * 56.0 : rawSin * 26.0;
  const t = clamp((wrapped - 5.5) / 14.5, 0, 1);
  const sunAzimuth = 142.0 + t * 58.0;
  return { sunElevation, sunAzimuth };
}

export function encodeRecipeQuery(recipe) {
  const sp = new URLSearchParams();
  sp.set('seed', String(normalizeSeed(recipe.seed)));
  sp.set('time', Number(recipe.timeOfDay).toFixed(2));
  if (recipe.manualSun) {
    sp.set('sunEl', Number(recipe.sunElevation).toFixed(1));
    sp.set('sunAz', String(Math.round(recipe.sunAzimuth)));
  }
  sp.set('regime', recipe.regime);
  sp.set('cov', Number(recipe.coverage).toFixed(2));
  sp.set('brk', Number(recipe.breaks).toFixed(2));
  sp.set('type', Number(recipe.cloudType).toFixed(2));
  sp.set('dens', Number(recipe.density).toFixed(2));
  sp.set('det', Number(recipe.detail).toFixed(2));
  sp.set('wind', Number(recipe.windSpeed).toFixed(2));
  sp.set('alt', Number(recipe.altitudeKm).toFixed(recipe.altitudeKm < 0.05 ? 3 : 2));
  if (Math.abs(recipe.yawDeg - DEFAULT_SKY_RECIPE.yawDeg) > 1) {
    sp.set('yaw', String(Math.round(recipe.yawDeg)));
  }
  if (Math.abs(recipe.pitchDeg - DEFAULT_SKY_RECIPE.pitchDeg) > 1) {
    sp.set('pitch', String(Math.round(recipe.pitchDeg)));
  }
  return sp.toString();
}

export function buildShareUrl(recipe, baseUrl = DEMO_URL) {
  const cleanBase = baseUrl.replace(/\?.*$/, '');
  return `${cleanBase}?${encodeRecipeQuery(recipe)}`;
}

/**
 * Turns a plain-language prompt (EN or FR) into a recipe by keyword matching.
 * `base` holds explicit values that win over the prompt; `start` is the recipe the prompt modifies.
 */
export function parseSemanticSkyPrompt(prompt = '', base = {}, start = DEFAULT_SKY_RECIPE) {
  const p = String(prompt).toLowerCase();
  const seed = normalizeSeed(base.seed ?? (start === DEFAULT_SKY_RECIPE ? prompt || 'default' : start.seed));
  const rng = createSeededRng(seed);

  const out = {
    ...DEFAULT_SKY_RECIPE,
    ...start,
    ...base,
    seed,
  };

  if (/\b(storm|orage|temp[eê]te|thunder|supercell|cumulonimbus|dramatic dark)\b/.test(p)) {
    out.regime = 'storm';
    out.coverage = Number((0.84 + rng() * 0.12).toFixed(2));
    out.breaks = Number((0.22 + rng() * 0.25).toFixed(2));
    out.cloudType = Number((0.82 + rng() * 0.16).toFixed(2));
    out.density = 3.25;
    out.windSpeed = 1.45;
  } else if (/\b(overcast|couvert|gris|moody|stratus|foggy|heavy deck)\b/.test(p)) {
    out.regime = 'overcast';
    out.coverage = Number((0.94 + rng() * 0.06).toFixed(2));
    out.breaks = 0.04;
    out.cloudType = Number((0.30 + rng() * 0.18).toFixed(2));
    out.density = 2.75;
  } else if (/\b(broken|holes|trou[eé]es|perc[eé]es|cathedral|sea of clouds|mer de nuages|stratocumulus)\b/.test(p)) {
    out.regime = 'broken';
    out.coverage = Number((0.72 + rng() * 0.16).toFixed(2));
    out.breaks = Number((0.62 + rng() * 0.24).toFixed(2));
    out.cloudType = Number((0.65 + rng() * 0.22).toFixed(2));
    out.density = 2.85;
  } else if (/\b(clear|d[eé]gag[eé]|sparse|minimal|few clouds|quelques nuages)\b/.test(p)) {
    out.regime = 'fair';
    out.coverage = Number((0.20 + rng() * 0.14).toFixed(2));
    out.breaks = 0.12;
    out.cloudType = 0.90;
  } else if (/\b(cumulus|fluffy|towering|puffy|fair|summer|alpine|[eé]t[eé])\b/.test(p)) {
    out.regime = 'fair';
    out.coverage = Number((0.42 + rng() * 0.18).toFixed(2));
    out.breaks = Number((0.20 + rng() * 0.15).toFixed(2));
    out.cloudType = Number((0.88 + rng() * 0.12).toFixed(2));
    out.density = 2.95;
    out.detail = 0.70;
  }

  if (/\b(blue hour|heure bleue|twilight|night|nuit)\b/.test(p)) {
    Object.assign(out, {
      timeOfDay: TIME_PRESETS.bluehour.timeOfDay,
      sunElevation: TIME_PRESETS.bluehour.sunElevation,
      sunAzimuth: TIME_PRESETS.bluehour.sunAzimuth,
      manualSun: false,
    });
  } else if (/\b(dusk|cr[eé]puscule|sunset|coucher de soleil|crimson|amber horizon)\b/.test(p)) {
    Object.assign(out, {
      timeOfDay: TIME_PRESETS.dusk.timeOfDay,
      sunElevation: TIME_PRESETS.dusk.sunElevation,
      sunAzimuth: TIME_PRESETS.dusk.sunAzimuth,
      manualSun: false,
    });
  } else if (/\b(golden|heure dor[eé]e|late afternoon|warm sun|silver lining|piercing)\b/.test(p)) {
    Object.assign(out, {
      timeOfDay: TIME_PRESETS.golden.timeOfDay,
      sunElevation: TIME_PRESETS.golden.sunElevation,
      sunAzimuth: TIME_PRESETS.golden.sunAzimuth,
      manualSun: false,
    });
  } else if (/\b(dawn|aube|sunrise|lever de soleil|early morning)\b/.test(p)) {
    Object.assign(out, {
      timeOfDay: TIME_PRESETS.dawn.timeOfDay,
      sunElevation: TIME_PRESETS.dawn.sunElevation,
      sunAzimuth: TIME_PRESETS.dawn.sunAzimuth,
      manualSun: false,
    });
  } else if (/\b(morning|matin)\b/.test(p)) {
    Object.assign(out, {
      timeOfDay: TIME_PRESETS.morning.timeOfDay,
      sunElevation: TIME_PRESETS.morning.sunElevation,
      sunAzimuth: TIME_PRESETS.morning.sunAzimuth,
      manualSun: false,
    });
  } else if (/\b(midday|noon|midi|zenith|bright day)\b/.test(p)) {
    Object.assign(out, {
      timeOfDay: TIME_PRESETS.midday.timeOfDay,
      sunElevation: TIME_PRESETS.midday.sunElevation,
      sunAzimuth: TIME_PRESETS.midday.sunAzimuth,
      manualSun: false,
    });
  }

  if (/\b(above|sea of clouds|mer de nuages|aerial|airplane|avion|cruising)\b/.test(p)) {
    out.altitudeKm = 5.45;
    out.pitchDeg = -12;
  } else if (/\b(inside|through|dans les nuages|flythrough|canyon)\b/.test(p)) {
    out.altitudeKm = 2.65;
    out.pitchDeg = 2;
  } else if (/\b(ground|sol|depuis le sol|player|walking|fps)\b/.test(p)) {
    out.altitudeKm = 0.002;
    out.pitchDeg = 15;
    out.fov = 66;
  } else if (/\b(below|looking up)\b/.test(p)) {
    out.altitudeKm = 0.35;
    out.pitchDeg = 16;
  }

  if (/\b(more clouds|plus de nuages|heavier|denser)\b/.test(p)) {
    out.coverage = Number(clamp(out.coverage + 0.16, 0, 1).toFixed(2));
  }
  if (/\b(fewer clouds|less clouds|moins de nuages|lighter)\b/.test(p)) {
    out.coverage = Number(clamp(out.coverage - 0.18, 0.08, 1).toFixed(2));
  }
  if (/\b(more holes|more breaks|plus de trou[eé]es)\b/.test(p)) {
    out.breaks = Number(clamp(out.breaks + 0.25, 0, 1).toFixed(2));
  }
  if (/\b(lower sun|soleil plus bas)\b/.test(p)) {
    out.manualSun = true;
    out.sunElevation = Number(clamp(out.sunElevation - 8, -4, 75).toFixed(1));
  }
  if (/\b(higher sun|soleil plus haut)\b/.test(p)) {
    out.manualSun = true;
    out.sunElevation = Number(clamp(out.sunElevation + 12, -4, 78).toFixed(1));
  }
  if (/\b(crisp|sharp|nets?|sculpted)\b/.test(p)) {
    out.detail = Number(clamp(Math.max(out.detail, 0.72), 0, 1).toFixed(2));
    out.density = Number(clamp(Math.max(out.density, 3.05), 0.4, 5.0).toFixed(2));
  }

  // Explicit numeric overrides in `base` win
  for (const k of ['coverage', 'breaks', 'cloudType', 'density', 'detail', 'windSpeed', 'altitudeKm', 'yawDeg', 'pitchDeg', 'fov']) {
    if (base[k] !== undefined && Number.isFinite(Number(base[k]))) {
      out[k] = Number(base[k]);
    }
  }
  if (base.timeOfDay !== undefined && Number.isFinite(Number(base.timeOfDay))) {
    out.timeOfDay = clamp(Number(base.timeOfDay), 5.0, 21.0);
    if (base.sunElevation === undefined && base.sunAzimuth === undefined) {
      const solar = computeSolarAngles(out.timeOfDay);
      out.sunElevation = Number(solar.sunElevation.toFixed(1));
      out.sunAzimuth = Number(solar.sunAzimuth.toFixed(1));
    }
  }
  if (base.sunElevation !== undefined && Number.isFinite(Number(base.sunElevation))) {
    out.sunElevation = clamp(Number(base.sunElevation), -6, 82);
    out.manualSun = true;
  }
  if (base.sunAzimuth !== undefined && Number.isFinite(Number(base.sunAzimuth))) {
    out.sunAzimuth = ((Number(base.sunAzimuth) % 360) + 360) % 360;
    out.manualSun = true;
  }

  return out;
}

export function getEngineIntegrationSnippet(engine, hdrFilename = 'sky.hdr') {
  switch (String(engine).toLowerCase()) {
    case 'threejs':
    case 'three':
      return `import * as THREE from 'three';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';

new RGBELoader().load('/skies/${hdrFilename}', (tex) => {
  tex.mapping = THREE.EquirectangularReflectionMapping;
  scene.background = tex;
  scene.environment = tex;
});`;
    case 'unity':
      return `// Unity URP / Built-in:
// 1. Copy ${hdrFilename} into Assets/Skies/
// 2. Select texture -> Texture Shape: Cube (Latitude-Longitude Layout) -> Apply
// 3. Create Material (Shader: Skybox/Cubemap), assign cubemap, drag into Window -> Rendering -> Lighting -> Skybox Material.`;
    case 'unreal':
      return `// Unreal Engine 5:
// 1. Import ${hdrFilename} into Content/Skies/ (Compression: HDR / TC_HDR, Mip Gen: NoMipmaps)
// 2. Enable the built-in "HDRIBackdrop" plugin, drop an HDRIBackdrop actor in your level
// 3. Assign the imported texture to Cubemap and tune Intensity (1.0 - 2.0).`;
    case 'blender':
      return `# Blender Python snippet (World HDRI environment)
import bpy
world = bpy.context.scene.world
world.use_nodes = True
nt = world.node_tree
nt.nodes.clear()
bg = nt.nodes.new('ShaderNodeBackground')
env = nt.nodes.new('ShaderNodeTexEnvironment')
out = nt.nodes.new('ShaderNodeOutputWorld')
env.image = bpy.data.images.load(r'${hdrFilename}')
nt.links.new(env.outputs['Color'], bg.inputs['Color'])
nt.links.new(bg.outputs['Background'], out.inputs['Surface'])`;
    default:
      return getEngineIntegrationSnippet('threejs', hdrFilename);
  }
}
