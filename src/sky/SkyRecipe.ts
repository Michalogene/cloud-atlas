/**
 * Deterministic Sky Recipe, Seeded PRNG & URL Codec (zero React/DOM dependencies).
 * The CLI and MCP server produce the same URL format from `cli/sky-recipe.mjs`, which also holds the prompt parser.
 */

export type WeatherRegime = 'fair' | 'broken' | 'overcast' | 'storm';
export type AltitudePresetId = 'ground' | 'below' | 'inside' | 'above';
export type TimePresetId = 'dawn' | 'morning' | 'midday' | 'golden' | 'dusk' | 'bluehour';
export type SkyTextureMode = 'auto' | 'procedural' | 'fluid';
export type CloudFormMode = 'current' | 'billowy';

export interface SkyRecipe {
  seed: number;            // 1..999999 deterministic cloud topology & street orientation
  timeOfDay: number;       // 5.0..20.8 decimal hours
  sunElevation: number;    // -6..82 degrees (direct movable sun override or ephemeris)
  sunAzimuth: number;      // 0..360 degrees
  manualSun: boolean;      // true when sun position is explicitly placed rather than bound to timeOfDay
  regime: WeatherRegime;
  coverage: number;        // 0..1
  breaks: number;          // 0..1
  cloudType: number;       // 0..1 (0 = stratus, 0.5 = stratocumulus, 1 = tall cumulus)
  density: number;         // 0.6..4.5
  detail: number;          // 0..1
  windSpeed: number;       // 0..2.5
  altitudeKm: number;      // 0.002..12.0 (0.002 = 2m player eye height on ground)
  yawDeg: number;          // -180..180
  pitchDeg: number;        // -80..80
  fov: number;             // 28..74
}

export interface TimePreset {
  id: TimePresetId;
  label: string;
  shortLabel: string;
  timeOfDay: number;
  sunElevation: number;
  sunAzimuth: number;
}

export const TIME_PRESETS: Record<TimePresetId, TimePreset> = {
  dawn: {
    id: 'dawn',
    label: 'Dawn',
    shortLabel: 'Dawn',
    timeOfDay: 6.32,
    sunElevation: 4.3,
    sunAzimuth: 146,
  },
  morning: {
    id: 'morning',
    label: 'Morning',
    shortLabel: 'Morning',
    timeOfDay: 9.25,
    sunElevation: 31.0,
    sunAzimuth: 158,
  },
  midday: {
    id: 'midday',
    label: 'Midday',
    shortLabel: 'Midday',
    timeOfDay: 12.6,
    sunElevation: 54.0,
    sunAzimuth: 172,
  },
  golden: {
    id: 'golden',
    label: 'Golden Hour',
    shortLabel: 'Golden',
    timeOfDay: 18.24,
    sunElevation: 10.2,
    sunAzimuth: 192,
  },
  dusk: {
    id: 'dusk',
    label: 'Dusk',
    shortLabel: 'Dusk',
    timeOfDay: 18.85,
    sunElevation: 2.0,
    sunAzimuth: 194,
  },
  bluehour: {
    id: 'bluehour',
    label: 'Blue Hour',
    shortLabel: 'Blue Hr',
    timeOfDay: 19.48,
    sunElevation: -3.0,
    sunAzimuth: 198,
  },
};

export const TIME_PRESET_ORDER: TimePresetId[] = [
  'dawn',
  'morning',
  'midday',
  'golden',
  'dusk',
  'bluehour',
];

export const DEFAULT_SKY_RECIPE: SkyRecipe = {
  seed: 42017,
  timeOfDay: 13.0,
  sunElevation: 53.0,
  sunAzimuth: 175,
  manualSun: false,
  regime: 'overcast',
  coverage: 1.0,
  breaks: 0.0,
  cloudType: 0.36,
  density: 2.85,
  detail: 0.64,
  windSpeed: 0.95,
  altitudeKm: 0.42,
  yawDeg: 6,
  pitchDeg: 13,
  fov: 60,
};

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function normalizeSeed(seed: number | string | undefined | null): number {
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
    // FNV-1a 32-bit hash for arbitrary string seeds (e.g. "alpine-sunset")
    let h = 2166136261 >>> 0;
    for (let i = 0; i < seed.length; i++) {
      h ^= seed.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return (h % 999998) + 1;
  }
  return DEFAULT_SKY_RECIPE.seed;
}

export function randomSeed(): number {
  return Math.floor(Math.random() * 999998) + 1;
}

/** Deterministic Mulberry32 PRNG */
export function createSeededRng(seed: number): () => number {
  let a = (normalizeSeed(seed) * 2654435761) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface DerivedSeedParams {
  seed: number;
  weatherSeedVec: [number, number, number, number]; // phase offsets for GPU weather map bake
  weatherOffsetKm: [number, number];              // macro km offset
  shapeOffset: [number, number, number];          // 3D shape sampling offset
  weatherScaleMul: number;                        // 0.78..1.34 cumulus scale variation
  rotAngleRad: number;                            // cloud street orientation
  windAngleRad: number;                           // wind drift direction
  cellMix: number;                                // 0.18..0.52 cellular vs banded character
}

export function deriveSeedParams(seed: number): DerivedSeedParams {
  const s = normalizeSeed(seed);
  const rng = createSeededRng(s);
  return {
    seed: s,
    weatherSeedVec: [
      rng() * 64.0 + 1.13,
      rng() * 64.0 + 2.71,
      rng() * 64.0 + 5.39,
      rng() * 64.0 + 8.97,
    ],
    weatherOffsetKm: [(rng() - 0.5) * 140.0, (rng() - 0.5) * 140.0],
    shapeOffset: [rng() * 32.0, rng() * 16.0, rng() * 32.0],
    weatherScaleMul: 0.80 + rng() * 0.50,
    rotAngleRad: rng() * Math.PI * 2.0,
    windAngleRad: rng() * Math.PI * 2.0,
    cellMix: 0.22 + rng() * 0.34,
  };
}

/** Solar ephemeris from decimal timeOfDay (sunrise ~06:00, noon ~12:30, sunset ~19:00) */
export function computeSolarAngles(timeOfDay: number): {
  sunElevation: number;
  sunAzimuth: number;
} {
  const wrapped = ((timeOfDay % 24) + 24) % 24;
  const dayPhase = ((wrapped - 6.0) / 13.0) * Math.PI;
  const rawSin = Math.sin(dayPhase);
  const sunElevation = rawSin >= 0 ? rawSin * 56.0 : rawSin * 26.0;
  const t = clamp((wrapped - 5.5) / 14.5, 0, 1);
  // Sweeps cleanly across the forward sky hemisphere (142° -> 200°) so sunrise/golden/dusk stay framed!
  const sunAzimuth = 142.0 + t * 58.0;
  return { sunElevation, sunAzimuth };
}

/** Encode a SkyRecipe into clean, short URL query parameters */
export function encodeRecipeToSearchParams(recipe: SkyRecipe): URLSearchParams {
  const sp = new URLSearchParams();
  sp.set('seed', String(normalizeSeed(recipe.seed)));
  sp.set('time', recipe.timeOfDay.toFixed(2));
  if (recipe.manualSun) {
    sp.set('sunEl', recipe.sunElevation.toFixed(1));
    sp.set('sunAz', Math.round(recipe.sunAzimuth).toString());
  }
  sp.set('regime', recipe.regime);
  sp.set('cov', recipe.coverage.toFixed(2));
  sp.set('brk', recipe.breaks.toFixed(2));
  sp.set('type', recipe.cloudType.toFixed(2));
  sp.set('dens', recipe.density.toFixed(2));
  sp.set('det', recipe.detail.toFixed(2));
  sp.set('wind', recipe.windSpeed.toFixed(2));
  sp.set('alt', recipe.altitudeKm < 0.05 ? recipe.altitudeKm.toFixed(3) : recipe.altitudeKm.toFixed(2));
  if (Math.abs(recipe.yawDeg - DEFAULT_SKY_RECIPE.yawDeg) > 1) {
    sp.set('yaw', Math.round(recipe.yawDeg).toString());
  }
  if (Math.abs(recipe.pitchDeg - DEFAULT_SKY_RECIPE.pitchDeg) > 1) {
    sp.set('pitch', Math.round(recipe.pitchDeg).toString());
  }
  return sp;
}

/** Parse URL search/hash params back into a validated SkyRecipe + optional Single specimen deep-link */
export function decodeRecipeFromSearch(search: string): {
  recipe: SkyRecipe;
  hasUrlParams: boolean;
  initialMode: 'skyscape' | 'single';
  initialVolumeId: string | null;
  skyTextureMode: SkyTextureMode;
  cloudForm: CloudFormMode;
} {
  const raw = search.startsWith('?') || search.startsWith('#') ? search.slice(1) : search;
  const sp = new URLSearchParams(raw);
  const modeParam = sp.get('mode');
  const skyOnlyKeys = ['seed', 'time', 'preset', 'regime', 'cov', 'brk', 'type', 'alt', 'wind', 'skytex', 'cloudform'];
  const hasSkyParams = skyOnlyKeys.some((k) => sp.has(k));
  let initialMode: 'skyscape' | 'single' = 'single';
  if (modeParam === 'sky' || modeParam === 'skyscape') {
    initialMode = 'skyscape';
  } else if (modeParam === 'cloud' || modeParam === 'single' || sp.has('vol')) {
    initialMode = 'single';
  } else if (hasSkyParams) {
    initialMode = 'skyscape';
  }
  const initialVolumeId = sp.get('vol');

  const rawSkyTex = sp.get('skytex')?.trim().toLowerCase() ?? '';
  let skyTextureMode: SkyTextureMode = 'auto';
  if (rawSkyTex === 'procedural' || rawSkyTex === 'proc' || rawSkyTex === 'v3' || rawSkyTex === 'sky-v3' || rawSkyTex === 'off' || rawSkyTex === '0') {
    skyTextureMode = 'procedural';
  } else if (rawSkyTex === 'fluid' || rawSkyTex === 'v4' || rawSkyTex === 'sky-v4' || rawSkyTex === 'colab' || rawSkyTex === 'ns' || rawSkyTex === '1') {
    skyTextureMode = 'fluid';
  }

  const rawCloudForm = sp.get('cloudform')?.trim().toLowerCase() ?? '';
  const cloudForm: CloudFormMode = rawCloudForm === 'billowy' ? 'billowy' : 'current';

  const keys = ['mode', 'vol', 'seed', 'time', 'preset', 'sunEl', 'sunAz', 'regime', 'cov', 'brk', 'type', 'dens', 'det', 'wind', 'alt', 'yaw', 'pitch', 'skytex', 'cloudform'];
  const hasUrlParams = keys.some((k) => sp.has(k));

  const recipe: SkyRecipe = { ...DEFAULT_SKY_RECIPE };
  if (!hasUrlParams) {
    const solar = computeSolarAngles(recipe.timeOfDay);
    recipe.sunElevation = solar.sunElevation;
    recipe.sunAzimuth = solar.sunAzimuth;
    return { recipe, hasUrlParams: false, initialMode, initialVolumeId, skyTextureMode, cloudForm };
  }

  if (sp.has('seed')) recipe.seed = normalizeSeed(sp.get('seed'));

  const presetId = sp.get('preset') as TimePresetId | null;
  if (presetId && presetId in TIME_PRESETS) {
    const p = TIME_PRESETS[presetId];
    recipe.timeOfDay = p.timeOfDay;
    recipe.sunElevation = p.sunElevation;
    recipe.sunAzimuth = p.sunAzimuth;
  }

  const num = (k: string): number | null => {
    const v = sp.get(k);
    if (v === null || v === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };

  const t = num('time');
  if (t !== null) {
    recipe.timeOfDay = clamp(t, 5.0, 21.0);
    const solar = computeSolarAngles(recipe.timeOfDay);
    recipe.sunElevation = solar.sunElevation;
    recipe.sunAzimuth = solar.sunAzimuth;
  }

  const sunEl = num('sunEl');
  const sunAz = num('sunAz');
  if (sunEl !== null || sunAz !== null) {
    recipe.manualSun = true;
    if (sunEl !== null) recipe.sunElevation = clamp(sunEl, -6, 82);
    if (sunAz !== null) recipe.sunAzimuth = ((sunAz % 360) + 360) % 360;
  }

  const reg = sp.get('regime') as WeatherRegime | null;
  if (reg === 'fair' || reg === 'broken' || reg === 'overcast' || reg === 'storm') {
    recipe.regime = reg;
  }

  const cov = num('cov');
  if (cov !== null) recipe.coverage = clamp(cov, 0, 1);
  const brk = num('brk');
  if (brk !== null) recipe.breaks = clamp(brk, 0, 1);
  const type = num('type');
  if (type !== null) recipe.cloudType = clamp(type, 0, 1);
  const dens = num('dens');
  if (dens !== null) recipe.density = clamp(dens, 0.4, 5.0);
  const det = num('det');
  if (det !== null) recipe.detail = clamp(det, 0, 1);
  const wind = num('wind');
  if (wind !== null) recipe.windSpeed = clamp(wind, 0, 2.5);
  const alt = num('alt');
  if (alt !== null) recipe.altitudeKm = clamp(alt, 0.002, 12.0);
  const yaw = num('yaw');
  if (yaw !== null) recipe.yawDeg = clamp(yaw, -180, 180);
  const pitch = num('pitch');
  if (pitch !== null) recipe.pitchDeg = clamp(pitch, -80, 80);

  return { recipe, hasUrlParams: true, initialMode, initialVolumeId, skyTextureMode, cloudForm };
}
