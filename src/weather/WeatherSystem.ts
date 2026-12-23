/**
 * Standalone Volumetric Weather, Ephemeris & Timelapse Engine
 * Zero React/DOM dependencies — reusable directly in any Three.js / WebGL2 / game project.
 *
 * World metric convention for Skyscape: 1 world unit = 1 kilometer.
 * Cloud shell spans ~1.6 km (LCL base) to ~4.4–5.0 km (cloud tops) on a real-curvature Earth (R = 6371 km).
 */

export type WeatherRegime = 'fair' | 'broken' | 'overcast' | 'storm';
export type AltitudePresetId = 'ground' | 'below' | 'inside' | 'above';

export const SKY_PLANET_RADIUS_KM = 6371.0;
export const SKY_CLOUD_BASE_KM = 1.88;
export const SKY_CLOUD_MAX_TOP_KM = 9.0;

export interface WeatherRegimeProfile {
  id: WeatherRegime;
  label: string;
  /** Cloud coverage [0..1] (0 = clear sky, 1 = solid overcast) */
  defaultCoverage: number;
  /** Volumetric breaks / 3D holes punched through dense cloud layers [0..1] */
  defaultBreaks: number;
  /** Cloud character [0..1] (0 = flat stratus, 0.5 = stratocumulus, 1 = tall puffy cumulus) */
  defaultCloudType: number;
  /** Default wind speed multiplier [0..2.5] */
  defaultWindSpeed: number;
  /** Default time of day in decimal hours [0..24] */
  defaultTimeOfDay: number;
  /** Atmospheric storminess [0..1] (darkens bases, boosts convective relief & intra-cloud lightning) */
  storminess: number;
  /** Layer vertical thickness in km */
  layerThicknessKm: number;
  /** Atmospheric turbidity */
  turbidity: number;
}

export const WEATHER_REGIMES: Record<WeatherRegime, WeatherRegimeProfile> = {
  fair: {
    id: 'fair',
    label: 'Fair Cumulus',
    defaultCoverage: 0.36,
    defaultBreaks: 0.14,
    defaultCloudType: 0.88,
    defaultWindSpeed: 0.65,
    defaultTimeOfDay: 15.3,
    storminess: 0.0,
    layerThicknessKm: 2.9,
    turbidity: 1.08,
  },
  broken: {
    id: 'broken',
    label: 'Broken Holes',
    defaultCoverage: 0.82,
    defaultBreaks: 0.76,
    defaultCloudType: 0.68,
    defaultWindSpeed: 0.85,
    defaultTimeOfDay: 15.6,
    storminess: 0.12,
    layerThicknessKm: 2.9,
    turbidity: 1.20,
  },
  overcast: {
    id: 'overcast',
    label: 'Overcast',
    defaultCoverage: 1.00,
    defaultBreaks: 0.00,
    defaultCloudType: 0.36,
    defaultWindSpeed: 0.95,
    defaultTimeOfDay: 13.0,
    storminess: 0.14,
    layerThicknessKm: 2.75,
    turbidity: 1.75,
  },
  storm: {
    id: 'storm',
    label: 'Storm Front',
    defaultCoverage: 0.88,
    defaultBreaks: 0.34,
    defaultCloudType: 0.82,
    defaultWindSpeed: 1.55,
    defaultTimeOfDay: 16.6,
    storminess: 0.92,
    layerThicknessKm: 3.3,
    turbidity: 2.15,
  },
};

export interface WeatherTimelapseSample {
  coverage: number;
  breaks: number;
  cloudType: number;
  storminess: number;
  timeOfDay: number;
  phaseLabel: string;
}

export interface SkyWeatherInput {
  regime: WeatherRegime;
  timeOfDay: number;
  sunElevationDeg?: number;
  sunAzimuthDeg?: number;
  manualSun?: boolean;
  coverage: number;
  breaks: number;
  cloudType: number;
  density: number;
  detail: number;
  windSpeed: number;
}

/** Everything the sky renderer needs. Colours are absent on purpose: they come from the atmosphere tables. */
export interface DynamicAtmosphereState {
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  turbidity: number;
  /** 0..1 how completely the deck is closed */
  overcast: number;
  /** Exposure for a viewer in open sky */
  exposure: number;
  /** Extra gain once the eye has adapted to the gloom under a closed deck */
  underDeckGain: number;
  coverage: number;
  breaks: number;
  cloudType: number;
  layerBaseKm: number;
  layerThicknessKm: number;
  storminess: number;
}

export interface AltitudeViewPreset {
  id: AltitudePresetId;
  label: string;
  altitudeKm: number;
  pitchRad: number;
  yawRad: number;
  fov: number;
}

export const ALTITUDE_VIEW_PRESETS: Record<AltitudePresetId, AltitudeViewPreset> = {
  ground: {
    id: 'ground',
    label: 'Ground',
    altitudeKm: 0.002,
    pitchRad: 0.295,
    yawRad: 0.06,
    fov: 66,
  },
  below: {
    id: 'below',
    label: 'Below',
    altitudeKm: 0.32,
    pitchRad: 0.28,
    yawRad: -0.24,
    fov: 62,
  },
  inside: {
    id: 'inside',
    label: 'Inside',
    altitudeKm: 2.65,
    pitchRad: 0.02,
    yawRad: 0.24,
    fov: 64,
  },
  above: {
    id: 'above',
    label: 'Above',
    altitudeKm: 5.45,
    pitchRad: -0.22,
    yawRad: 0.28,
    fov: 58,
  },
};

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / Math.max(e1 - e0, 1e-5));
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// Exposure against sun elevation (degrees): the eye opens up about 6 stops from noon to blue hour
const EXPOSURE_KEYS: ReadonlyArray<readonly [number, number]> = [
  [-6, 26],
  [-3, 9],
  [0, 2.6],
  [2, 1.45],
  [5, 0.70],
  [10, 0.44],
  [20, 0.275],
  [40, 0.205],
  [60, 0.19],
];

function exposureForSun(elevationDeg: number): number {
  const k = EXPOSURE_KEYS;
  if (elevationDeg <= k[0][0]) return k[0][1];
  for (let i = 1; i < k.length; i++) {
    if (elevationDeg <= k[i][0]) {
      const t = (elevationDeg - k[i - 1][0]) / (k[i][0] - k[i - 1][0]);
      return Math.exp(lerp(Math.log(k[i - 1][1]), Math.log(k[i][1]), t));
    }
  }
  return k[k.length - 1][1];
}

/** Format decimal hour (e.g. 18.25) as "18:15" */
export function formatTimeOfDay(hour: number): string {
  const wrapped = ((hour % 24) + 24) % 24;
  const h = Math.floor(wrapped);
  const m = Math.floor((wrapped - h) * 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}

/** Format altitude in km cleanly as meters or kilometers */
export function formatAltitude(altKm: number): string {
  const meters = Math.round(altKm * 1000);
  if (Math.abs(meters) < 1000) return `${meters} m`;
  return `${altKm.toFixed(1)} km`;
}

/**
 * Continuous Weather Timelapse Cycle (progress in [0..1]):
 *   0.00 -> 0.25 : Clear sky -> Fair cumulus building up
 *   0.25 -> 0.58 : Growing cumulus merging into Broken Overcast with dramatic 3D holes
 *   0.58 -> 0.85 : Holes closing into thick dense Overcast ceiling
 *   0.85 -> 1.00 : Overcast parting & clearing smoothly back to fair sky
 */
export function evaluateWeatherTimelapse(progress: number): WeatherTimelapseSample {
  const p = ((progress % 1) + 1) % 1;

  // Keyframes: [t, coverage, breaks, cloudType, storminess]
  // Full meteorological spectrum: 0% clear -> 20-55% cumulus & banks -> 70-90% overcast with holes -> 100% solid overcast
  const keys: ReadonlyArray<readonly [number, number, number, number, number]> = [
    [0.00, 0.00, 0.18, 0.90, 0.00],
    [0.14, 0.28, 0.18, 0.88, 0.00],
    [0.30, 0.52, 0.36, 0.78, 0.02],
    [0.48, 0.80, 0.76, 0.62, 0.08],
    [0.62, 0.88, 0.54, 0.48, 0.14],
    [0.76, 1.00, 0.00, 0.32, 0.22],
    [0.88, 0.76, 0.70, 0.58, 0.08],
    [1.00, 0.00, 0.18, 0.90, 0.00],
  ];

  let k0 = keys[0];
  let k1 = keys[keys.length - 1];
  for (let i = 0; i < keys.length - 1; i++) {
    if (p >= keys[i][0] && p <= keys[i + 1][0]) {
      k0 = keys[i];
      k1 = keys[i + 1];
      break;
    }
  }

  const span = Math.max(k1[0] - k0[0], 1e-5);
  const rawT = clamp01((p - k0[0]) / span);
  const s = rawT * rawT * (3 - 2 * rawT);

  const coverage = lerp(k0[1], k1[1], s);
  const breaks = lerp(k0[2], k1[2], s);
  const cloudType = lerp(k0[3], k1[3], s);
  const storminess = lerp(k0[4], k1[4], s);

  // Smooth daylight arc from crisp morning (08:00) through midday into rich golden evening (18:45)
  const timeOfDay = 8.0 + p * 10.75;

  let phaseLabel = 'Clear';
  if (p < 0.12) phaseLabel = 'Clear';
  else if (p < 0.34) phaseLabel = 'Building Cumulus';
  else if (p < 0.64) phaseLabel = 'Broken · Holes';
  else if (p < 0.86) phaseLabel = 'Dense Overcast';
  else phaseLabel = 'Clearing';

  return { coverage, breaks, cloudType, storminess, timeOfDay, phaseLabel };
}

/**
 * Solar ephemeris, cloud layer geometry and exposure from the time of day and the weather controls.
 */
export function evaluateWeatherAtmosphere(
  input: Pick<
    SkyWeatherInput,
    'regime' | 'timeOfDay' | 'sunElevationDeg' | 'sunAzimuthDeg' | 'manualSun' | 'coverage' | 'breaks' | 'cloudType'
  >,
  storminessOverride?: number
): DynamicAtmosphereState {
  const prof = WEATHER_REGIMES[input.regime];
  const cov = clamp01(input.coverage);
  const brk = clamp01(input.breaks);
  const cType = clamp01(input.cloudType);

  // Solar arc: sunrise ~06:00, solar noon 12:30 (peak ~56°), sunset ~19:00
  const wrapped = ((input.timeOfDay % 24) + 24) % 24;
  const dayPhase = ((wrapped - 6.0) / 13.0) * Math.PI;
  const rawSin = Math.sin(dayPhase);
  const ephemElev = rawSin >= 0 ? rawSin * 56.0 : rawSin * 26.0;
  const ephemAz = 142.0 + clamp01((wrapped - 5.5) / 14.5) * 58.0;

  const sunElevationDeg =
    input.manualSun && input.sunElevationDeg !== undefined ? input.sunElevationDeg : ephemElev;
  const sunAzimuthDeg =
    input.manualSun && input.sunAzimuthDeg !== undefined ? input.sunAzimuthDeg : ephemAz;

  // Holes let sunlight through; above ~90% coverage they seal into a solid ceiling
  const holeSeal = 1.0 - smoothstep(0.89, 0.97, cov);
  const effBreaks = brk * holeSeal;
  const closedDeck = cov * (1.0 - effBreaks * 0.58);
  const baseStorm = storminessOverride !== undefined ? storminessOverride : prof.storminess;
  const effectiveStorminess = clamp01(baseStorm * (0.35 + 0.65 * smoothstep(0.32, 0.85, cov)));
  const effectiveOvercast = clamp01(
    effectiveStorminess * 0.42 + smoothstep(0.56, 0.96, closedDeck) * 0.86 + smoothstep(0.92, 1.0, cov) * 0.14
  );

  // Layer vertical thickness calibrated for 1.88 km LCL base:
  //   shallow stratus (~2.25-2.6 km -> tops ~4.4 km),
  //   towering fair/broken cumulus (~2.95-3.15 km -> tops ~5.0 km, cleanly below 5.45 km Above view!),
  //   deep convective Storm/Cb towers (~5.2-6.1 km -> up to ~7.9 km tops).
  const baseThickness = lerp(2.25, 3.10, cType) * lerp(0.95, 1.04, cov);
  const stormTowerBoost = smoothstep(0.28, 0.92, effectiveStorminess) * (1.65 + 1.35 * cType);
  const layerThicknessKm = baseThickness + stormTowerBoost;

  return {
    sunElevationDeg,
    sunAzimuthDeg,
    turbidity: lerp(prof.turbidity, 1.95, effectiveOvercast * 0.45),
    overcast: effectiveOvercast,
    exposure: exposureForSun(sunElevationDeg),
    underDeckGain: 1.0 + 4.2 * effectiveOvercast * (1.0 - 0.75 * effectiveStorminess),
    coverage: cov,
    breaks: brk,
    cloudType: cType,
    layerBaseKm: SKY_CLOUD_BASE_KM,
    layerThicknessKm: Math.min(layerThicknessKm, SKY_CLOUD_MAX_TOP_KM - SKY_CLOUD_BASE_KM),
    storminess: effectiveStorminess,
  };
}

/**
 * Procedural intra-cloud sheet lightning state machine for Storm Front weather.
 */
export class LightningController {
  private cooldown = 1.1;
  private flashIntensity = 0.0;
  private secondaryDelay = -1.0;
  private dirX = -0.35;
  private dirY = 0.22;
  private dirZ = -0.90;
  private rngState = 133742;

  private nextRand(): number {
    this.rngState = (Math.imul(this.rngState, 1664525) + 1013904223) >>> 0;
    return this.rngState / 4294967296;
  }

  public update(dt: number, storminess: number): {
    intensity: number;
    dir: [number, number, number];
  } {
    if (storminess < 0.45) {
      this.flashIntensity *= Math.exp(-16.0 * dt);
      return { intensity: this.flashIntensity, dir: [this.dirX, this.dirY, this.dirZ] };
    }

    this.flashIntensity *= Math.exp(-11.5 * dt);
    if (this.flashIntensity < 0.004) this.flashIntensity = 0.0;

    if (this.secondaryDelay > 0) {
      this.secondaryDelay -= dt;
      if (this.secondaryDelay <= 0) {
        this.flashIntensity = 0.72 + this.nextRand() * 0.35;
      }
    }

    this.cooldown -= dt * (0.6 + storminess * 0.9);
    if (this.cooldown <= 0) {
      const angle = (this.nextRand() - 0.5) * 2.2 - Math.PI * 0.5;
      const elev = 0.14 + this.nextRand() * 0.28;
      const cosE = Math.cos(elev);
      this.dirX = Math.cos(angle) * cosE;
      this.dirY = Math.sin(elev);
      this.dirZ = Math.sin(angle) * cosE;
      this.flashIntensity = 0.95 + this.nextRand() * 0.60;
      this.secondaryDelay = this.nextRand() > 0.30 ? 0.08 + this.nextRand() * 0.12 : -1.0;
      this.cooldown = 1.9 + this.nextRand() * 3.4;
    }

    return { intensity: this.flashIntensity, dir: [this.dirX, this.dirY, this.dirZ] };
  }
}
