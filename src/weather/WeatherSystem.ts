/**
 * Standalone Volumetric Weather, Ephemeris & Timelapse Engine
 * Zero React/DOM dependencies — reusable directly in any Three.js / WebGL2 / game project.
 *
 * World metric convention for Skyscape: 1 world unit = 1 kilometer.
 * Cloud shell spans ~1.6 km (LCL base) to ~4.4–5.0 km (cloud tops) on a real-curvature Earth (R = 6371 km).
 */

export type WeatherRegime = 'fair' | 'broken' | 'overcast' | 'storm';
export type AltitudePresetId = 'below' | 'inside' | 'above';

export const SKY_PLANET_RADIUS_KM = 6371.0;
export const SKY_CLOUD_BASE_KM = 1.6;
export const SKY_CLOUD_MAX_TOP_KM = 4.8;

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

export interface DynamicAtmosphereState {
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  sunColor: [number, number, number];
  sunIntensity: number;
  skyZenith: [number, number, number];
  skyHorizon: [number, number, number];
  groundColor: [number, number, number];
  ambientTop: [number, number, number];
  ambientBottom: [number, number, number];
  turbidity: number;
  overcast: number;
  exposure: number;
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

function lerp3(
  a: [number, number, number],
  b: [number, number, number],
  t: number
): [number, number, number] {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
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
 * Physically inspired solar ephemeris & atmospheric palette from Time of Day + Cloud State.
 * Preserves vivid clear-sky blue & golden sunlight visible through 3D volumetric holes!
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
  const ephemAz = 92.0 + clamp01((wrapped - 5.5) / 14.5) * 142.0;

  const sunElevationDeg =
    input.manualSun && input.sunElevationDeg !== undefined ? input.sunElevationDeg : ephemElev;
  const sunAzimuthDeg =
    input.manualSun && input.sunAzimuthDeg !== undefined ? input.sunAzimuthDeg : ephemAz;

  const dayFactor = smoothstep(-2.0, 18.0, sunElevationDeg);
  const highNoon = smoothstep(14.0, 42.0, sunElevationDeg);
  // Golden hour peaks around 6°..14°, Dusk peaks sharply around -1.5°..5°, Blue Hour below -1°
  const goldenFactor =
    smoothstep(-2.5, 6.5, sunElevationDeg) * (1.0 - smoothstep(11.0, 26.0, sunElevationDeg));
  const duskFactor =
    smoothstep(-5.5, 0.5, sunElevationDeg) * (1.0 - smoothstep(2.5, 11.0, sunElevationDeg));
  const nightFactor = 1.0 - smoothstep(-7.5, -0.2, sunElevationDeg);

  // Holes let blue sky & direct sunlight shine through, so overcast atmospheric damping scales down with breaks —
  // except above 89%..97% coverage where holes seal completely into a true 100% solid overcast ceiling!
  const holeSeal = 1.0 - smoothstep(0.89, 0.97, cov);
  const effBreaks = brk * holeSeal;
  const closedDeck = cov * (1.0 - effBreaks * 0.58);
  const baseStorm = storminessOverride !== undefined ? storminessOverride : prof.storminess;
  const effectiveStorminess = clamp01(baseStorm * (0.35 + 0.65 * smoothstep(0.32, 0.85, cov)));
  const effectiveOvercast = clamp01(
    effectiveStorminess * 0.42 + smoothstep(0.56, 0.96, closedDeck) * 0.86 + smoothstep(0.92, 1.0, cov) * 0.14
  );

  // Clear-sky physical HDR palette calibrated for ACES Filmic (clean cobalt day -> warm gold -> vivid coral-indigo dusk -> velvet blue hour)
  let skyZenith: [number, number, number] = lerp3([0.015, 0.068, 0.30], [0.012, 0.090, 0.48], highNoon);
  skyZenith = lerp3(skyZenith, [0.016, 0.036, 0.195], goldenFactor * 0.82);
  skyZenith = lerp3(skyZenith, [0.018, 0.022, 0.138], duskFactor * 0.88);
  skyZenith = lerp3(skyZenith, [0.005, 0.011, 0.044], nightFactor * 0.92);

  let skyHorizon: [number, number, number] = lerp3([0.40, 0.60, 0.88], [0.34, 0.62, 0.92], highNoon);
  skyHorizon = lerp3(skyHorizon, [1.34, 0.46, 0.14], goldenFactor * 0.88);
  skyHorizon = lerp3(skyHorizon, [1.46, 0.31, 0.16], duskFactor * 0.92);
  skyHorizon = lerp3(skyHorizon, [0.055, 0.072, 0.165], nightFactor * 0.88);

  let sunColor: [number, number, number] = lerp3([1.0, 0.80, 0.56], [1.0, 0.96, 0.88], highNoon);
  sunColor = lerp3(sunColor, [1.0, 0.52, 0.17], goldenFactor * 0.90);
  sunColor = lerp3(sunColor, [1.0, 0.30, 0.11], duskFactor * 0.94);
  sunColor = lerp3(sunColor, [0.46, 0.58, 0.86], nightFactor * 0.88);

  // Keep twilight top ambient crisp cool indigo-blue (prevents muddy brown/taupe cloud shadows at dusk!)
  let ambientTop: [number, number, number] = lerp3([0.17, 0.31, 0.66], [0.20, 0.42, 0.90], highNoon);
  ambientTop = lerp3(ambientTop, [0.14, 0.22, 0.54], goldenFactor * 0.78);
  ambientTop = lerp3(ambientTop, [0.10, 0.14, 0.42], duskFactor * 0.86);
  ambientTop = lerp3(ambientTop, [0.032, 0.052, 0.135], nightFactor * 0.88);

  // Warm rose-coral horizon bounce under cloud bellies at dusk vs crisp cool blue-grey at midday
  let ambientBottom: [number, number, number] = lerp3([0.070, 0.090, 0.145], [0.062, 0.096, 0.172], highNoon);
  ambientBottom = lerp3(ambientBottom, [0.165, 0.088, 0.072], goldenFactor * 0.82);
  ambientBottom = lerp3(ambientBottom, [0.21, 0.078, 0.088], duskFactor * 0.88);
  ambientBottom = lerp3(ambientBottom, [0.020, 0.026, 0.056], nightFactor * 0.90);

  let groundColor: [number, number, number] = lerp3([0.09, 0.14, 0.24], [0.10, 0.20, 0.36], dayFactor);
  groundColor = lerp3(groundColor, [0.20, 0.12, 0.11], goldenFactor * 0.70);
  groundColor = lerp3(groundColor, [0.14, 0.075, 0.105], duskFactor * 0.78);
  groundColor = lerp3(groundColor, [0.014, 0.020, 0.042], nightFactor * 0.90);

  // Overcast slate desaturation when deck closes (matches distant 100% overcast underside seamlessly at horizon)
  const ovBlend = effectiveOvercast * (1.0 - nightFactor * 0.85);
  skyZenith = lerp3(skyZenith, [0.16, 0.21, 0.28], ovBlend * 0.78);
  skyHorizon = lerp3(skyHorizon, [0.42, 0.47, 0.54], ovBlend * 0.78);
  ambientTop = lerp3(ambientTop, [0.30, 0.36, 0.45], ovBlend * 0.74);
  ambientBottom = lerp3(ambientBottom, [0.082, 0.102, 0.132], ovBlend * 0.70);

  // Storm darkening
  const stBlend = effectiveStorminess * (1.0 - nightFactor * 0.75);
  skyZenith = lerp3(skyZenith, [0.016, 0.032, 0.074], stBlend * 0.78);
  skyHorizon = lerp3(skyHorizon, [0.14, 0.21, 0.30], stBlend * 0.72);
  ambientTop = lerp3(ambientTop, [0.11, 0.18, 0.30], stBlend * 0.72);
  ambientBottom = lerp3(ambientBottom, [0.025, 0.038, 0.064], stBlend * 0.80);

  const baseIntensity =
    lerp(0.85, 3.65, dayFactor) * lerp(1.0, 1.24, goldenFactor) * lerp(1.0, 1.28, duskFactor);
  const sunIntensity =
    baseIntensity *
    lerp(1.0, 0.48, effectiveOvercast) *
    lerp(1.0, 0.78, effectiveStorminess);

  const exposure =
    lerp(0.92, 0.84, highNoon) *
    lerp(1.0, 1.03, goldenFactor) *
    lerp(1.0, 1.08, duskFactor) *
    lerp(1.0, 1.12, nightFactor) *
    lerp(1.0, 1.04, effectiveOvercast) *
    lerp(1.0, 1.04, effectiveStorminess);

  // Layer vertical thickness adapts smoothly to cloud character (flat stratus vs tall cumulus/storm)
  const layerThicknessKm =
    lerp(2.0, 3.25, cType) * lerp(0.92, 1.12, effectiveStorminess) * lerp(0.94, 1.08, cov);

  return {
    sunElevationDeg,
    sunAzimuthDeg,
    sunColor,
    sunIntensity,
    skyZenith,
    skyHorizon,
    groundColor,
    ambientTop,
    ambientBottom,
    turbidity: lerp(prof.turbidity, 1.95, effectiveOvercast * 0.45),
    overcast: effectiveOvercast,
    exposure,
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
  private cooldown = 2.4;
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
      this.flashIntensity = 0.85 + this.nextRand() * 0.55;
      this.secondaryDelay = this.nextRand() > 0.35 ? 0.09 + this.nextRand() * 0.12 : -1.0;
      this.cooldown = 3.2 + this.nextRand() * 5.8;
    }

    return { intensity: this.flashIntensity, dir: [this.dirX, this.dirY, this.dirZ] };
  }
}
