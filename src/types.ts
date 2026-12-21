import type { AltitudePresetId, TimePresetId, WeatherRegime } from './sky/SkyRecipe';

export type WeatherPresetId = 'midday' | 'golden' | 'overcast' | 'storm';
export type { AltitudePresetId, TimePresetId, WeatherRegime };
export type QualityPreset = 'low' | 'medium' | 'high' | 'ultra';
export type CameraMode = 'orbit' | 'fly';
export type ViewMode = 'single' | 'skyscape';
export type ResolutionScale = 0.75 | 1.0;

export function normalizeQualityPreset(raw: string | undefined | null): QualityPreset {
  const v = (raw ?? '').trim().toLowerCase();
  if (v === 'low' || v === 'fast') return 'low';
  if (v === 'medium' || v === 'med' || v === 'balanced') return 'medium';
  if (v === 'ultra') return 'ultra';
  return 'high';
}

export interface ShaderProfile {
  erosionStrength: number;
  detailFreq: number;
  wispyShear: number;
  density: number;
  defaultPreset?: WeatherPresetId;
  cameraDistance?: number;
  cameraElevation?: number; // degrees
  cameraAzimuth?: number;   // degrees
}

export interface VolumeEntry {
  id: string;
  name: string;
  category?: string;
  description?: string;
  url: string;
  dims?: [number, number, number];
  resolution?: [number, number, number];
  boxScale?: [number, number, number];
  bounds?: [number, number, number];
  format: 'uint8-gzip' | 'uint8-raw';
  defaultDensity?: number;
  shaderProfile?: ShaderProfile;
  vdbUrl?: string | null;
}

export interface VolumeManifest {
  version: number;
  volumes: VolumeEntry[];
}

export interface WeatherLook {
  id: WeatherPresetId;
  label: string;
  sunElevation: number;
  sunAzimuth: number;
  density: number;
  detail: number;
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
}

export interface RenderParams {
  viewMode: ViewMode;
  seed: number;                // Deterministic Skyscape cloud topology seed
  preset: WeatherPresetId;
  weatherRegime: WeatherRegime;
  timeOfDay: number;           // 5.0..20.8 decimal hours (Skyscape solar ephemeris)
  manualSun: boolean;          // True when user manually moved sun azimuth/elevation in Skyscape
  sunDragMode: boolean;        // Touch/mouse drag moves the sun across the sky directly
  autoFly: boolean;            // Smooth hands-free cruise forward through the clouds (mobile & desktop)
  coverage: number;            // 0..1 continuous volumetric cloud coverage
  breaks: number;              // 0..1 volumetric 3D holes / openings through cloud deck
  cloudType: number;           // 0..1 stratus <-> stratocumulus <-> cumulus
  windSpeed: number;           // 0..2.5 wind advection multiplier
  timelapsePlaying: boolean;   // Continuous weather timelapse playback
  timelapseProgress: number;   // 0..1 continuous evolution: Clear -> Cumulus -> Broken Holes -> Overcast
  timelapseSpeed: number;      // 0.25..4.0 speed multiplier
  timelapseSyncSun: boolean;   // Sync sun / time of day with weather timelapse
  sunElevation: number;
  sunAzimuth: number;
  density: number;
  detail: number;
  detailFreq: number;
  wispyShear: number;
  quality: QualityPreset;
  autoAdapt: boolean;          // Dynamically adapts resolution/tier ONLY if GPU struggles (<42 fps); false when user locks choice
  resolutionScale: ResolutionScale;
  cameraMode: CameraMode;
  turntable: boolean;
}

export interface TimelapseSyncUpdate {
  progress: number;
  coverage: number;
  breaks: number;
  cloudType: number;
  timeOfDay?: number;
}

export interface EngineStats {
  fps: number;
  gpuMs: number | null;
  cpuMs: number;
  vramMB: number;
  effectiveQuality: QualityPreset;
  dynamicScale: number;
  resolution: [number, number, number];
  renderWidth: number;
  renderHeight: number;
  altitudeKm: number;
  loading: boolean;
  error: string | null;
}

export function getVolumeDims(entry: VolumeEntry): [number, number, number] {
  return entry.dims ?? entry.resolution ?? [192, 192, 192];
}

export function getVolumeBoxScale(entry: VolumeEntry): [number, number, number] {
  return entry.boxScale ?? entry.bounds ?? [2.25, 1.45, 1.65];
}

// Linear HDR atmospheric palettes calibrated for ACES Filmic tone mapping (Single volume mode)
export const WEATHER_PRESETS: Record<WeatherPresetId, WeatherLook> = {
  midday: {
    id: 'midday',
    label: 'Midday',
    sunElevation: 26,
    sunAzimuth: 172,
    density: 3.2,
    detail: 0.42,
    sunColor: [1.0, 0.95, 0.86],
    sunIntensity: 3.45,
    skyZenith: [0.014, 0.085, 0.44],
    skyHorizon: [0.34, 0.60, 0.90],
    groundColor: [0.12, 0.24, 0.42],
    ambientTop: [0.19, 0.39, 0.86],
    ambientBottom: [0.062, 0.092, 0.165],
    turbidity: 1.05,
    overcast: 0.0,
    exposure: 0.84,
  },
  golden: {
    id: 'golden',
    label: 'Golden',
    sunElevation: 11,
    sunAzimuth: 188,
    density: 3.0,
    detail: 0.44,
    sunColor: [1.0, 0.44, 0.13],
    sunIntensity: 4.35,
    skyZenith: [0.016, 0.032, 0.175],
    skyHorizon: [1.18, 0.36, 0.11],
    groundColor: [0.22, 0.12, 0.11],
    ambientTop: [0.14, 0.20, 0.48],
    ambientBottom: [0.14, 0.075, 0.068],
    turbidity: 1.65,
    overcast: 0.04,
    exposure: 0.86,
  },
  overcast: {
    id: 'overcast',
    label: 'Overcast',
    sunElevation: 32,
    sunAzimuth: 130,
    density: 2.7,
    detail: 0.38,
    sunColor: [0.92, 0.94, 0.98],
    sunIntensity: 1.55,
    skyZenith: [0.14, 0.20, 0.28],
    skyHorizon: [0.44, 0.50, 0.58],
    groundColor: [0.22, 0.26, 0.32],
    ambientTop: [0.32, 0.38, 0.46],
    ambientBottom: [0.10, 0.12, 0.155],
    turbidity: 1.25,
    overcast: 0.68,
    exposure: 0.86,
  },
  storm: {
    id: 'storm',
    label: 'Storm',
    sunElevation: 16,
    sunAzimuth: 138,
    density: 3.55,
    detail: 0.42,
    sunColor: [0.84, 0.90, 1.0],
    sunIntensity: 2.55,
    skyZenith: [0.012, 0.028, 0.072],
    skyHorizon: [0.12, 0.19, 0.28],
    groundColor: [0.055, 0.088, 0.138],
    ambientTop: [0.10, 0.17, 0.29],
    ambientBottom: [0.03, 0.045, 0.075],
    turbidity: 1.45,
    overcast: 0.50,
    exposure: 0.88,
  },
};
