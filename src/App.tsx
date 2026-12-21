import { StrictMode, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { CloudEngine, SunScreenState } from './scene/CloudEngine';
import {
  AltitudePresetId,
  CameraMode,
  EngineStats,
  QualityPreset,
  RenderParams,
  ResolutionScale,
  TimePresetId,
  ViewMode,
  VolumeEntry,
  VolumeManifest,
  WEATHER_PRESETS,
  WeatherPresetId,
  WeatherRegime,
  normalizeQualityPreset,
} from './types';
import {
  ALTITUDE_VIEW_PRESETS,
  WEATHER_REGIMES,
  formatAltitude,
  formatTimeOfDay,
} from './weather/WeatherSystem';
import {
  CloudFormMode,
  SkyRecipe,
  SkyTextureMode,
  TIME_PRESETS,
  TIME_PRESET_ORDER,
  computeSolarAngles,
  decodeRecipeFromSearch,
  encodeRecipeToSearchParams,
  normalizeSeed,
  randomSeed,
} from './sky/SkyRecipe';
import type { SkyTextureStatus } from './weather/SkyFluidLoader';
import {
  encodeRadianceHDR,
  exportDawnToDuskVideo,
  exportRecipeJSON,
  exportSkyHDRI,
  exportSkyPNG,
} from './export/SkyExporter';
import './styles.css';

const GITHUB_REPO_URL = 'https://github.com/Michalogene/cloud-atlas';
const PRESET_ORDER: WeatherPresetId[] = ['midday', 'golden', 'overcast', 'storm'];
const REGIME_ORDER: WeatherRegime[] = ['fair', 'broken', 'overcast', 'storm'];
const ALTITUDE_ORDER: AltitudePresetId[] = ['ground', 'below', 'inside', 'above'];
const QUALITY_OPTIONS: { id: QualityPreset; label: string }[] = [
  { id: 'low', label: 'Low' },
  { id: 'medium', label: 'Med' },
  { id: 'high', label: 'High' },
  { id: 'ultra', label: 'Ultra' },
];

interface ArchetypeGroup {
  key: string;
  label: string;
  prefix: string;
}

const SPECIMEN_ARCHETYPES: ArchetypeGroup[] = [
  { key: 'congestus', label: 'Cumulus', prefix: 'cumulus_congestus_' },
  { key: 'humilis', label: 'Fair Puff', prefix: 'cumulus_humilis_' },
  { key: 'stratocumulus', label: 'Strato', prefix: 'stratocumulus_field_' },
  { key: 'anvil', label: 'Supercell', prefix: 'cumulonimbus_anvil_' },
  { key: 'kh', label: 'Kelvin-Helmholtz', prefix: 'kelvin_helmholtz_' },
  { key: 'lenticularis', label: 'Lenticular', prefix: 'lenticularis_' },
];

// Embedded default specimen metadata so the preloaded hero cloud renders immediately
// without waiting for the manifest.json network round-trip!
const DEFAULT_BOOT_VOLUME: VolumeEntry = {
  id: 'cumulus_congestus_01',
  name: 'Cumulus Congestus I',
  category: 'Cumulus',
  url: './volumes/cumulus_congestus_01.bin.gz',
  dims: [240, 224, 176],
  resolution: [240, 224, 176],
  boxScale: [2.15, 1.85, 1.55],
  bounds: [2.15, 1.85, 1.55],
  format: 'uint8-gzip',
  defaultDensity: 3.15,
  shaderProfile: {
    erosionStrength: 0.42,
    detailFreq: 1.15,
    wispyShear: 0.0,
    density: 3.15,
    defaultPreset: 'midday',
    cameraDistance: 2.65,
    cameraElevation: -6,
    cameraAzimuth: 24,
  },
};

function detectIsMobile(): boolean {
  if (typeof window === 'undefined') return false;
  return (
    window.innerWidth < 768 ||
    (typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches)
  );
}

function buildInitialState(): {
  params: RenderParams;
  initialRecipe: SkyRecipe;
  hasUrlParams: boolean;
  initialVolumeId: string | null;
  skyTextureMode: SkyTextureMode;
  cloudForm: CloudFormMode;
  isMobile: boolean;
} {
  const isMobile = detectIsMobile();
  const search = typeof window !== 'undefined' ? window.location.search || window.location.hash : '';
  const { recipe, hasUrlParams, initialMode, initialVolumeId, skyTextureMode, cloudForm } = decodeRecipeFromSearch(search);

  const params: RenderParams = {
    viewMode: initialMode,
    seed: recipe.seed,
    preset: 'midday',
    weatherRegime: recipe.regime,
    timeOfDay: recipe.timeOfDay,
    manualSun: recipe.manualSun,
    sunDragMode: false,
    autoFly: false,
    coverage: recipe.coverage,
    breaks: recipe.breaks,
    cloudType: recipe.cloudType,
    windSpeed: recipe.windSpeed,
    timelapsePlaying: false,
    timelapseProgress: 0.32,
    timelapseSpeed: 1,
    timelapseSyncSun: true,
    sunElevation: recipe.sunElevation,
    sunAzimuth: recipe.sunAzimuth,
    density: recipe.density,
    detail: recipe.detail,
    detailFreq: 1.0,
    wispyShear: 0.0,
    quality: isMobile ? 'medium' : 'high',
    autoAdapt: true,
    resolutionScale: 1.0,
    cameraMode: 'orbit',
    turntable: !hasUrlParams && initialMode === 'single',
  };

  return { params, initialRecipe: recipe, hasUrlParams, initialVolumeId, skyTextureMode, cloudForm, isMobile };
}

function formatResolution(res: [number, number, number]): string {
  const [x, y, z] = res;
  if (x === y && y === z) return `${x}³`;
  return `${x}×${y}×${z}`;
}

function formatCloudTypeLabel(t: number): string {
  if (t < 0.30) return 'Stratus';
  if (t < 0.70) return 'Stratocumulus';
  return 'Cumulus';
}

function findMatchingTimePreset(timeOfDay: number, manualSun: boolean): TimePresetId | null {
  if (manualSun) return null;
  for (const id of TIME_PRESET_ORDER) {
    if (Math.abs(TIME_PRESETS[id].timeOfDay - timeOfDay) < 0.38) {
      return id;
    }
  }
  return null;
}

function uint8ToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

/* Crisp 1.5px monochrome hairline icons */
const IconShuffle = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M16 3h5v5" />
    <path d="M4 20 21 3" />
    <path d="M21 16v5h-5" />
    <path d="m15 15 6 6" />
    <path d="m4 4 5 5" />
  </svg>
);

const IconFly = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M22 2 11 13" />
    <path d="m22 2-7 20-4-9-9-4Z" />
  </svg>
);

const IconPlay = () => (
  <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <path d="M6 4.5v15l13-7.5-13-7.5Z" />
  </svg>
);

const IconStop = () => (
  <svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <rect x="5" y="5" width="14" height="14" rx="2.5" />
  </svg>
);

const IconDownload = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="7 10 12 15 17 10" />
    <line x1="12" y1="15" x2="12" y2="3" />
  </svg>
);

const IconSliders = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <line x1="4" y1="6" x2="20" y2="6" />
    <line x1="4" y1="12" x2="20" y2="12" />
    <line x1="4" y1="18" x2="20" y2="18" />
    <circle cx="9" cy="6" r="2" fill="currentColor" />
    <circle cx="15" cy="12" r="2" fill="currentColor" />
    <circle cx="11" cy="18" r="2" fill="currentColor" />
  </svg>
);

const IconLink = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" />
    <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />
  </svg>
);

const IconSpin = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M21 12a9 9 0 1 1-3-6.7" />
    <polyline points="21 3 21 9 15 9" />
  </svg>
);

const IconClose = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
    <path d="M18 6 6 18M6 6l12 12" />
  </svg>
);

const IconGitHub = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <path d="M12 1.5C6.2 1.5 1.5 6.2 1.5 12c0 4.64 3.01 8.58 7.18 9.97.52.1.72-.23.72-.5 0-.25-.01-1.08-.01-1.96-2.92.63-3.54-1.24-3.54-1.24-.48-1.21-1.16-1.53-1.16-1.53-.95-.65.07-.64.07-.64 1.05.07 1.61 1.08 1.61 1.08.94 1.6 2.46 1.14 3.06.87.09-.68.37-1.14.67-1.4-2.33-.26-4.78-1.17-4.78-5.19 0-1.15.41-2.08 1.08-2.82-.11-.27-.47-1.33.1-2.78 0 0 .88-.28 2.89 1.08a10.04 10.04 0 0 1 5.26 0c2-1.36 2.88-1.08 2.88-1.08.58 1.45.22 2.51.11 2.78.67.74 1.08 1.67 1.08 2.82 0 4.03-2.46 4.92-4.8 5.18.38.33.72.97.72 1.96 0 1.41-.01 2.55-.01 2.9 0 .28.19.61.73.5A10.5 10.5 0 0 0 22.5 12c0-5.8-4.7-10.5-10.5-10.5Z" />
  </svg>
);

interface SkyFactoryBridge {
  applyRecipe: (recipe: SkyRecipe) => void;
  setSingleMode: (volumeId?: string, preset?: WeatherPresetId) => void;
  waitForReady: () => Promise<boolean>;
  setQuality: (q: QualityPreset | 'fast' | 'med') => void;
  setHudVisible: (visible: boolean) => void;
  setSkyTextureSource: (mode: SkyTextureMode) => Promise<SkyTextureStatus>;
  getSkyTextureStatus: () => SkyTextureStatus;
  setCloudForm: (mode: CloudFormMode) => CloudFormMode;
  renderConverged: (frames?: number) => void;
  renderHDRBase64: (width?: number, height?: number, samples?: number) => {
    base64: string;
    bytes: number;
    peakLuminance: number;
  };
  getStats: () => EngineStats;
}

function App() {
  const bootRef = useRef<ReturnType<typeof buildInitialState> | null>(null);
  if (!bootRef.current) {
    bootRef.current = buildInitialState();
  }
  const boot = bootRef.current;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<CloudEngine | null>(null);
  const sunReticleRef = useRef<HTMLDivElement | null>(null);
  const sweepRafRef = useRef<number>(0);
  const manifestFetchedRef = useRef(false);

  const [isMobile, setIsMobile] = useState(boot.isMobile);
  const [volumes, setVolumes] = useState<VolumeEntry[]>(() =>
    boot.params.viewMode === 'single' && !boot.initialVolumeId ? [DEFAULT_BOOT_VOLUME] : []
  );
  const [activeVolumeId, setActiveVolumeId] = useState<string>(
    boot.initialVolumeId ?? (boot.params.viewMode === 'single' ? DEFAULT_BOOT_VOLUME.id : '')
  );
  const [params, setParams] = useState<RenderParams>(boot.params);
  const [seedInput, setSeedInput] = useState<string>(String(boot.params.seed));
  const [activeAltitude, setActiveAltitude] = useState<AltitudePresetId>(() => {
    const a = boot.initialRecipe.altitudeKm;
    if (a <= 0.04) return 'ground';
    if (a < 1.8) return 'below';
    if (a < 4.2) return 'inside';
    return 'above';
  });
  const [panelOpen, setPanelOpen] = useState<boolean>(false);
  const [exportOpen, setExportOpen] = useState<boolean>(false);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [cloudForm, setCloudFormState] = useState<CloudFormMode>(boot.cloudForm);
  const [sweeping, setSweeping] = useState<boolean>(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [showSunHint, setShowSunHint] = useState<boolean>(!boot.hasUrlParams);
  const [sunUi, setSunUi] = useState<SunScreenState>({
    x: -999,
    y: -999,
    visible: false,
    dragging: false,
    hovering: false,
  });
  const [stats, setStats] = useState<EngineStats>({
    fps: 60,
    gpuMs: null,
    cpuMs: 0.2,
    vramMB: 0,
    effectiveQuality: boot.params.quality,
    dynamicScale: 1.0,
    resolution: [240, 224, 176],
    renderWidth: 0,
    renderHeight: 0,
    altitudeKm: boot.initialRecipe.altitudeKm,
    loading: boot.params.viewMode === 'single',
    error: null,
  });

  const activeVolume = volumes.find((v) => v.id === activeVolumeId) ?? null;
  const activeTimePreset = findMatchingTimePreset(params.timeOfDay, params.manualSun);

  const activeArchetype = useMemo(() => {
    if (!activeVolumeId) return SPECIMEN_ARCHETYPES[0];
    return (
      SPECIMEN_ARCHETYPES.find((g) => activeVolumeId.startsWith(g.prefix)) ?? SPECIMEN_ARCHETYPES[0]
    );
  }, [activeVolumeId]);

  const activeArchetypeVariants = useMemo(
    () => volumes.filter((v) => v.id.startsWith(activeArchetype.prefix)),
    [volumes, activeArchetype]
  );

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 2400);
  }, []);

  const stopSweep = useCallback(() => {
    if (sweepRafRef.current) {
      cancelAnimationFrame(sweepRafRef.current);
      sweepRafRef.current = 0;
    }
    setSweeping(false);
  }, []);

  const playSignatureSweep = useCallback(
    (durationMs = 2800, startHour = 6.2, endHour = 17.55) => {
      stopSweep();
      setSweeping(true);
      const t0 = performance.now();
      const tickSweep = (now: number) => {
        const u = Math.min(1, (now - t0) / durationMs);
        const eased = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
        const nextHour = startHour + (endHour - startHour) * eased;
        const solar = computeSolarAngles(nextHour);
        setParams((prev) => ({
          ...prev,
          viewMode: 'skyscape',
          manualSun: false,
          timelapsePlaying: false,
          timeOfDay: nextHour,
          sunElevation: solar.sunElevation,
          sunAzimuth: solar.sunAzimuth,
        }));
        if (u < 1) {
          sweepRafRef.current = requestAnimationFrame(tickSweep);
        } else {
          sweepRafRef.current = 0;
          setSweeping(false);
        }
      };
      sweepRafRef.current = requestAnimationFrame(tickSweep);
    },
    [stopSweep]
  );

  useEffect(() => {
    const onResize = () => {
      const mobile = detectIsMobile();
      setIsMobile(mobile);
      if (mobile) setPanelOpen(false);
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // Auto-fade the whisper "Drag the sun" hint after the intro reveal finishes
  useEffect(() => {
    if (!showSunHint) return;
    const t = window.setTimeout(() => setShowSunHint(false), 7500);
    return () => window.clearTimeout(t);
  }, [showSunHint]);

  // Boot Three.js CloudEngine once
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let engine: CloudEngine;
    try {
      engine = new CloudEngine(
        canvas,
        boot.params,
        setStats,
        (update) => {
          setParams((prev) => {
            if (!prev.timelapsePlaying) return prev;
            const nextTime = update.timeOfDay !== undefined ? update.timeOfDay : prev.timeOfDay;
            const solar = computeSolarAngles(nextTime);
            return {
              ...prev,
              timelapseProgress: update.progress,
              coverage: update.coverage,
              breaks: update.breaks,
              cloudType: update.cloudType,
              timeOfDay: nextTime,
              sunElevation: prev.manualSun ? prev.sunElevation : solar.sunElevation,
              sunAzimuth: prev.manualSun ? prev.sunAzimuth : solar.sunAzimuth,
            };
          });
        },
        (sunElevation, sunAzimuth) => {
          stopSweep();
          setShowSunHint(false);
          setParams((prev) => ({
            ...prev,
            manualSun: true,
            sunElevation,
            sunAzimuth,
          }));
        },
        (sunState) => {
          // Imperative DOM transform for 144Hz zero-re-render sun reticle tracking!
          const el = sunReticleRef.current;
          if (el) {
            el.style.transform = `translate3d(${sunState.x}px, ${sunState.y}px, 0)`;
          }
          setSunUi((prev) => {
            if (
              prev.visible === sunState.visible &&
              prev.dragging === sunState.dragging &&
              prev.hovering === sunState.hovering
            ) {
              return prev;
            }
            return sunState;
          });
        },
        boot.skyTextureMode,
        boot.cloudForm
      );

      if (boot.params.viewMode === 'skyscape') {
        engine.setCameraPose(
          [0, boot.initialRecipe.altitudeKm, 0],
          (boot.initialRecipe.yawDeg * Math.PI) / 180,
          (boot.initialRecipe.pitchDeg * Math.PI) / 180,
          boot.initialRecipe.fov
        );
      }

      engineRef.current = engine;
      const win = window as unknown as {
        __cloudEngine?: CloudEngine;
        __skyFactory?: SkyFactoryBridge;
      };
      win.__cloudEngine = engine;
      win.__skyFactory = {
        applyRecipe: (recipe: SkyRecipe) => {
          stopSweep();
          setShowSunHint(false);
          engine.applySkyRecipe(recipe);
          setActiveAltitude(
            recipe.altitudeKm <= 0.04
              ? 'ground'
              : recipe.altitudeKm < 1.8
                ? 'below'
                : recipe.altitudeKm < 4.2
                  ? 'inside'
                  : 'above'
          );
          setSeedInput(String(recipe.seed));
          setParams((prev) => ({
            ...prev,
            viewMode: 'skyscape',
            seed: recipe.seed,
            weatherRegime: recipe.regime,
            timeOfDay: recipe.timeOfDay,
            sunElevation: recipe.sunElevation,
            sunAzimuth: recipe.sunAzimuth,
            manualSun: recipe.manualSun,
            coverage: recipe.coverage,
            breaks: recipe.breaks,
            cloudType: recipe.cloudType,
            density: recipe.density,
            detail: recipe.detail,
            windSpeed: recipe.windSpeed,
            timelapsePlaying: false,
          }));
        },
        setQuality: (q: QualityPreset | 'fast' | 'med') => {
          const normalized = normalizeQualityPreset(q);
          setParams((prev) => ({ ...prev, quality: normalized, autoAdapt: false }));
        },
        setSingleMode: (volumeId?: string, preset?: WeatherPresetId) => {
          stopSweep();
          setShowSunHint(false);
          if (volumeId) setActiveVolumeId(volumeId);
          setParams((prev) => {
            const nextPreset = preset ?? prev.preset;
            const look = WEATHER_PRESETS[nextPreset];
            return {
              ...prev,
              viewMode: 'single',
              turntable: false,
              preset: nextPreset,
              sunElevation: preset ? look.sunElevation : prev.sunElevation,
              sunAzimuth: preset ? look.sunAzimuth : prev.sunAzimuth,
            };
          });
        },
        waitForReady: () => engine.waitForHeroClouds(),
        setHudVisible: (visible: boolean) => {
          setHudVisible(visible);
        },
        setSkyTextureSource: (mode: SkyTextureMode) => engine.setSkyTextureMode(mode),
        getSkyTextureStatus: () => engine.getSkyTextureStatus(),
        setCloudForm: (mode: CloudFormMode) => {
          const next = engine.setCloudForm(mode);
          setCloudFormState(next);
          return next;
        },
        renderConverged: (frames = 14) => {
          engine.renderConvergedFrames(frames);
        },
        renderHDRBase64: (width = 2048, height = 1024, samples = 4) => {
          const rgba = engine.captureEquirectangularHDR(width, height, samples);
          let peakLuminance = 0;
          for (let i = 0; i < rgba.length; i += 4) {
            const lum = 0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
            if (lum > peakLuminance) peakLuminance = lum;
          }
          const hdr = encodeRadianceHDR(rgba, width, height);
          return {
            base64: uint8ToBase64(hdr),
            bytes: hdr.byteLength,
            peakLuminance,
          };
        },
        getStats: () => engine.getStatsSnapshot(),
      };
    } catch (err) {
      setStats((prev) => ({
        ...prev,
        loading: false,
        error: err instanceof Error ? err.message : 'WebGL2 initialization failed',
      }));
      return;
    }

    // Smooth 2.8s Dawn -> Golden Hour signature sweep ending with the sun framed right next to a cumulus edge!
    let introTimer = 0;
    if (!boot.hasUrlParams && boot.params.viewMode === 'skyscape') {
      introTimer = window.setTimeout(() => {
        playSignatureSweep(2800, 6.25, 17.55);
      }, 220);
    }

    return () => {
      window.clearTimeout(introTimer);
      stopSweep();
      engine.dispose();
      engineRef.current = null;
      const win = window as unknown as {
        __cloudEngine?: CloudEngine;
        __skyFactory?: SkyFactoryBridge;
      };
      delete win.__cloudEngine;
      delete win.__skyFactory;
    };
  }, [boot, playSignatureSweep, stopSweep]);

  // Lazy-load fluid-simulated Specimen manifest only when Cloud mode is opened
  useEffect(() => {
    if (params.viewMode !== 'single' || manifestFetchedRef.current) return;
    manifestFetchedRef.current = true;
    fetch('./volumes/manifest.json')
      .then((res) => {
        if (!res.ok) throw new Error(`Manifest load failed (${res.status})`);
        return res.json() as Promise<VolumeManifest>;
      })
      .then((manifest) => {
        if (!manifest.volumes?.length) return;
        setVolumes(manifest.volumes);
        setActiveVolumeId((prev) => {
          if (prev && manifest.volumes.some((v) => v.id === prev)) return prev;
          return manifest.volumes[0].id;
        });
      })
      .catch((err) => {
        setStats((prev) => ({
          ...prev,
          loading: false,
          error: err instanceof Error ? err.message : 'Failed to read manifest.json',
        }));
      });
  }, [params.viewMode]);

  // Load selected Specimen volume & apply its calibrated shaderProfile
  useEffect(() => {
    if (params.viewMode !== 'single' || !activeVolume || !engineRef.current) return;
    const prof = activeVolume.shaderProfile;
    setParams((prev) => {
      const nextPreset = prof?.defaultPreset ?? prev.preset;
      const presetLook = WEATHER_PRESETS[nextPreset];
      return {
        ...prev,
        preset: nextPreset,
        sunElevation: prof?.defaultPreset ? presetLook.sunElevation : prev.sunElevation,
        sunAzimuth: prof?.defaultPreset ? presetLook.sunAzimuth : prev.sunAzimuth,
        density: prof?.density ?? activeVolume.defaultDensity ?? prev.density,
        detail: prof?.erosionStrength ?? presetLook.detail,
        detailFreq: prof?.detailFreq ?? 1.0,
        wispyShear: prof?.wispyShear ?? 0.0,
      };
    });
    void engineRef.current.loadVolume(activeVolume);
  }, [activeVolume, params.viewMode]);

  useEffect(() => {
    engineRef.current?.updateParams(params);
  }, [params]);

  const buildCurrentRecipe = useCallback((): SkyRecipe => {
    const pose = engineRef.current?.getCameraPose() ?? {
      altitudeKm: boot.initialRecipe.altitudeKm,
      yawDeg: boot.initialRecipe.yawDeg,
      pitchDeg: boot.initialRecipe.pitchDeg,
      fov: boot.initialRecipe.fov,
    };
    return {
      seed: params.seed,
      timeOfDay: params.timeOfDay,
      sunElevation: params.sunElevation,
      sunAzimuth: params.sunAzimuth,
      manualSun: params.manualSun,
      regime: params.weatherRegime,
      coverage: params.coverage,
      breaks: params.breaks,
      cloudType: params.cloudType,
      density: params.density,
      detail: params.detail,
      windSpeed: params.windSpeed,
      altitudeKm: pose.altitudeKm,
      yawDeg: pose.yawDeg,
      pitchDeg: pose.pitchDeg,
      fov: pose.fov,
    };
  }, [boot.initialRecipe, params]);

  // Keep shareable URL cleanly updated in BOTH Sky and Cloud Specimen modes
  useEffect(() => {
    if (sweeping) return;
    const timer = window.setTimeout(() => {
      if (params.viewMode === 'skyscape') {
        const sp = encodeRecipeToSearchParams(buildCurrentRecipe());
        window.history.replaceState(null, '', `${window.location.pathname}?${sp.toString()}`);
      } else if (activeVolumeId) {
        const sp = new URLSearchParams();
        sp.set('mode', 'cloud');
        sp.set('vol', activeVolumeId);
        sp.set('sunEl', params.sunElevation.toFixed(1));
        sp.set('sunAz', String(Math.round(params.sunAzimuth)));
        window.history.replaceState(null, '', `${window.location.pathname}?${sp.toString()}`);
      }
    }, 260);
    return () => window.clearTimeout(timer);
  }, [activeVolumeId, buildCurrentRecipe, params.sunAzimuth, params.sunElevation, params.viewMode, sweeping]);

  const jumpAltitude = (presetId: AltitudePresetId) => {
    setActiveAltitude(presetId);
    engineRef.current?.setAltitudePreset(presetId);
  };

  const applyNewSeed = (nextSeed: number) => {
    const s = normalizeSeed(nextSeed);
    setSeedInput(String(s));
    setParams((prev) => ({ ...prev, viewMode: 'skyscape', seed: s }));
  };

  const handleRandomSeed = () => {
    stopSweep();
    const s = randomSeed();
    applyNewSeed(s);
    showToast(`Seed #${s}`);
  };

  const applyTimePreset = (id: TimePresetId) => {
    stopSweep();
    const p = TIME_PRESETS[id];
    setParams((prev) => ({
      ...prev,
      viewMode: 'skyscape',
      timelapsePlaying: false,
      manualSun: false,
      timeOfDay: p.timeOfDay,
      sunElevation: p.sunElevation,
      sunAzimuth: p.sunAzimuth,
    }));
  };

  const handleScrubTime = (hour: number) => {
    stopSweep();
    const solar = computeSolarAngles(hour);
    setParams((prev) => ({
      ...prev,
      viewMode: 'skyscape',
      timelapsePlaying: false,
      manualSun: false,
      timeOfDay: hour,
      sunElevation: solar.sunElevation,
      sunAzimuth: solar.sunAzimuth,
    }));
  };

  const selectSpecimenArchetype = (group: ArchetypeGroup) => {
    const matching = volumes.filter((v) => v.id.startsWith(group.prefix));
    if (!matching.length) return;
    const curIdx = matching.findIndex((v) => v.id === activeVolumeId);
    const next = curIdx >= 0 ? matching[(curIdx + 1) % matching.length] : matching[0];
    setActiveVolumeId(next.id);
  };

  const handleCopyShareUrl = async () => {
    let query = '';
    let label = '';
    if (params.viewMode === 'skyscape') {
      const recipe = buildCurrentRecipe();
      query = encodeRecipeToSearchParams(recipe).toString();
      label = `Link copied · #${recipe.seed}`;
    } else {
      const sp = new URLSearchParams();
      sp.set('mode', 'cloud');
      if (activeVolumeId) sp.set('vol', activeVolumeId);
      sp.set('sunEl', params.sunElevation.toFixed(1));
      sp.set('sunAz', String(Math.round(params.sunAzimuth)));
      query = sp.toString();
      label = `Link copied · ${activeVolume?.name ?? 'Specimen'}`;
    }
    const shareUrl = `${window.location.origin}${window.location.pathname}?${query}`;
    window.history.replaceState(null, '', `?${query}`);
    setExportOpen(false);
    try {
      await navigator.clipboard.writeText(shareUrl);
      showToast(label);
    } catch {
      showToast('URL updated');
    }
  };

  const handleExportPNG = async () => {
    if (!engineRef.current || exportStatus) return;
    setExportOpen(false);
    setExportStatus('PNG');
    try {
      const file = await exportSkyPNG(engineRef.current, params.seed);
      showToast(`Saved ${file}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'PNG export failed');
    } finally {
      setExportStatus(null);
    }
  };

  const handleExportHDRI = async (width: number, height: number) => {
    if (!engineRef.current || exportStatus) return;
    setExportOpen(false);
    setExportStatus(width === 4096 ? 'HDRI 4K' : 'HDRI 2K');
    try {
      const res = await exportSkyHDRI(engineRef.current, params.seed, width, height);
      const mb = (res.bytes / (1024 * 1024)).toFixed(1);
      showToast(`Saved .hdr (${mb} MB)`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'HDRI export failed');
    } finally {
      setExportStatus(null);
    }
  };

  const handleExportVideo = async () => {
    if (!engineRef.current || exportStatus) return;
    setExportOpen(false);
    stopSweep();
    const prevTime = params.timeOfDay;
    const prevManual = params.manualSun;
    setExportStatus('REC 0%');
    try {
      const file = await exportDawnToDuskVideo(
        engineRef.current,
        params.seed,
        (hour) => {
          const solar = computeSolarAngles(hour);
          setParams((p) => ({
            ...p,
            viewMode: 'skyscape',
            manualSun: false,
            timeOfDay: hour,
            sunElevation: solar.sunElevation,
            sunAzimuth: solar.sunAzimuth,
          }));
        },
        (pct) => setExportStatus(`REC ${pct}%`),
        4000
      );
      showToast(`Saved ${file}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Video export failed');
    } finally {
      setExportStatus(null);
      setParams((p) => ({ ...p, timeOfDay: prevTime, manualSun: prevManual }));
    }
  };

  const handleExportJSON = () => {
    setExportOpen(false);
    const file = exportRecipeJSON(buildCurrentRecipe());
    showToast(`Saved ${file}`);
  };

  // Silent power-user shortcuts: H cinema HUD toggle, R random seed, T spin, S mode, 1-4 altitude
  const shortcutHandlerRef = useRef<(e: KeyboardEvent) => void>(() => {});
  shortcutHandlerRef.current = (e: KeyboardEvent) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === 'h') {
      e.preventDefault();
      setHudVisible((v) => !v);
    } else if (key === 'r' && params.viewMode === 'skyscape') {
      e.preventDefault();
      handleRandomSeed();
    } else if (key === 't') {
      e.preventDefault();
      setParams((p) => ({
        ...p,
        cameraMode: p.turntable ? p.cameraMode : 'orbit',
        turntable: !p.turntable,
      }));
    } else if (key === 's' && params.cameraMode !== 'fly') {
      e.preventDefault();
      setViewMode(params.viewMode === 'single' ? 'skyscape' : 'single');
    } else if (params.viewMode === 'skyscape') {
      if (key === '1') {
        e.preventDefault();
        jumpAltitude('ground');
      } else if (key === '2') {
        e.preventDefault();
        jumpAltitude('below');
      } else if (key === '3') {
        e.preventDefault();
        jumpAltitude('inside');
      } else if (key === '4') {
        e.preventDefault();
        jumpAltitude('above');
      }
    }
  };
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => shortcutHandlerRef.current(e);
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const setViewMode = (viewMode: ViewMode) => {
    stopSweep();
    setExportOpen(false);
    setParams((prev) => ({
      ...prev,
      viewMode,
      sunDragMode: false,
      autoFly: viewMode === 'single' ? false : prev.autoFly,
      timelapsePlaying: viewMode === 'single' ? false : prev.timelapsePlaying,
      density:
        viewMode === 'skyscape'
          ? prev.weatherRegime === 'storm'
            ? 3.15
            : 2.85
          : activeVolume?.shaderProfile?.density ?? WEATHER_PRESETS[prev.preset].density,
      detail:
        viewMode === 'skyscape'
          ? 0.64
          : activeVolume?.shaderProfile?.erosionStrength ?? WEATHER_PRESETS[prev.preset].detail,
    }));
  };

  const applyWeatherRegime = (regime: WeatherRegime) => {
    stopSweep();
    const prof = WEATHER_REGIMES[regime];
    setParams((prev) => ({
      ...prev,
      weatherRegime: regime,
      timelapsePlaying: false,
      coverage: prof.defaultCoverage,
      breaks: prof.defaultBreaks,
      cloudType: prof.defaultCloudType,
      windSpeed: prof.defaultWindSpeed,
      density: regime === 'storm' ? 3.2 : 2.85,
      detail: 0.64,
    }));
  };

  const applyWeatherPreset = (presetId: WeatherPresetId) => {
    const look = WEATHER_PRESETS[presetId];
    const prof = params.viewMode === 'single' ? activeVolume?.shaderProfile : undefined;
    setParams((prev) => ({
      ...prev,
      preset: presetId,
      sunElevation: look.sunElevation,
      sunAzimuth: look.sunAzimuth,
      density: prof?.density ?? look.density,
      detail: prof?.erosionStrength ?? look.detail,
    }));
  };

  const setCameraMode = (cameraMode: CameraMode) =>
    setParams((prev) => ({
      ...prev,
      cameraMode,
      turntable: cameraMode === 'fly' ? false : prev.turntable,
    }));

  const setQuality = (quality: QualityPreset) =>
    setParams((prev) => ({ ...prev, quality, autoAdapt: false }));

  const toggleAutoAdapt = () =>
    setParams((prev) => ({ ...prev, autoAdapt: !prev.autoAdapt }));

  const setResolutionScale = (resolutionScale: ResolutionScale) =>
    setParams((prev) => ({ ...prev, resolutionScale, autoAdapt: false }));

  return (
    <div className="atlas-root">
      <canvas
        ref={canvasRef}
        className={`atlas-canvas ${sunUi.dragging ? 'is-grabbing' : ''}`}
        onPointerDown={() => {
          if (sweeping) stopSweep();
          if (params.viewMode === 'single' && params.turntable) {
            setParams((p) => ({ ...p, turntable: false }));
          }
          if (exportOpen) setExportOpen(false);
        }}
      />

      {/* Direct tactile Sun Grab Reticle (tracks 3D sun 1:1 on screen in BOTH Sky & Cloud modes!) */}
      <div
        ref={sunReticleRef}
        className={`sun-reticle ${
          hudVisible && sunUi.visible ? 'is-visible' : ''
        } ${sunUi.hovering ? 'is-hover' : ''} ${sunUi.dragging ? 'is-dragging' : ''} ${
          showSunHint && !sweeping && sunUi.visible ? 'is-hint' : ''
        }`}
        aria-hidden="true"
      >
        <div className="sun-ring" />
        {(sunUi.dragging || (showSunHint && !sweeping)) && (
          <span className="sun-label mono">
            {sunUi.dragging ? `${Math.round(params.sunElevation)}°` : 'Drag sun'}
          </span>
        )}
      </div>

      {/* Subtle Toast */}
      {toast && (
        <div className="toast-pill glass mono" role="status" aria-live="polite">
          {toast}
        </div>
      )}

      {/* Top Navigation: Whisper-minimal Wordmark + Sky/Cloud Mode Switch + Export & Controls Icons */}
      <header className={`top-chrome ${hudVisible ? '' : 'is-hidden'}`}>
        <div className="top-left">
          <span className="wordmark">Cloud Atlas</span>
          <div className="mode-pill glass" role="tablist" aria-label="View mode">
            <button
              type="button"
              role="tab"
              aria-selected={params.viewMode === 'single'}
              className={`mode-btn ${params.viewMode === 'single' ? 'is-active' : ''}`}
              onClick={() => setViewMode('single')}
            >
              Cloud
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={params.viewMode === 'skyscape'}
              className={`mode-btn ${params.viewMode === 'skyscape' ? 'is-active' : ''}`}
              onClick={() => setViewMode('skyscape')}
            >
              Sky
            </button>
          </div>
          {params.viewMode === 'skyscape' && (
            <div className="mode-pill glass" role="tablist" aria-label="Cloud form">
              <button
                type="button"
                role="tab"
                aria-selected={cloudForm === 'current'}
                className={`mode-btn ${cloudForm === 'current' ? 'is-active' : ''}`}
                onClick={() => {
                  const next = engineRef.current?.setCloudForm('current') ?? 'current';
                  setCloudFormState(next);
                }}
              >
                Current
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={cloudForm === 'billowy'}
                className={`mode-btn ${cloudForm === 'billowy' ? 'is-active' : ''}`}
                onClick={() => {
                  const next = engineRef.current?.setCloudForm('billowy') ?? 'billowy';
                  setCloudFormState(next);
                }}
              >
                Billowy
              </button>
            </div>
          )}
        </div>

        <div className="top-right">
          {exportStatus && (
            <span className="status-pill glass mono">{exportStatus}</span>
          )}

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="github-pill glass"
            title="Open Source on GitHub — MIT License · 100% local in WebGL2"
            aria-label="View Cloud Atlas on GitHub (Open Source, MIT License)"
          >
            <IconGitHub />
            <span className="github-label">Open Source</span>
            <span className="github-meta mono">MIT</span>
          </a>

          <div className="export-anchor">
            <button
              type="button"
              className={`circle-btn glass ${exportOpen ? 'is-active' : ''}`}
              onClick={() => {
                setExportOpen((o) => !o);
                setPanelOpen(false);
              }}
              aria-label="Export sky"
              title="Export PNG, Video, HDRI .hdr or Share"
            >
              <IconDownload />
            </button>

            {exportOpen && (
              <div className="export-menu glass" role="menu">
                <button type="button" className="menu-item" onClick={() => void handleExportPNG()}>
                  <span>Image</span>
                  <span className="mono muted">PNG</span>
                </button>
                {params.viewMode === 'skyscape' && (
                  <>
                    <button
                      type="button"
                      className="menu-item"
                      onClick={() => void handleExportVideo()}
                    >
                      <span>4s Sweep</span>
                      <span className="mono muted">WebM</span>
                    </button>
                    <div className="menu-sep" />
                    <button
                      type="button"
                      className="menu-item is-accent"
                      onClick={() => void handleExportHDRI(2048, 1024)}
                    >
                      <span>360° HDRI</span>
                      <span className="mono muted">2K .hdr</span>
                    </button>
                    <button
                      type="button"
                      className="menu-item"
                      onClick={() => void handleExportHDRI(4096, 2048)}
                    >
                      <span>360° HDRI</span>
                      <span className="mono muted">4K .hdr</span>
                    </button>
                    <button type="button" className="menu-item" onClick={handleExportJSON}>
                      <span>Recipe</span>
                      <span className="mono muted">JSON</span>
                    </button>
                  </>
                )}
                <div className="menu-sep" />
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => void handleCopyShareUrl()}
                >
                  <span>Copy Link</span>
                  <IconLink />
                </button>
              </div>
            )}
          </div>

          <button
            type="button"
            className={`circle-btn glass ${panelOpen ? 'is-active' : ''}`}
            onClick={() => {
              setPanelOpen((o) => !o);
              setExportOpen(false);
            }}
            aria-label="Toggle controls"
            title="Controls"
          >
            {panelOpen ? <IconClose /> : <IconSliders />}
          </button>
        </div>
      </header>

      {/* Collapsible Precision Inspector Drawer (Closed by default -> 96% pure sky!) */}
      {panelOpen && (
        <aside className={`inspector glass ${hudVisible ? '' : 'is-hidden'}`}>
          <div className="inspector-body">
            {params.viewMode === 'skyscape' ? (
              <>
                <div className="section">
                  <div className="label-row">
                    <span className="field-label">Seed</span>
                    <button type="button" className="text-btn" onClick={handleRandomSeed}>
                      Shuffle
                    </button>
                  </div>
                  <form
                    className="seed-row"
                    onSubmit={(e) => {
                      e.preventDefault();
                      applyNewSeed(normalizeSeed(seedInput));
                    }}
                  >
                    <input
                      type="text"
                      className="glass-input mono"
                      value={seedInput}
                      onChange={(e) => setSeedInput(e.target.value)}
                      onBlur={() => applyNewSeed(normalizeSeed(seedInput))}
                      aria-label="Sky seed"
                    />
                    <button type="submit" className="seg-btn">
                      Set
                    </button>
                  </form>
                </div>

                <div className="section">
                  <div className="label-row">
                    <span className="field-label">Light</span>
                    <span className="mono muted-val">{formatTimeOfDay(params.timeOfDay)}</span>
                  </div>
                  <div className="seg-row cols-3">
                    {TIME_PRESET_ORDER.map((id) => (
                      <button
                        key={id}
                        type="button"
                        className={`seg-btn ${activeTimePreset === id ? 'is-active' : ''}`}
                        onClick={() => applyTimePreset(id)}
                      >
                        {TIME_PRESETS[id].shortLabel}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="section">
                  <span className="field-label">Formation</span>
                  <div className="seg-row cols-2">
                    {REGIME_ORDER.map((id) => (
                      <button
                        key={id}
                        type="button"
                        className={`seg-btn ${params.weatherRegime === id ? 'is-active' : ''}`}
                        onClick={() => applyWeatherRegime(id)}
                      >
                        {WEATHER_REGIMES[id].label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="section sliders">
                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Coverage</span>
                      <span className="mono">{Math.round(params.coverage * 100)}%</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.coverage}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, coverage: Number(e.target.value) }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Breaks</span>
                      <span className="mono">{Math.round(params.breaks * 100)}%</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.breaks}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, breaks: Number(e.target.value) }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Shape</span>
                      <span className="mono">{formatCloudTypeLabel(params.cloudType)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.cloudType}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, cloudType: Number(e.target.value) }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Density</span>
                      <span className="mono">{params.density.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0.6}
                      max={4.5}
                      step={0.05}
                      value={params.density}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, density: Number(e.target.value) }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Detail</span>
                      <span className="mono">{params.detail.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.detail}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, detail: Number(e.target.value) }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Wind</span>
                      <span className="mono">{params.windSpeed.toFixed(2)}×</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={2.5}
                      step={0.05}
                      value={params.windSpeed}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, windSpeed: Number(e.target.value) }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Sun Elevation</span>
                      <span className="mono">{Math.round(params.sunElevation)}°</span>
                    </span>
                    <input
                      type="range"
                      min={-6}
                      max={80}
                      step={0.5}
                      value={params.sunElevation}
                      onChange={(e) => {
                        stopSweep();
                        setParams((p) => ({
                          ...p,
                          manualSun: true,
                          sunElevation: Number(e.target.value),
                        }));
                      }}
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Sun Azimuth</span>
                      <span className="mono">{Math.round(params.sunAzimuth)}°</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={360}
                      step={1}
                      value={params.sunAzimuth}
                      onChange={(e) => {
                        stopSweep();
                        setParams((p) => ({
                          ...p,
                          manualSun: true,
                          sunAzimuth: Number(e.target.value),
                        }));
                      }}
                    />
                  </label>
                </div>

                <div className="section">
                  <div className="label-row">
                    <span className="field-label">Altitude</span>
                    <span className="mono muted-val">{formatAltitude(stats.altitudeKm)}</span>
                  </div>
                  <div className="seg-row cols-4">
                    {ALTITUDE_ORDER.map((id) => (
                      <button
                        key={id}
                        type="button"
                        className={`seg-btn ${activeAltitude === id ? 'is-active' : ''}`}
                        onClick={() => jumpAltitude(id)}
                      >
                        {ALTITUDE_VIEW_PRESETS[id].label}
                      </button>
                    ))}
                  </div>
                  {!isMobile && (
                    <div className="seg-row cols-2" style={{ marginTop: 2 }}>
                      <button
                        type="button"
                        className={`seg-btn ${params.cameraMode === 'orbit' ? 'is-active' : ''}`}
                        onClick={() => setCameraMode('orbit')}
                      >
                        Look
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${params.cameraMode === 'fly' ? 'is-active' : ''}`}
                        onClick={() => setCameraMode('fly')}
                      >
                        Free Fly
                      </button>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <>
                <div className="section">
                  <span className="field-label">Atmosphere</span>
                  <div className="seg-row cols-2">
                    {PRESET_ORDER.map((id) => (
                      <button
                        key={id}
                        type="button"
                        className={`seg-btn ${params.preset === id ? 'is-active' : ''}`}
                        onClick={() => applyWeatherPreset(id)}
                      >
                        {WEATHER_PRESETS[id].label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="section sliders">
                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Sun Elevation</span>
                      <span className="mono">{Math.round(params.sunElevation)}°</span>
                    </span>
                    <input
                      type="range"
                      min={-4}
                      max={85}
                      step={1}
                      value={params.sunElevation}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, sunElevation: Number(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Sun Azimuth</span>
                      <span className="mono">{Math.round(params.sunAzimuth)}°</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={360}
                      step={1}
                      value={params.sunAzimuth}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, sunAzimuth: Number(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Density</span>
                      <span className="mono">{params.density.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0.4}
                      max={5.0}
                      step={0.05}
                      value={params.density}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, density: Number(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Erosion</span>
                      <span className="mono">{params.detail.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.detail}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, detail: Number(e.target.value) }))
                      }
                    />
                  </label>
                </div>
              </>
            )}

            <div className="section">
              <div className="label-row">
                <span className="field-label">Quality</span>
                <div className="scale-toggle">
                  <button
                    type="button"
                    className={`mini-btn mono ${params.autoAdapt ? 'is-active' : ''}`}
                    onClick={toggleAutoAdapt}
                    title="Auto-adapt resolution/tier only if GPU struggles"
                  >
                    Auto
                  </button>
                  {([0.75, 1.0] as ResolutionScale[]).map((sc) => (
                    <button
                      key={sc}
                      type="button"
                      className={`mini-btn mono ${params.resolutionScale === sc ? 'is-active' : ''}`}
                      onClick={() => setResolutionScale(sc)}
                    >
                      {sc === 1.0 ? '1.0×' : '0.75×'}
                    </button>
                  ))}
                </div>
              </div>
              <div className="seg-row cols-4">
                {QUALITY_OPTIONS.map((q) => {
                  const activeTier = params.autoAdapt ? stats.effectiveQuality : params.quality;
                  return (
                    <button
                      key={q.id}
                      type="button"
                      className={`seg-btn ${activeTier === q.id ? 'is-active' : ''}`}
                      onClick={() => setQuality(q.id)}
                    >
                      {q.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </aside>
      )}

      {/* Unified Cinematic Bottom Floating Dock */}
      {params.viewMode === 'skyscape' ? (
        <section
          className={`bottom-dock glass ${hudVisible ? '' : 'is-hidden'}`}
          aria-label="Sky controls"
        >
          <button
            type="button"
            className="dock-icon-btn"
            onClick={handleRandomSeed}
            title="New random sky (R)"
            aria-label="New random sky"
          >
            <IconShuffle />
          </button>

          <button
            type="button"
            className={`dock-icon-btn ${params.autoFly ? 'is-active' : ''}`}
            onClick={() => setParams((p) => ({ ...p, autoFly: !p.autoFly }))}
            title="Fly through clouds"
            aria-label="Fly through clouds"
          >
            <IconFly />
          </button>

          <div className="dock-divider" />

          <button
            type="button"
            className={`dock-icon-btn ${sweeping ? 'is-active' : ''}`}
            onClick={() => (sweeping ? stopSweep() : playSignatureSweep(3000, 6.1, 19.35))}
            title="Sweep Dawn to Dusk"
            aria-label="Sweep Dawn to Dusk"
          >
            {sweeping ? <IconStop /> : <IconPlay />}
          </button>

          <div className="scrubber-wrap">
            <input
              type="range"
              className="day-scrubber"
              min={5.8}
              max={19.8}
              step={0.04}
              value={params.timeOfDay}
              onChange={(e) => handleScrubTime(Number(e.target.value))}
              aria-label="Time of day"
            />
          </div>

          <span className="mono dock-readout">
            {params.manualSun
              ? `${Math.round(params.sunElevation)}°`
              : formatTimeOfDay(params.timeOfDay)}
          </span>

          {!isMobile && (
            <>
              <div className="dock-divider" />
              <div className="alt-strip">
                {ALTITUDE_ORDER.map((id) => (
                  <button
                    key={id}
                    type="button"
                    className={`alt-btn ${activeAltitude === id ? 'is-active' : ''}`}
                    onClick={() => jumpAltitude(id)}
                  >
                    {ALTITUDE_VIEW_PRESETS[id].label}
                  </button>
                ))}
              </div>
            </>
          )}
        </section>
      ) : (
        <section
          className={`bottom-dock specimen-dock glass ${hudVisible ? '' : 'is-hidden'}`}
          aria-label="Cloud specimen gallery"
        >
          <div className="specimen-strip">
            {SPECIMEN_ARCHETYPES.map((group) => {
              const isActive = activeArchetype.key === group.key;
              return (
                <button
                  key={group.key}
                  type="button"
                  className={`specimen-btn ${isActive ? 'is-active' : ''}`}
                  onClick={() => selectSpecimenArchetype(group)}
                  title={isActive ? 'Click again to cycle variant' : group.label}
                >
                  {group.label}
                </button>
              );
            })}
          </div>

          {activeArchetypeVariants.length > 1 && (
            <>
              <div className="dock-divider" />
              <div className="variant-dots" role="group" aria-label="Specimen variant">
                {activeArchetypeVariants.map((v, idx) => (
                  <button
                    key={v.id}
                    type="button"
                    className={`variant-dot mono ${v.id === activeVolumeId ? 'is-active' : ''}`}
                    onClick={() => setActiveVolumeId(v.id)}
                    title={v.name}
                  >
                    {idx + 1}
                  </button>
                ))}
              </div>
            </>
          )}

          <div className="dock-divider" />

          <button
            type="button"
            className={`dock-icon-btn ${params.turntable ? 'is-active' : ''}`}
            onClick={() =>
              setParams((p) => ({
                ...p,
                cameraMode: p.turntable ? p.cameraMode : 'orbit',
                turntable: !p.turntable,
              }))
            }
            title="Orbit turntable (T)"
            aria-label="Toggle orbit turntable"
          >
            <IconSpin />
          </button>
        </section>
      )}

      {/* Whisper-quiet bottom-left telemetry (no chrome box clutter!) */}
      <footer className={`whisper-telemetry mono ${hudVisible ? '' : 'is-hidden'}`}>
        {stats.error ? (
          <span className="telemetry-error">{stats.error}</span>
        ) : (
          <>
            <span>
              {params.viewMode === 'skyscape'
                ? `#${params.seed} · ${formatAltitude(stats.altitudeKm)}`
                : activeVolume
                  ? `${activeVolume.name} · ${formatResolution(stats.resolution)}`
                  : 'Loading…'}
            </span>
            <span className="sep">·</span>
            <span>
              {stats.loading
                ? 'Loading'
                : stats.gpuMs !== null
                  ? `${stats.fps} fps · ${stats.gpuMs.toFixed(1)} ms`
                  : `${stats.fps} fps`}
            </span>
          </>
        )}
      </footer>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
