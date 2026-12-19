import { StrictMode, useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { CloudEngine } from './scene/CloudEngine';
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
} from './types';
import {
  ALTITUDE_VIEW_PRESETS,
  WEATHER_REGIMES,
  evaluateWeatherTimelapse,
  formatAltitude,
  formatTimeOfDay,
} from './weather/WeatherSystem';
import {
  SkyRecipe,
  TIME_PRESETS,
  TIME_PRESET_ORDER,
  computeSolarAngles,
  decodeRecipeFromSearch,
  encodeRecipeToSearchParams,
  normalizeSeed,
  randomSeed,
} from './sky/SkyRecipe';
import {
  encodeRadianceHDR,
  exportDawnToDuskVideo,
  exportRecipeJSON,
  exportSkyHDRI,
  exportSkyPNG,
} from './export/SkyExporter';
import './styles.css';

const PRESET_ORDER: WeatherPresetId[] = ['midday', 'golden', 'overcast', 'storm'];
const REGIME_ORDER: WeatherRegime[] = ['fair', 'broken', 'overcast', 'storm'];
const ALTITUDE_ORDER: AltitudePresetId[] = ['below', 'inside', 'above'];
const QUALITY_OPTIONS: { id: QualityPreset; label: string }[] = [
  { id: 'fast', label: 'Fast' },
  { id: 'high', label: 'High' },
  { id: 'ultra', label: 'Ultra' },
];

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
  isMobile: boolean;
} {
  const isMobile = detectIsMobile();
  const search = typeof window !== 'undefined' ? window.location.search || window.location.hash : '';
  const { recipe, hasUrlParams } = decodeRecipeFromSearch(search);

  const params: RenderParams = {
    viewMode: 'skyscape',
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
    quality: isMobile ? 'fast' : 'high',
    resolutionScale: 1.0,
    cameraMode: 'orbit',
    turntable: false,
  };

  return { params, initialRecipe: recipe, hasUrlParams, isMobile };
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

interface SkyFactoryBridge {
  applyRecipe: (recipe: SkyRecipe) => void;
  setQuality: (q: QualityPreset) => void;
  setHudVisible: (visible: boolean) => void;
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
  const sweepRafRef = useRef<number>(0);
  const manifestFetchedRef = useRef(false);

  const [isMobile, setIsMobile] = useState(boot.isMobile);
  const [volumes, setVolumes] = useState<VolumeEntry[]>([]);
  const [activeVolumeId, setActiveVolumeId] = useState<string>('');
  const [params, setParams] = useState<RenderParams>(boot.params);
  const [seedInput, setSeedInput] = useState<string>(String(boot.params.seed));
  const [activeAltitude, setActiveAltitude] = useState<AltitudePresetId>('below');
  const [collapsed, setCollapsed] = useState<boolean>(boot.isMobile);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [sweeping, setSweeping] = useState<boolean>(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [stats, setStats] = useState<EngineStats>({
    fps: 60,
    gpuMs: null,
    cpuMs: 0.2,
    resolution: [240, 224, 176],
    renderWidth: 0,
    renderHeight: 0,
    altitudeKm: boot.initialRecipe.altitudeKm,
    loading: false,
    error: null,
  });

  const activeVolume = volumes.find((v) => v.id === activeVolumeId) ?? null;
  const activeTimePreset = findMatchingTimePreset(params.timeOfDay, params.manualSun);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 2600);
  }, []);

  const stopSweep = useCallback(() => {
    if (sweepRafRef.current) {
      cancelAnimationFrame(sweepRafRef.current);
      sweepRafRef.current = 0;
    }
    setSweeping(false);
  }, []);

  /**
   * 3-second signature gesture: sweeps the entire sky seamlessly from Dawn (06:05) -> Midday -> Golden -> Dusk (19:05)
   */
  const playSignatureSweep = useCallback(
    (durationMs = 2900, startHour = 6.1, endHour = 18.88) => {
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

  // Track viewport breakpoint cleanly and auto-collapse Studio drawer on narrow mobile screens
  useEffect(() => {
    const onResize = () => {
      const mobile = detectIsMobile();
      setIsMobile(mobile);
      if (mobile) setCollapsed(true);
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // Boot Three.js CloudEngine once (0 MB volume download at boot!)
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
          setParams((prev) => ({
            ...prev,
            manualSun: true,
            sunElevation,
            sunAzimuth,
          }));
        }
      );

      // Apply exact initial Skyscape camera pose from URL or default recipe
      engine.setCameraPose(
        [0, boot.initialRecipe.altitudeKm, 0],
        (boot.initialRecipe.yawDeg * Math.PI) / 180,
        (boot.initialRecipe.pitchDeg * Math.PI) / 180,
        boot.initialRecipe.fov
      );

      engineRef.current = engine;
      const win = window as unknown as {
        __cloudEngine?: CloudEngine;
        __skyFactory?: SkyFactoryBridge;
      };
      win.__cloudEngine = engine;
      win.__skyFactory = {
        applyRecipe: (recipe: SkyRecipe) => {
          stopSweep();
          engine.applySkyRecipe(recipe);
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
        setQuality: (q: QualityPreset) => {
          setParams((prev) => ({ ...prev, quality: q }));
        },
        setHudVisible: (visible: boolean) => {
          setHudVisible(visible);
        },
        renderConverged: (frames = 8) => {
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

    // Play the 3-second Dawn -> Golden/Afternoon signature sweep on fresh visit (skipped when opened via shareable seed URL)
    let introTimer = 0;
    if (!boot.hasUrlParams) {
      introTimer = window.setTimeout(() => {
        playSignatureSweep(2800, 6.25, 16.4);
      }, 260);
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

  // Lazy-load Single mode volume manifest ONLY if user explicitly opens Single mode!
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
        setActiveVolumeId(manifest.volumes[0].id);
      })
      .catch((err) => {
        setStats((prev) => ({
          ...prev,
          loading: false,
          error: err instanceof Error ? err.message : 'Failed to read manifest.json',
        }));
      });
  }, [params.viewMode]);

  // Load selected volume in Single mode & apply its dedicated shaderProfile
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

  // Push render parameters to engine
  useEffect(() => {
    engineRef.current?.updateParams(params);
  }, [params]);

  // Sync current SkyRecipe to shareable URL (debounced so dragging sliders stays 100% smooth)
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

  useEffect(() => {
    if (params.viewMode !== 'skyscape' || sweeping) return;
    const timer = window.setTimeout(() => {
      const sp = encodeRecipeToSearchParams(buildCurrentRecipe());
      const nextUrl = `${window.location.pathname}?${sp.toString()}`;
      window.history.replaceState(null, '', nextUrl);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [buildCurrentRecipe, params.viewMode, sweeping]);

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

  const handleCopyShareUrl = async () => {
    const recipe = buildCurrentRecipe();
    const sp = encodeRecipeToSearchParams(recipe);
    const shareUrl = `${window.location.origin}${window.location.pathname}?${sp.toString()}`;
    window.history.replaceState(null, '', `?${sp.toString()}`);
    try {
      await navigator.clipboard.writeText(shareUrl);
      showToast(`Link copied · Seed #${recipe.seed}`);
    } catch {
      showToast(`URL updated · Seed #${recipe.seed}`);
    }
  };

  const handleExportPNG = async () => {
    if (!engineRef.current || exportStatus) return;
    setExportStatus('PNG…');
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
    setExportStatus(`HDRI ${width === 4096 ? '4K' : '2K'}…`);
    try {
      const res = await exportSkyHDRI(engineRef.current, params.seed, width, height);
      const mb = (res.bytes / (1024 * 1024)).toFixed(1);
      showToast(`Saved ${res.filename} (${mb} MB, peak ${res.peakLuminance.toFixed(1)}×)`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'HDRI export failed');
    } finally {
      setExportStatus(null);
    }
  };

  const handleExportVideo = async () => {
    if (!engineRef.current || exportStatus) return;
    stopSweep();
    const prevTime = params.timeOfDay;
    const prevManual = params.manualSun;
    setExportStatus('Video 0%');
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
        (pct) => setExportStatus(`Video ${pct}%`),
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
    const file = exportRecipeJSON(buildCurrentRecipe());
    showToast(`Saved ${file}`);
  };

  // Global keyboard shortcuts: H HUD, R Random Seed, T Turntable, S Single/Skyscape, 1/2/3 Altitude
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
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
        setParams((p) => ({
          ...p,
          viewMode: p.viewMode === 'single' ? 'skyscape' : 'single',
          timelapsePlaying: p.viewMode === 'skyscape' ? false : p.timelapsePlaying,
        }));
      } else if (params.viewMode === 'skyscape') {
        if (key === '1') {
          e.preventDefault();
          jumpAltitude('below');
        } else if (key === '2') {
          e.preventDefault();
          jumpAltitude('inside');
        } else if (key === '3') {
          e.preventDefault();
          jumpAltitude('above');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const setViewMode = (viewMode: ViewMode) => {
    stopSweep();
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
          ? 0.68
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
      detail: 0.68,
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
    setParams((prev) => ({ ...prev, quality }));

  const setResolutionScale = (resolutionScale: ResolutionScale) =>
    setParams((prev) => ({ ...prev, resolutionScale }));

  const timelapseInfo = evaluateWeatherTimelapse(params.timelapseProgress);

  return (
    <div className="atlas-root">
      <canvas
        ref={canvasRef}
        className={`atlas-canvas ${params.sunDragMode ? 'is-sun-drag' : ''}`}
        onPointerDown={() => {
          if (sweeping) stopSweep();
        }}
      />

      {/* Toast feedback */}
      {toast && (
        <div className="toast-pill glass mono" role="status" aria-live="polite">
          {toast}
        </div>
      )}

      {/* Top-left compact brand + quick Seed & Share bar */}
      <header className={`top-bar ${hudVisible ? '' : 'is-hidden'}`}>
        <div className="brand-pill glass">
          <span className="brand-dot" aria-hidden="true" />
          <span className="brand-name">Cloud Atlas</span>
          {params.viewMode === 'skyscape' && (
            <>
              <span className="sep">·</span>
              <span className="mono seed-badge" title="Current deterministic sky seed">
                #{params.seed}
              </span>
            </>
          )}
        </div>

        {params.viewMode === 'skyscape' && (
          <div className="quick-actions glass">
            <button
              type="button"
              className="dock-btn"
              onClick={handleRandomSeed}
              title="Generate a new random sky (R)"
            >
              New Sky
            </button>
            <button
              type="button"
              className={`dock-btn ${params.autoFly ? 'is-active' : ''}`}
              onClick={() => setParams((p) => ({ ...p, autoFly: !p.autoFly }))}
              title="Smoothly fly forward through the clouds"
            >
              {params.autoFly ? 'Flying' : 'Fly'}
            </button>
            <button
              type="button"
              className={`dock-btn ${params.sunDragMode ? 'is-active' : ''}`}
              onClick={() => setParams((p) => ({ ...p, sunDragMode: !p.sunDragMode }))}
              title="Drag across the sky to move the sun directly (or hold Alt + Drag)"
            >
              {params.sunDragMode ? 'Sun Drag ✓' : 'Move Sun'}
            </button>
            <button
              type="button"
              className="dock-btn"
              onClick={() => void handleCopyShareUrl()}
              title="Copy shareable link for this exact seed & sky"
            >
              Share
            </button>
          </div>
        )}
      </header>

      {/* Top-right collapsible Liquid Glass inspector */}
      <aside className={`hud-panel glass ${collapsed ? 'is-collapsed' : ''} ${hudVisible ? '' : 'is-hidden'}`}>
        <div className="panel-header" onClick={() => setCollapsed((c) => !c)}>
          <div className="panel-title">{collapsed ? 'Studio' : 'Sky Studio'}</div>
          <button
            type="button"
            className="icon-btn"
            onClick={(e) => {
              e.stopPropagation();
              setCollapsed((c) => !c);
            }}
            aria-label={collapsed ? 'Expand controls' : 'Collapse controls'}
            title={collapsed ? 'Expand' : 'Collapse'}
          >
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path
                d={collapsed ? 'M4 6l4 4 4-4' : 'M4 10l4-4 4 4'}
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>
        </div>

        {!collapsed && (
          <div className="panel-body">
            {/* Mode selector: Skyscape (default) / Single Fluid Volume */}
            <div className="section">
              <div className="label-row">
                <span className="field-label">Mode</span>
                {!isMobile && <span className="hint-text mono">S</span>}
              </div>
              <div className="seg-row cols-2">
                <button
                  type="button"
                  className={`seg-btn ${params.viewMode === 'skyscape' ? 'is-active' : ''}`}
                  onClick={() => setViewMode('skyscape')}
                >
                  Sky Factory
                </button>
                <button
                  type="button"
                  className={`seg-btn ${params.viewMode === 'single' ? 'is-active' : ''}`}
                  onClick={() => setViewMode('single')}
                >
                  Single Voxel
                </button>
              </div>
            </div>

            {params.viewMode === 'skyscape' ? (
              <>
                {/* Seed control */}
                <div className="section">
                  <div className="label-row">
                    <span className="field-label">Seed</span>
                    <button type="button" className="mini-btn" onClick={handleRandomSeed}>
                      Randomize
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
                      placeholder="42017 or text"
                    />
                    <button type="submit" className="seg-btn">
                      Apply
                    </button>
                  </form>
                </div>

                {/* 6 Time-of-Day Presets */}
                <div className="section">
                  <div className="label-row">
                    <span className="field-label">Time of Day</span>
                    <span className="hint-text mono">{formatTimeOfDay(params.timeOfDay)}</span>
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

                {/* Weather Formation Presets */}
                <div className="section">
                  <span className="field-label">Formation</span>
                  <div className="preset-grid">
                    {REGIME_ORDER.map((id) => (
                      <button
                        key={id}
                        type="button"
                        className={`seg-btn ${
                          !params.timelapsePlaying && params.weatherRegime === id ? 'is-active' : ''
                        }`}
                        onClick={() => applyWeatherRegime(id)}
                      >
                        {WEATHER_REGIMES[id].label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Movable Sun + Cloud Parameters */}
                <div className="section sliders">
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
                        setParams((p) => ({
                          ...p,
                          timelapsePlaying: false,
                          coverage: Number(e.target.value),
                        }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Breaks / Holes</span>
                      <span className="mono">{Math.round(params.breaks * 100)}%</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.breaks}
                      onChange={(e) =>
                        setParams((p) => ({
                          ...p,
                          timelapsePlaying: false,
                          breaks: Number(e.target.value),
                        }))
                      }
                    />
                  </label>

                  <label className="slider-row">
                    <span className="slider-meta">
                      <span>Cloud Type</span>
                      <span className="mono">{formatCloudTypeLabel(params.cloudType)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={params.cloudType}
                      onChange={(e) =>
                        setParams((p) => ({
                          ...p,
                          timelapsePlaying: false,
                          cloudType: Number(e.target.value),
                        }))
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
                      <span>Edge Crispness</span>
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
                      <span>Wind Speed</span>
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
                </div>

                {/* 1-Click Exports */}
                <div className="section export-box">
                  <div className="label-row">
                    <span className="field-label">Export (100% Local)</span>
                    {exportStatus && <span className="hint-text mono accent">{exportStatus}</span>}
                  </div>
                  <div className="preset-grid">
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={Boolean(exportStatus)}
                      onClick={() => void handleExportPNG()}
                    >
                      PNG Image
                    </button>
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={Boolean(exportStatus)}
                      onClick={() => void handleExportVideo()}
                    >
                      4s Video
                    </button>
                    <button
                      type="button"
                      className="seg-btn is-primary"
                      disabled={Boolean(exportStatus)}
                      onClick={() => void handleExportHDRI(2048, 1024)}
                      title="360° Linear Radiance HDRI (.hdr) for Unity, Unreal, Blender & Three.js"
                    >
                      HDRI .hdr 2K
                    </button>
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={Boolean(exportStatus)}
                      onClick={() => void handleExportHDRI(4096, 2048)}
                      title="High-resolution 4096×2048 360° Linear Radiance HDRI"
                    >
                      HDRI .hdr 4K
                    </button>
                  </div>
                  <div className="seg-row cols-2" style={{ marginTop: 2 }}>
                    <button type="button" className="seg-btn" onClick={handleExportJSON}>
                      Recipe .json
                    </button>
                    <button
                      type="button"
                      className="seg-btn"
                      onClick={() => void handleCopyShareUrl()}
                    >
                      Copy Seed URL
                    </button>
                  </div>
                </div>

                {/* Altitude & Camera */}
                <div className="section">
                  <div className="label-row">
                    <span className="field-label">Flight & View</span>
                    <span className="hint-text mono">{formatAltitude(stats.altitudeKm)}</span>
                  </div>
                  <div className="seg-row cols-3">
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
                        Free Fly (WASD)
                      </button>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <>
                {/* Single Voxel Mode (lazy-loaded on demand) */}
                <div className="section">
                  <span className="field-label">Fluid-Simulated Volume</span>
                  <select
                    className="glass-select"
                    value={activeVolumeId}
                    onChange={(e) => {
                      setActiveVolumeId(e.target.value);
                      e.currentTarget.blur();
                    }}
                    disabled={volumes.length === 0}
                  >
                    {volumes.length === 0 ? (
                      <option value="">Loading volumes…</option>
                    ) : (
                      volumes.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.name}
                        </option>
                      ))
                    )}
                  </select>
                </div>

                <div className="section">
                  <span className="field-label">Atmosphere</span>
                  <div className="preset-grid">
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
                </div>
              </>
            )}

            {/* Quality + Resolution Scale */}
            <div className="section">
              <div className="label-row">
                <span className="field-label">Quality</span>
                <div className="scale-toggle" role="group" aria-label="Render scale">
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
              <div className="seg-row cols-3">
                {QUALITY_OPTIONS.map((q) => (
                  <button
                    key={q.id}
                    type="button"
                    className={`seg-btn ${params.quality === q.id ? 'is-active' : ''}`}
                    onClick={() => setQuality(q.id)}
                  >
                    {q.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </aside>

      {/* Signature 3-second Dawn -> Dusk Interactive Scrubber Dock (bottom-center) */}
      {params.viewMode === 'skyscape' && (
        <section
          className={`signature-dock glass ${hudVisible ? '' : 'is-hidden'}`}
          aria-label="Dawn to Dusk scrubber"
        >
          <button
            type="button"
            className={`sweep-btn ${sweeping ? 'is-active' : ''}`}
            onClick={() => (sweeping ? stopSweep() : playSignatureSweep(3000, 6.1, 19.35))}
            title="Play 3-second Dawn to Dusk sweep"
          >
            {sweeping ? 'Stop' : '▶ Dawn→Dusk'}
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
              aria-label="Scrub time of day from Dawn to Blue Hour"
            />
            <div className="scrubber-ticks" aria-hidden="true">
              <span>Dawn</span>
              <span>Noon</span>
              <span>Golden</span>
              <span>Dusk</span>
            </div>
          </div>

          <span className="mono time-readout">
            {params.manualSun
              ? `${Math.round(params.sunElevation)}°`
              : formatTimeOfDay(params.timeOfDay)}
          </span>
        </section>
      )}

      {/* Bottom-left discreet telemetry (compact single-line on mobile, no desktop keycaps on touch!) */}
      <footer className={`hud-telemetry glass ${hudVisible ? '' : 'is-hidden'}`}>
        {stats.error ? (
          <span className="telemetry-error">{stats.error}</span>
        ) : (
          <>
            <span className="mono">
              {params.viewMode === 'skyscape'
                ? formatAltitude(stats.altitudeKm)
                : formatResolution(stats.resolution)}
            </span>
            <span className="sep">·</span>
            <span className="mono">
              {stats.loading
                ? 'Loading…'
                : stats.gpuMs !== null
                  ? `${stats.fps} FPS · ${stats.gpuMs.toFixed(1)}ms`
                  : `${stats.fps} FPS`}
            </span>
            {!isMobile && (
              <>
                <span className="sep">·</span>
                <span className="hint-key">
                  <kbd className="mono">R</kbd> Seed
                </span>
                <span className="sep">·</span>
                <span className="hint-key">
                  <kbd className="mono">H</kbd> HUD
                </span>
                {params.timelapsePlaying && (
                  <>
                    <span className="sep">·</span>
                    <span className="mono">{timelapseInfo.phaseLabel}</span>
                  </>
                )}
              </>
            )}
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
