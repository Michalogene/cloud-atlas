import { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { CloudEngine } from './scene/CloudEngine';
import {
  AltitudePresetId,
  CameraMode,
  EngineStats,
  QualityPreset,
  RenderParams,
  ResolutionScale,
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
import './styles.css';

const PRESET_ORDER: WeatherPresetId[] = ['midday', 'golden', 'overcast', 'storm'];
const REGIME_ORDER: WeatherRegime[] = ['fair', 'broken', 'overcast', 'storm'];
const ALTITUDE_ORDER: AltitudePresetId[] = ['below', 'inside', 'above'];
const TIMELAPSE_SPEEDS = [0.5, 1, 2, 4] as const;
const QUALITY_OPTIONS: { id: QualityPreset; label: string }[] = [
  { id: 'fast', label: 'Fast' },
  { id: 'high', label: 'High' },
  { id: 'ultra', label: 'Ultra' },
];

const INITIAL_PARAMS: RenderParams = {
  viewMode: 'single',
  preset: 'midday',
  weatherRegime: 'broken',
  timeOfDay: WEATHER_REGIMES.broken.defaultTimeOfDay,
  coverage: WEATHER_REGIMES.broken.defaultCoverage,
  breaks: WEATHER_REGIMES.broken.defaultBreaks,
  cloudType: WEATHER_REGIMES.broken.defaultCloudType,
  windSpeed: WEATHER_REGIMES.broken.defaultWindSpeed,
  timelapsePlaying: false,
  timelapseProgress: 0.48,
  timelapseSpeed: 1,
  timelapseSyncSun: true,
  sunElevation: WEATHER_PRESETS.midday.sunElevation,
  sunAzimuth: WEATHER_PRESETS.midday.sunAzimuth,
  density: WEATHER_PRESETS.midday.density,
  detail: WEATHER_PRESETS.midday.detail,
  detailFreq: 1.0,
  wispyShear: 0.0,
  quality: 'high',
  resolutionScale: 1.0,
  cameraMode: 'orbit',
  turntable: false,
};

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

function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<CloudEngine | null>(null);

  const [volumes, setVolumes] = useState<VolumeEntry[]>([]);
  const [activeVolumeId, setActiveVolumeId] = useState<string>('');
  const [params, setParams] = useState<RenderParams>(INITIAL_PARAMS);
  const [activeAltitude, setActiveAltitude] = useState<AltitudePresetId>('below');
  const [collapsed, setCollapsed] = useState(false);
  const [hudVisible, setHudVisible] = useState(true);
  const [stats, setStats] = useState<EngineStats>({
    fps: 60,
    gpuMs: null,
    cpuMs: 0.2,
    resolution: [256, 240, 192],
    renderWidth: 0,
    renderHeight: 0,
    altitudeKm: 0.32,
    loading: true,
    error: null,
  });

  const activeVolume = volumes.find((v) => v.id === activeVolumeId) ?? null;
  const timelapseInfo = evaluateWeatherTimelapse(params.timelapseProgress);

  // Boot Three.js CloudEngine once
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let engine: CloudEngine;
    try {
      engine = new CloudEngine(canvas, INITIAL_PARAMS, setStats, (update) => {
        setParams((prev) => {
          if (!prev.timelapsePlaying) return prev;
          return {
            ...prev,
            timelapseProgress: update.progress,
            coverage: update.coverage,
            breaks: update.breaks,
            cloudType: update.cloudType,
            timeOfDay: update.timeOfDay !== undefined ? update.timeOfDay : prev.timeOfDay,
          };
        });
      });
      engineRef.current = engine;
      (window as unknown as { __cloudEngine?: CloudEngine }).__cloudEngine = engine;
    } catch (err) {
      setStats((prev) => ({
        ...prev,
        loading: false,
        error: err instanceof Error ? err.message : 'WebGL2 initialization failed',
      }));
      return;
    }

    let cancelled = false;
    fetch('./volumes/manifest.json')
      .then((res) => {
        if (!res.ok) throw new Error(`Manifest load failed (${res.status})`);
        return res.json() as Promise<VolumeManifest>;
      })
      .then((manifest) => {
        if (cancelled || !manifest.volumes?.length) return;
        setVolumes(manifest.volumes);
        setActiveVolumeId(manifest.volumes[0].id);
      })
      .catch((err) => {
        if (cancelled) return;
        setStats((prev) => ({
          ...prev,
          loading: false,
          error: err instanceof Error ? err.message : 'Failed to read manifest.json',
        }));
      });

    return () => {
      cancelled = true;
      engine.dispose();
      engineRef.current = null;
      delete (window as unknown as { __cloudEngine?: CloudEngine }).__cloudEngine;
    };
  }, []);

  // Load selected volume in Single mode & apply its dedicated shaderProfile
  useEffect(() => {
    if (!activeVolume || !engineRef.current) return;
    if (params.viewMode === 'single') {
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
    }
    void engineRef.current.loadVolume(activeVolume);
  }, [activeVolume]);

  // Push render parameters to engine
  useEffect(() => {
    engineRef.current?.updateParams(params);
  }, [params]);

  const jumpAltitude = (presetId: AltitudePresetId) => {
    setActiveAltitude(presetId);
    engineRef.current?.setAltitudePreset(presetId);
  };

  // Global keyboard shortcuts: H HUD, T Turntable, S Single/Skyscape, 1/2/3 Skyscape Altitude
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === 'h') {
        e.preventDefault();
        setHudVisible((v) => !v);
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
  }, [params.cameraMode, params.viewMode]);

  const setViewMode = (viewMode: ViewMode) =>
    setParams((prev) => ({
      ...prev,
      viewMode,
      timelapsePlaying: viewMode === 'single' ? false : prev.timelapsePlaying,
      density:
        viewMode === 'skyscape'
          ? prev.weatherRegime === 'storm'
            ? 3.1
            : 2.65
          : activeVolume?.shaderProfile?.density ?? WEATHER_PRESETS[prev.preset].density,
      detail:
        viewMode === 'skyscape'
          ? 0.62
          : activeVolume?.shaderProfile?.erosionStrength ?? WEATHER_PRESETS[prev.preset].detail,
    }));

  const applyWeatherRegime = (regime: WeatherRegime) => {
    const prof = WEATHER_REGIMES[regime];
    setParams((prev) => ({
      ...prev,
      weatherRegime: regime,
      timelapsePlaying: false,
      coverage: prof.defaultCoverage,
      breaks: prof.defaultBreaks,
      cloudType: prof.defaultCloudType,
      windSpeed: prof.defaultWindSpeed,
      timeOfDay: prof.defaultTimeOfDay,
      density: regime === 'storm' ? 3.1 : 2.65,
      detail: 0.62,
    }));
  };

  const scrubTimelapse = (progress: number) => {
    const sample = evaluateWeatherTimelapse(progress);
    setParams((prev) => ({
      ...prev,
      timelapsePlaying: false,
      timelapseProgress: progress,
      coverage: sample.coverage,
      breaks: sample.breaks,
      cloudType: sample.cloudType,
      timeOfDay: prev.timelapseSyncSun ? sample.timeOfDay : prev.timeOfDay,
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

  const toggleTurntable = () =>
    setParams((prev) => ({
      ...prev,
      cameraMode: prev.turntable ? prev.cameraMode : 'orbit',
      turntable: !prev.turntable,
    }));

  const setQuality = (quality: QualityPreset) =>
    setParams((prev) => ({ ...prev, quality }));

  const setResolutionScale = (resolutionScale: ResolutionScale) =>
    setParams((prev) => ({ ...prev, resolutionScale }));

  return (
    <div className="atlas-root">
      <canvas ref={canvasRef} className="atlas-canvas" />

      {/* Top-right collapsible Liquid Glass controls */}
      <aside className={`hud-panel glass ${collapsed ? 'is-collapsed' : ''} ${hudVisible ? '' : 'is-hidden'}`}>
        <div className="panel-header">
          <div className="panel-title">Cloud Atlas</div>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setCollapsed((c) => !c)}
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
            {/* Scene mode: Single / Skyscape (S) */}
            <div className="section">
              <div className="label-row">
                <span className="field-label">Scene</span>
                <span className="hint-text mono">S</span>
              </div>
              <div className="seg-row cols-2">
                <button
                  type="button"
                  className={`seg-btn ${params.viewMode === 'single' ? 'is-active' : ''}`}
                  onClick={() => setViewMode('single')}
                >
                  Single
                </button>
                <button
                  type="button"
                  className={`seg-btn ${params.viewMode === 'skyscape' ? 'is-active' : ''}`}
                  onClick={() => setViewMode('skyscape')}
                >
                  Skyscape
                </button>
              </div>
            </div>

            {/* Volume selector (Single mode only — untouched) */}
            {params.viewMode === 'single' && (
              <div className="section">
                <div className="label-row">
                  <span className="field-label">Volume</span>
                  {activeVolume?.vdbUrl ? (
                    <a
                      href={activeVolume.vdbUrl}
                      download
                      className="vdb-link"
                      title="Download OpenVDB volume"
                    >
                      .vdb ↓
                    </a>
                  ) : null}
                </div>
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
                    <option value="">Loading manifest…</option>
                  ) : (
                    volumes.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}
                      </option>
                    ))
                  )}
                </select>
              </div>
            )}

            {/* Weather Presets (Skyscape) vs Atmosphere Presets (Single) */}
            {params.viewMode === 'skyscape' ? (
              <>
                <div className="section">
                  <span className="field-label">Weather</span>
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

                {/* Weather Timelapse */}
                <div className="section timelapse-box">
                  <div className="label-row">
                    <span className="field-label">Timelapse</span>
                    <span className="hint-text mono">{timelapseInfo.phaseLabel}</span>
                  </div>
                  <div className="timelapse-controls">
                    <button
                      type="button"
                      className={`mini-btn ${params.timelapsePlaying ? 'is-active' : ''}`}
                      onClick={() =>
                        setParams((p) => ({ ...p, timelapsePlaying: !p.timelapsePlaying }))
                      }
                    >
                      {params.timelapsePlaying ? 'Pause' : 'Play'}
                    </button>
                    <div className="scale-toggle" role="group" aria-label="Timelapse speed">
                      {TIMELAPSE_SPEEDS.map((spd) => (
                        <button
                          key={spd}
                          type="button"
                          className={`mini-btn mono ${
                            params.timelapseSpeed === spd ? 'is-active' : ''
                          }`}
                          onClick={() => setParams((p) => ({ ...p, timelapseSpeed: spd }))}
                        >
                          {spd}×
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      className={`mini-btn ${params.timelapseSyncSun ? 'is-active' : ''}`}
                      onClick={() =>
                        setParams((p) => ({ ...p, timelapseSyncSun: !p.timelapseSyncSun }))
                      }
                      title="Synchronize sun position with weather timelapse"
                    >
                      Sun
                    </button>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.999}
                    step={0.005}
                    value={params.timelapseProgress}
                    onChange={(e) => scrubTimelapse(Number(e.target.value))}
                    aria-label="Weather timelapse progress"
                  />
                </div>
              </>
            ) : (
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
            )}

            {/* Sliders */}
            <div className="section sliders">
              {params.viewMode === 'skyscape' ? (
                <>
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
                      <span>Time of Day</span>
                      <span className="mono">{formatTimeOfDay(params.timeOfDay)}</span>
                    </span>
                    <input
                      type="range"
                      min={5.2}
                      max={21.0}
                      step={0.05}
                      value={params.timeOfDay}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, timeOfDay: Number(e.target.value) }))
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
                </>
              ) : (
                <>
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
                </>
              )}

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
                  <span>Detail / Erosion</span>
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

            {/* Camera mode + Altitude quick jumps (Skyscape) */}
            <div className="section">
              <div className="label-row">
                <span className="field-label">Camera</span>
                {params.cameraMode === 'fly' ? (
                  <span className="hint-text mono">
                    {params.viewMode === 'skyscape'
                      ? 'WASD · Space/C · Shift'
                      : 'ZQSD / WASD · Drag'}
                  </span>
                ) : (
                  <button
                    type="button"
                    className={`mini-btn mono ${params.turntable ? 'is-active' : ''}`}
                    onClick={toggleTurntable}
                    title="Toggle slow orbital turntable (T)"
                  >
                    {params.turntable ? 'Turntable · On' : 'Turntable · T'}
                  </button>
                )}
              </div>
              <div className="seg-row cols-2">
                <button
                  type="button"
                  className={`seg-btn ${params.cameraMode === 'orbit' ? 'is-active' : ''}`}
                  onClick={() => setCameraMode('orbit')}
                >
                  Orbit
                </button>
                <button
                  type="button"
                  className={`seg-btn ${params.cameraMode === 'fly' ? 'is-active' : ''}`}
                  onClick={() => setCameraMode('fly')}
                >
                  Fly
                </button>
              </div>
              {params.viewMode === 'skyscape' && (
                <div className="seg-row cols-3" style={{ marginTop: 2 }}>
                  {ALTITUDE_ORDER.map((id, idx) => (
                    <button
                      key={id}
                      type="button"
                      className={`seg-btn ${activeAltitude === id ? 'is-active' : ''}`}
                      onClick={() => jumpAltitude(id)}
                      title={`Jump ${ALTITUDE_VIEW_PRESETS[id].label.toLowerCase()} cloud layer (${idx + 1})`}
                    >
                      {ALTITUDE_VIEW_PRESETS[id].label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </aside>

      {/* Bottom-left discreet telemetry */}
      <footer className={`hud-telemetry glass ${hudVisible ? '' : 'is-hidden'}`}>
        {stats.error ? (
          <span className="telemetry-error">{stats.error}</span>
        ) : (
          <>
            <span className="mono">
              {params.viewMode === 'skyscape'
                ? `ALT ${formatAltitude(stats.altitudeKm)}`
                : formatResolution(stats.resolution)}
            </span>
            <span className="sep">·</span>
            <span className="mono">
              {stats.loading
                ? 'Loading…'
                : stats.gpuMs !== null
                  ? `${stats.fps} FPS · ${stats.gpuMs.toFixed(1)} ms`
                  : `${stats.fps} FPS`}
            </span>
            <span className="sep">·</span>
            <span className="hint-key">
              <kbd className="mono">H</kbd> HUD
            </span>
            <span className="sep">·</span>
            <span className="hint-key">
              <kbd className="mono">S</kbd> Sky
            </span>
            {params.viewMode === 'skyscape' ? (
              <>
                <span className="sep">·</span>
                <span className="hint-key">
                  <kbd className="mono">1-3</kbd> Alt
                </span>
              </>
            ) : (
              <>
                <span className="sep">·</span>
                <span className="hint-key">
                  <kbd className="mono">T</kbd> Spin
                </span>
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
