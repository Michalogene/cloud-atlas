import * as THREE from 'three';
import {
  CLOUD_FRAGMENT_SHADER,
  CLOUD_VERTEX_SHADER,
  COMPOSITE_FRAGMENT_SHADER,
  COMPOSITE_VERTEX_SHADER,
  CUBE_TO_EQUIRECT_FRAGMENT_SHADER,
  FULLSCREEN_VERTEX_SHADER,
  GODRAYS_FRAGMENT_SHADER,
  RESOLVE_FRAGMENT_SHADER,
} from '../shaders/cloudShader';
import {
  SKYSCAPE_HERO_MERGE_FRAGMENT_SHADER,
  SKYSCAPE_RESOLVE_FRAGMENT_SHADER,
} from '../shaders/skyscapeCloudShader';
import {
  AltitudePresetId,
  CameraMode,
  EngineStats,
  QualityPreset,
  RenderParams,
  TimelapseSyncUpdate,
  ViewMode,
  VolumeEntry,
  WEATHER_PRESETS,
  getVolumeBoxScale,
  getVolumeDims,
  normalizeQualityPreset,
} from '../types';
import {
  SKYSCAPE_DEPTH_RANGE_KM,
  VolumetricCloudSystem,
} from '../weather/VolumetricCloudSystem';
import type { SkyTextureMode, SkyTextureStatus } from '../weather/SkyFluidLoader';
import { HeroCloudField, type HeroRenderOptions } from '../weather/HeroCloudField';
import {
  ALTITUDE_VIEW_PRESETS,
  DynamicAtmosphereState,
  evaluateWeatherAtmosphere,
  evaluateWeatherTimelapse,
} from '../weather/WeatherSystem';
import { CloudFormMode, SkyRecipe, clamp } from '../sky/SkyRecipe';

interface QualityConfigEntry {
  primary: number;
  light: number;
  rtScale: number;
  skySteps: number;
  skyLight: number;
  skyScale: number;
  skyMaxEdge: number;
  heroMaxSteps: number;
  heroLightSteps: number;
  maxHeroes: number;
  godRays: boolean;
  oceanQuality: number;
  maxDpr: number;
  maxOutputPixels: number;
}

const QUALITY_CONFIG: Record<QualityPreset, QualityConfigEntry> = {
  low: {
    primary: 34,
    light: 4,
    rtScale: 0.52,
    skySteps: 36,
    skyLight: 2,
    skyScale: 0.48,
    skyMaxEdge: 640,
    heroMaxSteps: 32,
    heroLightSteps: 3,
    maxHeroes: 6,
    godRays: false,
    oceanQuality: 0,
    maxDpr: 1.0,
    maxOutputPixels: 1_250_000,
  },
  medium: {
    primary: 50,
    light: 5,
    rtScale: 0.66,
    skySteps: 54,
    skyLight: 3,
    skyScale: 0.62,
    skyMaxEdge: 880,
    heroMaxSteps: 44,
    heroLightSteps: 3,
    maxHeroes: 12,
    godRays: true,
    oceanQuality: 1,
    maxDpr: 1.35,
    maxOutputPixels: 2_200_000,
  },
  high: {
    primary: 68,
    light: 6,
    rtScale: 0.78,
    skySteps: 72,
    skyLight: 4,
    skyScale: 0.75,
    skyMaxEdge: 1120,
    heroMaxSteps: 56,
    heroLightSteps: 4,
    maxHeroes: 18,
    godRays: true,
    oceanQuality: 2,
    maxDpr: 1.75,
    maxOutputPixels: 3_700_000,
  },
  ultra: {
    primary: 96,
    light: 6,
    rtScale: 0.90,
    skySteps: 96,
    skyLight: 4,
    skyScale: 0.88,
    skyMaxEdge: 1440,
    heroMaxSteps: 64,
    heroLightSteps: 4,
    maxHeroes: 18,
    godRays: true,
    oceanQuality: 2,
    maxDpr: 2.0,
    maxOutputPixels: 8_300_000,
  },
};

function detectRecommendedQuality(
  gl: WebGL2RenderingContext,
  isCompactMobile: boolean
): QualityPreset {
  const nav = typeof navigator !== 'undefined' ? (navigator as Navigator & { deviceMemory?: number }) : null;
  const memGB = nav?.deviceMemory ?? 8;
  const cores = nav?.hardwareConcurrency ?? 8;

  let rendererStr = '';
  try {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (dbg) {
      rendererStr = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '').toLowerCase();
    }
  } catch {
    rendererStr = '';
  }

  // Software rasterizers or severely memory-constrained devices -> Low
  if (
    /swiftshader|llvmpipe|softpipe|microsoft basic render|mesa offscreen/.test(rendererStr) ||
    memGB <= 2
  ) {
    return 'low';
  }

  // Dedicated desktop/laptop GPUs & Apple Silicon Pro/Max -> High untouched!
  if (
    /nvidia|geforce|rtx|gtx|quadro|radeon rx|radeon pro|arc a\d|apple m[2-9]\s*(pro|max|ultra)/.test(
      rendererStr
    )
  ) {
    return isCompactMobile ? 'medium' : 'high';
  }

  // Older integrated / low-end mobile GPUs -> Low
  if (
    /intel.*(hd graphics [2-6]\d\d|uhd graphics 6\d\d)|adreno.*(5\d\d|61\d)|mali-(t|g5[127]|g71|g72)/.test(
      rendererStr
    ) ||
    (isCompactMobile && memGB <= 4)
  ) {
    return 'low';
  }

  // Modern integrated laptops (Intel Iris Xe / UHD 7xx / AMD Radeon Vega / Apple M1-M4 base) & modern mobile -> Medium
  if (
    isCompactMobile ||
    /intel.*(iris|uhd|hd graphics)|apple gpu|apple m[1-4](?!\s*(pro|max|ultra))|radeon\(tm\) graphics|adreno|mali-g/.test(
      rendererStr
    ) ||
    cores <= 4
  ) {
    return 'medium';
  }

  return 'high';
}

const DEG2RAD = Math.PI / 180;
const SINGLE_DEPTH_RANGE = 160.0;

async function fetchAndDecompressVolume(url: string): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Volume load failed (${response.status}): ${url}`);
  }

  const rawBuffer = await response.arrayBuffer();
  const bytes = new Uint8Array(rawBuffer);

  const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!isGzip) return bytes;

  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support DecompressionStream("gzip")');
  }

  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const decompressed = await new Response(stream).arrayBuffer();
  return new Uint8Array(decompressed);
}

function createVolume3DTexture(
  data: Uint8Array<ArrayBuffer>,
  dims: [number, number, number]
): THREE.Data3DTexture {
  const [nx, ny, nz] = dims;
  const expectedBytes = nx * ny * nz;
  if (data.byteLength < expectedBytes) {
    throw new Error(`Unexpected volume size: got ${data.byteLength}, expected ${expectedBytes}`);
  }
  const tex = new THREE.Data3DTexture(
    data.byteLength === expectedBytes ? data : data.subarray(0, expectedBytes),
    nx,
    ny,
    nz
  );
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.internalFormat = 'R8';
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

export interface SunScreenState {
  x: number;
  y: number;
  visible: boolean;
  dragging: boolean;
  hovering: boolean;
}

const DEFAULT_ORBIT_TARGET = new THREE.Vector3(0.0, 0.03, 0.0);
const DEFAULT_ORBIT_YAW = 0.42;
const DEFAULT_ORBIT_PITCH = -0.075;
const DEFAULT_ORBIT_DIST = 2.25;

export class CloudEngine {
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly cloudScene: THREE.Scene;
  private readonly resolveScene: THREE.Scene;
  private readonly skyResolveScene: THREE.Scene;
  private readonly godRaysScene: THREE.Scene;
  private readonly compositeScene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;

  private readonly cloudRT: THREE.WebGLRenderTarget;
  private readonly historyRTs: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private readonly skyCloudRT: THREE.WebGLRenderTarget;
  // Dedicated Hero fluid-cloud MRT + depth-aware merged MRT (separate FBOs -> zero read/write feedback loops)
  private readonly heroCloudRT: THREE.WebGLRenderTarget;
  private readonly mergedCloudRT: THREE.WebGLRenderTarget;
  private readonly heroMergeScene: THREE.Scene;
  private readonly heroMergeMaterial: THREE.ShaderMaterial;
  private readonly heroMergeMesh: THREE.Mesh;
  private readonly skyHistoryRTs: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private readonly godRaysRT: THREE.WebGLRenderTarget;
  private readonly skyFullRes = new THREE.Vector2(128, 128);
  private readonly skySubPixelOffset = new THREE.Vector2(0, 0);
  private readonly hdrEncodeScale: number;
  private readonly rtBytesPerPixel: number;
  private historyIdx = 0;
  private historyValid = false;
  private frameIndex = 0;
  private skyFrameCounter = 0;
  private paramMotion = 0;

  // Single-volume mode resources (shares GPU-baked 96^3/48^3 Worley detailTex for instant boot!)
  private readonly sharedBoxGeom: THREE.BoxGeometry;
  private readonly cloudMaterial: THREE.ShaderMaterial;
  private readonly cloudMesh: THREE.Mesh;
  private readonly emptyVolumeTex: THREE.Data3DTexture;
  private readonly volumeCache = new Map<string, THREE.Data3DTexture>();
  private readonly volumeCacheBytes = new Map<string, number>();
  private readonly maxVolumeCacheEntries: number;
  private activeVolumeUrl: string | null = null;
  private loadingUrl: string | null = null;

  // Game-ready continuous Skyscape volumetric weather subsystem + real Colab fluid Hero Cloud Field
  private readonly isCompactMobile: boolean;
  private readonly skyscapeSystem: VolumetricCloudSystem;
  private readonly heroCloudField: HeroCloudField;
  private currentSkyAtm: DynamicAtmosphereState;
  private timelapseStormOverride: number | undefined = undefined;
  private timelapseEmitAccum = 0.0;
  private readonly onTimelapseSync?: (update: TimelapseSyncUpdate) => void;
  private readonly onSunDrag?: (sunElevation: number, sunAzimuth: number) => void;
  private readonly onSunScreenUpdate?: (state: SunScreenState) => void;
  private grabbingSun = false;
  private hoveringSun = false;
  private sunScreenX = -9999;
  private sunScreenY = -9999;
  private sunScreenVisible = false;
  private lastSunEmitTime = 0;
  private viewportAspect = 16 / 9;
  private viewportWidth = 1280;
  private viewportHeight = 720;
  private effectiveQuality: QualityPreset;
  private dynamicScale = 1.0;
  private emaFrameMs = 16.0;
  private adaptGraceSec = 3.0;
  private adaptSlowAccum = 0.0;
  private adaptFastAccum = 0.0;
  private pausedByVisibility = false;
  private contextLost = false;
  private heroRtAllocatedW = 1;
  private heroRtAllocatedH = 1;

  // Post-processing passes (Temporal Reprojection + 2x2 Skyscape Reconstruct + Quarter-Res God Rays + Physical Sky Composite)
  private readonly resolveMaterial: THREE.ShaderMaterial;
  private readonly skyResolveMaterial: THREE.ShaderMaterial;
  private readonly godRaysMaterial: THREE.ShaderMaterial;
  private readonly compositeMaterial: THREE.ShaderMaterial;
  private readonly resolveMesh: THREE.Mesh;
  private readonly skyResolveMesh: THREE.Mesh;
  private readonly godRaysMesh: THREE.Mesh;
  private readonly compositeMesh: THREE.Mesh;

  private params: RenderParams;
  private activeResolution: [number, number, number] = [256, 240, 192];
  private isLoading = false;
  private lastError: string | null = null;
  private loadToken = 0;

  // Single-mode Orbit camera state
  private homeOrbitTarget = DEFAULT_ORBIT_TARGET.clone();
  private homeOrbitYaw = DEFAULT_ORBIT_YAW;
  private homeOrbitPitch = DEFAULT_ORBIT_PITCH;
  private homeOrbitDist = DEFAULT_ORBIT_DIST;

  private orbitTarget = DEFAULT_ORBIT_TARGET.clone();
  private orbitTargetGoal = DEFAULT_ORBIT_TARGET.clone();
  private orbitYaw = DEFAULT_ORBIT_YAW;
  private orbitYawGoal = DEFAULT_ORBIT_YAW;
  private orbitPitch = DEFAULT_ORBIT_PITCH;
  private orbitPitchGoal = DEFAULT_ORBIT_PITCH;
  private orbitDist = DEFAULT_ORBIT_DIST;
  private orbitDistGoal = DEFAULT_ORBIT_DIST;
  private singleMinOrbitDist = 0.72;

  // Skyscape free-altitude look/orbit state (1 unit = 1 km)
  private skyCamPos = new THREE.Vector3(0, ALTITUDE_VIEW_PRESETS.below.altitudeKm, 0);
  private skyCamPosGoal = new THREE.Vector3(0, ALTITUDE_VIEW_PRESETS.below.altitudeKm, 0);
  private skyLookYaw = ALTITUDE_VIEW_PRESETS.below.yawRad;
  private skyLookYawGoal = ALTITUDE_VIEW_PRESETS.below.yawRad;
  private skyLookPitch = ALTITUDE_VIEW_PRESETS.below.pitchRad;
  private skyLookPitchGoal = ALTITUDE_VIEW_PRESETS.below.pitchRad;
  private skyscapeFov = ALTITUDE_VIEW_PRESETS.below.fov;
  private skyscapeFovGoal = ALTITUDE_VIEW_PRESETS.below.fov;

  // Fly mode state (shared by Single & Skyscape, with mode-calibrated speeds)
  private flyPos = new THREE.Vector3();
  private flyVel = new THREE.Vector3();
  private flyYaw = 0;
  private flyPitch = 0;
  private flyYawGoal = 0;
  private flyPitchGoal = 0;

  private readonly prevViewProj = new THREE.Matrix4();
  private readonly prevCamPos = new THREE.Vector3();
  private readonly prevCamQuat = new THREE.Quaternion();

  private keys = new Set<string>();
  private draggingButton: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private activePointers = new Map<number, { x: number; y: number }>();
  private lastPinchDist = 0;

  private rafId = 0;
  private lastTime = 0;
  private simTime = 0;
  private fpsFrames = 0;
  private fpsAccum = 0;
  private currentFps = 60;
  private currentGpuMs: number | null = null;
  private currentCpuMs = 0.2;
  private disposed = false;
  private readonly onStats?: (stats: EngineStats) => void;

  // Non-blocking WebGL2 GPU timer query ring (zero pipeline stalls; graceful fallback when unavailable)
  private readonly gpuTimerExt: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null;
  private readonly gpuQueries: WebGLQuery[] = [];
  private gpuQueryActive = false;

  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpMove = new THREE.Vector3();
  private readonly tmpSunDir = new THREE.Vector3();
  private readonly tmpSunProj = new THREE.Vector3();
  private readonly tmpRayNdc = new THREE.Vector4();
  private readonly tmpRayView = new THREE.Vector3();
  private readonly tmpRayWorld = new THREE.Vector3();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpDrawSize = new THREE.Vector2();

  constructor(
    canvas: HTMLCanvasElement,
    initialParams: RenderParams,
    onStats?: (stats: EngineStats) => void,
    onTimelapseSync?: (update: TimelapseSyncUpdate) => void,
    onSunDrag?: (sunElevation: number, sunAzimuth: number) => void,
    onSunScreenUpdate?: (state: SunScreenState) => void,
    initialSkyTextureMode: SkyTextureMode = 'auto',
    initialCloudForm: CloudFormMode = 'current'
  ) {
    this.canvas = canvas;
    this.params = { ...initialParams };
    this.onStats = onStats;
    this.onTimelapseSync = onTimelapseSync;
    this.onSunDrag = onSunDrag;
    this.onSunScreenUpdate = onSunScreenUpdate;
    this.isCompactMobile =
      typeof window !== 'undefined' &&
      (window.innerWidth < 768 ||
        (typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches));

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });

    if (!this.renderer.capabilities.isWebGL2) {
      throw new Error('WebGL2 is required for 3D volumetric cloud rendering.');
    }

    this.renderer.autoClear = false;
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    this.gpuTimerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2') as {
      TIME_ELAPSED_EXT: number;
      GPU_DISJOINT_EXT: number;
    } | null;

    this.params.quality = normalizeQualityPreset(initialParams.quality);
    const detectedTier = detectRecommendedQuality(gl, this.isCompactMobile);
    this.effectiveQuality = initialParams.autoAdapt ? detectedTier : this.params.quality;
    this.maxVolumeCacheEntries = this.isCompactMobile || detectedTier === 'low' ? 3 : 6;

    this.cloudScene = new THREE.Scene();
    this.resolveScene = new THREE.Scene();
    this.skyResolveScene = new THREE.Scene();
    this.godRaysScene = new THREE.Scene();
    this.compositeScene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(46, 1, 0.01, 320);
    this.camera.matrixAutoUpdate = true;

    const look = WEATHER_PRESETS[initialParams.preset];
    const quality = QUALITY_CONFIG[this.effectiveQuality];

    const supportsHalfFloatRT =
      this.renderer.extensions.has('EXT_color_buffer_float') ||
      this.renderer.extensions.has('EXT_color_buffer_half_float');
    const rtType = supportsHalfFloatRT ? THREE.HalfFloatType : THREE.UnsignedByteType;
    this.rtBytesPerPixel = supportsHalfFloatRT ? 8 : 4;
    this.hdrEncodeScale = supportsHalfFloatRT ? 1.0 : 0.2;
    const hdrDecodeScale = supportsHalfFloatRT ? 1.0 : 5.0;

    this.cloudRT = new THREE.WebGLRenderTarget(1, 1, {
      count: 2,
      format: THREE.RGBAFormat,
      type: rtType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.cloudRT.textures[1].minFilter = THREE.NearestFilter;
    this.cloudRT.textures[1].magFilter = THREE.NearestFilter;

    const historyOpts = {
      format: THREE.RGBAFormat,
      type: rtType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    };
    this.historyRTs = [
      new THREE.WebGLRenderTarget(1, 1, historyOpts),
      new THREE.WebGLRenderTarget(1, 1, historyOpts),
    ];

    // Dedicated continuous sub-res raymarch RT + history RTs (inactive mode shrinks to 1x1 -> saves 40+ MB VRAM!)
    this.skyCloudRT = new THREE.WebGLRenderTarget(1, 1, {
      count: 2,
      format: THREE.RGBAFormat,
      type: rtType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.skyCloudRT.textures[1].minFilter = THREE.NearestFilter;
    this.skyCloudRT.textures[1].magFilter = THREE.NearestFilter;
    const makeSkyMrt = () => {
      const rt = new THREE.WebGLRenderTarget(1, 1, {
        count: 2,
        format: THREE.RGBAFormat,
        type: rtType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
        generateMipmaps: false,
      });
      rt.textures[1].minFilter = THREE.NearestFilter;
      rt.textures[1].magFilter = THREE.NearestFilter;
      return rt;
    };
    this.heroCloudRT = makeSkyMrt();
    this.mergedCloudRT = makeSkyMrt();
    this.skyHistoryRTs = [
      new THREE.WebGLRenderTarget(1, 1, historyOpts),
      new THREE.WebGLRenderTarget(1, 1, historyOpts),
    ];
    // God rays buffer stores [0..1] shaft/transmittance -> RGBA8 halves bandwidth with identical visual output!
    this.godRaysRT = new THREE.WebGLRenderTarget(1, 1, {
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });

    // Game-ready continuous Skyscape volumetric system (GPU-only WebGL3DRenderTarget bake -> 0 CPU readback stall;
    // transparently upgrades to Colab Navier-Stokes fluid volumes off the main thread when present in public/sky-fluid/)
    const useCompactTextures = this.isCompactMobile || detectedTier === 'low';
    this.skyscapeSystem = new VolumetricCloudSystem(
      this.renderer,
      this.hdrEncodeScale,
      useCompactTextures,
      initialSkyTextureMode,
      () => {
        this.historyValid = false;
        this.paramMotion = 1.0;
      },
      initialCloudForm
    );
    this.skyscapeSystem.applySeed(initialParams.seed);

    // Single-mode resources share the GPU-baked 96^3/48^3 Worley detail texture directly (saves ~1.5-3s CPU boot freeze!)
    const emptyData = new Uint8Array([0]);
    this.emptyVolumeTex = createVolume3DTexture(emptyData, [1, 1, 1]);
    this.sharedBoxGeom = new THREE.BoxGeometry(1, 1, 1);

    this.cloudMaterial = this.createSingleCloudMaterial(
      this.emptyVolumeTex,
      this.skyscapeSystem.getDetailTexture()
    );
    this.cloudMaterial.uniforms.uPrimarySteps.value = quality.primary;
    this.cloudMaterial.uniforms.uLightSteps.value = quality.light;

    this.cloudMesh = new THREE.Mesh(this.sharedBoxGeom, this.cloudMaterial);
    this.cloudMesh.scale.set(2.25, 1.45, 1.65);
    this.cloudMesh.frustumCulled = false;
    this.cloudScene.add(this.cloudMesh);

    this.heroCloudField = new HeroCloudField(
      this.skyscapeSystem.getDetailTexture(),
      this.skyscapeSystem.getBlueNoiseTexture(),
      this.skyscapeSystem.getWeatherTexture(),
      this.hdrEncodeScale,
      useCompactTextures
    );
    this.heroCloudField.syncSeedAndRegime(initialParams.seed, initialParams.weatherRegime);
    if (initialParams.viewMode === 'skyscape') {
      void this.heroCloudField.preloadCore();
    }
    this.currentSkyAtm = evaluateWeatherAtmosphere({
      regime: initialParams.weatherRegime,
      timeOfDay: initialParams.timeOfDay,
      sunElevationDeg: initialParams.sunElevation,
      sunAzimuthDeg: initialParams.sunAzimuth,
      manualSun: initialParams.manualSun,
      coverage: initialParams.coverage,
      breaks: initialParams.breaks,
      cloudType: initialParams.cloudType,
    });

    const makeFullscreenTri = () => {
      const g = new THREE.BufferGeometry();
      g.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)
      );
      return g;
    };

    this.resolveMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: RESOLVE_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uCurrentCloud: { value: this.cloudRT.textures[0] },
        uCurrentDepth: { value: this.cloudRT.textures[1] },
        uHistoryCloud: { value: this.historyRTs[0].texture },
        uCloudRes: { value: new THREE.Vector2(128, 128) },
        uInvProjection: { value: new THREE.Matrix4() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uPrevViewProj: { value: new THREE.Matrix4() },
        uMotionFactor: { value: 0.0 },
        uHistoryReset: { value: 1.0 },
        uDepthRange: {
          value: initialParams.viewMode === 'skyscape' ? SKYSCAPE_DEPTH_RANGE_KM : SINGLE_DEPTH_RANGE,
        },
      },
    });
    this.resolveMesh = new THREE.Mesh(makeFullscreenTri(), this.resolveMaterial);
    this.resolveMesh.frustumCulled = false;
    this.resolveScene.add(this.resolveMesh);

    this.skyResolveMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: SKYSCAPE_RESOLVE_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uCurrentCloud: { value: this.skyCloudRT.textures[0] },
        uCurrentDepth: { value: this.skyCloudRT.textures[1] },
        uHistoryCloud: { value: this.skyHistoryRTs[0].texture },
        uQuarterRes: { value: new THREE.Vector2(64, 64) },
        uFullRes: { value: new THREE.Vector2(128, 128) },
        uSubPixelCoord: { value: new THREE.Vector2(0, 0) },
        uWindDelta: { value: new THREE.Vector2(0, 0) },
        uInvProjection: { value: new THREE.Matrix4() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uPrevViewProj: { value: new THREE.Matrix4() },
        uMotionFactor: { value: 0.0 },
        uHistoryReset: { value: 1.0 },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
      },
    });
    this.skyResolveMesh = new THREE.Mesh(makeFullscreenTri(), this.skyResolveMaterial);
    this.skyResolveMesh.frustumCulled = false;
    this.skyResolveScene.add(this.skyResolveMesh);

    // Pass 1C: depth-aware Skyscape <-> Hero merge (reads skyCloudRT + heroCloudRT, writes mergedCloudRT)
    this.heroMergeScene = new THREE.Scene();
    this.heroMergeMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: SKYSCAPE_HERO_MERGE_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      transparent: false,
      blending: THREE.NoBlending,
      uniforms: {
        uSkyCloud: { value: this.skyCloudRT.textures[0] },
        uSkyDepth: { value: this.skyCloudRT.textures[1] },
        uHeroCloud: { value: this.heroCloudRT.textures[0] },
        uHeroDepth: { value: this.heroCloudRT.textures[1] },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
      },
    });
    this.heroMergeMesh = new THREE.Mesh(makeFullscreenTri(), this.heroMergeMaterial);
    this.heroMergeMesh.frustumCulled = false;
    this.heroMergeScene.add(this.heroMergeMesh);

    this.godRaysMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: GODRAYS_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uCloudTex: { value: this.skyHistoryRTs[1].texture },
        uSunScreenUv: { value: new THREE.Vector2(0.5, 0.5) },
        uViewportAspect: { value: 16 / 9 },
        uFrameIndex: { value: 0 },
      },
    });
    this.godRaysMesh = new THREE.Mesh(makeFullscreenTri(), this.godRaysMaterial);
    this.godRaysMesh.frustumCulled = false;
    this.godRaysScene.add(this.godRaysMesh);

    this.compositeMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: COMPOSITE_VERTEX_SHADER,
      fragmentShader: COMPOSITE_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uCloudTex: { value: this.historyRTs[1].texture },
        uCloudDepthTex: { value: this.skyCloudRT.textures[1] },
        uGodRaysTex: { value: this.godRaysRT.texture },
        uHdrDecodeScale: { value: hdrDecodeScale },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
        uInvProjection: { value: new THREE.Matrix4() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5) },
        uSunColor: { value: new THREE.Vector3(...look.sunColor) },
        uSkyZenith: { value: new THREE.Vector3(...look.skyZenith) },
        uSkyHorizon: { value: new THREE.Vector3(...look.skyHorizon) },
        uGroundColor: { value: new THREE.Vector3(...look.groundColor) },
        uTurbidity: { value: look.turbidity },
        uOvercast: { value: look.overcast },
        uExposure: { value: look.exposure },
        uSkyscapeMode: { value: initialParams.viewMode === 'skyscape' ? 1.0 : 0.0 },
        uCirrusAmount: { value: 0.78 },
        uStorminess: { value: 0.0 },
        uWeatherTex: { value: this.skyscapeSystem.getWeatherTexture() },
        uOceanWaveTex: { value: this.skyscapeSystem.getOceanWaveTexture() },
        uWindOffset: { value: this.skyscapeSystem.getWindOffset() },
        uSeedWeatherOffset: { value: new THREE.Vector2(0, 0) },
        uSeedWeatherScale: { value: 1.0 },
        uSeedRot: { value: new THREE.Vector2(1, 0) },
        uCoverage: { value: initialParams.coverage },
        uBreaks: { value: initialParams.breaks },
        uLayerBase: { value: 1.6 },
        uLayerThickness: { value: 2.7 },
        uSunScreenUv: { value: new THREE.Vector2(0.5, 0.5) },
        uGodRaysTexel: { value: new THREE.Vector2(1 / 256, 1 / 144) },
        uSunScreenWeight: { value: 0.0 },
        uViewportAspect: { value: 16 / 9 },
        uCloudPresence: { value: 0.5 },
        uLinearHdrExport: { value: 0.0 },
        uSampleWeight: { value: 1.0 },
        uTime: { value: 0.0 },
        uWindSpeed: { value: initialParams.windSpeed },
        uWindDir: { value: this.skyscapeSystem.getWindDir().clone() },
        uPixelAngle: { value: 0.001 },
        uOceanQuality: { value: quality.oceanQuality },
      },
    });
    this.compositeMesh = new THREE.Mesh(makeFullscreenTri(), this.compositeMaterial);
    this.compositeMesh.frustumCulled = false;
    this.compositeScene.add(this.compositeMesh);

    if (initialParams.viewMode === 'skyscape') {
      this.camera.near = 0.001;
      this.camera.far = 600.0;
      this.camera.fov = this.skyscapeFov;
      this.camera.updateProjectionMatrix();
      this.applySkyscapeCamera();
    } else {
      this.applySingleOrbitToCamera();
    }

    this.syncUniforms();
    this.handleResize();
    this.bindEvents();

    this.lastTime = performance.now();
    this.rafId = requestAnimationFrame(this.tick);
  }

  /**
   * Pass 1B + 1C (Skyscape): renders the Hero fluid field into its OWN MRT (never on top of the
   * Skyscape FBO), then depth-sorts both premultiplied layers into `mergeRT`. Every pass reads and
   * writes distinct framebuffers, so there is no WebGL2 feedback loop. Returns the [color, depth]
   * textures the next pass must consume (the untouched Skyscape MRT when no hero volume was drawn).
   */
  private renderHeroAndMerge(
    camera: THREE.PerspectiveCamera,
    skyRT: THREE.WebGLRenderTarget,
    heroRT: THREE.WebGLRenderTarget,
    mergeRT: THREE.WebGLRenderTarget,
    opts: HeroRenderOptions
  ): [THREE.Texture, THREE.Texture] {
    const skyOnly: [THREE.Texture, THREE.Texture] = [skyRT.textures[0], skyRT.textures[1]];
    if (!this.heroCloudField.isReady()) return skyOnly;

    // Cull & sort BEFORE binding/clearing heroRT so Above/Overcast/Clear frames skip FBO clear & merge completely!
    const visibleCount = this.heroCloudField.prepareFrame(camera, opts);
    if (visibleCount <= 0) return skyOnly;

    // Lazy-allocate live heroRT/mergeRT only when heroes actually draw (keeps VRAM lean when unused)
    if (heroRT === this.heroCloudRT && (this.heroRtAllocatedW !== this.skyFullRes.x || this.heroRtAllocatedH !== this.skyFullRes.y)) {
      this.heroRtAllocatedW = this.skyFullRes.x;
      this.heroRtAllocatedH = this.skyFullRes.y;
      this.heroCloudRT.setSize(this.heroRtAllocatedW, this.heroRtAllocatedH);
      this.mergedCloudRT.setSize(this.heroRtAllocatedW, this.heroRtAllocatedH);
    }

    this.renderer.setRenderTarget(heroRT);
    this.renderer.setClearColor(0x000000, 1.0);
    this.renderer.clear(true, false, false);
    const drawn = this.heroCloudField.render(this.renderer, camera, opts, true);
    if (drawn <= 0) return skyOnly;

    const mu = this.heroMergeMaterial.uniforms;
    mu.uSkyCloud.value = skyRT.textures[0];
    mu.uSkyDepth.value = skyRT.textures[1];
    mu.uHeroCloud.value = heroRT.textures[0];
    mu.uHeroDepth.value = heroRT.textures[1];
    this.renderer.setRenderTarget(mergeRT);
    this.renderer.render(this.heroMergeScene, camera);
    return [mergeRT.textures[0], mergeRT.textures[1]];
  }

  private createSingleCloudMaterial(
    volTex: THREE.Data3DTexture,
    detailTex: THREE.Data3DTexture
  ): THREE.ShaderMaterial {
    const look = WEATHER_PRESETS[this.params.preset];
    const quality = QUALITY_CONFIG[this.effectiveQuality];
    return new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: CLOUD_VERTEX_SHADER,
      fragmentShader: CLOUD_FRAGMENT_SHADER,
      side: THREE.BackSide,
      depthTest: false,
      depthWrite: false,
      transparent: false,
      blending: THREE.NoBlending,
      uniforms: {
        uVolume: { value: volTex },
        uDetailVolume: { value: detailTex },
        uBlueNoiseTex: { value: this.skyscapeSystem.getBlueNoiseTexture() },
        uWeatherTex: { value: this.skyscapeSystem.getWeatherTexture() },
        uOceanWaveTex: { value: this.skyscapeSystem.getOceanWaveTexture() },
        uInvModel: { value: new THREE.Matrix4() },
        uBoxHalf: { value: new THREE.Vector3(1.125, 0.725, 0.825) },
        uDetailOffset: { value: new THREE.Vector3(0, 0, 0) },
        uAerialScale: { value: 0.044 },
        uZoomScale: { value: 1.0 },
        uDensity: { value: this.params.density },
        uDetail: { value: this.params.detail },
        uDetailFreq: { value: this.params.detailFreq },
        uWispyShear: { value: this.params.wispyShear },
        uTime: { value: 0.0 },
        uFrameIndex: { value: 0 },
        uPrimarySteps: { value: quality.primary },
        uLightSteps: { value: quality.light },
        uHdrEncodeScale: { value: this.hdrEncodeScale },
        uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5) },
        uSunColor: { value: new THREE.Vector3(...look.sunColor) },
        uSunIntensity: { value: look.sunIntensity },
        uSkyZenith: { value: new THREE.Vector3(...look.skyZenith) },
        uSkyHorizon: { value: new THREE.Vector3(...look.skyHorizon) },
        uAmbientTop: { value: new THREE.Vector3(...look.ambientTop) },
        uAmbientBottom: { value: new THREE.Vector3(...look.ambientBottom) },
        uOvercast: { value: look.overcast },
        uTurbidity: { value: look.turbidity },
        uOpacityScale: { value: 1.0 },
        uDepthRange: { value: SINGLE_DEPTH_RANGE },
        uLightningIntensity: { value: 0.0 },
        uLightningDir: { value: new THREE.Vector3(0, 0.2, -1) },
        uStormAnvil: { value: 0.0 },
        uStorminess: { value: 0.0 },
        uSkyscapeHero: { value: 0.0 },
        uWindOffset: { value: new THREE.Vector2(0, 0) },
        uSeedWeatherOffset: { value: new THREE.Vector2(0, 0) },
        uSeedWeatherScale: { value: 1.0 },
        uSeedRot: { value: new THREE.Vector2(1, 0) },
        uCoverage: { value: 0.0 },
        uBreaks: { value: 0.0 },
        uLayerBase: { value: 1.6 },
        uLayerThickness: { value: 3.0 },
      },
    });
  }

  public async loadVolume(entry: VolumeEntry): Promise<void> {
    if (this.isLoading && this.loadingUrl === entry.url) {
      return;
    }
    if (this.activeVolumeUrl === entry.url && this.volumeCache.has(entry.url) && !this.isLoading) {
      return;
    }
    const token = ++this.loadToken;
    const cached = this.volumeCache.get(entry.url);
    if (!cached) {
      this.isLoading = true;
      this.loadingUrl = entry.url;
      this.lastError = null;
      this.emitStats();
    }

    try {
      let tex = cached;
      const dims = getVolumeDims(entry);
      if (!tex) {
        const data = await fetchAndDecompressVolume(entry.url);
        if (this.disposed || token !== this.loadToken) return;
        tex = createVolume3DTexture(data, dims);
        // Keep recent specimen volumes warm in VRAM (capped by memory tier)
        if (this.volumeCache.size >= this.maxVolumeCacheEntries) {
          const oldestKey = this.volumeCache.keys().next().value;
          if (oldestKey && oldestKey !== entry.url) {
            this.volumeCache.get(oldestKey)?.dispose();
            this.volumeCache.delete(oldestKey);
            this.volumeCacheBytes.delete(oldestKey);
          }
        }
        this.volumeCache.set(entry.url, tex);
        this.volumeCacheBytes.set(entry.url, dims[0] * dims[1] * dims[2]);
      } else {
        // Refresh LRU order
        this.volumeCache.delete(entry.url);
        this.volumeCache.set(entry.url, tex);
      }

      this.activeVolumeUrl = entry.url;
      this.cloudMaterial.uniforms.uVolume.value = tex;

      const [sx, sy, sz] = getVolumeBoxScale(entry);
      this.cloudMesh.scale.set(sx, sy, sz);
      this.cloudMaterial.uniforms.uBoxHalf.value.set(sx * 0.5, sy * 0.5, sz * 0.5);
      this.cloudMaterial.uniforms.uInvModel.value.identity();
      this.activeResolution = dims;
      this.historyValid = false;

      const prof = entry.shaderProfile;
      const maxSpan = Math.max(sx, sy, sz);
      this.singleMinOrbitDist = Math.max(0.58, Math.min(sx, sy, sz) * 0.42);
      this.homeOrbitTarget.copy(DEFAULT_ORBIT_TARGET);
      this.homeOrbitDist = prof?.cameraDistance ?? Math.max(2.15, maxSpan * 1.05);
      this.homeOrbitPitch =
        prof?.cameraElevation !== undefined ? prof.cameraElevation * DEG2RAD : DEFAULT_ORBIT_PITCH;
      this.homeOrbitYaw =
        prof?.cameraAzimuth !== undefined ? prof.cameraAzimuth * DEG2RAD : DEFAULT_ORBIT_YAW;

      if (this.params.viewMode === 'single' && this.params.cameraMode === 'orbit') {
        this.orbitTargetGoal.copy(this.homeOrbitTarget);
        this.orbitDistGoal = this.homeOrbitDist;
        this.orbitPitchGoal = this.homeOrbitPitch;
        this.orbitYawGoal = this.homeOrbitYaw;
      }

      this.isLoading = false;
      this.loadingUrl = null;
      this.emitStats();
    } catch (err) {
      if (this.disposed || token !== this.loadToken) return;
      this.isLoading = false;
      this.loadingUrl = null;
      this.lastError = err instanceof Error ? err.message : 'Failed to load cloud volume';
      this.emitStats();
    }
  }

  /**
   * Jump smoothly (or snap) to an aviation altitude preset in Skyscape mode:
   *  - 'below'  : ~320 m under the cloud deck looking up/across
   *  - 'inside' : ~2.65 km right inside the volumetric cloud layer / near a hole canyon
   *  - 'above'  : ~5.55 km cruising above the 3D sea of clouds
   */
  public setAltitudePreset(presetId: AltitudePresetId, immediate = false): void {
    const p = ALTITUDE_VIEW_PRESETS[presetId];
    const targetX = presetId === 'inside' ? this.skyCamPosGoal.x : this.skyCamPosGoal.x;
    const targetZ = presetId === 'inside' ? this.skyCamPosGoal.z : this.skyCamPosGoal.z;

    this.skyCamPosGoal.set(targetX, p.altitudeKm, targetZ);
    this.skyLookYawGoal = p.yawRad;
    this.skyLookPitchGoal = p.pitchRad;
    this.skyscapeFovGoal = p.fov;

    if (this.params.cameraMode === 'fly' || immediate) {
      this.skyCamPos.copy(this.skyCamPosGoal);
      this.skyLookYaw = this.skyLookYawGoal;
      this.skyLookPitch = this.skyLookPitchGoal;
      this.skyscapeFov = this.skyscapeFovGoal;
      this.camera.fov = this.skyscapeFov;
      this.camera.updateProjectionMatrix();
      this.applySkyscapeCamera();
      this.syncFlyFromCamera();
      this.historyValid = false;
    } else {
      this.paramMotion = 1.0;
    }
    this.emitStats();
  }

  /**
   * Programmatic camera pose helper (useful for external game integration or cinematic viewpoints).
   */
  public setCameraPose(
    pos: [number, number, number],
    yawRad: number,
    pitchRad: number,
    fov = 58
  ): void {
    this.skyCamPos.set(pos[0], pos[1], pos[2]);
    this.skyCamPosGoal.copy(this.skyCamPos);
    this.skyLookYaw = this.skyLookYawGoal = yawRad;
    this.skyLookPitch = this.skyLookPitchGoal = THREE.MathUtils.clamp(pitchRad, -1.48, 1.48);
    this.skyscapeFov = this.skyscapeFovGoal = fov;
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
    this.applySkyscapeCamera();
    this.syncFlyFromCamera();
    this.historyValid = false;
    this.emitStats();
  }

  /** Return current Skyscape camera pose for URL sharing & recipe export */
  public getCameraPose(): { altitudeKm: number; yawDeg: number; pitchDeg: number; fov: number } {
    const pos = this.params.cameraMode === 'fly' ? this.flyPos : this.skyCamPos;
    const yaw = this.params.cameraMode === 'fly' ? this.flyYaw : this.skyLookYaw;
    const pitch = this.params.cameraMode === 'fly' ? this.flyPitch : this.skyLookPitch;
    return {
      altitudeKm: Number(pos.y.toFixed(pos.y < 0.05 ? 3 : 2)),
      yawDeg: Number(((yaw / DEG2RAD) % 360).toFixed(1)),
      pitchDeg: Number((pitch / DEG2RAD).toFixed(1)),
      fov: Math.round(this.camera.fov),
    };
  }

  /** Apply a full SkyRecipe (camera pose + seed + atmosphere) cleanly in one call */
  public applySkyRecipe(recipe: SkyRecipe): void {
    this.setCameraPose(
      [0, clamp(recipe.altitudeKm, 0.002, 12.0), 0],
      recipe.yawDeg * DEG2RAD,
      recipe.pitchDeg * DEG2RAD,
      clamp(recipe.fov, 24, 74)
    );
    this.updateParams({
      ...this.params,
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
    });
  }

  public getCanvas(): HTMLCanvasElement {
    return this.canvas;
  }

  public getEstimatedVramMB(): number {
    this.renderer.getDrawingBufferSize(this.tmpDrawSize);
    const rtPx = (rt: THREE.WebGLRenderTarget, bpp: number) =>
      rt.width * rt.height * rt.textures.length * bpp;

    let bytes = this.tmpDrawSize.x * this.tmpDrawSize.y * 4;
    bytes += this.skyscapeSystem.getEstimatedVramBytes();
    bytes += this.heroCloudField.getEstimatedVramBytes();
    for (const vBytes of this.volumeCacheBytes.values()) {
      bytes += vBytes;
    }

    const bpp = this.rtBytesPerPixel;
    bytes += rtPx(this.cloudRT, bpp);
    bytes += rtPx(this.historyRTs[0], bpp) + rtPx(this.historyRTs[1], bpp);
    bytes += rtPx(this.skyCloudRT, bpp);
    bytes += rtPx(this.heroCloudRT, bpp);
    bytes += rtPx(this.mergedCloudRT, bpp);
    bytes += rtPx(this.skyHistoryRTs[0], bpp) + rtPx(this.skyHistoryRTs[1], bpp);
    bytes += rtPx(this.godRaysRT, 4);

    return Number((bytes / (1024 * 1024)).toFixed(1));
  }

  public getStatsSnapshot(): EngineStats {
    this.renderer.getDrawingBufferSize(this.tmpDrawSize);
    return {
      fps: this.currentFps,
      gpuMs: this.currentGpuMs,
      cpuMs: this.currentCpuMs,
      vramMB: this.getEstimatedVramMB(),
      effectiveQuality: this.effectiveQuality,
      dynamicScale: this.dynamicScale,
      resolution: this.activeResolution,
      renderWidth: this.tmpDrawSize.x,
      renderHeight: this.tmpDrawSize.y,
      altitudeKm: Math.max(0, this.camera.position.y),
      loading: this.isLoading,
      error: this.lastError,
    };
  }

  /** Synchronously renders converged frames so PNG capture is silky-smooth & noise-free */
  public renderConvergedFrames(count = 16): void {
    const steps = Math.max(1, Math.min(32, count));
    this.paramMotion = 0.0;
    this.historyValid = false;
    for (let i = 0; i < steps; i++) {
      this.paramMotion = 0.0;
      this.renderFrameInternal(0.0);
    }
  }

  /** Wait until real A100 Navier-Stokes hero clouds & optional Sky v4 fluid textures are loaded (used by CLI/MCP exports) */
  public async waitForHeroClouds(): Promise<boolean> {
    const [ok] = await Promise.all([
      this.heroCloudField.waitForReady(),
      this.skyscapeSystem.waitForFluidReady(),
    ]);
    if (ok) {
      this.heroCloudField.snapFadeIn();
      this.historyValid = false;
    }
    return ok;
  }

  /** Instant zero-reload A/B switch between `procedural` (sky-v3), `fluid` (sky-v4 Colab), and `auto` */
  public async setSkyTextureMode(mode: SkyTextureMode): Promise<SkyTextureStatus> {
    const status = await this.skyscapeSystem.setSkyTextureMode(mode);
    this.historyValid = false;
    this.paramMotion = 1.0;
    return status;
  }

  public getSkyTextureStatus(): SkyTextureStatus {
    return this.skyscapeSystem.getTextureStatus();
  }

  public setCloudForm(mode: CloudFormMode): CloudFormMode {
    const next = this.skyscapeSystem.setCloudForm(mode);
    this.historyValid = false;
    this.paramMotion = 1.0;
    return next;
  }

  public getCloudForm(): CloudFormMode {
    return this.skyscapeSystem.getCloudForm();
  }

  /**
   * Renders a true un-tonemapped 360°×180° Linear HDR Float32 equirectangular image for `.hdr` export.
   * Captures a seamless 6-face linear HDR cubemap combining BOTH the 285 km procedural sky AND
   * the real A100 Navier-Stokes HeroCloudField volumes (exact seed, lighting, wind & altitude),
   * then reprojects to equirectangular via seamless WebGL2 hardware `samplerCube` filtering.
   */
  public captureEquirectangularHDR(
    width = 2048,
    height = 1024,
    samples = 4
  ): Float32Array {
    this.camera.updateMatrixWorld();
    this.camera.matrixWorldInverse.copy(this.camera.matrixWorld).invert();
    this.syncUniforms();

    if (this.heroCloudField.isReady()) {
      this.heroCloudField.snapFadeIn();
    }

    const supportsFloat = this.renderer.extensions.has('EXT_color_buffer_float');
    const supportsHalfFloat =
      supportsFloat || this.renderer.extensions.has('EXT_color_buffer_half_float');
    const cubeRTType = supportsHalfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType;
    const faceEncodeScale = supportsHalfFloat ? 1.0 : 0.03;
    const faceDecodeScale = supportsHalfFloat ? 1.0 : 1.0 / 0.03;

    const faceSize = width >= 4096 ? 1536 : 1024;
    const nSamples = Math.max(1, Math.min(8, samples));

    const prevTarget = this.renderer.getRenderTarget();
    const prevCubeFace = this.renderer.getActiveCubeFace();
    const prevMipLevel = this.renderer.getActiveMipmapLevel();
    const prevSkyState = this.skyscapeSystem.getHdrRenderState();
    const prevHeroEncode = this.heroCloudField.getHdrEncodeScale();

    const makeFaceMrt = () => {
      const rt = new THREE.WebGLRenderTarget(faceSize, faceSize, {
        count: 2,
        format: THREE.RGBAFormat,
        type: cubeRTType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
        generateMipmaps: false,
      });
      rt.textures[1].minFilter = THREE.NearestFilter;
      rt.textures[1].magFilter = THREE.NearestFilter;
      return rt;
    };
    // Separate Skyscape / Hero / merged face MRTs -> same depth-accurate occlusion as the live view
    const faceCloudRT = makeFaceMrt();
    const faceHeroRT = makeFaceMrt();
    const faceMergeRT = makeFaceMrt();
    const cubeRT = new THREE.WebGLCubeRenderTarget(faceSize, {
      format: THREE.RGBAFormat,
      type: cubeRTType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    const equirectRT = new THREE.WebGLRenderTarget(width, height, {
      format: THREE.RGBAFormat,
      type: supportsFloat ? THREE.FloatType : THREE.UnsignedByteType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });

    const triGeom = new THREE.BufferGeometry();
    triGeom.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)
    );

    const srcU = this.compositeMaterial.uniforms;
    const hdrFaceMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: COMPOSITE_VERTEX_SHADER,
      fragmentShader: COMPOSITE_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      blendEquationAlpha: THREE.AddEquation,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneFactor,
      uniforms: {
        uCloudTex: { value: faceCloudRT.textures[0] },
        uCloudDepthTex: { value: faceCloudRT.textures[1] },
        uGodRaysTex: { value: this.godRaysRT.texture },
        uHdrDecodeScale: { value: faceDecodeScale },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
        uInvProjection: { value: new THREE.Matrix4() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uSunDir: { value: (srcU.uSunDir.value as THREE.Vector3).clone() },
        uSunColor: { value: (srcU.uSunColor.value as THREE.Vector3).clone() },
        uSkyZenith: { value: (srcU.uSkyZenith.value as THREE.Vector3).clone() },
        uSkyHorizon: { value: (srcU.uSkyHorizon.value as THREE.Vector3).clone() },
        uGroundColor: { value: (srcU.uGroundColor.value as THREE.Vector3).clone() },
        uTurbidity: { value: srcU.uTurbidity.value },
        uOvercast: { value: srcU.uOvercast.value },
        uExposure: { value: srcU.uExposure.value },
        uSkyscapeMode: { value: 1.0 },
        uCirrusAmount: { value: srcU.uCirrusAmount.value },
        uStorminess: { value: srcU.uStorminess.value },
        uWeatherTex: { value: srcU.uWeatherTex.value },
        uOceanWaveTex: { value: srcU.uOceanWaveTex.value },
        uWindOffset: { value: (srcU.uWindOffset.value as THREE.Vector2).clone() },
        uSeedWeatherOffset: { value: (srcU.uSeedWeatherOffset.value as THREE.Vector2).clone() },
        uSeedWeatherScale: { value: srcU.uSeedWeatherScale.value },
        uSeedRot: { value: (srcU.uSeedRot.value as THREE.Vector2).clone() },
        uCoverage: { value: srcU.uCoverage.value },
        uBreaks: { value: srcU.uBreaks.value },
        uLayerBase: { value: srcU.uLayerBase.value },
        uLayerThickness: { value: srcU.uLayerThickness.value },
        uSunScreenUv: { value: new THREE.Vector2(0.5, 0.5) },
        uGodRaysTexel: { value: new THREE.Vector2(1 / 256, 1 / 144) },
        uSunScreenWeight: { value: 0.0 },
        uViewportAspect: { value: 1.0 },
        uCloudPresence: { value: 0.0 },
        uLinearHdrExport: { value: 1.0 },
        uSampleWeight: { value: (1.0 / nSamples) * faceEncodeScale },
        uTime: { value: this.simTime },
        uWindSpeed: { value: this.params.windSpeed },
        uWindDir: { value: this.skyscapeSystem.getWindDir().clone() },
        uPixelAngle: { value: 2.0 / faceSize },
        uOceanQuality: { value: 2.0 },
      },
    });
    const hdrFaceScene = new THREE.Scene();
    const hdrFaceMesh = new THREE.Mesh(triGeom, hdrFaceMat);
    hdrFaceMesh.frustumCulled = false;
    hdrFaceScene.add(hdrFaceMesh);

    const equirectMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: CUBE_TO_EQUIRECT_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
      uniforms: {
        uCubeTex: { value: cubeRT.texture },
        // For Uint8 fallback, keep encoded [0..1] in equirectRT so CPU readback decodes ONCE (no double-scale clip!)
        uInvEncodeScale: { value: supportsFloat ? faceDecodeScale : 1.0 },
      },
    });
    const equirectScene = new THREE.Scene();
    const equirectMesh = new THREE.Mesh(triGeom, equirectMat);
    equirectMesh.frustumCulled = false;
    equirectScene.add(equirectMesh);

    const CUBE_FACES: ReadonlyArray<{
      target: readonly [number, number, number];
      up: readonly [number, number, number];
    }> = [
      { target: [1, 0, 0], up: [0, 1, 0] },   // 0: +X
      { target: [-1, 0, 0], up: [0, 1, 0] },  // 1: -X
      { target: [0, 1, 0], up: [0, 0, -1] },  // 2: +Y
      { target: [0, -1, 0], up: [0, 0, 1] },  // 3: -Y
      { target: [0, 0, 1], up: [0, 1, 0] },   // 4: +Z
      { target: [0, 0, -1], up: [0, 1, 0] },  // 5: -Z
    ];

    const cubeCam = new THREE.PerspectiveCamera(90, 1, 0.001, 600.0);
    cubeCam.position.copy(this.camera.position);
    const outFloat = new Float32Array(width * height * 4);

    try {
      const heroClearKm = this.heroCloudField.getActiveClearRadiusKm(
        this.currentSkyAtm.coverage,
        this.camera.position.y
      );
      this.skyscapeSystem.setHeroClearRadius(heroClearKm);
      this.skyscapeSystem.setHdrRenderState({
        maxSteps: Math.max(prevSkyState.maxSteps, 84),
        lightSteps: Math.max(prevSkyState.lightSteps, 5),
        hdrEncodeScale: faceEncodeScale,
        fullRes: [faceSize, faceSize],
        subPixelOffset: [0, 0],
      });
      this.heroCloudField.setHdrEncodeScale(faceEncodeScale);
      const lightning = this.skyscapeSystem.getLightningState();

      for (let f = 0; f < 6; f++) {
        const face = CUBE_FACES[f];
        cubeCam.up.set(face.up[0], face.up[1], face.up[2]);
        cubeCam.lookAt(
          cubeCam.position.x + face.target[0],
          cubeCam.position.y + face.target[1],
          cubeCam.position.z + face.target[2]
        );
        cubeCam.updateMatrixWorld(true);
        cubeCam.matrixWorldInverse.copy(cubeCam.matrixWorld).invert();

        hdrFaceMat.uniforms.uInvProjection.value.copy(cubeCam.projectionMatrixInverse);
        hdrFaceMat.uniforms.uCameraWorld.value.copy(cubeCam.matrixWorld);

        this.renderer.setRenderTarget(cubeRT, f);
        this.renderer.setClearColor(0x000000, 0.0);
        this.renderer.clear(true, false, false);

        for (let s = 0; s < nSamples; s++) {
          // Consecutive golden-ratio blue-noise phases for optimal low-variance stratification across all 6 faces
          const sampleFrame = s & 63;
          this.skyscapeSystem.setHdrRenderState({ frameIndex: sampleFrame });

          // Pass 1A: 285 km procedural skyscape into faceCloudRT
          this.renderer.setRenderTarget(faceCloudRT);
          this.renderer.setClearColor(0x000000, 1.0);
          this.renderer.clear(true, false, false);
          this.skyscapeSystem.render(this.renderer, cubeCam);

          // Pass 1B + 1C: Real A100 Navier-Stokes Hero fluid clouds into their own face MRT,
          // depth-merged with the procedural skyscape (unlimited visible heroes -> 100% seamless cubemap edges!)
          const wsHdr = this.skyscapeSystem.getWeatherSeedUniforms();
          const [faceColorTex, faceDepthTex] = this.renderHeroAndMerge(cubeCam, faceCloudRT, faceHeroRT, faceMergeRT, {
            atmosphere: this.currentSkyAtm,
            sunDir: this.tmpSunDir,
            windOffset: this.skyscapeSystem.getWindOffset(),
            weatherTex: this.skyscapeSystem.getWeatherTexture(),
            seedWeatherOffset: wsHdr.offset,
            seedWeatherScale: wsHdr.scale,
            seedRot: wsHdr.rot,
            density: this.params.density,
            detail: this.params.detail,
            simTime: this.simTime,
            frameIndex: sampleFrame,
            maxPrimarySteps: 72,
            lightSteps: 5,
            lightningIntensity: lightning.intensity,
            lightningDir: lightning.dir,
            dt: 0,
            unlimitedVisible: true,
          });
          hdrFaceMat.uniforms.uCloudTex.value = faceColorTex;
          hdrFaceMat.uniforms.uCloudDepthTex.value = faceDepthTex;

          // Pass 2: Linear HDR sky + cloud composite accumulated into cubeRT face f
          this.renderer.setRenderTarget(cubeRT, f);
          this.renderer.render(hdrFaceScene, cubeCam);
        }
      }

      // Pass 3: Seamless samplerCube -> 360x180 linear Float32 equirectangular projection
      this.renderer.setRenderTarget(equirectRT);
      this.renderer.setClearColor(0x000000, 1.0);
      this.renderer.clear(true, false, false);
      this.renderer.render(equirectScene, cubeCam);

      if (supportsFloat) {
        this.renderer.readRenderTargetPixels(equirectRT, 0, 0, width, height, outFloat);
      } else {
        const bytes = new Uint8Array(width * height * 4);
        this.renderer.readRenderTargetPixels(equirectRT, 0, 0, width, height, bytes);
        for (let i = 0; i < outFloat.length; i++) {
          outFloat[i] = (bytes[i] / 255.0) * faceDecodeScale;
        }
      }
    } finally {
      this.skyscapeSystem.setHdrRenderState(prevSkyState);
      this.heroCloudField.setHdrEncodeScale(prevHeroEncode);
      this.renderer.setRenderTarget(prevTarget, prevCubeFace, prevMipLevel);
      faceCloudRT.dispose();
      faceHeroRT.dispose();
      faceMergeRT.dispose();
      cubeRT.dispose();
      equirectRT.dispose();
      hdrFaceMat.dispose();
      equirectMat.dispose();
      triGeom.dispose();
    }

    return outFloat;
  }

  public updateParams(next: RenderParams): void {
    const prev = this.params;
    const seedChanged = prev.seed !== next.seed;
    const regimeChanged = prev.weatherRegime !== next.weatherRegime;
    const manualTimelapseScrub =
      !next.timelapsePlaying && Math.abs(prev.timelapseProgress - next.timelapseProgress) > 1e-4;

    if (regimeChanged) {
      this.timelapseStormOverride = undefined;
    } else if (manualTimelapseScrub) {
      this.timelapseStormOverride = evaluateWeatherTimelapse(next.timelapseProgress).storminess;
    }

    const visualChanged =
      seedChanged ||
      prev.viewMode !== next.viewMode ||
      prev.preset !== next.preset ||
      prev.manualSun !== next.manualSun ||
      regimeChanged ||
      Math.abs(prev.timeOfDay - next.timeOfDay) > 0.01 ||
      Math.abs(prev.coverage - next.coverage) > 0.004 ||
      Math.abs(prev.breaks - next.breaks) > 0.004 ||
      Math.abs(prev.cloudType - next.cloudType) > 0.004 ||
      Math.abs(prev.sunElevation - next.sunElevation) > 0.05 ||
      Math.abs(prev.sunAzimuth - next.sunAzimuth) > 0.05 ||
      prev.density !== next.density ||
      prev.detail !== next.detail ||
      prev.detailFreq !== next.detailFreq ||
      prev.wispyShear !== next.wispyShear;

    const prevViewMode: ViewMode = prev.viewMode;
    const prevScale = prev.resolutionScale;
    const prevQuality = prev.quality;
    const prevAutoAdapt = prev.autoAdapt;
    const normalizedQuality = normalizeQualityPreset(next.quality);
    const prevMode = prev.cameraMode;
    this.params = { ...next, quality: normalizedQuality };

    let qualityOrScaleChanged =
      prevScale !== next.resolutionScale ||
      prevQuality !== normalizedQuality ||
      prevAutoAdapt !== next.autoAdapt;

    if (!next.autoAdapt) {
      if (this.effectiveQuality !== normalizedQuality || this.dynamicScale !== 1.0) {
        this.effectiveQuality = normalizedQuality;
        this.dynamicScale = 1.0;
        qualityOrScaleChanged = true;
      }
      this.adaptSlowAccum = 0;
      this.adaptFastAccum = 0;
    } else if (!prevAutoAdapt && next.autoAdapt) {
      this.adaptGraceSec = 2.0;
      this.adaptSlowAccum = 0;
      this.adaptFastAccum = 0;
    }

    if (seedChanged) {
      this.skyscapeSystem.applySeed(next.seed);
      this.historyValid = false;
    }
    if (seedChanged || regimeChanged) {
      this.heroCloudField.syncSeedAndRegime(next.seed, next.weatherRegime);
      this.historyValid = false;
    }

    if (prevViewMode !== next.viewMode) {
      this.historyValid = false;
      if (next.viewMode === 'skyscape') {
        void this.heroCloudField.preloadCore();
        this.camera.near = 0.001;
        this.camera.far = 600.0;
        this.camera.fov = this.skyscapeFov;
        this.camera.updateProjectionMatrix();
        this.applySkyscapeCamera();
        if (next.cameraMode === 'fly') {
          this.syncFlyFromCamera();
        }
      } else {
        this.camera.near = 0.01;
        this.camera.far = 320.0;
        this.camera.fov = 46;
        this.camera.updateProjectionMatrix();
        if (next.cameraMode === 'orbit') {
          this.orbitTargetGoal.copy(this.homeOrbitTarget);
          this.orbitDistGoal = this.homeOrbitDist;
          this.orbitPitchGoal = this.homeOrbitPitch;
          this.orbitYawGoal = this.homeOrbitYaw;
          this.applySingleOrbitToCamera();
        } else {
          this.applySingleOrbitToCamera();
          this.syncFlyFromCamera();
        }
      }
      this.emitStats();
    }

    if (visualChanged) {
      this.paramMotion = 1.0;
    }

    if (prevMode !== next.cameraMode) {
      this.switchCameraMode(next.cameraMode);
    }

    this.syncUniforms();
    if (qualityOrScaleChanged || prevViewMode !== next.viewMode) {
      this.handleResize();
    }
  }

  public resetCamera(): void {
    if (this.params.viewMode === 'skyscape') {
      this.skyCamPosGoal.set(0, ALTITUDE_VIEW_PRESETS.below.altitudeKm, 0);
      this.skyLookYawGoal = ALTITUDE_VIEW_PRESETS.below.yawRad;
      this.skyLookPitchGoal = ALTITUDE_VIEW_PRESETS.below.pitchRad;
      this.skyscapeFovGoal = ALTITUDE_VIEW_PRESETS.below.fov;
      if (this.params.cameraMode === 'fly') {
        this.skyCamPos.copy(this.skyCamPosGoal);
        this.skyLookYaw = this.skyLookYawGoal;
        this.skyLookPitch = this.skyLookPitchGoal;
        this.applySkyscapeCamera();
        this.syncFlyFromCamera();
      }
    } else {
      this.orbitTargetGoal.copy(this.homeOrbitTarget);
      this.orbitYawGoal = this.homeOrbitYaw;
      this.orbitPitchGoal = this.homeOrbitPitch;
      this.orbitDistGoal = this.homeOrbitDist;
      if (this.params.cameraMode === 'fly') {
        this.orbitTarget.copy(this.orbitTargetGoal);
        this.orbitYaw = this.orbitYawGoal;
        this.orbitPitch = this.orbitPitchGoal;
        this.orbitDist = this.orbitDistGoal;
        this.applySingleOrbitToCamera();
        this.syncFlyFromCamera();
      }
    }
    this.historyValid = false;
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.unbindEvents();

    this.heroCloudField.dispose();
    this.skyscapeSystem.dispose();
    this.emptyVolumeTex.dispose();
    for (const tex of this.volumeCache.values()) {
      tex.dispose();
    }
    this.volumeCache.clear();
    this.volumeCacheBytes.clear();
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    for (const q of this.gpuQueries) {
      gl.deleteQuery(q);
    }
    this.gpuQueries.length = 0;
    this.cloudRT.dispose();
    this.historyRTs[0].dispose();
    this.historyRTs[1].dispose();
    this.skyCloudRT.dispose();
    this.heroCloudRT.dispose();
    this.mergedCloudRT.dispose();
    this.heroMergeMesh.geometry.dispose();
    this.heroMergeMaterial.dispose();
    this.skyHistoryRTs[0].dispose();
    this.skyHistoryRTs[1].dispose();
    this.godRaysRT.dispose();
    this.sharedBoxGeom.dispose();
    this.cloudMaterial.dispose();
    this.resolveMesh.geometry.dispose();
    this.resolveMaterial.dispose();
    this.skyResolveMesh.geometry.dispose();
    this.skyResolveMaterial.dispose();
    this.godRaysMesh.geometry.dispose();
    this.godRaysMaterial.dispose();
    this.compositeMesh.geometry.dispose();
    this.compositeMaterial.dispose();
    this.renderer.dispose();
  }

  private syncUniforms(): void {
    const quality = QUALITY_CONFIG[this.effectiveQuality];
    const isSkyscape = this.params.viewMode === 'skyscape';

    const singleLook = WEATHER_PRESETS[this.params.preset];
    if (isSkyscape) {
      this.currentSkyAtm = evaluateWeatherAtmosphere(
        {
          regime: this.params.weatherRegime,
          timeOfDay: this.params.timeOfDay,
          sunElevationDeg: this.params.sunElevation,
          sunAzimuthDeg: this.params.sunAzimuth,
          manualSun: this.params.manualSun,
          coverage: this.params.coverage,
          breaks: this.params.breaks,
          cloudType: this.params.cloudType,
        },
        this.timelapseStormOverride
      );
    }

    const sunElevDeg = isSkyscape
      ? this.currentSkyAtm.sunElevationDeg
      : this.params.sunElevation;
    const sunAzDeg = isSkyscape
      ? this.currentSkyAtm.sunAzimuthDeg
      : this.params.sunAzimuth;
    const el = sunElevDeg * DEG2RAD;
    const az = sunAzDeg * DEG2RAD;
    this.tmpSunDir
      .set(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az))
      .normalize();

    const activeLook = isSkyscape ? this.currentSkyAtm : singleLook;

    if (isSkyscape) {
      // Dirty-flagged Skyscape atmosphere sync (zero per-frame redundant uniform uploads!)
      this.skyscapeSystem.syncAtmosphere({
        atmosphere: this.currentSkyAtm,
        sunDir: this.tmpSunDir,
        density: this.params.density,
        detail: this.params.detail,
        quality: {
          maxSteps: quality.skySteps,
          lightSteps: quality.skyLight,
        },
      });
    } else {
      // Single-mode cloud uniforms (100% preserved)
      const cu = this.cloudMaterial.uniforms;
      cu.uSunDir.value.copy(this.tmpSunDir);
      cu.uSunColor.value.set(...singleLook.sunColor);
      cu.uSunIntensity.value = singleLook.sunIntensity;
      cu.uSkyZenith.value.set(...singleLook.skyZenith);
      cu.uSkyHorizon.value.set(...singleLook.skyHorizon);
      cu.uAmbientTop.value.set(...singleLook.ambientTop);
      cu.uAmbientBottom.value.set(...singleLook.ambientBottom);
      cu.uOvercast.value = singleLook.overcast;
      cu.uTurbidity.value = singleLook.turbidity;
      cu.uDensity.value = this.params.density;
      cu.uDetail.value = this.params.detail;
      cu.uDetailFreq.value = this.params.detailFreq;
      cu.uWispyShear.value = this.params.wispyShear;
      cu.uPrimarySteps.value = quality.primary;
      cu.uLightSteps.value = quality.light;
      cu.uOpacityScale.value = 1.0;
    }

    // Temporal resolve depth range
    this.resolveMaterial.uniforms.uDepthRange.value = isSkyscape
      ? SKYSCAPE_DEPTH_RANGE_KM
      : SINGLE_DEPTH_RANGE;

    // Full-screen atmospheric sky & composite uniforms
    const su = this.compositeMaterial.uniforms;
    su.uSunDir.value.copy(this.tmpSunDir);
    su.uSunColor.value.set(...activeLook.sunColor);
    su.uSkyZenith.value.set(...activeLook.skyZenith);
    su.uSkyHorizon.value.set(...activeLook.skyHorizon);
    su.uGroundColor.value.set(...activeLook.groundColor);
    su.uTurbidity.value = activeLook.turbidity;
    su.uOvercast.value = activeLook.overcast;
    su.uExposure.value = activeLook.exposure;
    su.uSkyscapeMode.value = isSkyscape ? 1.0 : 0.0;
    su.uCirrusAmount.value = 0.78;
    su.uStorminess.value = isSkyscape ? this.currentSkyAtm.storminess : 0.0;
    su.uOceanQuality.value = quality.oceanQuality;
    if (isSkyscape) {
      const ws = this.skyscapeSystem.getWeatherSeedUniforms();
      su.uWeatherTex.value = this.skyscapeSystem.getWeatherTexture();
      su.uWindOffset.value = this.skyscapeSystem.getWindOffset();
      su.uWindDir.value.copy(this.skyscapeSystem.getWindDir());
      su.uWindSpeed.value = this.params.windSpeed;
      su.uSeedWeatherOffset.value.copy(ws.offset);
      su.uSeedWeatherScale.value = ws.scale;
      su.uSeedRot.value.copy(ws.rot);
      su.uCoverage.value = this.currentSkyAtm.coverage;
      su.uBreaks.value = this.currentSkyAtm.breaks;
      su.uLayerBase.value = this.currentSkyAtm.layerBaseKm;
      su.uLayerThickness.value = this.currentSkyAtm.layerThicknessKm;
    }
  }

  private switchCameraMode(mode: CameraMode): void {
    this.keys.clear();
    if (mode === 'fly') {
      this.syncFlyFromCamera();
    } else if (this.params.viewMode === 'skyscape') {
      this.skyCamPos.copy(this.camera.position);
      this.skyCamPosGoal.copy(this.camera.position);
      this.tmpEuler.setFromQuaternion(this.camera.quaternion, 'YXZ');
      this.skyLookYaw = this.skyLookYawGoal = this.tmpEuler.y;
      this.skyLookPitch = this.skyLookPitchGoal = THREE.MathUtils.clamp(
        this.tmpEuler.x,
        -1.45,
        1.45
      );
    } else {
      this.camera.getWorldDirection(this.tmpForward);
      const dist = Math.max(0.5, Math.min(4.5, this.camera.position.length()));
      this.orbitTarget.copy(this.camera.position).addScaledVector(this.tmpForward, dist);
      this.orbitTargetGoal.copy(this.orbitTarget);

      const offset = this.camera.position.clone().sub(this.orbitTarget);
      this.orbitDist = this.orbitDistGoal = Math.max(0.15, Math.min(9.0, offset.length()));
      this.orbitPitch = this.orbitPitchGoal = Math.asin(
        THREE.MathUtils.clamp(offset.y / this.orbitDist, -0.99, 0.99)
      );
      this.orbitYaw = this.orbitYawGoal = Math.atan2(offset.x, offset.z);
    }
  }

  private syncFlyFromCamera(): void {
    this.flyPos.copy(this.camera.position);
    this.flyVel.set(0, 0, 0);
    this.tmpEuler.setFromQuaternion(this.camera.quaternion, 'YXZ');
    this.flyYaw = this.flyYawGoal = this.tmpEuler.y;
    this.flyPitch = this.flyPitchGoal = THREE.MathUtils.clamp(this.tmpEuler.x, -1.48, 1.48);
  }

  private applySingleOrbitToCamera(): void {
    const cosP = Math.cos(this.orbitPitch);
    const x = this.orbitTarget.x + this.orbitDist * cosP * Math.sin(this.orbitYaw);
    const y = this.orbitTarget.y + this.orbitDist * Math.sin(this.orbitPitch);
    const z = this.orbitTarget.z + this.orbitDist * cosP * Math.cos(this.orbitYaw);
    this.camera.position.set(x, y, z);
    this.camera.lookAt(this.orbitTarget);
  }

  private applySkyscapeCamera(): void {
    this.camera.position.copy(this.skyCamPos);
    this.tmpEuler.set(this.skyLookPitch, this.skyLookYaw, 0, 'YXZ');
    this.camera.quaternion.setFromEuler(this.tmpEuler);
  }

  private advanceDynamicWeather(dt: number): void {
    if (this.params.viewMode !== 'skyscape') return;

    // 1. Continuous Weather Timelapse (Clear -> Growing Cumulus -> Broken Holes -> Dense Overcast)
    if (this.params.timelapsePlaying) {
      const cycleRate = 0.036 * this.params.timelapseSpeed; // ~28s full cycle at 1.0x
      const nextProgress = (this.params.timelapseProgress + dt * cycleRate) % 1.0;
      const sample = evaluateWeatherTimelapse(nextProgress);

      this.params.timelapseProgress = nextProgress;
      this.params.coverage = sample.coverage;
      this.params.breaks = sample.breaks;
      this.params.cloudType = sample.cloudType;
      this.timelapseStormOverride = sample.storminess;
      if (this.params.timelapseSyncSun) {
        this.params.timeOfDay = sample.timeOfDay;
      }

      this.syncUniforms();
      this.paramMotion = Math.max(this.paramMotion, 0.32);

      this.timelapseEmitAccum += dt;
      if (this.onTimelapseSync && this.timelapseEmitAccum >= 0.14) {
        this.timelapseEmitAccum = 0;
        this.onTimelapseSync({
          progress: nextProgress,
          coverage: sample.coverage,
          breaks: sample.breaks,
          cloudType: sample.cloudType,
          timeOfDay: this.params.timelapseSyncSun ? sample.timeOfDay : undefined,
        });
      }
    }

    // 2. Zero-alloc per-frame Skyscape advance (wind advection, pixel-centered rays -> zero border strobe!)
    this.skySubPixelOffset.set(0, 0);

    this.skyscapeSystem.stepFrame({
      windSpeed: this.params.windSpeed,
      storminess: this.currentSkyAtm.storminess,
      fullRes: this.skyFullRes,
      subPixelOffset: this.skySubPixelOffset,
      dt,
      simTime: this.simTime,
      frameIndex: this.skyFrameCounter,
    });
  }

  private pollGpuTimer(gl: WebGL2RenderingContext): void {
    const ext = this.gpuTimerExt;
    if (!ext || this.gpuQueries.length === 0) return;
    const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT) as boolean;
    while (this.gpuQueries.length > 0) {
      const oldest = this.gpuQueries[0];
      const available = gl.getQueryParameter(oldest, gl.QUERY_RESULT_AVAILABLE) as boolean;
      if (!available) break;
      this.gpuQueries.shift();
      if (!disjoint) {
        const ns = gl.getQueryParameter(oldest, gl.QUERY_RESULT) as number;
        const ms = ns * 1e-6;
        if (ms > 0.01 && ms < 200) {
          this.currentGpuMs =
            this.currentGpuMs === null ? ms : this.currentGpuMs * 0.85 + ms * 0.15;
        }
      }
      gl.deleteQuery(oldest);
    }
  }

  private beginGpuTimer(gl: WebGL2RenderingContext): void {
    const ext = this.gpuTimerExt;
    if (!ext || this.gpuQueryActive || this.gpuQueries.length >= 4) return;
    const q = gl.createQuery();
    if (!q) return;
    gl.beginQuery(ext.TIME_ELAPSED_EXT, q);
    this.gpuQueries.push(q);
    this.gpuQueryActive = true;
  }

  private endGpuTimer(gl: WebGL2RenderingContext): void {
    const ext = this.gpuTimerExt;
    if (!ext || !this.gpuQueryActive) return;
    gl.endQuery(ext.TIME_ELAPSED_EXT);
    this.gpuQueryActive = false;
  }

  private updateAdaptivePerformance(rawDtMs: number, dt: number): void {
    if (!this.params.autoAdapt) return;
    if (this.adaptGraceSec > 0) {
      this.adaptGraceSec = Math.max(0, this.adaptGraceSec - dt);
      return;
    }

    const clampedMs = Math.min(rawDtMs, 100);
    this.emaFrameMs = this.emaFrameMs * 0.92 + clampedMs * 0.08;
    const gpuStruggling = this.currentGpuMs !== null && this.currentGpuMs > 18.0;
    const frameStruggling = this.emaFrameMs > 23.5; // < ~42.5 fps sustained

    if (frameStruggling || gpuStruggling) {
      this.adaptSlowAccum += dt;
      this.adaptFastAccum = 0;

      if (this.adaptSlowAccum >= 2.2) {
        this.adaptSlowAccum = 0;
        if (this.dynamicScale > 0.86) {
          this.dynamicScale = 0.85;
          this.adaptGraceSec = 2.0;
          this.handleResize();
          return;
        }
        if (this.dynamicScale > 0.76) {
          this.dynamicScale = 0.75;
          this.adaptGraceSec = 2.0;
          this.handleResize();
          return;
        }
        // Only drop quality tier if still struggling (< 38 fps) after dynamic scale hit 0.75
        if (this.emaFrameMs > 26.5 || (this.currentGpuMs !== null && this.currentGpuMs > 21.0)) {
          const nextTier: QualityPreset | null =
            this.effectiveQuality === 'ultra'
              ? 'high'
              : this.effectiveQuality === 'high'
                ? 'medium'
                : this.effectiveQuality === 'medium'
                  ? 'low'
                  : null;
          if (nextTier) {
            this.effectiveQuality = nextTier;
            this.dynamicScale = 1.0;
            this.adaptGraceSec = 2.8;
            this.syncUniforms();
            this.handleResize();
          }
        }
      }
    } else if (
      this.dynamicScale < 0.99 &&
      this.emaFrameMs < 13.0 &&
      (this.currentGpuMs === null || this.currentGpuMs < 9.5)
    ) {
      this.adaptFastAccum += dt;
      this.adaptSlowAccum = 0;
      if (this.adaptFastAccum >= 4.0) {
        this.adaptFastAccum = 0;
        this.dynamicScale = this.dynamicScale < 0.80 ? 0.85 : 1.0;
        this.adaptGraceSec = 2.5;
        this.handleResize();
      }
    } else {
      this.adaptSlowAccum = Math.max(0, this.adaptSlowAccum - dt * 0.5);
      this.adaptFastAccum = Math.max(0, this.adaptFastAccum - dt * 0.5);
    }
  }

  private tick = (now: number): void => {
    if (this.disposed || this.pausedByVisibility || this.contextLost) return;
    this.rafId = requestAnimationFrame(this.tick);
    const cpuStart = performance.now();

    const rawDtMs = Math.max(1, now - this.lastTime);
    const dt = Math.min(rawDtMs * 0.001, 0.05);
    this.lastTime = now;

    this.simTime += dt;
    this.frameIndex = (this.frameIndex + 1) & 15;
    this.skyFrameCounter = (this.skyFrameCounter + 1) & 63;
    if (this.params.viewMode === 'single') {
      this.cloudMaterial.uniforms.uTime.value = this.simTime;
      this.cloudMaterial.uniforms.uFrameIndex.value = this.frameIndex;
    }

    this.updateAdaptivePerformance(rawDtMs, dt);

    this.fpsFrames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.35) {
      this.currentFps = Math.round(this.fpsFrames / this.fpsAccum);
      this.fpsFrames = 0;
      this.fpsAccum = 0;
      this.emitStats();
    }

    const damp = 1 - Math.exp(-10 * dt);

    if (this.params.cameraMode === 'orbit') {
      if (this.params.viewMode === 'skyscape') {
        if (this.params.turntable && this.draggingButton === null) {
          this.skyLookYawGoal += 0.085 * dt;
        }
        // Smooth 1-tap Cloud Cruise (works on phone & desktop without needing keyboard!)
        if (this.params.autoFly) {
          this.camera.getWorldDirection(this.tmpForward);
          this.skyCamPosGoal.addScaledVector(this.tmpForward, 0.72 * dt);
          this.skyCamPosGoal.y = THREE.MathUtils.clamp(this.skyCamPosGoal.y, 0.002, 11.5);
        }
        this.skyCamPos.lerp(this.skyCamPosGoal, damp);
        this.skyLookYaw += (this.skyLookYawGoal - this.skyLookYaw) * damp;
        this.skyLookPitch += (this.skyLookPitchGoal - this.skyLookPitch) * damp;
        const prevFov = this.skyscapeFov;
        this.skyscapeFov += (this.skyscapeFovGoal - this.skyscapeFov) * damp;
        if (Math.abs(this.skyscapeFov - prevFov) > 0.005) {
          this.camera.fov = this.skyscapeFov;
          this.camera.updateProjectionMatrix();
          this.paramMotion = Math.max(this.paramMotion, 0.65);
        }
        this.applySkyscapeCamera();
      } else {
        if (this.params.turntable && this.draggingButton === null) {
          this.orbitYawGoal += 0.14 * dt;
        }
        this.orbitYaw += (this.orbitYawGoal - this.orbitYaw) * damp;
        this.orbitPitch += (this.orbitPitchGoal - this.orbitPitch) * damp;
        this.orbitDist += (this.orbitDistGoal - this.orbitDist) * damp;
        this.orbitTarget.lerp(this.orbitTargetGoal, damp);
        this.applySingleOrbitToCamera();
      }
    } else {
      // Smooth flight controls (Aircraft-ready in Skyscape: ~0.95 km/s cruise, ~3.4 km/s Shift boost!)
      this.flyYaw += (this.flyYawGoal - this.flyYaw) * Math.min(1, 1 - Math.exp(-18 * dt));
      this.flyPitch += (this.flyPitchGoal - this.flyPitch) * Math.min(1, 1 - Math.exp(-18 * dt));
      this.tmpEuler.set(this.flyPitch, this.flyYaw, 0, 'YXZ');
      this.camera.quaternion.setFromEuler(this.tmpEuler);

      this.camera.getWorldDirection(this.tmpForward);
      this.tmpRight.crossVectors(this.tmpForward, this.tmpUp).normalize();
      this.tmpMove.set(0, 0, 0);

      if (this.keys.has('KeyW') || this.keys.has('ArrowUp') || this.params.autoFly) this.tmpMove.add(this.tmpForward);
      if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) this.tmpMove.sub(this.tmpForward);
      if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) this.tmpMove.add(this.tmpRight);
      if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) this.tmpMove.sub(this.tmpRight);
      if (this.keys.has('Space') || this.keys.has('KeyE')) this.tmpMove.y += 1;
      if (this.keys.has('KeyC') || this.keys.has('ControlLeft')) this.tmpMove.y -= 1;

      const isSky = this.params.viewMode === 'skyscape';
      const sprint = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? (isSky ? 3.5 : 2.5) : 1.0;
      const baseSpeed = isSky ? 0.95 : 1.15;
      if (this.tmpMove.lengthSq() > 1e-5) {
        this.tmpMove.normalize().multiplyScalar(baseSpeed * sprint);
      }

      const velDamp = 1 - Math.exp(-8.5 * dt);
      this.flyVel.lerp(this.tmpMove, velDamp);
      this.flyPos.addScaledVector(this.flyVel, dt);
      if (isSky) {
        this.flyPos.y = THREE.MathUtils.clamp(this.flyPos.y, 0.002, 18.0);
        this.skyCamPos.copy(this.flyPos);
        this.skyCamPosGoal.copy(this.flyPos);
      }
      this.camera.position.copy(this.flyPos);
    }

    this.camera.updateMatrixWorld();
    this.camera.matrixWorldInverse.copy(this.camera.matrixWorld).invert();
    this.renderFrameInternal(dt);
    this.updateSunScreenProjection(now);

    const cpuElapsed = performance.now() - cpuStart;
    this.currentCpuMs = this.currentCpuMs * 0.9 + cpuElapsed * 0.1;
  };

  /** Projects the 3D sun direction onto CSS screen pixels so users can grab & drag the sun directly! */
  private updateSunScreenProjection(now: number): void {
    if (!this.onSunScreenUpdate) return;
    // Project a distant point along uSunDir relative to the camera
    this.tmpSunProj.copy(this.camera.position).addScaledVector(this.tmpSunDir, 100.0);
    this.tmpSunProj.project(this.camera);

    // Check if sun is in front of camera (dot > 0.05) and inside NDC bounds
    this.camera.getWorldDirection(this.tmpForward);
    const inFront = this.tmpForward.dot(this.tmpSunDir) > 0.08;
    const width = Math.max(1, this.viewportWidth);
    const height = Math.max(1, this.viewportHeight);
    const sx = (this.tmpSunProj.x * 0.5 + 0.5) * width;
    const sy = (-this.tmpSunProj.y * 0.5 + 0.5) * height;
    const onScreen =
      inFront &&
      this.tmpSunProj.z >= -1 &&
      this.tmpSunProj.z <= 1 &&
      sx >= -60 &&
      sx <= width + 60 &&
      sy >= -60 &&
      sy <= height + 60;

    const changed =
      onScreen !== this.sunScreenVisible ||
      Math.abs(sx - this.sunScreenX) > 0.5 ||
      Math.abs(sy - this.sunScreenY) > 0.5;

    this.sunScreenX = sx;
    this.sunScreenY = sy;
    this.sunScreenVisible = onScreen;

    if (changed || this.grabbingSun || now - this.lastSunEmitTime > 120) {
      this.lastSunEmitTime = now;
      this.onSunScreenUpdate({
        x: sx,
        y: sy,
        visible: onScreen,
        dragging: this.grabbingSun,
        hovering: this.hoveringSun,
      });
    }
  }

  /** Converts a screen pointer (clientX, clientY) directly into an exact 3D sun direction (elevation & azimuth) */
  private setSunFromPointer(clientX: number, clientY: number): void {
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ndcY = -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;

    this.tmpRayNdc.set(ndcX, ndcY, 1.0, 1.0).applyMatrix4(this.camera.projectionMatrixInverse);
    this.tmpRayView.set(this.tmpRayNdc.x, this.tmpRayNdc.y, this.tmpRayNdc.z).divideScalar(this.tmpRayNdc.w).normalize();
    this.tmpRayWorld.copy(this.tmpRayView).transformDirection(this.camera.matrixWorld).normalize();

    const rawElev = Math.asin(THREE.MathUtils.clamp(this.tmpRayWorld.y, -0.999, 0.999)) / DEG2RAD;
    const nextEl = THREE.MathUtils.clamp(rawElev, -6, 82);
    const nextAz = (((Math.atan2(this.tmpRayWorld.x, this.tmpRayWorld.z) / DEG2RAD) % 360) + 360) % 360;

    this.params.manualSun = true;
    this.params.sunElevation = nextEl;
    this.params.sunAzimuth = nextAz;
    this.paramMotion = 1.0;
    this.syncUniforms();
    this.onSunDrag?.(nextEl, nextAz);
  }

  private isPointerOnSun(clientX: number, clientY: number): boolean {
    if (!this.sunScreenVisible) return false;
    const hitRadius = this.isCompactMobile ? 52 : 44;
    return Math.hypot(clientX - this.sunScreenX, clientY - this.sunScreenY) <= hitRadius;
  }

  /** Updates projected screen-space sun UV & runs quarter-res crepuscular rays pass when sun is visible */
  private renderCrepuscularRaysPass(cloudTex: THREE.Texture): void {
    const su = this.compositeMaterial.uniforms;
    su.uViewportAspect.value = this.viewportAspect;
    if (!QUALITY_CONFIG[this.effectiveQuality].godRays) {
      su.uSunScreenWeight.value = 0.0;
      return;
    }
    const cloudPresence =
      this.params.viewMode === 'skyscape'
        ? THREE.MathUtils.smoothstep(this.currentSkyAtm.coverage, 0.02, 0.24)
        : 1.0;
    su.uCloudPresence.value = cloudPresence;

    this.camera.getWorldDirection(this.tmpForward);
    const sunDotFwd = this.tmpForward.dot(this.tmpSunDir);
    if (sunDotFwd > 0.04 && cloudPresence > 0.002 && this.tmpSunDir.y > -0.045) {
      this.tmpSunProj.copy(this.camera.position).addScaledVector(this.tmpSunDir, 100.0);
      this.tmpSunProj.project(this.camera);
      const uvX = this.tmpSunProj.x * 0.5 + 0.5;
      const uvY = this.tmpSunProj.y * 0.5 + 0.5;
      su.uSunScreenUv.value.set(uvX, uvY);

      const edgeDist = Math.max(0.0, -uvX, uvX - 1.0, -uvY, uvY - 1.0);
      const offscreenFade = 1.0 - THREE.MathUtils.smoothstep(edgeDist, 0.08, 0.55);
      const fwdFade = THREE.MathUtils.smoothstep(sunDotFwd, 0.06, 0.30);
      const weight = offscreenFade * fwdFade;
      su.uSunScreenWeight.value = weight;

      if (weight > 0.002) {
        const gru = this.godRaysMaterial.uniforms;
        gru.uCloudTex.value = cloudTex;
        gru.uSunScreenUv.value.set(uvX, uvY);
        gru.uViewportAspect.value = this.viewportAspect;
        gru.uFrameIndex.value = this.frameIndex;
        this.renderer.setRenderTarget(this.godRaysRT);
        this.renderer.render(this.godRaysScene, this.camera);
      }
    } else {
      su.uSunScreenWeight.value = 0.0;
    }
  }

  private renderFrameInternal(dt: number): void {
    this.advanceDynamicWeather(dt);

    let motionFactor = 0.0;
    if (this.historyValid) {
      const posDelta = this.camera.position.distanceTo(this.prevCamPos);
      const rotDot = Math.min(1.0, Math.abs(this.camera.quaternion.dot(this.prevCamQuat)));
      const rotAngle = Math.sqrt(Math.max(0, 1.0 - rotDot));
      // Pure rotation has exact reprojection in Skyscape (no parallax), so keep rotational damping mild;
      // translation parallax & parameter changes still tighten TAA quickly to prevent ghosting.
      const posWeight = this.params.viewMode === 'skyscape' ? 1.8 : 5.0;
      const rotWeight = this.params.viewMode === 'skyscape' ? 4.5 : 14.0;
      const camMotion = Math.min(1.0, posDelta * posWeight + rotAngle * rotWeight);
      motionFactor = Math.min(1.0, Math.max(camMotion, this.paramMotion));
    }
    this.paramMotion *= Math.exp(-14.0 * Math.max(dt, 0.016));
    if (this.paramMotion < 0.01) this.paramMotion = 0.0;

    const readIdx = this.historyIdx;
    const writeIdx = 1 - this.historyIdx;
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (dt > 0) {
      this.pollGpuTimer(gl);
      this.beginGpuTimer(gl);
    }

    if (this.params.viewMode === 'skyscape') {
      const quality = QUALITY_CONFIG[this.effectiveQuality];
      // Yield foreground procedural ring to real Colab A100 Navier-Stokes hero clouds once streamed
      const heroClearKm = this.heroCloudField.getActiveClearRadiusKm(
        this.currentSkyAtm.coverage,
        this.camera.position.y
      );
      this.skyscapeSystem.setHeroClearRadius(heroClearKm);

      // Pass 1A (Skyscape): Distant 285 km procedural clouds + solid Overcast strata
      this.renderer.setRenderTarget(this.skyCloudRT);
      this.renderer.setClearColor(0x000000, 1.0);
      this.renderer.clear(true, false, false);
      this.skyscapeSystem.render(this.renderer, this.camera);

      // Pass 1B + 1C (Hybrid Hero Field): Real A100 Navier-Stokes fluid volumes rendered into their own
      // MRT, then depth-sorted against the Skyscape MRT (true occlusion, zero X-ray bleed)
      const lightning = this.skyscapeSystem.getLightningState();
      const ws = this.skyscapeSystem.getWeatherSeedUniforms();
      const [curCloudTex, curDepthTex] = this.renderHeroAndMerge(
        this.camera,
        this.skyCloudRT,
        this.heroCloudRT,
        this.mergedCloudRT,
        {
          atmosphere: this.currentSkyAtm,
          sunDir: this.tmpSunDir,
          windOffset: this.skyscapeSystem.getWindOffset(),
          weatherTex: this.skyscapeSystem.getWeatherTexture(),
          seedWeatherOffset: ws.offset,
          seedWeatherScale: ws.scale,
          seedRot: ws.rot,
          density: this.params.density,
          detail: this.params.detail,
          simTime: this.simTime,
          frameIndex: this.skyFrameCounter,
          maxPrimarySteps: quality.heroMaxSteps,
          lightSteps: quality.heroLightSteps,
          maxVisible: quality.maxHeroes,
          lightningIntensity: lightning.intensity,
          lightningDir: lightning.dir,
          dt,
        }
      );

      // Pass 2 (Skyscape): Full-resolution temporal reconstruction + wind-compensated 3x3 AABB clamping
      const sru = this.skyResolveMaterial.uniforms;
      sru.uCurrentCloud.value = curCloudTex;
      sru.uCurrentDepth.value = curDepthTex;
      sru.uHistoryCloud.value = this.skyHistoryRTs[readIdx].texture;
      sru.uSubPixelCoord.value.copy(this.skySubPixelOffset);
      sru.uWindDelta.value.copy(this.skyscapeSystem.getWindDelta());
      sru.uInvProjection.value.copy(this.camera.projectionMatrixInverse);
      sru.uCameraWorld.value.copy(this.camera.matrixWorld);
      sru.uPrevViewProj.value.copy(this.prevViewProj);
      sru.uMotionFactor.value = motionFactor;
      sru.uHistoryReset.value = this.historyValid ? 0.0 : 1.0;

      this.renderer.setRenderTarget(this.skyHistoryRTs[writeIdx]);
      this.renderer.render(this.skyResolveScene, this.camera);

      // Pass 2.5: Quarter-res crepuscular rays (God Rays, <= 0.4 ms GPU; skipped in Low tier)
      this.renderCrepuscularRaysPass(this.skyHistoryRTs[writeIdx].texture);

      // Pass 3: Full-resolution physical atmosphere + photorealistic ocean + HDR volumetric composite
      const su = this.compositeMaterial.uniforms;
      su.uCloudTex.value = this.skyHistoryRTs[writeIdx].texture;
      su.uCloudDepthTex.value = curDepthTex;
      su.uDepthRange.value = SKYSCAPE_DEPTH_RANGE_KM;
      su.uInvProjection.value.copy(this.camera.projectionMatrixInverse);
      su.uCameraWorld.value.copy(this.camera.matrixWorld);
      su.uTime.value = this.simTime;
      su.uPixelAngle.value =
        (2.0 * Math.tan(this.camera.fov * 0.5 * DEG2RAD)) / Math.max(this.tmpDrawSize.y, 1);

      this.renderer.setRenderTarget(null);
      this.renderer.render(this.compositeScene, this.camera);
    } else {
      // Single-volume mode (100% preserved)
      this.renderer.setRenderTarget(this.cloudRT);
      this.renderer.setClearColor(0x000000, 1.0);
      this.renderer.clear(true, false, false);

      const quality = QUALITY_CONFIG[this.effectiveQuality];
      const closeBoost = THREE.MathUtils.clamp((2.2 - this.orbitDist) / 1.4, 0.0, 1.0);
      this.cloudMaterial.uniforms.uPrimarySteps.value = Math.min(
        118,
        Math.round(quality.primary * (1.0 + 0.35 * closeBoost))
      );
      this.cloudMaterial.uniforms.uZoomScale.value = 1.0 + 0.85 * closeBoost;
      this.renderer.render(this.cloudScene, this.camera);

      const ru = this.resolveMaterial.uniforms;
      ru.uHistoryCloud.value = this.historyRTs[readIdx].texture;
      ru.uInvProjection.value.copy(this.camera.projectionMatrixInverse);
      ru.uCameraWorld.value.copy(this.camera.matrixWorld);
      ru.uPrevViewProj.value.copy(this.prevViewProj);
      ru.uMotionFactor.value = motionFactor;
      ru.uHistoryReset.value = this.historyValid ? 0.0 : 1.0;

      this.renderer.setRenderTarget(this.historyRTs[writeIdx]);
      this.renderer.render(this.resolveScene, this.camera);

      this.renderCrepuscularRaysPass(this.historyRTs[writeIdx].texture);

      const su = this.compositeMaterial.uniforms;
      su.uCloudTex.value = this.historyRTs[writeIdx].texture;
      su.uCloudDepthTex.value = this.cloudRT.textures[1];
      su.uDepthRange.value = SINGLE_DEPTH_RANGE;
      su.uInvProjection.value.copy(this.camera.projectionMatrixInverse);
      su.uCameraWorld.value.copy(this.camera.matrixWorld);

      this.renderer.setRenderTarget(null);
      this.renderer.render(this.compositeScene, this.camera);
    }

    if (dt > 0) {
      this.endGpuTimer(gl);
    }

    this.historyIdx = writeIdx;
    this.historyValid = true;
    this.prevViewProj.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
    this.prevCamPos.copy(this.camera.position);
    this.prevCamQuat.copy(this.camera.quaternion);
    if (dt === 0) {
      this.skyFrameCounter = (this.skyFrameCounter + 1) & 63;
      this.frameIndex = (this.frameIndex + 1) & 15;
    }
  }

  private emitStats(): void {
    if (!this.onStats) return;
    this.onStats(this.getStatsSnapshot());
  }

  private handleResize = (): void => {
    const width = Math.max(1, window.innerWidth);
    const height = Math.max(1, window.innerHeight);
    this.viewportWidth = width;
    this.viewportHeight = height;

    const quality = QUALITY_CONFIG[this.effectiveQuality];
    const effScale = this.params.resolutionScale * this.dynamicScale;
    const rawDpr = Math.min(window.devicePixelRatio || 1, this.isCompactMobile ? Math.min(quality.maxDpr, 1.35) : quality.maxDpr);

    // Pixel-budget DPR cap prevents 4K/Retina displays from running full-screen Composite at 8.3M+ pixels on modest GPUs,
    // while keeping 1080p & 1440p monitors 100% native crisp in High!
    let targetDpr = rawDpr * effScale;
    const projectedPixels = width * height * targetDpr * targetDpr;
    if (projectedPixels > quality.maxOutputPixels) {
      targetDpr = Math.sqrt(quality.maxOutputPixels / Math.max(1, width * height));
    }
    targetDpr = Math.max(0.5, targetDpr);

    this.renderer.setPixelRatio(targetDpr);
    this.renderer.setSize(width, height, false);
    this.renderer.getDrawingBufferSize(this.tmpDrawSize);

    const isSky = this.params.viewMode === 'skyscape';

    if (!isSky) {
      const rtDpr = Math.min(rawDpr, 1.35);
      const rtScale = quality.rtScale * effScale * rtDpr;
      const rtW = Math.max(64, Math.round(width * rtScale));
      const rtH = Math.max(64, Math.round(height * rtScale));
      this.cloudRT.setSize(rtW, rtH);
      this.historyRTs[0].setSize(rtW, rtH);
      this.historyRTs[1].setSize(rtW, rtH);
      this.resolveMaterial.uniforms.uCloudRes.value.set(rtW, rtH);

      // Shrink inactive Skyscape RTs to 1x1 (saves ~45 MB VRAM in Single mode!)
      this.skyCloudRT.setSize(1, 1);
      this.heroCloudRT.setSize(1, 1);
      this.mergedCloudRT.setSize(1, 1);
      this.heroRtAllocatedW = 1;
      this.heroRtAllocatedH = 1;
      this.skyHistoryRTs[0].setSize(1, 1);
      this.skyHistoryRTs[1].setSize(1, 1);
    } else {
      // Shrink inactive Single-mode RTs to 1x1 (saves ~40 MB VRAM in Skyscape mode!)
      this.cloudRT.setSize(1, 1);
      this.historyRTs[0].setSize(1, 1);
      this.historyRTs[1].setSize(1, 1);

      // Skyscape continuous sub-resolution volumetric RT + matched TAA history RTs
      const rawW = this.tmpDrawSize.x * quality.skyScale;
      const rawH = this.tmpDrawSize.y * quality.skyScale;
      const maxRaw = Math.max(rawW, rawH, 1);
      const cappedEdge = Math.round(quality.skyMaxEdge * this.dynamicScale);
      const cap = maxRaw > cappedEdge ? cappedEdge / maxRaw : 1.0;
      const skyW = Math.max(128, Math.round(rawW * cap));
      const skyH = Math.max(128, Math.round(rawH * cap));

      this.skyFullRes.set(skyW, skyH);
      this.skyCloudRT.setSize(skyW, skyH);
      if (this.heroCloudField.isReady()) {
        this.heroCloudRT.setSize(skyW, skyH);
        this.mergedCloudRT.setSize(skyW, skyH);
        this.heroRtAllocatedW = skyW;
        this.heroRtAllocatedH = skyH;
      } else {
        this.heroCloudRT.setSize(1, 1);
        this.mergedCloudRT.setSize(1, 1);
        this.heroRtAllocatedW = 1;
        this.heroRtAllocatedH = 1;
      }
      this.skyHistoryRTs[0].setSize(skyW, skyH);
      this.skyHistoryRTs[1].setSize(skyW, skyH);
      this.skyResolveMaterial.uniforms.uQuarterRes.value.set(skyW, skyH);
      this.skyResolveMaterial.uniforms.uFullRes.value.set(skyW, skyH);
    }

    // Quarter-resolution crepuscular rays RT (RGBA8, shrunk to 1x1 in Low tier)
    if (quality.godRays) {
      const rayW = Math.max(96, Math.min(384, Math.round(this.tmpDrawSize.x * 0.20)));
      const rayH = Math.max(64, Math.min(216, Math.round(this.tmpDrawSize.y * 0.20)));
      this.godRaysRT.setSize(rayW, rayH);
      this.compositeMaterial.uniforms.uGodRaysTexel.value.set(1 / rayW, 1 / rayH);
    } else {
      this.godRaysRT.setSize(1, 1);
    }

    this.historyValid = false;

    this.camera.aspect = width / height;
    this.viewportAspect = width / height;
    this.camera.updateProjectionMatrix();
    this.compositeMaterial.uniforms.uPixelAngle.value =
      (2.0 * Math.tan(this.camera.fov * 0.5 * DEG2RAD)) / Math.max(this.tmpDrawSize.y, 1);
    this.emitStats();
  };

  private onPointerDown = (e: PointerEvent): void => {
    if (e.pointerType === 'mouse' && e.button !== 0 && e.button !== 2) return;
    this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.activePointers.size === 2) {
      const pts = Array.from(this.activePointers.values());
      this.lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      this.grabbingSun = false;
    }
    this.draggingButton = e.pointerType === 'mouse' ? e.button : 0;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.canvas.setPointerCapture(e.pointerId);

    // Direct Sun Grab: clicking/touching directly on the sun disc lets you drag the sun 1:1 across the sky!
    if (
      this.activePointers.size === 1 &&
      this.draggingButton === 0 &&
      (this.params.sunDragMode || e.altKey || this.isPointerOnSun(e.clientX, e.clientY))
    ) {
      this.grabbingSun = true;
      this.setSunFromPointer(e.clientX, e.clientY);
      this.onSunScreenUpdate?.({
        x: this.sunScreenX,
        y: this.sunScreenY,
        visible: this.sunScreenVisible,
        dragging: true,
        hovering: true,
      });
    }
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (this.activePointers.has(e.pointerId)) {
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    // Track hover state over the sun disc even when not dragging (for tactile magnetic halo & cursor!)
    if (this.draggingButton === null && e.pointerType === 'mouse') {
      const over = this.isPointerOnSun(e.clientX, e.clientY);
      if (over !== this.hoveringSun) {
        this.hoveringSun = over;
        this.canvas.style.cursor = over ? 'grab' : '';
        this.onSunScreenUpdate?.({
          x: this.sunScreenX,
          y: this.sunScreenY,
          visible: this.sunScreenVisible,
          dragging: false,
          hovering: over,
        });
      }
      return;
    }

    // 2-finger touch pinch -> smooth altitude climb/descend in Skyscape or zoom in Single
    if (this.activePointers.size === 2) {
      const pts = Array.from(this.activePointers.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      if (this.lastPinchDist > 1) {
        const delta = dist - this.lastPinchDist;
        if (this.params.viewMode === 'skyscape') {
          this.skyCamPosGoal.y = THREE.MathUtils.clamp(
            this.skyCamPosGoal.y + delta * 0.012,
            0.002,
            10.0
          );
        } else {
          this.orbitDistGoal = THREE.MathUtils.clamp(
            this.orbitDistGoal * Math.exp(-delta * 0.004),
            this.singleMinOrbitDist,
            9.0
          );
        }
      }
      this.lastPinchDist = dist;
      return;
    }

    if (this.draggingButton === null) return;
    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    // Direct 1:1 Sun Grab & Drag (works in BOTH Sky and Single Specimen modes!)
    if (this.grabbingSun) {
      this.setSunFromPointer(e.clientX, e.clientY);
      return;
    }

    if (this.params.cameraMode === 'orbit') {
      if (this.params.viewMode === 'skyscape') {
        if (this.draggingButton === 0 && !e.shiftKey) {
          this.skyLookYawGoal -= dx * 0.0044;
          this.skyLookPitchGoal = THREE.MathUtils.clamp(
            this.skyLookPitchGoal - dy * 0.0044,
            -1.45,
            1.45
          );
        } else {
          // Right-drag or Shift+drag in Skyscape Orbit climbs/descends altitude smoothly!
          this.skyCamPosGoal.y = THREE.MathUtils.clamp(
            this.skyCamPosGoal.y - dy * 0.014,
            0.002,
            14.0
          );
          this.camera.getWorldDirection(this.tmpForward);
          this.tmpRight.crossVectors(this.tmpForward, this.tmpUp).normalize();
          this.skyCamPosGoal.addScaledVector(this.tmpRight, -dx * 0.018);
        }
      } else {
        if (this.draggingButton === 0 && !e.shiftKey) {
          this.orbitYawGoal -= dx * 0.0055;
          this.orbitPitchGoal = THREE.MathUtils.clamp(
            this.orbitPitchGoal + dy * 0.0055,
            -1.45,
            1.45
          );
        } else {
          const panSpeed = this.orbitDist * 0.0014;
          this.camera.getWorldDirection(this.tmpForward);
          this.tmpRight.crossVectors(this.tmpForward, this.tmpUp).normalize();
          const camUp = this.tmpRight.clone().cross(this.tmpForward).normalize();
          this.orbitTargetGoal.addScaledVector(this.tmpRight, -dx * panSpeed);
          this.orbitTargetGoal.addScaledVector(camUp, -dy * panSpeed);
        }
      }
    } else {
      this.flyYawGoal -= dx * 0.0038;
      this.flyPitchGoal = THREE.MathUtils.clamp(this.flyPitchGoal - dy * 0.0038, -1.48, 1.48);
    }
  };

  private onPointerUp = (e: PointerEvent): void => {
    this.activePointers.delete(e.pointerId);
    if (this.activePointers.size < 2) {
      this.lastPinchDist = 0;
    }
    if (this.grabbingSun) {
      this.grabbingSun = false;
      this.onSunScreenUpdate?.({
        x: this.sunScreenX,
        y: this.sunScreenY,
        visible: this.sunScreenVisible,
        dragging: false,
        hovering: this.hoveringSun,
      });
    }
    if (this.activePointers.size === 0 && this.draggingButton !== null) {
      this.draggingButton = null;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
    }
  };

  private onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    if (this.params.cameraMode === 'orbit') {
      if (this.params.viewMode === 'skyscape') {
        if (e.shiftKey) {
          // Shift+scroll adjusts altitude directly in Orbit mode
          this.skyCamPosGoal.y = THREE.MathUtils.clamp(
            this.skyCamPosGoal.y - e.deltaY * 0.0025,
            0.002,
            14.0
          );
        } else {
          // Optical telephoto / wide-angle zoom (22°..74°)
          const fovFactor = Math.exp(e.deltaY * 0.0008);
          this.skyscapeFovGoal = THREE.MathUtils.clamp(this.skyscapeFovGoal * fovFactor, 22, 74);
        }
      } else {
        const factor = Math.exp(e.deltaY * 0.0012);
        this.orbitDistGoal = THREE.MathUtils.clamp(
          this.orbitDistGoal * factor,
          this.singleMinOrbitDist,
          9.0
        );
      }
    } else {
      this.camera.getWorldDirection(this.tmpForward);
      const step = this.params.viewMode === 'skyscape' ? 0.0018 : 0.0015;
      this.flyPos.addScaledVector(this.tmpForward, -e.deltaY * step);
      if (this.params.viewMode === 'skyscape') {
        this.flyPos.y = THREE.MathUtils.clamp(this.flyPos.y, 0.002, 18.0);
      }
    }
  };

  private onDoubleClick = (): void => {
    this.resetCamera();
  };

  private onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (this.params.cameraMode === 'fly') {
      this.keys.add(e.code);
      if (e.code === 'Space') e.preventDefault();
    }
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
  };

  private onWindowBlur = (): void => {
    this.keys.clear();
    this.draggingButton = null;
  };

  private onVisibilityChange = (): void => {
    if (this.disposed) return;
    if (document.hidden) {
      this.pausedByVisibility = true;
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
      this.keys.clear();
      this.draggingButton = null;
    } else if (this.pausedByVisibility) {
      this.pausedByVisibility = false;
      this.lastTime = performance.now();
      this.adaptGraceSec = Math.max(this.adaptGraceSec, 1.5);
      this.historyValid = false;
      if (!this.contextLost && !this.rafId) {
        this.rafId = requestAnimationFrame(this.tick);
      }
    }
  };

  private onContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    this.gpuQueryActive = false;
    this.gpuQueries.length = 0;
    this.lastError = 'WebGL context lost — waiting for GPU recovery…';
    this.emitStats();
  };

  private onContextRestored = (): void => {
    if (this.disposed) return;
    this.contextLost = false;
    this.lastError = null;
    this.historyValid = false;
    this.adaptGraceSec = 3.0;
    this.lastTime = performance.now();
    this.handleResize();
    this.syncUniforms();
    this.emitStats();
    if (!this.pausedByVisibility && !this.rafId) {
      this.rafId = requestAnimationFrame(this.tick);
    }
  };

  private bindEvents(): void {
    window.addEventListener('resize', this.handleResize);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onWindowBlur);
    document.addEventListener('visibilitychange', this.onVisibilityChange);
    this.canvas.addEventListener('webglcontextlost', this.onContextLost, false);
    this.canvas.addEventListener('webglcontextrestored', this.onContextRestored, false);
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('pointercancel', this.onPointerUp);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    this.canvas.addEventListener('dblclick', this.onDoubleClick);
    this.canvas.addEventListener('contextmenu', this.onContextMenu);
  }

  private unbindEvents(): void {
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onWindowBlur);
    document.removeEventListener('visibilitychange', this.onVisibilityChange);
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('pointercancel', this.onPointerUp);
    this.canvas.removeEventListener('wheel', this.onWheel);
    this.canvas.removeEventListener('dblclick', this.onDoubleClick);
    this.canvas.removeEventListener('contextmenu', this.onContextMenu);
  }
}
