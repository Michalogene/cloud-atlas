import * as THREE from 'three';
import { FULLSCREEN_VERTEX_SHADER } from '../shaders/cloudShader';
import { SKYSCAPE_CLOUD_FRAGMENT_SHADER } from '../shaders/skyscapeCloudShader';
import type { AtmosphereLuts } from './AtmosphereLuts';
import {
  ProceduralCloudTextures,
  WEATHER_GRID,
  WEATHER_SIZE,
  createProceduralCloudTextures,
} from './CloudTextures';
import {
  SkyFluidTextureBundle,
  SkyTextureActiveSource,
  SkyTextureMode,
  SkyTextureStatus,
  loadSkyFluidTextures,
} from './SkyFluidLoader';
import {
  DynamicAtmosphereState,
  LightningController,
  SKY_CLOUD_BASE_KM,
} from './WeatherSystem';
import { CloudFormMode, DEFAULT_SKY_RECIPE, deriveSeedParams } from '../sky/SkyRecipe';

export interface VolumetricCloudQuality {
  maxSteps: number;
  lightSteps: number;
}

export interface VolumetricCloudAtmosphereParams {
  atmosphere: DynamicAtmosphereState;
  sunDir: THREE.Vector3;
  density: number;
  detail: number;
  quality: VolumetricCloudQuality;
}

export interface VolumetricCloudFrameParams {
  windSpeed: number;
  storminess: number;
  fullRes: THREE.Vector2;
  /** Sub-pixel ray offset, in pixels of the raymarch target */
  jitter: THREE.Vector2;
  pixelAngle: number;
  dt: number;
  frameIndex: number;
}

const WIND_DIR_X = 0.84;
const WIND_DIR_Z = 0.54;
export const SKYSCAPE_DEPTH_RANGE_KM = 300.0;
const WEATHER_TILE_KM = 64.0;

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(a: number, b: number, x: number): number {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Volumetric cloud layer: owns the noise and weather textures, turns the weather controls into the
 * parameters of the dome field (cloudFieldGLSL.ts), and draws the raymarch pass.
 *
 * `fieldUniforms` is shared by reference with the sky composite, so the ocean's shadows and reflections
 * always describe the clouds on screen.
 */
export class VolumetricCloudSystem {
  public readonly fieldUniforms: Record<string, THREE.IUniform>;
  private readonly textures: ProceduralCloudTextures;
  private weatherGrid: Float32Array = new Float32Array(0);
  private sortedDomes: Float32Array = new Float32Array(0);
  private fluidBundle: SkyFluidTextureBundle | null = null;
  private fluidLoadPromise: Promise<SkyFluidTextureBundle | null> | null = null;
  private fluidProbeAttempted = false;
  private fluidForceProbed = false;
  private fluidLoading = false;
  private requestedTextureMode: SkyTextureMode = 'auto';
  private activeTextureSource: SkyTextureActiveSource = 'procedural';
  private cloudFormMode: CloudFormMode = 'current';
  private onTextureSourceChanged?: (status: SkyTextureStatus) => void;
  private disposed = false;
  private readonly scene: THREE.Scene;
  private readonly mesh: THREE.Mesh;
  private readonly material: THREE.ShaderMaterial;
  private readonly windOffset = new THREE.Vector2(3.4, -2.1);
  private readonly windDelta = new THREE.Vector2(0.0, 0.0);
  private windDirX = WIND_DIR_X;
  private windDirZ = WIND_DIR_Z;
  private readonly windDirVec = new THREE.Vector2(WIND_DIR_X, WIND_DIR_Z);
  private activeSeed = -1;
  private readonly lightning = new LightningController();

  constructor(
    renderer: THREE.WebGLRenderer,
    luts: AtmosphereLuts,
    hdrEncodeScale: number,
    compact = false,
    initialTextureMode: SkyTextureMode = 'auto',
    onTextureSourceChanged?: (status: SkyTextureStatus) => void,
    initialCloudForm: CloudFormMode = 'current'
  ) {
    this.textures = createProceduralCloudTextures(renderer, compact);
    this.requestedTextureMode = initialTextureMode;
    this.cloudFormMode = initialCloudForm;
    this.onTextureSourceChanged = onTextureSourceChanged;
    this.scene = new THREE.Scene();

    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)
    );

    this.fieldUniforms = {
      uWeatherTex: { value: this.textures.weatherTex },
      uWindOffset: { value: this.windOffset },
      uSeedWeatherOffset: { value: new THREE.Vector2(0, 0) },
      uSeedWeatherScale: { value: 1.0 },
      uSeedRot: { value: new THREE.Vector2(1, 0) },
      uLayerBase: { value: SKY_CLOUD_BASE_KM },
      uLayerThickness: { value: 2.7 },
      uDomeThreshold: { value: 0.4 },
      uDomeAspect: { value: 0.9 },
      uDeckKm: { value: 0.3 },
      uSynopticAmount: { value: 0.6 },
      uHoleAmount: { value: 0.0 },
      uDensity: { value: 2.8 },
    };

    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: SKYSCAPE_CLOUD_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
      uniforms: {
        ...luts.uniforms,
        ...this.fieldUniforms,
        uShapeTex: { value: this.textures.shapeTex },
        uDetailTex: { value: this.textures.detailTex },
        uWispTex: { value: this.textures.detailTex },
        uBlueNoiseTex: { value: this.textures.blueNoiseTex },
        uInvProjection: { value: new THREE.Matrix4() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uFullRes: { value: new THREE.Vector2(128, 128) },
        uJitter: { value: new THREE.Vector2(0, 0) },
        uPixelAngle: { value: 0.001 },
        uStorminess: { value: 0.0 },
        uOvercast: { value: 0.0 },
        uDetail: { value: 0.5 },
        uRoundness: { value: 0.0 },
        uSeedShapeOffset: { value: new THREE.Vector3(0, 0, 0) },
        uFrameIndex: { value: 0 },
        uMaxSteps: { value: 64 },
        uLightSteps: { value: 4 },
        uHdrEncodeScale: { value: hdrEncodeScale },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
        uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5) },
        uLightningIntensity: { value: 0.0 },
        uLightningDir: { value: new THREE.Vector3(0, 0.2, -1) },
      },
    });

    this.mesh = new THREE.Mesh(geom, this.material);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);

    this.applySeed(DEFAULT_SKY_RECIPE.seed);
    this.setCloudForm(initialCloudForm);
    if (this.requestedTextureMode !== 'procedural') {
      void this.preloadFluidTextures(this.requestedTextureMode === 'fluid');
    }
  }

  /**
   * Non-blocking background load of the periodic Navier-Stokes fields from `public/sky-fluid/`:
   * the turbulent filaments that tear cloud edges, and the flow that bends the cirrus.
   */
  public preloadFluidTextures(forceProbeFiles = false): Promise<SkyTextureStatus> {
    if (this.disposed) return Promise.resolve(this.getTextureStatus());
    if (this.fluidBundle) {
      this.applyActiveTextureBinding();
      return Promise.resolve(this.getTextureStatus());
    }
    if (this.fluidLoadPromise) {
      if (!forceProbeFiles || this.fluidForceProbed) {
        return this.fluidLoadPromise.then(() => this.getTextureStatus());
      }
    }
    if (this.fluidProbeAttempted && (!forceProbeFiles || this.fluidForceProbed)) {
      return Promise.resolve(this.getTextureStatus());
    }

    this.fluidLoading = true;
    this.fluidForceProbed = this.fluidForceProbed || forceProbeFiles;
    const p = loadSkyFluidTextures(forceProbeFiles)
      .then((bundle) => {
        if (this.disposed) {
          bundle?.dispose();
          return null;
        }
        this.fluidProbeAttempted = true;
        this.fluidLoading = false;
        if (bundle) {
          this.fluidBundle?.dispose();
          this.fluidBundle = bundle;
        }
        this.applyActiveTextureBinding();
        return bundle;
      })
      .catch(() => {
        this.fluidProbeAttempted = true;
        this.fluidLoading = false;
        this.applyActiveTextureBinding();
        return null;
      });
    this.fluidLoadPromise = p;
    return p.then(() => this.getTextureStatus());
  }

  /** Instantly switch between procedural (`sky-v3`), Colab fluid (`sky-v4`), and `auto` (zero reload A/B). */
  public async setSkyTextureMode(mode: SkyTextureMode): Promise<SkyTextureStatus> {
    this.requestedTextureMode = mode;
    if (mode === 'procedural') {
      this.applyActiveTextureBinding();
      return this.getTextureStatus();
    }
    await this.preloadFluidTextures(mode === 'fluid');
    this.applyActiveTextureBinding();
    return this.getTextureStatus();
  }

  public async waitForFluidReady(): Promise<SkyTextureStatus> {
    if (this.requestedTextureMode === 'procedural') {
      return this.getTextureStatus();
    }
    return this.preloadFluidTextures(this.requestedTextureMode === 'fluid');
  }

  public setCloudForm(mode: CloudFormMode): CloudFormMode {
    const normalized: CloudFormMode = mode === 'billowy' ? 'billowy' : 'current';
    this.cloudFormMode = normalized;
    this.material.uniforms.uRoundness.value = normalized === 'billowy' ? 1.0 : 0.25;
    return normalized;
  }

  public getCloudForm(): CloudFormMode {
    return this.cloudFormMode;
  }

  public getTextureStatus(): SkyTextureStatus {
    const useFluid = this.activeTextureSource === 'fluid' && this.fluidBundle !== null;
    const s = this.textures.shapeSize;
    const d = this.textures.detailSize;
    return {
      requestedMode: this.requestedTextureMode,
      activeSource: useFluid ? 'fluid' : 'procedural',
      fluidAvailable: this.fluidBundle !== null,
      fluidLoaded: this.fluidBundle !== null,
      loading: this.fluidLoading,
      dims: {
        shape: [s, s, s],
        detail: useFluid && this.fluidBundle ? this.fluidBundle.dims.detail : [d, d, d],
        weather: [WEATHER_SIZE, WEATHER_SIZE],
      },
    };
  }

  private applyActiveTextureBinding(): void {
    const wantFluid = this.requestedTextureMode !== 'procedural' && this.fluidBundle !== null;
    const nextSource: SkyTextureActiveSource = wantFluid ? 'fluid' : 'procedural';
    const u = this.material.uniforms;

    if (wantFluid && this.fluidBundle) {
      u.uWispTex.value = this.fluidBundle.detailTex;
      this.textures.setFluidWeatherBasis(this.fluidBundle.weatherBasisTex);
    } else {
      u.uWispTex.value = this.textures.detailTex;
      this.textures.setFluidWeatherBasis(null);
    }

    if (nextSource !== this.activeTextureSource) {
      this.activeTextureSource = nextSource;
      this.onTextureSourceChanged?.(this.getTextureStatus());
    }
  }

  /** Deterministically re-seeds the weather map, street orientation, cloud scale and 3D noise phase */
  public applySeed(seed: number): boolean {
    const derived = deriveSeedParams(seed);
    if (derived.seed === this.activeSeed) return false;
    this.activeSeed = derived.seed;

    this.textures.rebakeWeather(derived.weatherSeedVec, derived.cellMix);
    this.weatherGrid = this.textures.readWeatherGrid();
    this.sortedDomes = this.weatherGrid.filter((_, i) => i % 4 === 0).sort();
    const u = this.material.uniforms;
    u.uSeedWeatherOffset.value.set(derived.weatherOffsetKm[0], derived.weatherOffsetKm[1]);
    u.uSeedShapeOffset.value.set(derived.shapeOffset[0], derived.shapeOffset[1], derived.shapeOffset[2]);
    u.uSeedWeatherScale.value = derived.weatherScaleMul;
    u.uSeedRot.value.set(Math.cos(derived.rotAngleRad), Math.sin(derived.rotAngleRad));
    this.windDirX = Math.cos(derived.windAngleRad);
    this.windDirZ = Math.sin(derived.windAngleRad);
    this.windDirVec.set(this.windDirX, this.windDirZ);
    this.windOffset.set(0, 0);
    this.windDelta.set(0, 0);
    return true;
  }

  /** Dome threshold leaving `area` of the tile above it, read off this seed's own distribution */
  private thresholdForArea(area: number): number {
    const last = this.sortedDomes.length - 1;
    const x = clamp01(1 - area) * last;
    const i = Math.min(Math.floor(x), last - 1);
    return lerp(this.sortedDomes[i], this.sortedDomes[i + 1], x - i);
  }

  /** Call only when weather, sun, density, detail, or quality changes. */
  public syncAtmosphere(params: VolumetricCloudAtmosphereParams): void {
    const atm = params.atmosphere;
    const u = this.material.uniforms;
    const cov = atm.coverage;
    const closed = smoothstep(0.88, 0.98, cov);
    const puffy = atm.cloudType;

    // Fair-weather cover grows slowly at first (isolated cells), then the domes merge into a deck
    const area = 0.88 * Math.pow(cov, 0.95) + 0.12 * closed;
    const front = smoothstep(0.4, 0.9, atm.storminess);
    u.uDomeThreshold.value =
      this.thresholdForArea(lerp(area, 0.97, 0.75 * front)) - 0.32 * closed + 1.6 * (1 - smoothstep(0.0, 0.06, cov));
    u.uSynopticAmount.value = 0.75 * (1 - closed);
    u.uHoleAmount.value = 1.5 * atm.breaks * smoothstep(0.35, 0.7, cov) * (1 - closed) * (1 - 0.8 * front);
    u.uDomeAspect.value = lerp(0.30, 1.05, puffy) * (1 + 0.9 * atm.storminess);
    u.uDeckKm.value = lerp(0.75, 0.22, puffy) * (0.45 + 0.55 * cov) + 0.05 * closed;
    u.uLayerBase.value = atm.layerBaseKm;
    u.uLayerThickness.value = atm.layerThicknessKm;
    u.uStorminess.value = atm.storminess;
    u.uOvercast.value = atm.overcast;
    u.uDensity.value = params.density;
    u.uDetail.value = params.detail;
    u.uMaxSteps.value = params.quality.maxSteps;
    u.uLightSteps.value = params.quality.lightSteps;
    u.uSunDir.value.copy(params.sunDir);
  }

  /** CPU twin of sampleColumn().e in cloudFieldGLSL.ts, on the coarse weather grid */
  private domeExcessAt(x: number, z: number): number {
    const f = this.fieldUniforms;
    const rot = f.uSeedRot.value as THREE.Vector2;
    const off = f.uSeedWeatherOffset.value as THREE.Vector2;
    const scale = f.uSeedWeatherScale.value as number;
    const px = (x + this.windOffset.x + off.x) * scale;
    const pz = (z + this.windOffset.y + off.y) * scale;
    const wx = rot.x * px + rot.y * pz;
    const wz = -rot.y * px + rot.x * pz;
    const fetch = (uu: number, vv: number, channel: number) => {
      const i = ((Math.floor(uu * WEATHER_GRID) % WEATHER_GRID) + WEATHER_GRID) % WEATHER_GRID;
      const j = ((Math.floor(vv * WEATHER_GRID) % WEATHER_GRID) + WEATHER_GRID) % WEATHER_GRID;
      return this.weatherGrid[(j * WEATHER_GRID + i) * 4 + channel];
    };
    const su = (0.7986 * wx + 0.6018 * wz) / 187.0 + 0.31;
    const sv = (-0.6018 * wx + 0.7986 * wz) / 187.0 + 0.17;
    const syn = fetch(su, sv, 2);
    const synHole = fetch(su, sv, 3);
    const uu = (wx + (syn - 0.5) * 9.0) / WEATHER_TILE_KM;
    const vv = (wz + (synHole - 0.5) * 9.0) / WEATHER_TILE_KM;
    const hole = smoothstep(0.42, 0.86, lerp(fetch(uu, vv, 3), synHole, 0.22));
    return (
      fetch(uu, vv, 0) -
      (f.uDomeThreshold.value as number) +
      (syn - 0.5) * (f.uSynopticAmount.value as number) -
      hole * (f.uHoleAmount.value as number)
    );
  }

  /** Nearest gap between clouds, so the Inside view opens among cloud walls and not in blank fog */
  public findClearing(x: number, z: number, maxKm = 26): [number, number] {
    for (let r = 0; r <= maxKm; r += 0.6) {
      const n = Math.max(1, Math.round(r * 5));
      for (let k = 0; k < n; k++) {
        const a = (k / n) * Math.PI * 2;
        const cx = x + Math.cos(a) * r;
        const cz = z + Math.sin(a) * r;
        const e = this.domeExcessAt(cx, cz);
        if (e < -0.3 && e > -1.4) return [cx, cz];
      }
    }
    return [x, z];
  }

  /** Zero-allocation per-frame advance (wind, ray jitter, storm lightning). */
  public stepFrame(params: VolumetricCloudFrameParams): void {
    const speedKmPerSec = params.windSpeed * 0.22;
    if (speedKmPerSec > 1e-4) {
      const dx = this.windDirX * speedKmPerSec * params.dt;
      const dz = this.windDirZ * speedKmPerSec * params.dt;
      this.windDelta.set(dx, dz);
      this.windOffset.x += dx;
      this.windOffset.y += dz;
    } else {
      this.windDelta.set(0, 0);
    }

    const u = this.material.uniforms;
    u.uFrameIndex.value = params.frameIndex;
    u.uFullRes.value.copy(params.fullRes);
    u.uJitter.value.copy(params.jitter);
    u.uPixelAngle.value = params.pixelAngle;

    if (params.storminess >= 0.45 || u.uLightningIntensity.value > 0.004) {
      const flash = this.lightning.update(params.dt, params.storminess);
      u.uLightningIntensity.value = flash.intensity;
      u.uLightningDir.value.set(flash.dir[0], flash.dir[1], flash.dir[2]);
    }
  }

  public render(renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera): void {
    const u = this.material.uniforms;
    u.uInvProjection.value.copy(camera.projectionMatrixInverse);
    u.uCameraWorld.value.copy(camera.matrixWorld);
    renderer.render(this.scene, camera);
  }

  public getHdrRenderState(): {
    maxSteps: number;
    lightSteps: number;
    hdrEncodeScale: number;
    frameIndex: number;
    fullRes: [number, number];
    jitter: [number, number];
    pixelAngle: number;
  } {
    const u = this.material.uniforms;
    const fr = u.uFullRes.value as THREE.Vector2;
    const sp = u.uJitter.value as THREE.Vector2;
    return {
      maxSteps: u.uMaxSteps.value as number,
      lightSteps: u.uLightSteps.value as number,
      hdrEncodeScale: u.uHdrEncodeScale.value as number,
      frameIndex: u.uFrameIndex.value as number,
      fullRes: [fr.x, fr.y],
      jitter: [sp.x, sp.y],
      pixelAngle: u.uPixelAngle.value as number,
    };
  }

  public setHdrRenderState(state: {
    maxSteps?: number;
    lightSteps?: number;
    hdrEncodeScale?: number;
    frameIndex?: number;
    fullRes?: [number, number];
    jitter?: [number, number];
    pixelAngle?: number;
  }): void {
    const u = this.material.uniforms;
    if (state.maxSteps !== undefined) u.uMaxSteps.value = state.maxSteps;
    if (state.lightSteps !== undefined) u.uLightSteps.value = state.lightSteps;
    if (state.hdrEncodeScale !== undefined) u.uHdrEncodeScale.value = state.hdrEncodeScale;
    if (state.frameIndex !== undefined) u.uFrameIndex.value = state.frameIndex;
    if (state.fullRes !== undefined) (u.uFullRes.value as THREE.Vector2).set(state.fullRes[0], state.fullRes[1]);
    if (state.jitter !== undefined) (u.uJitter.value as THREE.Vector2).set(state.jitter[0], state.jitter[1]);
    if (state.pixelAngle !== undefined) u.uPixelAngle.value = state.pixelAngle;
  }

  public getDetailTexture(): THREE.Data3DTexture {
    return this.textures.detailTex;
  }

  public getCirrusTexture(): THREE.Texture {
    return this.textures.cirrusTex;
  }

  public getBlueNoiseTexture(): THREE.Texture {
    return this.textures.blueNoiseTex;
  }

  public getOceanWaveTexture(): THREE.Texture {
    return this.textures.oceanWaveTex;
  }

  public getWindDir(): THREE.Vector2 {
    return this.windDirVec;
  }

  public getEstimatedVramBytes(): number {
    const s = this.textures.shapeSize;
    const d = this.textures.detailSize;
    const cirrus = this.textures.cirrusTex.image as { width: number; height: number };
    const map2D = WEATHER_SIZE * WEATHER_SIZE * 8 + cirrus.width * cirrus.height * 4 + 512 * 512 * 4;
    const procBytes = (s * s * s + d * d * d) * 4 * 1.143 + map2D * 1.334 + 64 * 64 * 4 + WEATHER_GRID * WEATHER_GRID * 8;
    const fluidBytes = this.fluidBundle ? this.fluidBundle.vramBytes : 0;
    return procBytes + fluidBytes;
  }

  public getWindOffset(): THREE.Vector2 {
    return this.windOffset;
  }

  public getWindDelta(): THREE.Vector2 {
    return this.windDelta;
  }

  public resetWindOffset(x = 3.4, z = -2.1): void {
    this.windOffset.set(x, z);
    this.windDelta.set(0, 0);
  }

  public dispose(): void {
    this.disposed = true;
    this.fluidBundle?.dispose();
    this.fluidBundle = null;
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.textures.dispose();
  }
}
