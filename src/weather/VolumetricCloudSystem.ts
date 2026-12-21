import * as THREE from 'three';
import {
  SKYSCAPE_CLOUD_FRAGMENT_SHADER,
  SKYSCAPE_CLOUD_VERTEX_SHADER,
} from '../shaders/skyscapeCloudShader';
import {
  ProceduralCloudTextures,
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
  subPixelOffset: THREE.Vector2;
  dt: number;
  simTime: number;
  frameIndex: number;
}

const WIND_DIR_X = 0.84;
const WIND_DIR_Z = 0.54;
export const SKYSCAPE_DEPTH_RANGE_KM = 250.0;

/**
 * Reusable Standalone Three.js Volumetric Cloud System
 * Zero React/DOM dependencies — drop directly into any Three.js / WebGL2 game engine.
 *
 * Game-engine optimization contract:
 *  - ~4.8 MB total GPU texture footprint (96^3 shape + 48^3 detail + 512^2 weather -> stays L2-cache resident)
 *  - Dirty-flagged static atmosphere sync (`syncAtmosphere`) separated from zero-alloc per-frame `stepFrame`
 *  - 2x2 Bayer sub-pixel interleaved raymarch (1/4 rays per frame -> full 100% native resolution via resolve pass)
 */
export class VolumetricCloudSystem {
  private readonly textures: ProceduralCloudTextures;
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

    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: SKYSCAPE_CLOUD_VERTEX_SHADER,
      fragmentShader: SKYSCAPE_CLOUD_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
      uniforms: {
        uShapeTex: { value: this.textures.shapeTex },
        uDetailTex: { value: this.textures.detailTex },
        uWeatherTex: { value: this.textures.weatherTex },
        uBlueNoiseTex: { value: this.textures.blueNoiseTex },
        uInvProjection: { value: new THREE.Matrix4() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uFullRes: { value: new THREE.Vector2(128, 128) },
        uSubPixelOffset: { value: new THREE.Vector2(0, 0) },
        uCoverage: { value: 0.30 },
        uBreaks: { value: 0.18 },
        uCloudType: { value: 0.85 },
        uLayerBase: { value: SKY_CLOUD_BASE_KM },
        uLayerThickness: { value: 2.7 },
        uStorminess: { value: 0.0 },
        uDensity: { value: 2.8 },
        uDetail: { value: 0.5 },
        uFluidMode: { value: 0.0 },
        uCloudFormBillowy: { value: initialCloudForm === 'billowy' ? 1.0 : 0.0 },
        uWindOffset: { value: this.windOffset },
        uSeedWeatherOffset: { value: new THREE.Vector2(0, 0) },
        uSeedShapeOffset: { value: new THREE.Vector3(0, 0, 0) },
        uSeedWeatherScale: { value: 1.0 },
        uSeedRot: { value: new THREE.Vector2(1, 0) },
        uEquirectangular: { value: 0.0 },
        uHdrSampleOffset: { value: 0.0 },
        uHeroClearRadius: { value: 0.0 },
        uTime: { value: 0.0 },
        uFrameIndex: { value: 0 },
        uMaxSteps: { value: 64 },
        uLightSteps: { value: 4 },
        uHdrEncodeScale: { value: hdrEncodeScale },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
        uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5) },
        uSunColor: { value: new THREE.Vector3(1.0, 0.95, 0.86) },
        uSunIntensity: { value: 3.5 },
        uSkyZenith: { value: new THREE.Vector3(0.014, 0.085, 0.44) },
        uSkyHorizon: { value: new THREE.Vector3(0.34, 0.60, 0.90) },
        uGroundColor: { value: new THREE.Vector3(0.10, 0.20, 0.36) },
        uAmbientTop: { value: new THREE.Vector3(0.19, 0.39, 0.86) },
        uAmbientBottom: { value: new THREE.Vector3(0.064, 0.096, 0.17) },
        uTurbidity: { value: 1.2 },
        uOvercast: { value: 0.0 },
        uLightningIntensity: { value: 0.0 },
        uLightningDir: { value: new THREE.Vector3(0, 0.2, -1) },
      },
    });

    this.mesh = new THREE.Mesh(geom, this.material);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);

    this.applySeed(DEFAULT_SKY_RECIPE.seed);
    if (this.requestedTextureMode !== 'procedural') {
      void this.preloadFluidTextures(this.requestedTextureMode === 'fluid');
    }
  }

  /**
   * Non-blocking background load of Sky v4 periodic Navier-Stokes fluid textures.
   * Starts instantly on procedural `sky-v3` textures (0 ms startup regression) and upgrades
   * seamlessly when `public/sky-fluid/*.bin.gz` are present.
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
    this.material.uniforms.uCloudFormBillowy.value = normalized === 'billowy' ? 1.0 : 0.0;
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
      dims: useFluid && this.fluidBundle
        ? {
            shape: this.fluidBundle.dims.shape,
            detail: this.fluidBundle.dims.detail,
            weather: this.fluidBundle.dims.weather,
          }
        : {
            shape: [s, s, s],
            detail: [d, d, d],
            weather: [512, 512],
          },
    };
  }

  private applyActiveTextureBinding(): void {
    const wantFluid = this.requestedTextureMode !== 'procedural' && this.fluidBundle !== null;
    const nextSource: SkyTextureActiveSource = wantFluid ? 'fluid' : 'procedural';
    const u = this.material.uniforms;

    if (wantFluid && this.fluidBundle) {
      u.uShapeTex.value = this.fluidBundle.shapeTex;
      u.uDetailTex.value = this.fluidBundle.detailTex;
      u.uFluidMode.value = 1.0;
      this.textures.setFluidWeatherBasis(this.fluidBundle.weatherBasisTex);
    } else {
      u.uShapeTex.value = this.textures.shapeTex;
      u.uDetailTex.value = this.textures.detailTex;
      u.uFluidMode.value = 0.0;
      this.textures.setFluidWeatherBasis(null);
    }

    if (nextSource !== this.activeTextureSource) {
      this.activeTextureSource = nextSource;
      this.onTextureSourceChanged?.(this.getTextureStatus());
    }
  }

  /** Deterministically re-seeds weather map (<0.3 ms GPU pass), street orientation, scale & 3D noise phase */
  public applySeed(seed: number): boolean {
    const derived = deriveSeedParams(seed);
    if (derived.seed === this.activeSeed) return false;
    this.activeSeed = derived.seed;

    this.textures.rebakeWeather(derived.weatherSeedVec, derived.cellMix);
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

  /** Call only when weather, sun, density, detail, or quality changes (zero per-frame overhead!). */
  public syncAtmosphere(params: VolumetricCloudAtmosphereParams): void {
    const atm = params.atmosphere;
    const u = this.material.uniforms;

    u.uCoverage.value = atm.coverage;
    u.uBreaks.value = atm.breaks;
    u.uCloudType.value = atm.cloudType;
    u.uLayerBase.value = atm.layerBaseKm;
    u.uLayerThickness.value = atm.layerThicknessKm;
    u.uStorminess.value = atm.storminess;
    u.uDensity.value = params.density;
    u.uDetail.value = params.detail;
    u.uMaxSteps.value = params.quality.maxSteps;
    u.uLightSteps.value = params.quality.lightSteps;

    u.uSunDir.value.copy(params.sunDir);
    u.uSunColor.value.set(atm.sunColor[0], atm.sunColor[1], atm.sunColor[2]);
    u.uSunIntensity.value = atm.sunIntensity;
    u.uSkyZenith.value.set(atm.skyZenith[0], atm.skyZenith[1], atm.skyZenith[2]);
    u.uSkyHorizon.value.set(atm.skyHorizon[0], atm.skyHorizon[1], atm.skyHorizon[2]);
    u.uGroundColor.value.set(atm.groundColor[0], atm.groundColor[1], atm.groundColor[2]);
    u.uAmbientTop.value.set(atm.ambientTop[0], atm.ambientTop[1], atm.ambientTop[2]);
    u.uAmbientBottom.value.set(atm.ambientBottom[0], atm.ambientBottom[1], atm.ambientBottom[2]);
    u.uTurbidity.value = atm.turbidity;
    u.uOvercast.value = atm.overcast;
  }

  /** Ultra-lightweight zero-allocation per-frame advance (wind, Bayer sub-pixel, optional storm lightning). */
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
    u.uTime.value = params.simTime;
    u.uFrameIndex.value = params.frameIndex;
    u.uFullRes.value.copy(params.fullRes);
    u.uSubPixelOffset.value.copy(params.subPixelOffset);

    if (params.storminess >= 0.45 || u.uLightningIntensity.value > 0.004) {
      const flash = this.lightning.update(params.dt, params.storminess);
      u.uLightningIntensity.value = flash.intensity;
      u.uLightningDir.value.set(flash.dir[0], flash.dir[1], flash.dir[2]);
    }
  }

  public render(renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera): void {
    const u = this.material.uniforms;
    u.uEquirectangular.value = 0.0;
    u.uInvProjection.value.copy(camera.projectionMatrixInverse);
    u.uCameraWorld.value.copy(camera.matrixWorld);
    renderer.render(this.scene, camera);
  }

  /**
   * Renders a full 360°×180° un-tonemapped linear HDR equirectangular Float32 buffer
   * suitable for encoding directly to Radiance `.hdr` (Unity / Unreal / Blender / three.js RGBELoader).
   */
  public renderEquirectangularHDR(
    renderer: THREE.WebGLRenderer,
    camera: THREE.PerspectiveCamera,
    width: number,
    height: number,
    samples = 4
  ): Float32Array {
    const u = this.material.uniforms;
    const prevSteps = u.uMaxSteps.value as number;
    const prevLightSteps = u.uLightSteps.value as number;
    const prevTarget = renderer.getRenderTarget();

    // Use FloatType when EXT_color_buffer_float is available (WebGL2 standard on desktop & modern mobile)
    const supportsFloat = renderer.extensions.has('EXT_color_buffer_float');
    const rt = new THREE.WebGLRenderTarget(width, height, {
      count: 2,
      format: THREE.RGBAFormat,
      type: supportsFloat ? THREE.FloatType : THREE.UnsignedByteType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });

    const accum = new Float32Array(width * height * 4);
    const scratchFloat = supportsFloat ? new Float32Array(width * height * 4) : null;
    const scratchByte = supportsFloat ? null : new Uint8Array(width * height * 4);

    u.uEquirectangular.value = 1.0;
    u.uMaxSteps.value = Math.max(prevSteps, 84);
    u.uLightSteps.value = Math.max(prevLightSteps, 5);
    u.uInvProjection.value.copy(camera.projectionMatrixInverse);
    u.uCameraWorld.value.copy(camera.matrixWorld);

    const nSamples = Math.max(1, samples);
    const invN = 1.0 / nSamples;

    for (let s = 0; s < nSamples; s++) {
      u.uHdrSampleOffset.value = (s * 0.61803398875) % 1.0;
      renderer.setRenderTarget(rt);
      renderer.render(this.scene, camera);

      if (supportsFloat && scratchFloat) {
        renderer.readRenderTargetPixels(rt, 0, 0, width, height, scratchFloat);
        for (let i = 0; i < accum.length; i++) {
          accum[i] += scratchFloat[i] * invN;
        }
      } else if (scratchByte) {
        renderer.readRenderTargetPixels(rt, 0, 0, width, height, scratchByte);
        for (let i = 0; i < accum.length; i++) {
          accum[i] += (scratchByte[i] / 255.0) * 5.0 * invN;
        }
      }
    }

    u.uEquirectangular.value = 0.0;
    u.uHdrSampleOffset.value = 0.0;
    u.uMaxSteps.value = prevSteps;
    u.uLightSteps.value = prevLightSteps;
    renderer.setRenderTarget(prevTarget);
    rt.dispose();

    return accum;
  }

  public setHeroClearRadius(radiusKm: number): void {
    this.material.uniforms.uHeroClearRadius.value = Math.max(0, radiusKm);
  }

  public getHdrRenderState(): {
    maxSteps: number;
    lightSteps: number;
    hdrEncodeScale: number;
    frameIndex: number;
    fullRes: [number, number];
    subPixelOffset: [number, number];
  } {
    const u = this.material.uniforms;
    const fr = u.uFullRes.value as THREE.Vector2;
    const sp = u.uSubPixelOffset.value as THREE.Vector2;
    return {
      maxSteps: u.uMaxSteps.value as number,
      lightSteps: u.uLightSteps.value as number,
      hdrEncodeScale: u.uHdrEncodeScale.value as number,
      frameIndex: u.uFrameIndex.value as number,
      fullRes: [fr.x, fr.y],
      subPixelOffset: [sp.x, sp.y],
    };
  }

  public setHdrRenderState(state: {
    maxSteps?: number;
    lightSteps?: number;
    hdrEncodeScale?: number;
    frameIndex?: number;
    fullRes?: [number, number];
    subPixelOffset?: [number, number];
  }): void {
    const u = this.material.uniforms;
    if (state.maxSteps !== undefined) u.uMaxSteps.value = state.maxSteps;
    if (state.lightSteps !== undefined) u.uLightSteps.value = state.lightSteps;
    if (state.hdrEncodeScale !== undefined) u.uHdrEncodeScale.value = state.hdrEncodeScale;
    if (state.frameIndex !== undefined) u.uFrameIndex.value = state.frameIndex;
    if (state.fullRes !== undefined) (u.uFullRes.value as THREE.Vector2).set(state.fullRes[0], state.fullRes[1]);
    if (state.subPixelOffset !== undefined) {
      (u.uSubPixelOffset.value as THREE.Vector2).set(state.subPixelOffset[0], state.subPixelOffset[1]);
    }
  }

  public getDetailTexture(): THREE.Data3DTexture {
    return this.textures.detailTex;
  }

  public getWeatherTexture(): THREE.Texture {
    return this.textures.weatherTex;
  }

  public getBlueNoiseTexture(): THREE.Texture {
    return this.textures.blueNoiseTex;
  }

  public getOceanWaveTexture(): THREE.Texture {
    return this.textures.oceanWaveTex;
  }

  public getWeatherSeedUniforms(): {
    offset: THREE.Vector2;
    scale: number;
    rot: THREE.Vector2;
  } {
    const u = this.material.uniforms;
    return {
      offset: u.uSeedWeatherOffset.value as THREE.Vector2,
      scale: u.uSeedWeatherScale.value as number,
      rot: u.uSeedRot.value as THREE.Vector2,
    };
  }

  public getLightningState(): { intensity: number; dir: THREE.Vector3 } {
    return {
      intensity: this.material.uniforms.uLightningIntensity.value as number,
      dir: this.material.uniforms.uLightningDir.value as THREE.Vector3,
    };
  }

  public getWindDir(): THREE.Vector2 {
    return this.windDirVec;
  }

  public getEstimatedVramBytes(): number {
    const s = this.textures.shapeSize;
    const d = this.textures.detailSize;
    const procBytes = s * s * s * 4 + d * d * d * 4 + 512 * 512 * 4 + 64 * 64 * 4 + 350000;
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
