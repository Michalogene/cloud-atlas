import * as THREE from 'three';
import { CLOUD_FRAGMENT_SHADER, CLOUD_VERTEX_SHADER, VIRGA_FRAGMENT_SHADER } from '../shaders/cloudShader';
import { createSeededRng, normalizeSeed, WeatherRegime } from '../sky/SkyRecipe';
import { DynamicAtmosphereState, SKY_CLOUD_BASE_KM, SKY_PLANET_RADIUS_KM } from './WeatherSystem';
import { SKYSCAPE_DEPTH_RANGE_KM } from './VolumetricCloudSystem';

interface HeroVolumeSpec {
  id: string;
  url: string;
  dims: [number, number, number];
  boxScale: [number, number, number]; // Base aspect ratios from Colab simulation
  erosion: number;
  detailFreq: number;
  wispyShear: number;
  kind: 'congestus' | 'humilis' | 'anvil';
}

const CORE_HERO_SPECS: HeroVolumeSpec[] = [
  {
    id: 'cumulus_congestus_03',
    url: './volumes/cumulus_congestus_03.bin.gz',
    dims: [240, 224, 176],
    boxScale: [2.78, 1.56, 2.02],
    erosion: 0.42,
    detailFreq: 1.18,
    wispyShear: 0.0,
    kind: 'congestus',
  },
  {
    id: 'cumulus_congestus_02',
    url: './volumes/cumulus_congestus_02.bin.gz',
    dims: [240, 224, 176],
    boxScale: [2.68, 1.62, 1.92],
    erosion: 0.42,
    detailFreq: 1.18,
    wispyShear: 0.0,
    kind: 'congestus',
  },
  {
    id: 'cumulus_congestus_04',
    url: './volumes/cumulus_congestus_04.bin.gz',
    dims: [240, 224, 176],
    boxScale: [2.48, 1.74, 1.88],
    erosion: 0.42,
    detailFreq: 1.15,
    wispyShear: 0.0,
    kind: 'congestus',
  },
  {
    id: 'cumulus_humilis_01',
    url: './volumes/cumulus_humilis_01.bin.gz',
    dims: [240, 160, 176],
    boxScale: [2.76, 1.08, 2.05],
    erosion: 0.40,
    detailFreq: 1.22,
    wispyShear: 0.0,
    kind: 'humilis',
  },
  {
    id: 'cumulus_humilis_02',
    url: './volumes/cumulus_humilis_02.bin.gz',
    dims: [240, 160, 176],
    boxScale: [2.88, 1.02, 1.96],
    erosion: 0.40,
    detailFreq: 1.22,
    wispyShear: 0.0,
    kind: 'humilis',
  },
  {
    id: 'cumulus_humilis_03',
    url: './volumes/cumulus_humilis_03.bin.gz',
    dims: [240, 160, 176],
    boxScale: [2.64, 1.12, 2.08],
    erosion: 0.40,
    detailFreq: 1.22,
    wispyShear: 0.0,
    kind: 'humilis',
  },
];

const MOBILE_HERO_SPECS: HeroVolumeSpec[] = [
  CORE_HERO_SPECS[0],
  CORE_HERO_SPECS[3],
  CORE_HERO_SPECS[4],
];

const STORM_ANVIL_SPEC: HeroVolumeSpec = {
  id: 'cumulonimbus_anvil_01',
  url: './volumes/cumulonimbus_anvil_01.bin.gz',
  dims: [272, 208, 176],
  boxScale: [3.25, 1.86, 2.05],
  erosion: 0.36,
  detailFreq: 1.05,
  wispyShear: 0.72,
  kind: 'anvil',
};

interface LoadedHeroVolume {
  spec: HeroVolumeSpec;
  texture: THREE.Data3DTexture;
  /** Measured normalized height (0..1 of box Y) of the simulated cloud's condensation base */
  baseFrac: number;
}

interface HeroInstance {
  specKind: 'congestus' | 'humilis' | 'anvil';
  variantIdx: number;
  baseX: number;         // km relative to wrap grid origin
  baseZ: number;         // km relative to wrap grid origin
  altOffsetKm: number;   // small vertical scatter above LCL base
  rotY: number;          // radians
  scaleKm: number;       // uniform km multiplier on boxScale
  aspectXZ: number;      // subtle horizontal stretch (0.86..1.18) so every cloud has a unique silhouette
  aspectY: number;       // subtle height variation (0.88..1.14)
  detailOffset: THREE.Vector3;
  densityMul: number;
  coverageThreshold: number; // 0..0.52 — cloud appears when uCoverage >= threshold
  stormCore: boolean;        // storm anvil / feeder tower: stays integrated into the storm deck at high coverage
  // Dynamic per-frame cached transform/culling values
  worldPos: THREE.Vector3;
  boxHalf: THREE.Vector3;
  boundingRadius: number;
  distSq: number;
}

const WRAP_SPAN_KM = 54.0;
const WRAP_HALF_KM = WRAP_SPAN_KM * 0.5;

async function fetchAndDecompressUint8(url: string): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Hero volume load failed (${response.status}): ${url}`);
  }
  const rawBuffer = await response.arrayBuffer();
  const bytes = new Uint8Array(rawBuffer);
  const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!isGzip) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const decompressed = await new Response(stream).arrayBuffer();
  return new Uint8Array(decompressed);
}

function makeR8Texture(data: Uint8Array<ArrayBuffer>, dims: [number, number, number]): THREE.Data3DTexture {
  const [nx, ny, nz] = dims;
  const expected = nx * ny * nz;
  const tex = new THREE.Data3DTexture(
    data.byteLength === expected ? data : data.subarray(0, expected),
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

/**
 * Scans a simulated density volume bottom-up (y = 0 is the cloud base side) and returns the normalized
 * height of its first well-populated slice, so the visible condensation base can be seated exactly on
 * the atmospheric LCL (`layerBaseKm`) instead of guessing a box offset. One-time cost at load.
 */
function measureBaseFraction(data: Uint8Array, dims: [number, number, number]): number {
  const [nx, ny, nz] = dims;
  if (data.length < nx * ny * nz || ny < 2) return 0.0;
  const sliceArea = nx * nz;
  const minCount = Math.max(4, Math.round(sliceArea * 0.0025));
  const threshold = 24;
  for (let y = 0; y < ny; y++) {
    let count = 0;
    for (let z = 0; z < nz && count < minCount; z++) {
      const rowBase = (z * ny + y) * nx;
      for (let x = 0; x < nx; x++) {
        if (data[rowBase + x] > threshold && ++count >= minCount) break;
      }
    }
    if (count >= minCount) {
      return Math.min(0.45, Math.max(0.0, y / (ny - 1)));
    }
  }
  return 0.0;
}

function wrapCoord(v: number, center: number): number {
  let d = v - center;
  d = ((((d + WRAP_HALF_KM) % WRAP_SPAN_KM) + WRAP_SPAN_KM) % WRAP_SPAN_KM) - WRAP_HALF_KM;
  return center + d;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(e1 - e0, 1e-5)));
  return t * t * (3 - 2 * t);
}

/**
 * Hero cumulus hand-off into the thickening Skyscape deck: fully present below 48% coverage, smoothly
 * eroded away by 68%, so dense Broken/Overcast skies are ONE cohesive deck with zero pasted-on stickers.
 */
function cumulusCoverageFade(cov: number): number {
  return 1.0 - smoothstep(0.48, 0.68, cov);
}

/** Storm anvils & feeder towers stay rooted in the storm deck until it closes near solid overcast */
function stormCoreCoverageFade(cov: number): number {
  return 1.0 - smoothstep(0.84, 0.96, cov);
}

/** Synchronized altitude hand-off (4.2..5.3 km) so Above sea-of-clouds (5.45 km) has zero floating ghosts */
function heroAltitudeFade(camAltKm: number): number {
  return 1.0 - smoothstep(4.2, 5.3, camAltKm);
}

/** Small organic LCL base scatter (km); never hangs below the deck by more than this */
const HERO_BASE_SINK_KM = 0.03;

export interface HeroRenderOptions {
  atmosphere: DynamicAtmosphereState;
  sunDir: THREE.Vector3;
  windOffset: THREE.Vector2;
  weatherTex: THREE.Texture;
  seedWeatherOffset: THREE.Vector2;
  seedWeatherScale: number;
  seedRot: THREE.Vector2;
  density: number;
  detail: number;
  simTime: number;
  frameIndex: number;
  maxPrimarySteps: number;
  lightSteps: number;
  lightningIntensity: number;
  lightningDir: THREE.Vector3;
  dt: number;
  /** Optional quality cap on simultaneous rendered hero clouds (defaults to 10 compact / 18 desktop) */
  maxVisible?: number;
  /** Disable per-face hero count cap (used by 360° cubemap .hdr export for 100% seamless face borders) */
  unlimitedVisible?: boolean;
}

/**
 * Hybrid Fluid-Simulated Hero Cloud Field for Skyscape
 *
 * Streams 2-4 real A100 Navier-Stokes fluid volumes (~1-2 MB gzip) asynchronously in the background,
 * places 10-22 non-overlapping seeded cloud cathedrals across 360° around the camera (1 unit = 1 km),
 * frustum-culls & back-to-front sorts them, and composites them over the distant procedural sky using
 * exact hardware premultiplied-alpha radiative transfer.
 */
export class HeroCloudField {
  private readonly compact: boolean;
  private readonly scene: THREE.Scene;
  private readonly boxGeom: THREE.BoxGeometry;
  private readonly placeholderTex: THREE.Data3DTexture;
  private readonly material: THREE.ShaderMaterial;
  private readonly mesh: THREE.Mesh;
  private readonly virgaScene: THREE.Scene;
  private readonly virgaMaterial: THREE.ShaderMaterial;
  private readonly virgaMesh: THREE.Mesh;

  private readonly loadedMap = new Map<string, LoadedHeroVolume>();
  private readonly congestusPool: LoadedHeroVolume[] = [];
  private readonly humilisPool: LoadedHeroVolume[] = [];
  private anvilVol: LoadedHeroVolume | null = null;

  private coreLoadingPromise: Promise<void> | null = null;
  private anvilLoadingPromise: Promise<void> | null = null;
  private coreReady = false;
  private disposed = false;
  private fadeIn = 0.0;

  private activeSeed = -1;
  private activeRegime: WeatherRegime = 'fair';
  private instances: HeroInstance[] = [];

  private readonly frustum = new THREE.Frustum();
  private readonly projScreenMat = new THREE.Matrix4();
  private readonly tmpSphere = new THREE.Sphere();
  private readonly tmpRigidMat = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScaleOne = new THREE.Vector3(1, 1, 1);
  private readonly tmpVirgaPos = new THREE.Vector3();
  private readonly yAxis = new THREE.Vector3(0, 1, 0);
  private readonly visibleList: HeroInstance[] = [];
  private preparedFrameId = -1;
  private preparedGlobalOpacity = 0;
  private preparedCumulusWeight = 0;
  private preparedStormWeight = 0;

  constructor(
    detailTex: THREE.Data3DTexture,
    blueNoiseTex: THREE.Texture,
    weatherTex: THREE.Texture,
    hdrEncodeScale: number,
    compact = false
  ) {
    this.compact = compact;
    this.scene = new THREE.Scene();
    this.boxGeom = new THREE.BoxGeometry(1, 1, 1);

    const placeholder = makeR8Texture(new Uint8Array([0]), [1, 1, 1]);
    this.placeholderTex = placeholder;

    // Exact hardware premultiplied-alpha radiative transfer over distant procedural sky:
    //   out.rgb = 1 * L_hero + T_hero * L_bg
    //   out.a   = 0 * T_hero + T_hero * T_bg
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: CLOUD_VERTEX_SHADER,
      fragmentShader: CLOUD_FRAGMENT_SHADER,
      side: THREE.BackSide,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.SrcAlphaFactor,
      blendEquationAlpha: THREE.AddEquation,
      blendSrcAlpha: THREE.ZeroFactor,
      blendDstAlpha: THREE.SrcAlphaFactor,
      uniforms: {
        uVolume: { value: placeholder },
        uDetailVolume: { value: detailTex },
        uBlueNoiseTex: { value: blueNoiseTex },
        uWeatherTex: { value: weatherTex },
        uInvModel: { value: new THREE.Matrix4() },
        uBoxHalf: { value: new THREE.Vector3(1, 1, 1) },
        uDetailOffset: { value: new THREE.Vector3(0, 0, 0) },
        uAerialScale: { value: 0.0135 },
        uZoomScale: { value: 1.0 },
        uDensity: { value: 3.0 },
        uDetail: { value: 0.44 },
        uDetailFreq: { value: 1.15 },
        uWispyShear: { value: 0.0 },
        uTime: { value: 0.0 },
        uFrameIndex: { value: 0 },
        uPrimarySteps: { value: 52 },
        uLightSteps: { value: 5 },
        uHdrEncodeScale: { value: hdrEncodeScale },
        uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5) },
        uSunColor: { value: new THREE.Vector3(1.0, 0.95, 0.86) },
        uSunIntensity: { value: 3.4 },
        uSkyZenith: { value: new THREE.Vector3(0.014, 0.085, 0.44) },
        uSkyHorizon: { value: new THREE.Vector3(0.34, 0.60, 0.90) },
        uAmbientTop: { value: new THREE.Vector3(0.19, 0.39, 0.86) },
        uAmbientBottom: { value: new THREE.Vector3(0.064, 0.096, 0.17) },
        uOvercast: { value: 0.0 },
        uTurbidity: { value: 1.2 },
        uOpacityScale: { value: 1.0 },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
        uLightningIntensity: { value: 0.0 },
        uLightningDir: { value: new THREE.Vector3(0, 0.2, -1) },
        uStormAnvil: { value: 0.0 },
        uStorminess: { value: 0.0 },
        uSkyscapeHero: { value: 1.0 },
        uWindOffset: { value: new THREE.Vector2(0, 0) },
        uSeedWeatherOffset: { value: new THREE.Vector2(0, 0) },
        uSeedWeatherScale: { value: 1.0 },
        uSeedRot: { value: new THREE.Vector2(1, 0) },
        uCoverage: { value: 0.46 },
        uBreaks: { value: 0.24 },
        uLayerBase: { value: SKY_CLOUD_BASE_KM },
        uLayerThickness: { value: 3.6 },
      },
    });

    this.mesh = new THREE.Mesh(this.boxGeom, this.material);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);

    this.virgaScene = new THREE.Scene();
    this.virgaMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: CLOUD_VERTEX_SHADER,
      fragmentShader: VIRGA_FRAGMENT_SHADER,
      side: THREE.BackSide,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.SrcAlphaFactor,
      blendEquationAlpha: THREE.AddEquation,
      blendSrcAlpha: THREE.ZeroFactor,
      blendDstAlpha: THREE.SrcAlphaFactor,
      uniforms: {
        uVolume: { value: placeholder },
        uDetailVolume: { value: detailTex },
        uBlueNoiseTex: { value: blueNoiseTex },
        uInvModel: { value: new THREE.Matrix4() },
        uBoxHalf: { value: new THREE.Vector3(1, 1, 1) },
        uDetailOffset: { value: new THREE.Vector3(0, 0, 0) },
        uTime: { value: 0.0 },
        uFrameIndex: { value: 0 },
        uHdrEncodeScale: { value: hdrEncodeScale },
        uOpacityScale: { value: 1.0 },
        uStorminess: { value: 0.0 },
        uDepthRange: { value: SKYSCAPE_DEPTH_RANGE_KM },
        uAerialScale: { value: 0.0135 },
        uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5) },
        uSunColor: { value: new THREE.Vector3(1.0, 0.95, 0.86) },
        uSkyHorizon: { value: new THREE.Vector3(0.34, 0.60, 0.90) },
        uAmbientBottom: { value: new THREE.Vector3(0.064, 0.096, 0.17) },
        uOvercast: { value: 0.0 },
        uLightningIntensity: { value: 0.0 },
      },
    });
    this.virgaMesh = new THREE.Mesh(this.boxGeom, this.virgaMaterial);
    this.virgaMesh.frustumCulled = false;
    this.virgaScene.add(this.virgaMesh);
  }

  /** Starts non-blocking background streaming of the core real Colab Navier-Stokes volumes (~1-2 MB),
   *  yielding 1 frame between GPU uploads to eliminate boot/streaming micro-freezes. */
  public preloadCore(): Promise<void> {
    if (this.coreLoadingPromise) return this.coreLoadingPromise;
    const specs = this.compact ? MOBILE_HERO_SPECS : CORE_HERO_SPECS;
    const nextFrame = () =>
      typeof requestAnimationFrame === 'function'
        ? new Promise<void>((r) => requestAnimationFrame(() => r()))
        : Promise.resolve();

    let uploadChain = Promise.resolve();
    this.coreLoadingPromise = Promise.all(
      specs.map(async (spec) => {
        try {
          const data = await fetchAndDecompressUint8(spec.url);
          if (this.disposed) return;
          const baseFrac = measureBaseFraction(data, spec.dims);
          // Serialize GPU 3D texture creation across separate animation frames (0 frame hitch!)
          uploadChain = uploadChain.then(async () => {
            if (this.disposed) return;
            const texture = makeR8Texture(data, spec.dims);
            const loaded: LoadedHeroVolume = { spec, texture, baseFrac };
            this.loadedMap.set(spec.id, loaded);
            if (spec.kind === 'congestus') this.congestusPool.push(loaded);
            else if (spec.kind === 'humilis') this.humilisPool.push(loaded);
            await nextFrame();
          });
          await uploadChain;
        } catch {
          // Graceful degradation: procedural Skyscape remains 100% functional if a volume fails
        }
      })
    ).then(() => {
      if (!this.disposed && (this.congestusPool.length > 0 || this.humilisPool.length > 0)) {
        this.coreReady = true;
      }
    });

    return this.coreLoadingPromise;
  }

  /** Lazily streams the real A100 Cumulonimbus Anvil supercell when Storm regime is active */
  private ensureStormAnvil(): void {
    if (this.anvilLoadingPromise || this.compact) return;
    this.anvilLoadingPromise = (async () => {
      try {
        const data = await fetchAndDecompressUint8(STORM_ANVIL_SPEC.url);
        if (this.disposed) return;
        const texture = makeR8Texture(data, STORM_ANVIL_SPEC.dims);
        this.anvilVol = {
          spec: STORM_ANVIL_SPEC,
          texture,
          baseFrac: measureBaseFraction(data, STORM_ANVIL_SPEC.dims),
        };
        this.loadedMap.set(STORM_ANVIL_SPEC.id, this.anvilVol);
      } catch {
        // Ignore gracefully
      }
    })();
  }

  public isReady(): boolean {
    return this.coreReady;
  }

  public async waitForReady(): Promise<boolean> {
    if (!this.coreReady) {
      await this.preloadCore();
    }
    if (this.activeRegime === 'storm' && this.anvilLoadingPromise) {
      await this.anvilLoadingPromise;
    }
    return this.coreReady;
  }

  public snapFadeIn(): void {
    if (this.coreReady) this.fadeIn = 1.0;
  }

  public getHdrEncodeScale(): number {
    return this.material.uniforms.uHdrEncodeScale.value as number;
  }

  public setHdrEncodeScale(scale: number): void {
    this.material.uniforms.uHdrEncodeScale.value = scale;
    this.virgaMaterial.uniforms.uHdrEncodeScale.value = scale;
  }

  /**
   * Deterministically builds a non-overlapping 360° Poisson-disc layout of real fluid-simulated
   * hero clouds for the given seed & weather regime.
   */
  public syncSeedAndRegime(seed: number, regime: WeatherRegime): void {
    const s = normalizeSeed(seed);
    if (regime === 'storm') this.ensureStormAnvil();
    if (s === this.activeSeed && regime === this.activeRegime && this.instances.length > 0) {
      return;
    }
    this.activeSeed = s;
    this.activeRegime = regime;

    const rng = createSeededRng(s ^ (regime === 'storm' ? 0x9e3779b9 : 0x517cc1b7));
    const maxCount = this.compact ? 14 : 26;
    const placed: HeroInstance[] = [];

    const tryAdd = (
      kind: 'congestus' | 'humilis' | 'anvil',
      x: number,
      z: number,
      scaleKm: number,
      coverageThreshold: number,
      densityMul: number,
      overlapAllowance = 0.86,
      stormCore = false
    ): boolean => {
      const refBox =
        kind === 'anvil'
          ? STORM_ANVIL_SPEC.boxScale
          : kind === 'congestus'
            ? CORE_HERO_SPECS[0].boxScale
            : CORE_HERO_SPECS[3].boxScale;
      const aspectXZ = 0.86 + rng() * 0.34;
      const aspectY = kind === 'anvil' ? 0.94 + rng() * 0.14 : 0.86 + rng() * 0.28;
      const halfX = refBox[0] * 0.5 * scaleKm * aspectXZ;
      const halfY = refBox[1] * 0.5 * scaleKm * aspectY;
      const halfZ = refBox[2] * 0.5 * scaleKm / Math.sqrt(aspectXZ);
      const radXZ = Math.hypot(halfX, halfZ);

      for (const other of placed) {
        const dx = x - other.baseX;
        const dz = z - other.baseZ;
        const otherRadXZ = Math.hypot(other.boxHalf.x, other.boxHalf.z);
        const minDist = (radXZ + otherRadXZ) * overlapAllowance;
        if (dx * dx + dz * dz < minDist * minDist) return false;
      }

      placed.push({
        specKind: kind,
        variantIdx: Math.floor(rng() * 18),
        baseX: x,
        baseZ: z,
        altOffsetKm: (rng() - 0.5) * 0.14,
        rotY: rng() * Math.PI * 2.0,
        scaleKm,
        aspectXZ,
        aspectY,
        detailOffset: new THREE.Vector3(rng() * 14.0, rng() * 14.0, rng() * 14.0),
        densityMul,
        coverageThreshold,
        stormCore,
        worldPos: new THREE.Vector3(),
        boxHalf: new THREE.Vector3(halfX, halfY, halfZ),
        boundingRadius: Math.hypot(halfX, halfY, halfZ),
        distSq: 0,
      });
      return true;
    };

    // 1. Cinematic foreground & midground composition in the forward hemisphere (-Z):
    //    Creates layered depth (near overhead puffs -> grand midground cumulus banks -> horizon bridge)
    //    so every seed opens with an immersive, asymmetrical real-fluid skyscape!
    const primarySide = rng() < 0.5 ? -1 : 1;

    // Hero Cathedral A (mid-near forward flank, elevated distance for true atmospheric scale & altitude!)
    const heroAngle1 = -Math.PI * 0.5 + primarySide * (0.16 + rng() * 0.24);
    const heroDist1 = regime === 'storm' ? 11.5 + rng() * 2.8 : 9.4 + rng() * 2.8;
    const heroKind1 = regime === 'storm' && !this.compact ? 'anvil' : 'congestus';
    const heroScale1 = heroKind1 === 'anvil' ? 2.45 + rng() * 0.35 : 1.95 + rng() * 0.38;
    const h1x = Math.cos(heroAngle1) * heroDist1;
    const h1z = Math.sin(heroAngle1) * heroDist1;
    tryAdd(heroKind1, h1x, h1z, heroScale1, 0.05, 1.04, 0.84, regime === 'storm');

    // Shoulder cloud nestled naturally next to Hero Cathedral A (forms an authentic multi-cell cloud bank!)
    const shoulderAngle = heroAngle1 + primarySide * (0.28 + rng() * 0.14);
    const shoulderDist = heroDist1 + 2.2 + rng() * 2.6;
    tryAdd(
      'humilis',
      Math.cos(shoulderAngle) * shoulderDist,
      Math.sin(shoulderAngle) * shoulderDist,
      1.65 + rng() * 0.42,
      0.08,
      0.98,
      0.80
    );

    // Hero Cathedral B (opposite flank at a distinctly different depth & scale for natural perspective!)
    const heroAngle2 = -Math.PI * 0.5 - primarySide * (0.24 + rng() * 0.28);
    const heroDist2 = 13.8 + rng() * 4.2;
    tryAdd(
      'congestus',
      Math.cos(heroAngle2) * heroDist2,
      Math.sin(heroAngle2) * heroDist2,
      2.15 + rng() * 0.48,
      0.10,
      1.02,
      0.84
    );

    // Mid-near fair-weather cumulus puff (natural high-altitude parallax without looming low over camera!)
    const nearAngle = -Math.PI * 0.5 - primarySide * (0.36 + rng() * 0.24);
    const nearDist = 6.2 + rng() * 2.2;
    tryAdd(
      'humilis',
      Math.cos(nearAngle) * nearDist,
      Math.sin(nearAngle) * nearDist,
      1.25 + rng() * 0.36,
      0.14,
      0.95,
      0.82
    );

    // Secondary canopy puff at natural distance (prevents giant blurry overhead ceiling in S1/S4/S8!)
    const canopyAngle = -Math.PI * 0.5 + primarySide * (0.48 + rng() * 0.25);
    const canopyDist = 5.8 + rng() * 2.0;
    tryAdd(
      'humilis',
      Math.cos(canopyAngle) * canopyDist,
      Math.sin(canopyAngle) * canopyDist,
      1.12 + rng() * 0.32,
      0.18,
      0.92,
      0.80
    );

    // Mid-far bridge cumulus cluster (15-21 km forward) seamlessly connecting Hero foreground to procedural horizon!
    for (let b = 0; b < 4; b++) {
      const bAngle = -Math.PI * 0.5 + ((b - 1.5) * 0.34) + (rng() - 0.5) * 0.16;
      const bDist = 15.5 + rng() * 6.5;
      const bKind = b % 2 === 0 ? 'congestus' : 'humilis';
      tryAdd(
        bKind,
        Math.cos(bAngle) * bDist,
        Math.sin(bAngle) * bDist,
        (bKind === 'congestus' ? 2.1 : 1.9) + rng() * 0.65,
        0.14 + b * 0.05,
        0.96 + rng() * 0.12,
        0.78
      );
    }

    // Extra storm feeder towers flanking the supercell trunk so it roots organically into the storm front
    if (regime === 'storm' && !this.compact) {
      for (let sf = 0; sf < 3; sf++) {
        const fa = heroAngle1 + (sf - 1) * 0.38 + (rng() - 0.5) * 0.14;
        const fd = heroDist1 + 3.5 + rng() * 5.0;
        tryAdd('congestus', Math.cos(fa) * fd, Math.sin(fa) * fd, 2.0 + rng() * 0.6, 0.20, 1.12, 0.76, true);
      }
      const a2 = -Math.PI * 0.5 - primarySide * (0.48 + rng() * 0.45);
      const d2 = 17.5 + rng() * 5.5;
      tryAdd('anvil', Math.cos(a2) * d2, Math.sin(a2) * d2, 2.65 + rng() * 0.45, 0.28, 1.14, 0.80, true);
    }

    // 2. Populate full 360° surrounding skyscape (near, mid, and outer transition ring up to 26 km)
    let attempts = 0;
    while (placed.length < maxCount && attempts < 420) {
      attempts++;
      const angle = rng() * Math.PI * 2.0;
      const u = rng();
      const dist = 5.2 + Math.sqrt(u) * 21.0;
      const x = Math.cos(angle) * dist;
      const z = Math.sin(angle) * dist;
      const isCongestus =
        regime === 'storm' ? rng() < 0.76 : regime === 'broken' ? rng() < 0.62 : rng() < 0.52;
      const kind = isCongestus ? 'congestus' : 'humilis';
      const scaleKm = isCongestus ? 1.75 + rng() * 0.95 : 1.45 + rng() * 0.85;
      const orderFrac = placed.length / maxCount;
      // Compressed into 0.08..0.52 so every cumulus has fully grown in before the 0.55..0.78 deck hand-off
      const covThresh = 0.08 + orderFrac * 0.44;
      tryAdd(kind, x, z, scaleKm, covThresh, 0.92 + rng() * 0.18, 0.82);
    }

    this.instances = placed;
  }

  /**
   * Hero hand-off radius (km) for the procedural Skyscape. The shader only softly THINS coverage inside the
   * annulus where hero cumulus live (never the zenith column), scaled by this radius / 11 km. It is tied to
   * actual hero occupancy: zero when the field is not streamed, at very low coverage (few heroes), once the
   * cumulus have handed off to the deck (>= 78%), and at cruise altitude.
   */
  public getActiveClearRadiusKm(coverage: number, camAltKm: number): number {
    if (!this.coreReady || this.fadeIn < 0.05) return 0.0;
    const occupancy = smoothstep(0.04, 0.30, coverage) * cumulusCoverageFade(coverage);
    const weight = this.fadeIn * occupancy * heroAltitudeFade(camAltKm);
    return weight > 0.02 ? 11.0 * weight : 0.0;
  }

  private resolveVolume(inst: HeroInstance): LoadedHeroVolume | null {
    if (inst.specKind === 'anvil' && this.anvilVol) return this.anvilVol;
    if (inst.specKind === 'congestus' && this.congestusPool.length > 0) {
      return this.congestusPool[inst.variantIdx % this.congestusPool.length];
    }
    if (this.humilisPool.length > 0) {
      return this.humilisPool[inst.variantIdx % this.humilisPool.length];
    }
    return this.congestusPool[0] ?? null;
  }

  public getEstimatedVramBytes(): number {
    let total = 0;
    for (const v of this.loadedMap.values()) {
      const [nx, ny, nz] = v.spec.dims;
      total += nx * ny * nz;
    }
    return total;
  }

  /**
   * Frustum-culls & sorts visible Hero clouds BEFORE binding/clearing heroRT so empty frames
   * (Above 5.45 km, Overcast, Clear sky) skip FBO clear & merge passes completely!
   */
  public prepareFrame(camera: THREE.PerspectiveCamera, opts: HeroRenderOptions): number {
    this.visibleList.length = 0;
    this.preparedFrameId = -1;
    if (!this.coreReady || this.instances.length === 0) return 0;

    if (this.fadeIn < 1.0) {
      this.fadeIn = Math.min(1.0, this.fadeIn + Math.max(opts.dt, 0.016) * 2.4);
    }

    const atm = opts.atmosphere;
    const cov = atm.coverage;
    if (cov <= 0.03) return 0;

    const cumulusWeight = cumulusCoverageFade(cov);
    const stormWeight = this.activeRegime === 'storm' ? stormCoreCoverageFade(cov) : cumulusWeight;
    const globalOpacity = this.fadeIn * heroAltitudeFade(camera.position.y);
    if (globalOpacity * Math.max(cumulusWeight, stormWeight) <= 0.01) return 0;

    this.projScreenMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.projScreenMat);

    const camX = camera.position.x;
    const camY = camera.position.y;
    const camZ = camera.position.z;
    const windX = opts.windOffset.x;
    const windZ = opts.windOffset.y;

    for (let i = 0; i < this.instances.length; i++) {
      const inst = this.instances[i];
      if (cov < inst.coverageThreshold) continue;
      if ((inst.stormCore ? stormWeight : cumulusWeight) <= 0.01) continue;

      const wx = wrapCoord(inst.baseX - windX, camX);
      const wz = wrapCoord(inst.baseZ - windZ, camZ);
      const dx = wx - camX;
      const dz = wz - camZ;
      const horizDistSq = dx * dx + dz * dz;
      if (horizDistSq > 28.5 * 28.5) continue;

      const vol = this.resolveVolume(inst);
      if (!vol) continue;

      const sx = vol.spec.boxScale[0] * inst.scaleKm * inst.aspectXZ;
      const sy = vol.spec.boxScale[1] * inst.scaleKm * inst.aspectY;
      const sz = (vol.spec.boxScale[2] * inst.scaleKm) / Math.sqrt(inst.aspectXZ);
      const halfY = sy * 0.5;

      const earthDip = horizDistSq / (2.0 * SKY_PLANET_RADIUS_KM);
      const baseAlt = atm.layerBaseKm || SKY_CLOUD_BASE_KM;
      const visibleBase = baseAlt + inst.altOffsetKm - HERO_BASE_SINK_KM - earthDip;
      const wy = visibleBase - vol.baseFrac * sy + halfY;

      inst.worldPos.set(wx, wy, wz);
      inst.boxHalf.set(sx * 0.5, halfY, sz * 0.5);
      inst.boundingRadius = Math.hypot(sx * 0.5, halfY, sz * 0.5);

      this.tmpSphere.center.copy(inst.worldPos);
      this.tmpSphere.radius = inst.boundingRadius * (opts.unlimitedVisible ? 1.15 : 1.0);
      if (!this.frustum.intersectsSphere(this.tmpSphere)) continue;

      const dy = wy - camY;
      inst.distSq = horizDistSq + dy * dy;
      this.visibleList.push(inst);
    }

    if (this.visibleList.length === 0) return 0;

    this.visibleList.sort((a, b) => a.distSq - b.distSq);
    if (!opts.unlimitedVisible) {
      const maxVisible = opts.maxVisible ?? (this.compact ? 10 : 18);
      if (this.visibleList.length > maxVisible) {
        this.visibleList.length = maxVisible;
      }
    }
    this.visibleList.reverse();

    this.preparedFrameId = opts.frameIndex;
    this.preparedGlobalOpacity = globalOpacity;
    this.preparedCumulusWeight = cumulusWeight;
    this.preparedStormWeight = stormWeight;
    return this.visibleList.length;
  }

  /**
   * Renders all frustum-visible real Colab Navier-Stokes hero clouds back-to-front into the active
   * Skyscape render target using exact hardware premultiplied-alpha blending.
   */
  public render(
    renderer: THREE.WebGLRenderer,
    camera: THREE.PerspectiveCamera,
    opts: HeroRenderOptions,
    alreadyPrepared = false
  ): number {
    if (!alreadyPrepared) {
      if (this.prepareFrame(camera, opts) === 0) return 0;
    } else if (this.visibleList.length === 0) {
      return 0;
    }

    const atm = opts.atmosphere;
    const cov = atm.coverage;
    const camY = camera.position.y;
    const cumulusWeight = this.preparedCumulusWeight;
    const stormWeight = this.preparedStormWeight;
    const globalOpacity = this.preparedGlobalOpacity;

    const u = this.material.uniforms;
    u.uSunDir.value.copy(opts.sunDir);
    u.uSunColor.value.set(atm.sunColor[0], atm.sunColor[1], atm.sunColor[2]);
    // Calibrated against skyscapeCloudShader's directLight factor (0.33 vs 0.52) for seamless horizon match
    u.uSunIntensity.value = atm.sunIntensity * 0.76;
    u.uSkyZenith.value.set(atm.skyZenith[0], atm.skyZenith[1], atm.skyZenith[2]);
    u.uSkyHorizon.value.set(atm.skyHorizon[0], atm.skyHorizon[1], atm.skyHorizon[2]);
    u.uAmbientTop.value.set(atm.ambientTop[0], atm.ambientTop[1], atm.ambientTop[2]);
    u.uAmbientBottom.value.set(atm.ambientBottom[0], atm.ambientBottom[1], atm.ambientBottom[2]);
    u.uOvercast.value = atm.overcast;
    u.uTurbidity.value = atm.turbidity;
    u.uStorminess.value = atm.storminess;
    u.uWeatherTex.value = opts.weatherTex;
    u.uWindOffset.value.copy(opts.windOffset);
    u.uSeedWeatherOffset.value.copy(opts.seedWeatherOffset);
    u.uSeedWeatherScale.value = opts.seedWeatherScale;
    u.uSeedRot.value.copy(opts.seedRot);
    u.uCoverage.value = atm.coverage;
    u.uBreaks.value = atm.breaks;
    u.uLayerBase.value = atm.layerBaseKm;
    u.uLayerThickness.value = atm.layerThicknessKm;
    u.uTime.value = opts.simTime;
    u.uFrameIndex.value = opts.frameIndex;
    u.uLightSteps.value = opts.lightSteps;
    u.uLightningIntensity.value = opts.lightningIntensity;
    u.uLightningDir.value.copy(opts.lightningDir);

    const airDensity = Math.exp(-Math.max(camY, 0.02) * 0.12);
    u.uAerialScale.value = (0.0068 + 0.0077 * airDensity) * (1.0 + 0.16 * atm.overcast);

    const zoomScale = Math.max(0.75, Math.min(2.4, 52.0 / Math.max(camera.fov, 20)));
    u.uZoomScale.value = zoomScale;

    for (let i = 0; i < this.visibleList.length; i++) {
      const inst = this.visibleList[i];
      const vol = this.resolveVolume(inst);
      if (!vol) continue;

      const dist = Math.sqrt(inst.distSq);
      const distFade = 1.0 - smoothstep(19.0, 26.2, dist);
      const covFade = smoothstep(inst.coverageThreshold, inst.coverageThreshold + 0.14, cov);
      const regimeFade = inst.stormCore ? stormWeight : cumulusWeight;
      const opacityScale = globalOpacity * distFade * covFade * regimeFade;
      if (opacityScale <= 0.01) continue;

      // Rigid world-space transform (translation + Y-rotation ONLY -> exact world km preserved in uInvModel!)
      this.tmpQuat.setFromAxisAngle(this.yAxis, inst.rotY);
      this.tmpRigidMat.compose(inst.worldPos, this.tmpQuat, this.tmpScaleOne);
      u.uInvModel.value.copy(this.tmpRigidMat).invert();

      this.mesh.position.copy(inst.worldPos);
      this.mesh.quaternion.copy(this.tmpQuat);
      this.mesh.scale.set(inst.boxHalf.x * 2.0, inst.boxHalf.y * 2.0, inst.boxHalf.z * 2.0);
      this.mesh.updateMatrixWorld(true);

      // Distance-adaptive primary steps: razor-sharp close-up, lean budget past 12 km for rock-solid >= 90 fps
      const distLod = 1.0 - smoothstep(7.0, 24.0, dist);
      const minSteps = inst.specKind === 'anvil' ? 42 : 34;
      const steps = Math.max(minSteps, Math.round(opts.maxPrimarySteps * (0.48 + 0.42 * distLod)));

      u.uVolume.value = vol.texture;
      u.uBoxHalf.value.copy(inst.boxHalf);
      u.uDetailOffset.value.copy(inst.detailOffset);
      u.uPrimarySteps.value = steps;
      u.uLightSteps.value = dist > 13.0 ? Math.min(opts.lightSteps, 4) : opts.lightSteps;
      u.uDensity.value = opts.density * inst.densityMul * 0.96;
      u.uDetail.value = Math.min(0.62, vol.spec.erosion * (0.65 + 0.65 * opts.detail));
      u.uDetailFreq.value = vol.spec.detailFreq;
      u.uWispyShear.value = vol.spec.wispyShear;
      u.uOpacityScale.value = opacityScale;
      u.uStormAnvil.value = inst.specKind === 'anvil' ? atm.storminess : 0.0;

      // For Storm Cumulonimbus Anvils, sort Virga vs Anvil by camera altitude so rain curtains
      // composite IN FRONT of the anvil base when viewed from below, and BEHIND it when viewed from above!
      const drawVirga = inst.specKind === 'anvil' && atm.storminess > 0.35;
      const anvilBaseY = inst.worldPos.y - inst.boxHalf.y + vol.baseFrac * inst.boxHalf.y * 2.0;
      const renderVirgaPass = () => {
        const virgaHalfY = Math.min(0.85, inst.boxHalf.y * 0.36);
        const virgaY = anvilBaseY + 0.06 - virgaHalfY;
        const vu = this.virgaMaterial.uniforms;
        this.tmpVirgaPos.set(inst.worldPos.x, virgaY, inst.worldPos.z);
        this.tmpRigidMat.compose(this.tmpVirgaPos, this.tmpQuat, this.tmpScaleOne);
        vu.uInvModel.value.copy(this.tmpRigidMat).invert();
        vu.uVolume.value = vol.texture;
        vu.uBoxHalf.value.set(inst.boxHalf.x * 0.88, virgaHalfY, inst.boxHalf.z * 0.88);
        vu.uDetailOffset.value.copy(inst.detailOffset);
        vu.uTime.value = opts.simTime;
        vu.uFrameIndex.value = opts.frameIndex;
        vu.uOpacityScale.value = opacityScale;
        vu.uStorminess.value = atm.storminess;
        vu.uAerialScale.value = u.uAerialScale.value;
        vu.uSunDir.value.copy(opts.sunDir);
        vu.uSunColor.value.set(atm.sunColor[0], atm.sunColor[1], atm.sunColor[2]);
        vu.uSkyHorizon.value.set(atm.skyHorizon[0], atm.skyHorizon[1], atm.skyHorizon[2]);
        vu.uAmbientBottom.value.set(atm.ambientBottom[0], atm.ambientBottom[1], atm.ambientBottom[2]);
        vu.uOvercast.value = atm.overcast;
        vu.uLightningIntensity.value = opts.lightningIntensity;

        this.virgaMesh.position.set(inst.worldPos.x, virgaY, inst.worldPos.z);
        this.virgaMesh.quaternion.copy(this.tmpQuat);
        this.virgaMesh.scale.set(inst.boxHalf.x * 1.76, virgaHalfY * 2.0, inst.boxHalf.z * 1.76);
        this.virgaMesh.updateMatrixWorld(true);
        renderer.render(this.virgaScene, camera);

        // Restore rigid matrix for the anvil cloud mesh
        this.tmpRigidMat.compose(inst.worldPos, this.tmpQuat, this.tmpScaleOne);
        u.uInvModel.value.copy(this.tmpRigidMat).invert();
      };

      if (drawVirga && camY >= anvilBaseY) {
        renderVirgaPass();
        renderer.render(this.scene, camera);
      } else {
        renderer.render(this.scene, camera);
        if (drawVirga) renderVirgaPass();
      }
    }

    return this.visibleList.length;
  }

  public dispose(): void {
    this.disposed = true;
    for (const v of this.loadedMap.values()) {
      v.texture.dispose();
    }
    this.loadedMap.clear();
    this.congestusPool.length = 0;
    this.humilisPool.length = 0;
    this.anvilVol = null;
    this.placeholderTex.dispose();
    this.boxGeom.dispose();
    this.material.dispose();
    this.virgaMaterial.dispose();
  }
}
