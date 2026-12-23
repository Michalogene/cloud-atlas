import * as THREE from 'three';
import {
  MULTI_SCATTER_LUT_FRAGMENT,
  SKY_IRRADIANCE_LUT_FRAGMENT,
  SKY_VIEW_LUT_FRAGMENT,
  TRANSMITTANCE_LUT_FRAGMENT,
} from '../shaders/atmosphereGLSL';
import { FULLSCREEN_VERTEX_SHADER } from '../shaders/cloudShader';

export interface AtmosphereLutParams {
  camAltKm: number;
  sunY: number;
  turbidity: number;
  /** 0..1 share of direct sunlight removed from the air below the cloud deck */
  deckShade: number;
  deckBaseKm: number;
  layerTopKm: number;
}

/**
 * Physical atmosphere look-up tables. `update()` only redraws what its inputs invalidate:
 * nothing on a static view, the two small view-dependent tables when the camera climbs or the sun moves.
 *
 * `uniforms` are shared by reference with every material that is lit by the sky.
 */
export class AtmosphereLuts {
  public readonly uniforms: Record<string, THREE.IUniform>;

  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly geometry = new THREE.BufferGeometry();
  private readonly mesh: THREE.Mesh;
  private readonly targets: Record<'transmittance' | 'multiScatter' | 'skyView' | 'irradiance', THREE.WebGLRenderTarget>;
  private readonly materials: Record<'transmittance' | 'multiScatter' | 'skyView' | 'irradiance', THREE.ShaderMaterial>;
  private mediumKey = '';
  private lightKey = '';
  private viewKey = '';

  constructor(renderer: THREE.WebGLRenderer) {
    const float =
      renderer.extensions.has('EXT_color_buffer_float') || renderer.extensions.has('EXT_color_buffer_half_float');
    const makeTarget = (w: number, h: number) =>
      new THREE.WebGLRenderTarget(w, h, {
        format: THREE.RGBAFormat,
        type: float ? THREE.HalfFloatType : THREE.UnsignedByteType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
        generateMipmaps: false,
      });
    this.targets = {
      transmittance: makeTarget(256, 64),
      multiScatter: makeTarget(96, 32),
      skyView: makeTarget(192, 160),
      irradiance: makeTarget(2, 1),
    };
    this.uniforms = {
      uTransmittanceLut: { value: this.targets.transmittance.texture },
      uMultiScatterLut: { value: this.targets.multiScatter.texture },
      uSkyViewLut: { value: this.targets.skyView.texture },
      uSkyIrradianceLut: { value: this.targets.irradiance.texture },
      uTurbidity: { value: 1.2 },
      uDeckShade: { value: 0.0 },
      uDeckBaseKm: { value: 1.9 },
    };

    // A pass must never sample its own target, so each one only binds the tables computed before it
    const { uTransmittanceLut, uMultiScatterLut, uTurbidity, uDeckShade, uDeckBaseKm } = this.uniforms;
    const medium = { uTurbidity, uDeckShade, uDeckBaseKm };
    const sunMu = { value: 0.5 };
    const makeMaterial = (fragmentShader: string, uniforms: Record<string, THREE.IUniform>) =>
      new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: FULLSCREEN_VERTEX_SHADER,
        fragmentShader,
        depthTest: false,
        depthWrite: false,
        blending: THREE.NoBlending,
        uniforms,
      });
    this.materials = {
      transmittance: makeMaterial(TRANSMITTANCE_LUT_FRAGMENT, { ...medium }),
      multiScatter: makeMaterial(MULTI_SCATTER_LUT_FRAGMENT, { ...medium, uTransmittanceLut }),
      skyView: makeMaterial(SKY_VIEW_LUT_FRAGMENT, {
        ...medium,
        uTransmittanceLut,
        uMultiScatterLut,
        uSunMu: sunMu,
        uCamAlt: { value: 0.3 },
      }),
      irradiance: makeMaterial(SKY_IRRADIANCE_LUT_FRAGMENT, {
        ...medium,
        uTransmittanceLut,
        uMultiScatterLut,
        uSunMu: sunMu,
        uLayerAlt: { value: 4.0 },
      }),
    };

    this.geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)
    );
    this.mesh = new THREE.Mesh(this.geometry, this.materials.transmittance);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);
  }

  public update(renderer: THREE.WebGLRenderer, p: AtmosphereLutParams): void {
    const mediumKey = p.turbidity.toFixed(3);
    const lightKey = [mediumKey, p.sunY.toFixed(5), p.deckShade.toFixed(3), p.deckBaseKm, p.layerTopKm.toFixed(2)].join();
    const viewKey = `${lightKey},${p.camAltKm.toFixed(4)}`;
    if (viewKey === this.viewKey) return;

    const prevTarget = renderer.getRenderTarget();
    this.uniforms.uTurbidity.value = p.turbidity;
    this.uniforms.uDeckShade.value = p.deckShade;
    this.uniforms.uDeckBaseKm.value = p.deckBaseKm;
    this.materials.skyView.uniforms.uSunMu.value = p.sunY;
    this.materials.skyView.uniforms.uCamAlt.value = Math.max(p.camAltKm, 0.0015);
    this.materials.irradiance.uniforms.uLayerAlt.value = p.layerTopKm;

    if (mediumKey !== this.mediumKey) {
      this.draw(renderer, 'transmittance');
      this.draw(renderer, 'multiScatter');
    }
    if (lightKey !== this.lightKey) this.draw(renderer, 'irradiance');
    this.draw(renderer, 'skyView');

    this.mediumKey = mediumKey;
    this.lightKey = lightKey;
    this.viewKey = viewKey;
    renderer.setRenderTarget(prevTarget);
  }

  /** Forget cached state (WebGL context restored) */
  public invalidate(): void {
    this.mediumKey = this.lightKey = this.viewKey = '';
  }

  private draw(renderer: THREE.WebGLRenderer, pass: keyof AtmosphereLuts['targets']): void {
    this.mesh.material = this.materials[pass];
    renderer.setRenderTarget(this.targets[pass]);
    renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    for (const t of Object.values(this.targets)) t.dispose();
    for (const m of Object.values(this.materials)) m.dispose();
    this.geometry.dispose();
  }
}
