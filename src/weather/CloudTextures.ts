import * as THREE from 'three';

/**
 * GPU-Baked Seamless Volumetric Cloud Texture Suite
 * Zero React/DOM dependencies — reusable in any Three.js / WebGL2 engine.
 *
 * Generates once at boot (< 25 ms on GPU):
 *  - Desktop: 128³ shapeTex + 64³ detailTex + 512² weatherTex (~10 MB VRAM)
 *  - Mobile / Compact: 96³ shapeTex + 48³ detailTex + 512² weatherTex (~4.8 MB VRAM)
 *  - Instant GPU weather map re-bake (< 0.3 ms) per seed for genuinely distinct sky formations.
 */

const BAKE_VERTEX_SHADER = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const PERIODIC_NOISE_GLSL = /* glsl */ `
vec3 hash33(vec3 p) {
  p = vec3(
    dot(p, vec3(127.1, 311.7, 74.7)),
    dot(p, vec3(269.5, 183.3, 246.1)),
    dot(p, vec3(113.5, 271.9, 124.6))
  );
  return fract(sin(p) * 43758.5453123);
}

vec2 hash22(vec2 p) {
  p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return fract(sin(p) * 43758.5453123);
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float remap(float v, float lo1, float hi1, float lo2, float hi2) {
  float t = clamp((v - lo1) / max(hi1 - lo1, 1e-5), 0.0, 1.0);
  return lo2 + t * (hi2 - lo2);
}

// Tileable 3D Gradient Perlin Noise with exact integer period
float perlin3D(vec3 p, float period) {
  vec3 gp = p * period;
  vec3 i = floor(gp);
  vec3 f = fract(gp);
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  float n000 = dot(hash33(mod(i + vec3(0.0, 0.0, 0.0), period)) * 2.0 - 1.0, f - vec3(0.0, 0.0, 0.0));
  float n100 = dot(hash33(mod(i + vec3(1.0, 0.0, 0.0), period)) * 2.0 - 1.0, f - vec3(1.0, 0.0, 0.0));
  float n010 = dot(hash33(mod(i + vec3(0.0, 1.0, 0.0), period)) * 2.0 - 1.0, f - vec3(0.0, 1.0, 0.0));
  float n110 = dot(hash33(mod(i + vec3(1.0, 1.0, 0.0), period)) * 2.0 - 1.0, f - vec3(1.0, 1.0, 0.0));
  float n001 = dot(hash33(mod(i + vec3(0.0, 0.0, 1.0), period)) * 2.0 - 1.0, f - vec3(0.0, 0.0, 1.0));
  float n101 = dot(hash33(mod(i + vec3(1.0, 0.0, 1.0), period)) * 2.0 - 1.0, f - vec3(1.0, 0.0, 1.0));
  float n011 = dot(hash33(mod(i + vec3(0.0, 1.0, 1.0), period)) * 2.0 - 1.0, f - vec3(0.0, 1.0, 1.0));
  float n111 = dot(hash33(mod(i + vec3(1.0, 1.0, 1.0), period)) * 2.0 - 1.0, f - vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  float nxy0 = mix(nx00, nx10, u.y);
  float nxy1 = mix(nx01, nx11, u.y);
  return clamp(mix(nxy0, nxy1, u.z) * 0.65 + 0.5, 0.0, 1.0);
}

float perlinFbm3D(vec3 p, float basePeriod) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  float freq = basePeriod;
  for (int i = 0; i < 4; i++) {
    sum += amp * perlin3D(p, freq);
    norm += amp;
    freq *= 2.0;
    amp *= 0.5;
  }
  return sum / norm;
}

// Tileable 3D Inverted Worley (billowy cauliflower cells, 1 at cell center, 0 at cell boundary)
float worley3D(vec3 p, float period) {
  vec3 gp = p * period;
  vec3 id = floor(gp);
  vec3 fd = fract(gp);
  float minD2 = 4.0;

  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        vec3 off = vec3(float(dx), float(dy), float(dz));
        vec3 cell = mod(id + off, period);
        vec3 pt = off + (0.08 + 0.84 * hash33(cell)) - fd;
        minD2 = min(minD2, dot(pt, pt));
      }
    }
  }
  float d = sqrt(minD2);
  return clamp(1.0 - d, 0.0, 1.0);
}

float worleyFbm3D(vec3 p, float period) {
  float w0 = worley3D(p, period);
  float w1 = worley3D(p, period * 2.0);
  float w2 = worley3D(p, period * 4.0);
  return w0 * 0.625 + w1 * 0.25 + w2 * 0.125;
}

// Tileable 2D Gradient Perlin Noise
float perlin2D(vec2 p, float period) {
  vec2 gp = p * period;
  vec2 i = floor(gp);
  vec2 f = fract(gp);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  vec2 g00 = normalize(hash22(mod(i + vec2(0.0, 0.0), period)) * 2.0 - 1.0 + 1e-4);
  vec2 g10 = normalize(hash22(mod(i + vec2(1.0, 0.0), period)) * 2.0 - 1.0 + 1e-4);
  vec2 g01 = normalize(hash22(mod(i + vec2(0.0, 1.0), period)) * 2.0 - 1.0 + 1e-4);
  vec2 g11 = normalize(hash22(mod(i + vec2(1.0, 1.0), period)) * 2.0 - 1.0 + 1e-4);

  float n00 = dot(g00, f - vec2(0.0, 0.0));
  float n10 = dot(g10, f - vec2(1.0, 0.0));
  float n01 = dot(g01, f - vec2(0.0, 1.0));
  float n11 = dot(g11, f - vec2(1.0, 1.0));

  float nx0 = mix(n00, n10, u.x);
  float nx1 = mix(n01, n11, u.x);
  return clamp(mix(nx0, nx1, u.y) * 0.72 + 0.5, 0.0, 1.0);
}

float perlinFbm2D(vec2 p, float basePeriod) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  float freq = basePeriod;
  for (int i = 0; i < 5; i++) {
    sum += amp * perlin2D(p, freq);
    norm += amp;
    freq *= 2.0;
    amp *= 0.5;
  }
  return sum / norm;
}

// Tileable 2D Voronoi F1 distance (0 at cell center, ~0.7+ at edges) + C-infinity smooth cell weight
// (smooth softmax weighting eliminates hard Voronoi-edge knife cuts in coverage/holes/height fields!)
vec2 voronoi2D(vec2 p, float period) {
  vec2 gp = p * period;
  vec2 id = floor(gp);
  vec2 fd = fract(gp);
  float minD2 = 8.0;
  float wNum = 0.0;
  float wDen = 0.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 off = vec2(float(dx), float(dy));
      vec2 cell = mod(id + off, period);
      vec2 jitter = 0.12 + 0.76 * hash22(cell);
      vec2 d = off + jitter - fd;
      float d2 = dot(d, d);
      if (d2 < minD2) {
        minD2 = d2;
      }
      float cw = hash21(cell + vec2(19.3, 47.1));
      float k = exp(-10.0 * d2);
      wNum += cw * k;
      wDen += k;
    }
  }
  return vec2(sqrt(minD2), wNum / max(wDen, 1e-6));
}
`;

// Packs a 3D volume (size^3) into a 2D tiled grid of (cols x rows) slices in ONE single draw call
const SHAPE_3D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform float uSize;
uniform float uCols;
uniform float uRows;

${PERIODIC_NOISE_GLSL}

void main() {
  vec2 gridCoord = vUv * vec2(uCols, uRows);
  vec2 sliceIdx = floor(gridCoord);
  vec2 localUv = fract(gridCoord);
  float zSlice = sliceIdx.y * uCols + sliceIdx.x;
  float w = (zSlice + 0.5) / uSize;
  vec3 p = vec3(localUv, w);

  float pFbm = perlinFbm3D(p, 4.0);
  float w4 = worley3D(p, 4.0);
  float w8 = worley3D(p, 8.0);
  float w16 = worley3D(p, 16.0);
  float wFbm = w4 * 0.625 + w8 * 0.25 + w16 * 0.125;

  // High-contrast Perlin-Worley spanning full [0..1] range: plump rounded cauliflower crowns & deep cavities!
  float perlinWorley = mix(pFbm, wFbm, 0.68);
  perlinWorley = remap(perlinWorley, 0.22, 0.82, 0.0, 1.0);
  perlinWorley = pow(clamp(perlinWorley, 0.0, 1.0), 0.80);

  // Plump rounded cauliflower Worley octaves with crisp dark crevices between lobes (matches Single mode!)
  float w1 = pow(clamp(remap(worley3D(p, 5.0), 0.08, 0.90, 0.0, 1.0), 0.0, 1.0), 0.72);
  float w2 = pow(clamp(remap(worley3D(p, 11.0), 0.08, 0.90, 0.0, 1.0), 0.0, 1.0), 0.72);
  float w3 = pow(clamp(remap(worley3D(p, 20.0), 0.08, 0.90, 0.0, 1.0), 0.0, 1.0), 0.72);

  fragColor = vec4(
    clamp(perlinWorley, 0.0, 1.0),
    clamp(w1, 0.0, 1.0),
    clamp(w2, 0.0, 1.0),
    clamp(w3, 0.0, 1.0)
  );
}
`;

const DETAIL_3D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform float uSize;
uniform float uCols;
uniform float uRows;

${PERIODIC_NOISE_GLSL}

void main() {
  vec2 gridCoord = vUv * vec2(uCols, uRows);
  vec2 sliceIdx = floor(gridCoord);
  vec2 localUv = fract(gridCoord);
  float zSlice = sliceIdx.y * uCols + sliceIdx.x;
  float w = (zSlice + 0.5) / uSize;
  vec3 p = vec3(localUv, w);

  // Single-mode matched 3-octave plump cauliflower Worley (periods 4, 9, 18) with crisp crevice contrast
  float w0 = pow(clamp(remap(worley3D(p, 4.0), 0.08, 0.90, 0.0, 1.0), 0.0, 1.0), 0.72);
  float w1 = pow(clamp(remap(worley3D(p, 9.0), 0.08, 0.90, 0.0, 1.0), 0.0, 1.0), 0.72);
  float w2 = pow(clamp(remap(worley3D(p, 18.0), 0.08, 0.90, 0.0, 1.0), 0.0, 1.0), 0.72);
  float wisps = remap(perlinFbm3D(p + vec3(0.31, 0.17, 0.63), 6.0), 0.20, 0.80, 0.0, 1.0);

  fragColor = vec4(
    clamp(w0, 0.0, 1.0),
    clamp(w1, 0.0, 1.0),
    clamp(w2, 0.0, 1.0),
    clamp(wisps, 0.0, 1.0)
  );
}
`;

// Tileable 512x512 RGBA8 Weather Map:
// R = Macro Cloud Coverage Field (organic mesoscale banks & cumulus streets)
// G = Volumetric Hole / Break Carve Field (0 at deep clearings/holes, 1 inside cloud deck)
// B = Cloud Top Height / Relief Field (rolling domes & convective towers)
// A = Local Cloud Type / Moisture Variation
const WEATHER_2D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform vec4 uSeedVec;
uniform float uCellMix;
uniform sampler2D uFluidWeatherTex;
uniform float uUseFluidWeather;

${PERIODIC_NOISE_GLSL}

// Strictly periodic conformal integer-lattice transforms on T^2 (zero tile seam at u,v = 0/1!)
const mat2 LAT_R45 = mat2(1.0, -1.0, 1.0, 1.0);   // 45 deg, scale sqrt(2)
const mat2 LAT_R26 = mat2(2.0, -1.0, 1.0, 2.0);   // 26.6 deg, scale sqrt(5)
const mat2 LAT_R63 = mat2(1.0, 2.0, -2.0, 1.0);   // -63.4 deg, scale sqrt(5)
const mat2 LAT_R18 = mat2(3.0, -1.0, 1.0, 3.0);   // 18.4 deg, scale sqrt(10)

// Smooth 9-tap isotropic Gaussian low-pass on the mipmapped 2D Navier-Stokes weather basis.
// Eliminates thin razor-sharp 2D vortex ribbons (which would extrude into vertical cloud curtains
// and marbled ground shadows) while preserving genuine fluid convergence fronts, arcs, and clearings.
vec4 sampleFluidGaussian(vec2 uv, float lod, float r) {
  float d = r * 0.70710678;
  vec4 acc = textureLod(uFluidWeatherTex, fract(uv), lod) * 0.25;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2( r,  0.0)), lod) * 0.125;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2(-r,  0.0)), lod) * 0.125;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2( 0.0,  r)), lod) * 0.125;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2( 0.0, -r)), lod) * 0.125;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2( d,  d)), lod) * 0.0625;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2(-d,  d)), lod) * 0.0625;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2( d, -d)), lod) * 0.0625;
  acc += textureLod(uFluidWeatherTex, fract(uv + vec2(-d, -d)), lod) * 0.0625;
  return acc;
}

vec4 boostFluidContrast(vec4 v, float gain) {
  return clamp((v - 0.5) * gain + 0.5, 0.0, 1.0);
}

vec4 sampleFluidWeather(vec2 uv, vec2 sA, vec2 sB, vec2 sC) {
  // Gentle synoptic-scale fluid domain warp (no thin filament tangling!)
  vec4 wWarp0 = boostFluidContrast(sampleFluidGaussian(uv + sA, 3.0, 0.038), 2.35);
  vec4 wWarp1 = boostFluidContrast(sampleFluidGaussian(LAT_R45 * uv + sB + vec2(0.17, 0.63), 3.0, 0.038), 2.35);
  vec2 warp = (vec2(wWarp0.a, wWarp1.a) - 0.5) * 0.095 + (vec2(wWarp0.b, wWarp1.r) - 0.5) * 0.035;

  // Multi-scale strictly band-limited Navier-Stokes mesoscale fields:
  //   fSyn: broad 25-45 km synoptic fronts & blue-sky corridors (sigma ~12 px)
  //   fMac: 10-20 km advected cumulus banks & convergence streets (sigma ~7 px)
  //   fMed: 6-12 km organic cumulus clusters & dome tops (sigma ~4.5 px, never raw spaghetti!)
  vec4 fSyn = boostFluidContrast(sampleFluidGaussian(uv + sA * 0.7 + warp * 0.45, 3.0, 0.036), 2.45);
  vec4 fMac = boostFluidContrast(sampleFluidGaussian(uv + sB + warp * 0.85 + vec2(0.29, 0.41), 2.2, 0.022), 1.95);
  vec4 fMed = boostFluidContrast(sampleFluidGaussian(LAT_R45 * uv + sC + warp * 0.65 + vec2(0.31, 0.57), 2.0, 0.019), 1.80);

  // Subtle low-frequency synoptic envelope (period 2) guarantees wide distinct clear sky corridors across seeds
  float synAnchor = perlinFbm2D(fract(uv + sA * 0.7 + warp * 0.55), 2.0);

  float wCell = clamp(uCellMix, 0.18, 0.50);
  float covRaw =
    synAnchor * 0.22 +
    fSyn.r * ((1.0 - wCell) * 0.42) +
    fMac.r * ((1.0 - wCell) * 0.36) +
    fMed.r * (wCell * 0.54) +
    fMed.b * (wCell * 0.24);
  float coverageField = remap(covRaw, 0.27, 0.80, 0.0, 1.0);

  // G: Fluid Volumetric Holes / Open-Cell Clearing Pockets
  // Calibrated to match procedural sky-v3 clearing ratio (keeps Storm ceilings brooding while
  // letting Broken / Inside carve dramatic, smooth advected fluid rifts with zero Voronoi circles!)
  vec4 hLarge = boostFluidContrast(sampleFluidGaussian(uv + sB + warp * 0.70 + vec2(0.23, 0.71), 2.8, 0.032), 2.20);
  vec4 hMed   = boostFluidContrast(sampleFluidGaussian(LAT_R45 * uv + sC + warp * 0.50 + vec2(0.53, 0.13), 2.0, 0.020), 1.85);
  float holeLarge = smoothstep(0.06, 0.44, hLarge.g);
  float holeMed   = smoothstep(0.08, 0.48, hMed.g);
  float edgePerturb = (fMed.a - 0.5) * 0.13;
  float holeField = clamp(min(holeLarge, mix(1.0, holeMed * 1.08, 0.58)) + edgePerturb, 0.0, 1.0);

  // B: Multi-Scale Fluid Cloud Top Relief (rolling sea-of-clouds domes + convective towers)
  float hMacro = fSyn.b * 0.36 + fMac.b * 0.38;
  float hCells = fMed.b * 0.26;
  float ridge = 1.0 - abs(fMac.a * 2.0 - 1.0);
  float heightField = hMacro + hCells * 0.88 + (ridge * ridge) * 0.12;
  heightField = remap(heightField, 0.16, 0.82, 0.0, 1.0);
  heightField = heightField * heightField * (3.0 - 2.0 * heightField) * 0.56 + heightField * 0.44;

  // A: Regional Fluid Cloud Type / Moisture Variation
  float typeField = clamp(fSyn.a * 0.60 + fMac.a * 0.40, 0.0, 1.0);

  return vec4(coverageField, holeField, heightField, typeField);
}

void main() {
  vec2 uv = vUv;
  vec2 sA = fract(uSeedVec.xy * 0.137);
  vec2 sB = fract(uSeedVec.zw * 0.193);
  vec2 sC = fract(vec2(uSeedVec.x + uSeedVec.z, uSeedVec.y - uSeedVec.w) * 0.113);

  if (uUseFluidWeather > 0.5) {
    fragColor = sampleFluidWeather(uv, sA, sB, sC);
    return;
  }

  // Periodic multi-scale domain warp for organic wind-swept cloud streets & non-geometric silhouettes
  vec2 warp = vec2(
    perlinFbm2D(fract(uv + sA + vec2(0.13, 0.41)), 3.0) - 0.5,
    perlinFbm2D(fract(uv + sB + vec2(0.71, 0.29)), 3.0) - 0.5
  );
  vec2 medWarp = vec2(
    perlin2D(fract(uv + sC + vec2(0.37, 0.62)), 7.0) - 0.5,
    perlin2D(fract(uv + sA + vec2(0.81, 0.14)), 7.0) - 0.5
  );
  vec2 fineWarp = vec2(
    perlin2D(fract(uv + sC + vec2(0.52, 0.18)), 13.0) - 0.5,
    perlin2D(fract(uv + sA + vec2(0.24, 0.83)), 13.0) - 0.5
  );

  // R: Hierarchical Macro Coverage Field (synoptic frontal banks + cathedral clusters + detached fractus)
  // Low-frequency synoptic swell (period 2 & 4 over 85 km tile) creates broad clear corridors vs dense banks
  vec2 covUv = fract(uv + sA + warp * 0.19 + medWarp * 0.05);
  float covSynoptic = perlinFbm2D(fract(uv + sA * 0.7 + warp * 0.12), 2.0);
  float covMacro = perlinFbm2D(covUv, 4.0);
  float covMed = perlinFbm2D(fract(uv + sB + warp * 0.13 + medWarp * 0.04 + vec2(0.37, 0.19)), 8.0);
  vec2 covCell = voronoi2D(fract(uv + sC + warp * 0.14 + medWarp * 0.04), 7.0);
  float cellBillow = pow(clamp(1.0 - covCell.x * 1.15, 0.0, 1.0), 0.85) * (0.55 + 0.45 * covCell.y);
  // Small satellite fair-weather fractus cloudlets around big cumulus clusters
  vec2 fractusCell = voronoi2D(fract(uv + sA + fineWarp * 0.07 + vec2(0.57, 0.13)), 15.0);
  float fractus = smoothstep(0.54, 0.94, clamp(1.0 - fractusCell.x * 1.42, 0.0, 1.0)) * smoothstep(0.42, 0.86, fractusCell.y) * 0.24;

  // Multi-scale warped cellular stratocumulus (replaces uniform period-23 egg-carton lattice):
  // blends irregular 9-cell, 15-cell & ridged 11-cell structures modulated by synoptic envelopes
  vec2 scWarpUv = fract(uv + sB + warp * 0.15 + medWarp * 0.06 + fineWarp * 0.03 + vec2(0.66, 0.42));
  vec2 scLo = voronoi2D(scWarpUv, 9.0);
  vec2 scHi = voronoi2D(fract(scWarpUv + vec2(0.31, 0.73) + fineWarp * 0.03), 17.0);
  float scLoB = pow(clamp(1.0 - scLo.x * 1.24, 0.0, 1.0), 0.78) * (0.52 + 0.48 * scLo.y);
  float scHiB = pow(clamp(1.0 - scHi.x * 1.28, 0.0, 1.0), 0.75) * (0.48 + 0.52 * scHi.y);
  float scScaleMix = smoothstep(0.28, 0.72, perlin2D(fract(uv + sC + warp * 0.10), 4.0));
  float scBillow = mix(scLoB, scHiB, scScaleMix * 0.58 + 0.18);

  float wCell = clamp(uCellMix, 0.18, 0.50);
  float wSyn = (1.0 - wCell) * 0.34;
  float wMacro = (1.0 - wCell) * 0.40;
  float wMed = (1.0 - wCell) * 0.26;
  float coverageField = covSynoptic * wSyn + covMacro * wMacro + covMed * wMed + cellBillow * wCell + fractus;
  // Subtle zero-mean multi-scale cellular modulation (no periodic rows!)
  coverageField += (scBillow - 0.44) * 0.065;
  coverageField = remap(coverageField, 0.20, 0.76, 0.0, 1.0);

  // G: Volumetric Holes / Breaks Carve Field (wide canyons + secondary openings)
  vec2 holeUvA = fract(uv + sB + warp * 0.18 + fineWarp * 0.05);
  vec2 vLarge = voronoi2D(holeUvA, 3.0);
  float largeHole = mix(1.0, clamp(vLarge.x * 1.56, 0.0, 1.0), smoothstep(0.12, 0.36, vLarge.y));

  vec2 holeUvB = fract(uv + sC + vec2(0.41, 0.67) + warp * 0.13 + fineWarp * 0.045);
  vec2 vMed = voronoi2D(holeUvB, 8.0);
  float medHole = mix(1.0, clamp(vMed.x * 1.72, 0.0, 1.0), smoothstep(0.26, 0.54, vMed.y));

  float edgePerturb = (perlinFbm2D(fract(uv + sA + vec2(0.19, 0.77)), 11.0) - 0.5) * 0.28;
  float holeField = clamp(min(largeHole, medHole * 1.04) + edgePerturb, 0.0, 1.0);

  // B: Multi-scale Cloud Top Relief (sea-of-clouds seen from above):
  //   macro frontal swells + irregular convective towers + warped multi-scale billow domes + ridged crests
  //   + STRICTLY PERIODIC integer-cycle undulatus rolls (zero v=0/1 tile seam!)
  vec2 hUv = fract(uv + sC + warp * 0.14 + vec2(0.61, 0.23));
  float hMacro = perlinFbm2D(hUv, 3.0);
  vec2 hCellA = voronoi2D(fract(uv + sA + warp * 0.12 + vec2(0.28, 0.54)), 7.0);
  vec2 hCellB = voronoi2D(fract(uv + sB + warp * 0.09 + vec2(0.73, 0.19)), 14.0);
  float hDome =
    pow(clamp(1.0 - hCellA.x * 1.12, 0.0, 1.0), 0.85) * (0.45 + 0.55 * hCellA.y) * 0.62 +
    pow(clamp(1.0 - hCellB.x * 1.16, 0.0, 1.0), 0.82) * (0.40 + 0.60 * hCellB.y) * 0.38;
  float ridgeN = perlinFbm2D(fract(uv + sB + warp * 0.15 + vec2(0.09, 0.71)), 6.0);
  float ridge = 1.0 - abs(ridgeN * 2.0 - 1.0);
  ridge = ridge * ridge;
  // Strictly periodic atmospheric wave rolls: integer multiples of 2*PI in both uv.x and uv.y, masked regionally
  float undMask = smoothstep(0.35, 0.75, perlin2D(fract(uv + sA + vec2(0.45, 0.17)), 3.0));
  float undulatus = (sin((uv.x * 6.0 + uv.y * 3.0 + warp.x * 2.4 + medWarp.y * 0.6) * 6.2831853) * 0.5 + 0.5) * undMask;
  float heightField =
    hMacro * 0.30 + hDome * 0.34 + scBillow * 0.16 + ridge * 0.15 + undulatus * 0.05;
  heightField = remap(heightField, 0.15, 0.78, 0.0, 1.0);
  // Gentle S-curve: decisive tall towers vs deep valleys without clipping
  heightField = heightField * heightField * (3.0 - 2.0 * heightField) * 0.58 + heightField * 0.42;

  // A: Local Cloud Type / Synoptic Moisture Variation
  float typeField = perlinFbm2D(fract(uv + sB + warp * 0.10 + vec2(0.83, 0.11)), 3.0);

  fragColor = vec4(coverageField, holeField, heightField, typeField);
}
`;

// Lightweight GPU-baked 64x64 RGBA8 tileable Blue Noise texture (< 0.2 ms GPU, 0 ms CPU boot, 16 KB VRAM).
// Applies a 5x5 toroidal Gaussian high-pass filter to 4 independent integer-hashed white noise fields,
// then equalizes back to uniform [0..1] via smooth Gaussian CDF -> clean blue-noise spatial spectrum!
const BLUE_NOISE_2D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

const float BN_SIZE = 64.0;

float pcgHash(uvec2 p, uint seed) {
  uint h = p.x * 374761393u + p.y * 668265263u + seed * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return float(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

float blueChannel(ivec2 base, uint seed) {
  float center = 0.0;
  float blur = 0.0;
  float wSum = 0.0;
  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      ivec2 q = (base + ivec2(dx, dy) + 64) & 63;
      float v = pcgHash(uvec2(q), seed);
      float r2 = float(dx * dx + dy * dy);
      float w = exp(-r2 * 0.42);
      if (dx == 0 && dy == 0) center = v;
      blur += v * w;
      wSum += w;
    }
  }
  float hp = center - (blur / wSum);
  // Gaussian CDF approximation maps zero-mean high-pass residual cleanly to uniform [0..1]
  return clamp(0.5 + 0.5 * tanh(hp * 2.95), 0.0, 1.0);
}

void main() {
  ivec2 ip = ivec2(floor(vUv * BN_SIZE)) & 63;
  fragColor = vec4(
    blueChannel(ip, 17u),
    blueChannel(ip, 53u),
    blueChannel(ip, 97u),
    blueChannel(ip, 149u)
  );
}
`;

// GPU-baked 512x512 mipmapped tileable 28-wave JONSWAP/trochoidal ocean slope+height spectrum (< 0.8 ms GPU, 1.33 MB VRAM).
// Strictly integer wavevectors (nx, nz) with |k| >= 2 guarantee 100% seamless tiling with ZERO dominant k=1 tile landmarks;
// hardware mipmaps provide artifact-free distance AA!
// Channels: R = slopeX*0.5+0.5, G = slopeZ*0.5+0.5, B = normalized wave height, A = fine crest turbulence (for storm foam)
const OCEAN_WAVE_2D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

const float TWO_PI = 6.28318530718;

void main() {
  // 28 strictly periodic integer wavevectors starting at |k| >= 2 (no dominant k=1 landmark per tile!)
  // Broad organic directional spread eliminates parallel rows while retaining subtle wind-aligned swell character.
  const vec2 K[28] = vec2[28](
    vec2( 2.0,  1.0), vec2( 1.0, -2.0), vec2( 2.0, -1.0), vec2( 2.0,  2.0),
    vec2( 3.0, -1.0), vec2( 1.0,  3.0), vec2( 3.0,  2.0), vec2( 2.0, -3.0),
    vec2( 4.0,  1.0), vec2( 3.0, -3.0), vec2( 1.0, -4.0), vec2( 4.0, -2.0),
    vec2( 5.0,  1.0), vec2( 4.0,  3.0), vec2( 3.0, -4.0), vec2( 2.0,  5.0),
    vec2( 6.0, -2.0), vec2( 5.0,  4.0), vec2( 4.0, -5.0), vec2( 7.0,  2.0),
    vec2( 6.0, -5.0), vec2( 3.0,  7.0), vec2( 8.0, -3.0), vec2( 7.0,  6.0),
    vec2( 9.0, -4.0), vec2( 5.0, -9.0), vec2(11.0,  4.0), vec2(10.0, -8.0)
  );
  const float PH[28] = float[28](
    0.42, 2.17, 4.83, 1.29, 3.65, 5.41, 0.94, 2.88, 4.19, 5.92,
    1.76, 3.24, 5.08, 0.63, 2.49, 4.55, 1.11, 3.87, 5.73, 2.04,
    0.78, 3.12, 5.29, 1.64, 4.03, 2.57, 5.61, 0.19
  );

  vec2 grad = vec2(0.0);
  float hSum = 0.0;
  float hMax = 0.0;
  float turb = 0.0;

  for (int i = 0; i < 28; i++) {
    vec2 kv = K[i];
    float kLen = length(kv);
    // Balanced directional spreading: subtle wind bias along +X without corduroy rows
    float dirBias = 0.72 + 0.28 * abs(kv.x / max(kLen, 1.0));
    float amp = pow(kLen, -1.26) * dirBias;
    float sharp = mix(0.88, 0.56, clamp((kLen - 2.0) / 11.0, 0.0, 1.0));

    float phi = dot(kv, vUv) * TWO_PI + PH[i];
    float s = sin(phi);
    float c = cos(phi);
    float e = exp(sharp * (s - 1.0));

    hSum += amp * e;
    hMax += amp;
    // Derivative d(amp * exp(sharp * (sin(phi) - 1))) / d(uv) ~ amp * sharp * e * c * kv
    grad += kv * (amp * sharp * e * c);
    if (i >= 14) {
      turb += amp * e * 2.4;
    }
  }

  float hNorm = clamp((hSum / max(hMax, 1e-4)) * 1.48, 0.0, 1.0);
  // Normalize slope into signed [-1, 1] with comfortable headroom before encoding into [0, 1]
  vec2 gEnc = clamp(grad * 0.125 * 0.5 + 0.5, 0.0, 1.0);
  float tNorm = clamp(turb * 1.35, 0.0, 1.0);

  fragColor = vec4(gEnc.x, gEnc.y, hNorm, tNorm);
}
`;

export interface ProceduralCloudTextures {
  shapeTex: THREE.Data3DTexture;
  detailTex: THREE.Data3DTexture;
  weatherTex: THREE.Texture;
  blueNoiseTex: THREE.Texture;
  oceanWaveTex: THREE.Texture;
  shapeSize: number;
  detailSize: number;
  rebakeWeather: (seedVec: [number, number, number, number], cellMix: number) => void;
  setFluidWeatherBasis: (tex: THREE.Texture | null) => void;
  dispose: () => void;
}

function makeFullscreenTriangle(): THREE.BufferGeometry {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)
  );
  return geom;
}

function bake3DTextureOnGPU(
  renderer: THREE.WebGLRenderer,
  fragmentShader: string,
  size: number,
  cols: number,
  rows: number
): THREE.Data3DTexture {
  const rtWidth = size * cols;
  const rtHeight = size * rows;

  const rt = new THREE.WebGLRenderTarget(rtWidth, rtHeight, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: false,
  });

  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const geom = makeFullscreenTriangle();
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: BAKE_VERTEX_SHADER,
    fragmentShader,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uSize: { value: size },
      uCols: { value: cols },
      uRows: { value: rows },
    },
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  scene.add(mesh);

  const prevTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(rt);
  renderer.render(scene, cam);
  renderer.setRenderTarget(prevTarget);

  const packed = new Uint8Array(rtWidth * rtHeight * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, rtWidth, rtHeight, packed);

  // Fast 32-bit word copy unpack of 2D tiled slice grid into contiguous 3D RGBA8 volume
  const volumeData = new Uint8Array(size * size * size * 4);
  const packed32 = new Uint32Array(packed.buffer);
  const vol32 = new Uint32Array(volumeData.buffer);
  const slicePixels = size * size;

  for (let z = 0; z < size; z++) {
    const col = z % cols;
    const row = Math.floor(z / cols);
    const srcX = col * size;
    const srcYBase = row * size;
    const dstSliceBase = z * slicePixels;

    for (let y = 0; y < size; y++) {
      const srcOffset = (srcYBase + y) * rtWidth + srcX;
      vol32.set(packed32.subarray(srcOffset, srcOffset + size), dstSliceBase + y * size);
    }
  }

  rt.dispose();
  geom.dispose();
  mat.dispose();

  const tex = new THREE.Data3DTexture(volumeData, size, size, size);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.internalFormat = 'RGBA8';
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.wrapR = THREE.RepeatWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

function bakeOceanWave2DOnGPU(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget {
  const rt = new THREE.WebGLRenderTarget(512, 512, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    minFilter: THREE.LinearMipmapLinearFilter,
    magFilter: THREE.LinearFilter,
    wrapS: THREE.RepeatWrapping,
    wrapT: THREE.RepeatWrapping,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: true,
  });

  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const geom = makeFullscreenTriangle();
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: BAKE_VERTEX_SHADER,
    fragmentShader: OCEAN_WAVE_2D_BAKE_FRAGMENT,
    depthTest: false,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  scene.add(mesh);

  const prevTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(rt);
  renderer.render(scene, cam);
  renderer.setRenderTarget(prevTarget);

  geom.dispose();
  mat.dispose();
  return rt;
}

function createWeatherBaker(
  renderer: THREE.WebGLRenderer,
  resolution = 512
): {
  rt: THREE.WebGLRenderTarget;
  rebake: (seedVec: [number, number, number, number], cellMix: number) => void;
  setFluidWeatherBasis: (tex: THREE.Texture | null) => void;
  dispose: () => void;
} {
  const rt = new THREE.WebGLRenderTarget(resolution, resolution, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    wrapS: THREE.RepeatWrapping,
    wrapT: THREE.RepeatWrapping,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: false,
  });

  // Always keep a valid 1x1 fallback texture bound on uFluidWeatherTex so WebGL2 never warns about incomplete samplers
  const dummyFluidTex = new THREE.DataTexture(
    new Uint8Array([128, 128, 128, 128]),
    1,
    1,
    THREE.RGBAFormat,
    THREE.UnsignedByteType
  );
  dummyFluidTex.minFilter = THREE.LinearMipmapLinearFilter;
  dummyFluidTex.magFilter = THREE.LinearFilter;
  dummyFluidTex.wrapS = THREE.RepeatWrapping;
  dummyFluidTex.wrapT = THREE.RepeatWrapping;
  dummyFluidTex.generateMipmaps = true;
  dummyFluidTex.needsUpdate = true;

  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const geom = makeFullscreenTriangle();
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: BAKE_VERTEX_SHADER,
    fragmentShader: WEATHER_2D_BAKE_FRAGMENT,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uSeedVec: { value: new THREE.Vector4(1.13, 2.71, 5.39, 8.97) },
      uCellMix: { value: 0.34 },
      uFluidWeatherTex: { value: dummyFluidTex },
      uUseFluidWeather: { value: 0.0 },
    },
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  scene.add(mesh);

  let lastSeedVec: [number, number, number, number] = [1.13, 2.71, 5.39, 8.97];
  let lastCellMix = 0.34;

  const rebake = (seedVec: [number, number, number, number], cellMix: number) => {
    lastSeedVec = [seedVec[0], seedVec[1], seedVec[2], seedVec[3]];
    lastCellMix = cellMix;
    mat.uniforms.uSeedVec.value.set(seedVec[0], seedVec[1], seedVec[2], seedVec[3]);
    mat.uniforms.uCellMix.value = cellMix;
    const prevTarget = renderer.getRenderTarget();
    renderer.setRenderTarget(rt);
    renderer.render(scene, cam);
    renderer.setRenderTarget(prevTarget);
  };

  const setFluidWeatherBasis = (tex: THREE.Texture | null) => {
    mat.uniforms.uFluidWeatherTex.value = tex ?? dummyFluidTex;
    mat.uniforms.uUseFluidWeather.value = tex ? 1.0 : 0.0;
    rebake(lastSeedVec, lastCellMix);
  };

  rebake([1.13, 2.71, 5.39, 8.97], 0.34);

  return {
    rt,
    rebake,
    setFluidWeatherBasis,
    dispose: () => {
      rt.dispose();
      dummyFluidTex.dispose();
      geom.dispose();
      mat.dispose();
    },
  };
}

function bakeBlueNoise2DOnGPU(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget {
  const rt = new THREE.WebGLRenderTarget(64, 64, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    wrapS: THREE.RepeatWrapping,
    wrapT: THREE.RepeatWrapping,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: false,
  });

  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const geom = makeFullscreenTriangle();
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: BAKE_VERTEX_SHADER,
    fragmentShader: BLUE_NOISE_2D_BAKE_FRAGMENT,
    depthTest: false,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  scene.add(mesh);

  const prevTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(rt);
  renderer.render(scene, cam);
  renderer.setRenderTarget(prevTarget);

  geom.dispose();
  mat.dispose();
  return rt;
}

/**
 * Generates the procedural 3D/2D volumetric cloud texture suite on the GPU.
 * - Desktop (`compact = false`): 128³ shape (8 MB) + 96³ detail (3.4 MB) + 512² weather (1 MB) + 64² blue noise (16 KB)
 * - Mobile (`compact = true`):   96³ shape (3.4 MB) + 48³ detail (0.43 MB) + 512² weather (1 MB) + 64² blue noise (16 KB)
 */
export function createProceduralCloudTextures(
  renderer: THREE.WebGLRenderer,
  compact = false
): ProceduralCloudTextures {
  const shapeSize = compact ? 96 : 128;
  const detailSize = compact ? 48 : 96;
  const shapeTex = compact
    ? bake3DTextureOnGPU(renderer, SHAPE_3D_BAKE_FRAGMENT, 96, 12, 8)
    : bake3DTextureOnGPU(renderer, SHAPE_3D_BAKE_FRAGMENT, 128, 16, 8);
  const detailTex = compact
    ? bake3DTextureOnGPU(renderer, DETAIL_3D_BAKE_FRAGMENT, 48, 8, 6)
    : bake3DTextureOnGPU(renderer, DETAIL_3D_BAKE_FRAGMENT, 96, 12, 8);
  const weatherBaker = createWeatherBaker(renderer, 512);
  const blueNoiseRT = bakeBlueNoise2DOnGPU(renderer);
  const oceanWaveRT = bakeOceanWave2DOnGPU(renderer);

  return {
    shapeTex,
    detailTex,
    weatherTex: weatherBaker.rt.texture,
    blueNoiseTex: blueNoiseRT.texture,
    oceanWaveTex: oceanWaveRT.texture,
    shapeSize,
    detailSize,
    rebakeWeather: weatherBaker.rebake,
    setFluidWeatherBasis: weatherBaker.setFluidWeatherBasis,
    dispose: () => {
      shapeTex.dispose();
      detailTex.dispose();
      weatherBaker.dispose();
      blueNoiseRT.dispose();
      oceanWaveRT.dispose();
    },
  };
}
