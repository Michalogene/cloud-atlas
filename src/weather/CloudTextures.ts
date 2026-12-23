import * as THREE from 'three';

/**
 * GPU-Baked Seamless Volumetric Cloud Texture Suite
 * Zero React/DOM dependencies — reusable in any Three.js / WebGL2 engine.
 *
 * Generates once at boot (< 25 ms on GPU):
 *  - Desktop: 128³ shapeTex + 64³ detailTex + 1024² weatherTex + 1024² cirrusTex, all mipmapped (~29 MB VRAM)
 *  - Mobile / Compact: 96³ shapeTex + 48³ detailTex + 1024² weatherTex + 512² cirrusTex, all mipmapped (~17 MB VRAM)
 *  - Instant GPU weather map re-bake (< 0.3 ms) per seed for genuinely distinct sky formations.
 */

export const WEATHER_SIZE = 1024;
export const WEATHER_GRID = 128;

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

// Packs a 3D volume (size^3) into a 2D tiled grid of (cols x rows) slices in ONE single draw call.
// RGB = three octaves of rounded billows (convective lobes), A = smooth Perlin field.
const SHAPE_3D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform float uSize;
uniform float uCols;
uniform float uRows;

${PERIODIC_NOISE_GLSL}

// Union of spheres with random radii: round crowns, sharp creases, no popcorn regularity
float billow3D(vec3 p, float period) {
  vec3 gp = p * period;
  vec3 id = floor(gp);
  vec3 fd = fract(gp);
  float best = 0.0;
  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        vec3 off = vec3(float(dx), float(dy), float(dz));
        vec3 cell = mod(id + off, period);
        vec3 h = hash33(cell);
        vec3 d = off + 0.1 + 0.8 * h - fd;
        float r = mix(0.62, 1.05, fract(h.x * 7.13 + h.y * 3.71));
        best = max(best, (1.0 - dot(d, d) / (r * r)) * mix(0.72, 1.0, r));
      }
    }
  }
  return best;
}

void main() {
  vec2 gridCoord = vUv * vec2(uCols, uRows);
  vec2 sliceIdx = floor(gridCoord);
  vec2 localUv = fract(gridCoord);
  float zSlice = sliceIdx.y * uCols + sliceIdx.x;
  float w = (zSlice + 0.5) / uSize;
  vec3 p = vec3(localUv, w);

  vec3 warp = vec3(perlin3D(p, 4.0), perlin3D(p + vec3(0.37, 0.11, 0.73), 4.0), perlin3D(p + vec3(0.71, 0.53, 0.29), 4.0)) - 0.5;
  vec3 q = p + warp * 0.085;
  float smoothField = clamp((perlinFbm3D(p + vec3(0.19, 0.43, 0.07), 3.0) - 0.5) * 1.9 + 0.5, 0.0, 1.0);

  fragColor = vec4(billow3D(q, 5.0), billow3D(q, 11.0), billow3D(q, 23.0), smoothField);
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

// Tileable 1024x1024 half-float weather map (64 km tile), see cloudFieldGLSL.ts for how it is read:
// R = dome potential, G = dome radius (km), B = synoptic field, A = hole field
const WEATHER_2D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform vec4 uSeedVec;
uniform float uCellMix;

${PERIODIC_NOISE_GLSL}

const float TILE_KM = 64.0;
const float SHARP = 11.0;

// Accumulates one population of convective cells into a smooth union (log-sum-exp) of paraboloid domes
void addDomes(vec2 uv, float period, float strength, float moisture, float seed, inout float wSum, inout vec2 radius) {
  vec2 gp = uv * period;
  vec2 id = floor(gp);
  vec2 fd = fract(gp);
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 off = vec2(float(dx), float(dy));
      vec2 cell = mod(id + off, period) + seed;
      vec2 h = hash22(cell);
      float size = hash21(cell + 31.7);
      float rho = mix(0.42, 0.88, size * size);
      vec2 d = off + 0.12 + 0.76 * h - fd;
      // Slightly elongated footprints with random orientation
      float ang = 6.2831853 * hash21(cell + 71.3);
      vec2 ax = vec2(cos(ang), sin(ang));
      vec2 de = vec2(dot(d, ax), dot(d, vec2(-ax.y, ax.x)) * 1.32);
      float s = strength * (0.45 + 0.55 * hash21(cell + 11.9)) + moisture;
      float D = s - dot(de, de) / (rho * rho);
      float w = exp(SHARP * clamp(D, -4.0, 3.0));
      wSum += w;
      // The size blends much more gently than the shape, so neighbouring tops never step
      float wr = exp(2.6 * clamp(D, -4.0, 3.0));
      radius += vec2(rho / period * TILE_KM, 1.0) * wr;
    }
  }
}

void main() {
  vec2 uv = vUv;
  vec2 sA = fract(uSeedVec.xy * 0.137);
  vec2 sB = fract(uSeedVec.zw * 0.193);
  vec2 sC = fract(vec2(uSeedVec.x + uSeedVec.z, uSeedVec.y - uSeedVec.w) * 0.113);

  vec2 warp = vec2(perlinFbm2D(uv + sA, 5.0), perlinFbm2D(uv + sB, 5.0)) - 0.5;
  vec2 q = uv + warp * 0.055;

  // Moisture gathers the cells into banks and streets
  float bank = perlinFbm2D(uv + sC + warp * 0.10, 3.0);
  float street = perlinFbm2D(uv + sB + warp * 0.08, 8.0);
  float moisture = (bank - 0.5) * 1.55 + (street - 0.5) * 0.75;

  float wSum = 1e-9;
  vec2 radius = vec2(1e-9);
  float cells = clamp((uCellMix - 0.22) / 0.34, 0.0, 1.0);
  addDomes(q + sA, 13.0, 1.00, moisture, 3.0, wSum, radius);
  addDomes(q + sB, 25.0, 0.95, moisture - mix(0.16, 0.04, cells), 17.0, wSum, radius);
  addDomes(q + sC, 49.0, 0.85, moisture * 1.15 - mix(0.30, 0.14, cells), 41.0, wSum, radius);

  float synoptic = clamp((perlinFbm2D(uv + sA + vec2(0.31, 0.57) + warp * 0.12, 4.0) - 0.5) * 2.1 + 0.5, 0.0, 1.0);

  // Holes: irregular open cells with fbm-frayed outlines
  vec2 hq = uv + sB + warp * 0.12;
  vec2 cellA = voronoi2D(hq, 6.0);
  vec2 cellB = voronoi2D(hq + vec2(0.41, 0.67), 13.0);
  float hole = max(1.0 - cellA.x * 1.25, (1.0 - cellB.x * 1.35) * 0.92);
  hole += (perlinFbm2D(uv + sC + vec2(0.13, 0.77), 12.0) - 0.5) * 0.7;

  fragColor = vec4(log(wSum) / SHARP, radius.x / radius.y, synoptic, clamp(hole, 0.0, 1.0));
}
`;

const WEATHER_GRID_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSource;
void main() {
  fragColor = textureLod(uSource, vUv, 1.0);
}
`;

// Tileable 1024x1024 cirrus map (R = fibres, G = veil, B = patches), mipmapped.
// Ice crystals fall out of generating cells and are drawn into long curved streaks by wind shear. That is
// literally a line integral convolution: noise is smeared along a smooth curved wind field.
// The wind is bent by the Navier-Stokes weather basis when the fluid pack is available.
const CIRRUS_2D_BAKE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uFluidWeatherTex;
uniform float uUseFluidWeather;

${PERIODIC_NOISE_GLSL}

vec2 windAt(vec2 p) {
  float a = (perlinFbm2D(p + vec2(0.17, 0.61), 2.0) - 0.5) * 3.4;
  if (uUseFluidWeather > 0.5) a += (textureLod(uFluidWeatherTex, p, 4.0).a - 0.5) * 1.3;
  return vec2(cos(a), sin(a));
}

void main() {
  vec2 p = vUv;
  vec2 q = vUv;
  float fine = 0.0;
  float broad = 0.0;
  float norm = 0.0;
  const int STEPS = 72;
  for (int i = 0; i < STEPS; i++) {
    float k = float(i) / float(STEPS);
    float w = exp(-k * 2.6);
    // Generating cells: sparse tufts of small-scale convection
    float tuft = smoothstep(0.50, 0.80, perlin2D(q, 90.0)) * 0.65 + smoothstep(0.48, 0.85, perlin2D(q + 0.37, 210.0)) * 0.75;
    fine += tuft * w;
    broad += perlin2D(q + 0.11, 36.0) * w;
    norm += w;
    q -= windAt(q) * 0.0021;
  }
  fine /= norm;
  broad /= norm;
  float patches = clamp((perlinFbm2D(p + vec2(0.43, 0.29), 3.0) - 0.5) * 2.4 + 0.5, 0.0, 1.0);
  fragColor = vec4(clamp(fine * 2.1, 0.0, 1.0), clamp((broad - 0.32) * 2.7, 0.0, 1.0), patches, 1.0);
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
  cirrusTex: THREE.Texture;
  blueNoiseTex: THREE.Texture;
  oceanWaveTex: THREE.Texture;
  shapeSize: number;
  detailSize: number;
  rebakeWeather: (seedVec: [number, number, number, number], cellMix: number) => void;
  /** Coarse CPU copy of the weather map (WEATHER_GRID^2 RGBA floats, same layout as the texture) */
  readWeatherGrid: () => Float32Array;
  /** Re-bakes the cirrus wind field from the Navier-Stokes basis (null = analytic wind) */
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
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.wrapR = THREE.RepeatWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

interface Baked2D {
  rt: THREE.WebGLRenderTarget;
  uniforms: Record<string, THREE.IUniform>;
  bake: () => void;
  dispose: () => void;
}

/** A fullscreen-shader texture that can be re-baked by changing its uniforms */
function createBaked2D(
  renderer: THREE.WebGLRenderer,
  fragmentShader: string,
  size: number,
  opts: { type?: THREE.TextureDataType; mipmaps?: boolean; nearest?: boolean; anisotropy?: number },
  uniforms: Record<string, THREE.IUniform> = {}
): Baked2D {
  const filter = opts.nearest ? THREE.NearestFilter : THREE.LinearFilter;
  const rt = new THREE.WebGLRenderTarget(size, size, {
    format: THREE.RGBAFormat,
    type: opts.type ?? THREE.UnsignedByteType,
    minFilter: opts.mipmaps ? THREE.LinearMipmapLinearFilter : filter,
    magFilter: filter,
    wrapS: THREE.RepeatWrapping,
    wrapT: THREE.RepeatWrapping,
    anisotropy: opts.anisotropy ?? 1,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: opts.mipmaps ?? false,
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
    blending: THREE.NoBlending,
    uniforms,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  scene.add(mesh);
  return {
    rt,
    uniforms,
    bake: () => {
      const prevTarget = renderer.getRenderTarget();
      renderer.setRenderTarget(rt);
      renderer.render(scene, cam);
      renderer.setRenderTarget(prevTarget);
    },
    dispose: () => {
      rt.dispose();
      geom.dispose();
      mat.dispose();
    },
  };
}

/**
 * Generates the procedural 3D/2D volumetric cloud texture suite on the GPU.
 * Compact mode (mobile / low tier) uses smaller 3D volumes and a smaller cirrus map.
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
  const supportsFloat =
    renderer.extensions.has('EXT_color_buffer_float') || renderer.extensions.has('EXT_color_buffer_half_float');
  if (!supportsFloat) {
    throw new Error('Skyscape needs EXT_color_buffer_float or EXT_color_buffer_half_float.');
  }

  const weather = createBaked2D(
    renderer,
    WEATHER_2D_BAKE_FRAGMENT,
    WEATHER_SIZE,
    { type: THREE.HalfFloatType, mipmaps: true },
    { uSeedVec: { value: new THREE.Vector4(1.13, 2.71, 5.39, 8.97) }, uCellMix: { value: 0.34 } }
  );

  const weatherGrid = createBaked2D(
    renderer,
    WEATHER_GRID_FRAGMENT,
    WEATHER_GRID,
    { type: THREE.HalfFloatType },
    { uSource: { value: weather.rt.texture } }
  );

  // Valid 1x1 fallback so the cirrus sampler is never incomplete
  const flatBasis = new THREE.DataTexture(new Uint8Array([128, 128, 128, 128]), 1, 1);
  flatBasis.needsUpdate = true;
  const cirrus = createBaked2D(
    renderer,
    CIRRUS_2D_BAKE_FRAGMENT,
    compact ? 512 : 1024,
    { mipmaps: true },
    { uFluidWeatherTex: { value: flatBasis }, uUseFluidWeather: { value: 0.0 } }
  );
  cirrus.bake();

  const blueNoise = createBaked2D(renderer, BLUE_NOISE_2D_BAKE_FRAGMENT, 64, { nearest: true });
  blueNoise.bake();
  const oceanWave = createBaked2D(renderer, OCEAN_WAVE_2D_BAKE_FRAGMENT, 512, { mipmaps: true });
  oceanWave.bake();

  return {
    shapeTex,
    detailTex,
    weatherTex: weather.rt.texture,
    cirrusTex: cirrus.rt.texture,
    blueNoiseTex: blueNoise.rt.texture,
    oceanWaveTex: oceanWave.rt.texture,
    shapeSize,
    detailSize,
    rebakeWeather: (seedVec, cellMix) => {
      (weather.uniforms.uSeedVec.value as THREE.Vector4).set(...seedVec);
      weather.uniforms.uCellMix.value = cellMix;
      weather.bake();
    },
    readWeatherGrid: () => {
      weatherGrid.bake();
      const half = new Uint16Array(WEATHER_GRID * WEATHER_GRID * 4);
      renderer.readRenderTargetPixels(weatherGrid.rt, 0, 0, WEATHER_GRID, WEATHER_GRID, half);
      return Float32Array.from(half, (v) => THREE.DataUtils.fromHalfFloat(v));
    },
    setFluidWeatherBasis: (tex) => {
      cirrus.uniforms.uFluidWeatherTex.value = tex ?? flatBasis;
      cirrus.uniforms.uUseFluidWeather.value = tex ? 1.0 : 0.0;
      cirrus.bake();
    },
    dispose: () => {
      shapeTex.dispose();
      detailTex.dispose();
      flatBasis.dispose();
      for (const t of [weather, weatherGrid, cirrus, blueNoise, oceanWave]) t.dispose();
    },
  };
}
