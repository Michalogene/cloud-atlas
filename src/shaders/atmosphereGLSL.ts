/**
 * Physical Earth atmosphere for Skyscape (GLSL3), after Bruneton 2008 / Hillaire 2020.
 *
 * Everything that is lit by the sky (dome, clouds, cirrus, ocean, haze) reads the SAME four look-up
 * textures, so the horizon, the aerial perspective and the cloud light always agree:
 *   uTransmittanceLut : sun transmittance (altitude, sun zenith angle), includes the Earth's shadow limb
 *   uMultiScatterLut  : infinite-order multiple scattering of the air itself
 *   uSkyViewLut       : sky radiance seen from the camera (azimuth relative to the sun, elevation)
 *   uSkyIrradianceLut : mean sky radiance above [texel 0] and below [texel 1] the cloud layer
 *
 * Units: 1 = 1 km, R = 6371 km. No hand-painted twilight colours anywhere.
 */

export const ATMOSPHERE_COMMON_GLSL = /* glsl */ `
const float ATMO_R = 6371.0;
const float ATMO_H = 100.0;
const float ATMO_PI = 3.14159265359;

// Sampled at 640 / 550 / 450 nm rather than the usual 680 / 550 / 440, closer to the sRGB primaries.
// At 680 nm ozone barely absorbs: it would remove green but no red and turn dusk magenta. At 640 nm the
// Chappuis band takes both, which is what keeps twilight blue.
const vec3 BETA_RAYLEIGH = vec3(7.395e-3, 13.558e-3, 30.255e-3);
const float H_RAYLEIGH = 8.0;
const float BETA_MIE_SCAT = 3.996e-3;
const float BETA_MIE_EXT = 4.440e-3;
const float H_MIE = 1.2;
const vec3 BETA_OZONE = vec3(1.600e-3, 1.881e-3, 0.170e-3);

// Solar irradiance at the top of the atmosphere, shared by the air, clouds, cirrus and ocean
const vec3 SUN_IRRADIANCE = vec3(20.0);

uniform sampler2D uTransmittanceLut;
uniform sampler2D uMultiScatterLut;
uniform float uTurbidity;
uniform float uDeckShade;    // 0..1 share of sunlight removed from the air underneath the cloud deck
uniform float uDeckBaseKm;

// Ray / sphere of altitude shellAlt, for a ray starting at altitude alt (stable near the ground)
vec2 atmoIntersectShell(float alt, float mu, float shellAlt) {
  float b = (ATMO_R + alt) * mu;
  float c = (alt - shellAlt) * (2.0 * ATMO_R + alt + shellAlt);
  float disc = b * b - c;
  if (disc < 0.0) return vec2(-1.0);
  float s = sqrt(disc);
  return vec2(-b - s, -b + s);
}

float altitudeAlongRay(float alt, float mu, float t) {
  float r0 = ATMO_R + alt;
  return max((2.0 * r0 * mu * t + t * t) / (sqrt(r0 * r0 + 2.0 * r0 * mu * t + t * t) + r0) + alt, 0.0);
}

void airCoefficients(float h, out vec3 sigmaR, out float sigmaM, out vec3 sigmaExt) {
  float dR = exp(-h / H_RAYLEIGH);
  float dM = exp(-h / H_MIE) * uTurbidity;
  float dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  sigmaR = BETA_RAYLEIGH * dR;
  sigmaM = BETA_MIE_SCAT * dM;
  sigmaExt = sigmaR + BETA_MIE_EXT * dM + BETA_OZONE * dO;
}

vec2 transmittanceUv(float alt, float mu) {
  float H = sqrt(ATMO_H * (2.0 * ATMO_R + ATMO_H));
  float rho = sqrt(max(alt * (2.0 * ATMO_R + alt), 0.0));
  float d = atmoIntersectShell(alt, mu, ATMO_H).y;
  float dMin = ATMO_H - alt;
  float dMax = rho + H;
  return vec2(clamp((d - dMin) / max(dMax - dMin, 1e-4), 0.0, 1.0), clamp(rho / H, 0.0, 1.0));
}

// Sun transmittance at altitude alt; fades over the solar disc as the Earth's limb covers it
vec3 sunTransmittance(float alt, float sunMu) {
  float h = clamp(alt, 0.0, ATMO_H - 0.01);
  float limb = -sqrt(h * (2.0 * ATMO_R + h)) / (ATMO_R + h);
  float disc = smoothstep(limb - 0.0050, limb + 0.0050, sunMu);
  if (disc <= 0.0) return vec3(0.0);
  vec2 uv = transmittanceUv(h, max(sunMu, limb + 1e-4));
  return textureLod(uTransmittanceLut, uv * (vec2(255.0, 63.0) / vec2(256.0, 64.0)) + 0.5 / vec2(256.0, 64.0), 0.0).rgb * disc;
}

// Texels are packed around the terminator and near the ground,
// where a linear axis (3.7 degrees per texel) is too coarse for twilight
const vec2 MULTI_SCATTER_SIZE = vec2(96.0, 32.0);

vec3 airMultiScatter(float alt, float sunMu) {
  vec2 uv = vec2(0.5 + 0.5 * sign(sunMu) * sqrt(abs(sunMu)), sqrt(clamp(alt / ATMO_H, 0.0, 1.0)));
  return textureLod(uMultiScatterLut, (uv * (MULTI_SCATTER_SIZE - 1.0) + 0.5) / MULTI_SCATTER_SIZE, 0.0).rgb;
}

float rayleighPhase(float c) {
  return 0.0596831037 * (1.0 + c * c);
}

float miePhase(float c) {
  const float g = 0.80;
  const float k = 3.0 / (8.0 * ATMO_PI) * (1.0 - g * g) / (2.0 + g * g);
  return k * (1.0 + c * c) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5);
}

// Sunlight reaching the air: cut underneath a closed deck, untouched above it
float airSunlit(float h) {
  return 1.0 - uDeckShade * (1.0 - smoothstep(uDeckBaseKm - 0.3, uDeckBaseKm + 1.4, h));
}

// Under a deck the air is lit by grey cloud light instead of blue sky
vec3 underDeckTint(vec3 ms, float lit) {
  float grey = dot(ms, vec3(0.45, 0.40, 0.15));
  return mix(grey * 0.62 * vec3(0.94, 1.03, 1.0), ms, lit);
}

// In-scattering + transmittance of the air on [0, dist]. steps is a compile-time constant at call sites.
void integrateAir(float alt, float mu, float cosSun, float sunMu0, float dist, int steps, out vec3 inscatter, out vec3 trans) {
  inscatter = vec3(0.0);
  trans = vec3(1.0);
  float phR = rayleighPhase(cosSun);
  float phM = miePhase(cosSun);
  float r0 = ATMO_R + alt;
  float prevT = 0.0;
  for (int i = 0; i < steps; i++) {
    float u = (float(i) + 1.0) / float(steps);
    float nextT = dist * u * u;
    float ds = nextT - prevT;
    float tm = prevT + 0.5 * ds;
    prevT = nextT;
    float h = altitudeAlongRay(alt, mu, tm);
    // Local sun zenith angle rotates as the ray travels around the Earth
    float sunMu = clamp((r0 * sunMu0 + tm * cosSun) / (ATMO_R + h), -1.0, 1.0);
    vec3 sR; float sM; vec3 sE;
    airCoefficients(h, sR, sM, sE);
    float lit = airSunlit(h);
    vec3 S = sunTransmittance(h, sunMu) * lit * (sR * phR + sM * phM)
           + underDeckTint(airMultiScatter(h, sunMu), lit) * (sR + sM);
    S *= SUN_IRRADIANCE;
    vec3 stepT = exp(-sE * ds);
    inscatter += trans * (S - S * stepT) / max(sE, vec3(1e-7));
    trans *= stepT;
  }
}

float horizonMu(float alt) {
  return -sqrt(max(alt * (2.0 * ATMO_R + alt), 0.0)) / (ATMO_R + alt);
}
`;

/** Sky-view look-up (dome radiance without the solar disc). Needs ATMOSPHERE_COMMON_GLSL. */
export const SKY_VIEW_GLSL = /* glsl */ `
const vec2 SKY_VIEW_SIZE = vec2(192.0, 160.0);

vec2 skyViewUv(vec3 rd, vec3 sunDir, float alt) {
  float horizon = asin(clamp(horizonMu(alt), -1.0, 1.0));
  float el = asin(clamp(rd.y, -1.0, 1.0)) - horizon;
  float span = el >= 0.0 ? 0.5 * ATMO_PI - horizon : 0.5 * ATMO_PI + horizon;
  float v = 0.5 + 0.5 * sign(el) * sqrt(clamp(abs(el) / span, 0.0, 1.0));
  vec2 a = rd.xz / max(length(rd.xz), 1e-5);
  vec2 b = sunDir.xz / max(length(sunDir.xz), 1e-5);
  float u = acos(clamp(dot(a, b), -1.0, 1.0)) / ATMO_PI;
  return (vec2(u, v) * (SKY_VIEW_SIZE - 1.0) + 0.5) / SKY_VIEW_SIZE;
}
`;

const LUT_HEAD = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 fragColor;
`;

export const TRANSMITTANCE_LUT_FRAGMENT = /* glsl */ `${LUT_HEAD}
${ATMOSPHERE_COMMON_GLSL}
void main() {
  vec2 uv = clamp((vUv * vec2(256.0, 64.0) - 0.5) / vec2(255.0, 63.0), 0.0, 1.0);
  float H = sqrt(ATMO_H * (2.0 * ATMO_R + ATMO_H));
  float rho = H * uv.y;
  float alt = rho * rho / (sqrt(rho * rho + ATMO_R * ATMO_R) + ATMO_R);
  float dMin = ATMO_H - alt;
  float d = dMin + uv.x * (rho + H - dMin);
  float mu = d > 1e-4 ? clamp((H * H - rho * rho - d * d) / (2.0 * (ATMO_R + alt) * d), -1.0, 1.0) : 1.0;
  vec3 od = vec3(0.0);
  for (int i = 0; i < 64; i++) {
    float h = altitudeAlongRay(alt, mu, d * (float(i) + 0.5) / 64.0);
    vec3 sR; float sM; vec3 sE;
    airCoefficients(h, sR, sM, sE);
    od += sE;
  }
  fragColor = vec4(exp(-od * d / 64.0), 1.0);
}
`;

export const MULTI_SCATTER_LUT_FRAGMENT = /* glsl */ `${LUT_HEAD}
${ATMOSPHERE_COMMON_GLSL}
void main() {
  vec2 uv = clamp((vUv * MULTI_SCATTER_SIZE - 0.5) / (MULTI_SCATTER_SIZE - 1.0), 0.0, 1.0);
  float s = uv.x * 2.0 - 1.0;
  float sunMu0 = s * abs(s);
  float alt = max(uv.y * uv.y * ATMO_H, 0.01);
  vec3 sunDir = vec3(sqrt(max(1.0 - sunMu0 * sunMu0, 0.0)), sunMu0, 0.0);
  vec3 L2 = vec3(0.0);
  vec3 fms = vec3(0.0);
  for (int i = 0; i < 64; i++) {
    float mu = 1.0 - 2.0 * (float(i) + 0.5) / 64.0;
    float phi = float(i) * 2.39996323;
    vec3 rd = vec3(sqrt(1.0 - mu * mu) * cos(phi), mu, sqrt(1.0 - mu * mu) * sin(phi));
    vec2 ground = atmoIntersectShell(alt, mu, 0.0);
    bool hit = ground.x > 0.0;
    float dist = hit ? ground.x : atmoIntersectShell(alt, mu, ATMO_H).y;
    float ds = dist / 20.0;
    vec3 tr = vec3(1.0);
    for (int j = 0; j < 20; j++) {
      float t = (float(j) + 0.5) * ds;
      float h = altitudeAlongRay(alt, mu, t);
      float sunMu = clamp(((ATMO_R + alt) * sunMu0 + t * dot(rd, sunDir)) / (ATMO_R + h), -1.0, 1.0);
      vec3 sR; float sM; vec3 sE;
      airCoefficients(h, sR, sM, sE);
      vec3 stepT = exp(-sE * ds);
      vec3 w = tr * (1.0 - stepT) / max(sE, vec3(1e-7)) * (sR + sM);
      L2 += w * sunTransmittance(h, sunMu) / (4.0 * ATMO_PI);
      fms += w;
      tr *= stepT;
    }
    if (hit) {
      float sunMu = ((ATMO_R + alt) * sunMu0 + dist * dot(rd, sunDir)) / ATMO_R;
      L2 += tr * sunTransmittance(0.0, sunMu) * max(sunMu, 0.0) * 0.07 / ATMO_PI;
    }
  }
  fragColor = vec4((L2 / 64.0) / max(1.0 - fms / 64.0, vec3(0.05)), 1.0);
}
`;

export const SKY_VIEW_LUT_FRAGMENT = /* glsl */ `${LUT_HEAD}
${ATMOSPHERE_COMMON_GLSL}
${SKY_VIEW_GLSL}
uniform float uCamAlt;
uniform float uSunMu;
void main() {
  vec2 uv = clamp((vUv * SKY_VIEW_SIZE - 0.5) / (SKY_VIEW_SIZE - 1.0), 0.0, 1.0);
  float horizon = asin(clamp(horizonMu(uCamAlt), -1.0, 1.0));
  float s = uv.y * 2.0 - 1.0;
  float el = horizon + sign(s) * s * s * (s >= 0.0 ? 0.5 * ATMO_PI - horizon : 0.5 * ATMO_PI + horizon);
  float mu = sin(el);
  float cosSun = cos(el) * sqrt(max(1.0 - uSunMu * uSunMu, 0.0)) * cos(uv.x * ATMO_PI) + mu * uSunMu;
  float ground = atmoIntersectShell(uCamAlt, mu, 0.0).x;
  float dist = (s < 0.0 && ground > 0.0) ? ground : atmoIntersectShell(uCamAlt, mu, ATMO_H).y;
  vec3 L; vec3 tr;
  integrateAir(uCamAlt, mu, cosSun, uSunMu, dist, 40, L, tr);
  fragColor = vec4(L, 1.0);
}
`;

// Texel 0: mean radiance of the sky above the layer. Texel 1: mean radiance coming up from below it.
export const SKY_IRRADIANCE_LUT_FRAGMENT = /* glsl */ `${LUT_HEAD}
${ATMOSPHERE_COMMON_GLSL}
uniform float uSunMu;
uniform float uLayerAlt;
void main() {
  bool up = vUv.x < 0.5;
  float alt = up ? uLayerAlt : max(uDeckBaseKm - 0.2, 0.3);
  vec3 sunDir = vec3(sqrt(max(1.0 - uSunMu * uSunMu, 0.0)), uSunMu, 0.0);
  vec3 sum = vec3(0.0);
  for (int i = 0; i < 48; i++) {
    float m = (float(i) + 0.5) / 48.0;
    float phi = float(i) * 2.39996323;
    float mu = up ? m : -m;
    vec3 rd = vec3(sqrt(1.0 - m * m) * cos(phi), mu, sqrt(1.0 - m * m) * sin(phi));
    float ground = atmoIntersectShell(alt, mu, 0.0).x;
    bool hit = ground > 0.0;
    vec3 L; vec3 tr;
    integrateAir(alt, mu, dot(rd, sunDir), uSunMu, hit ? ground : atmoIntersectShell(alt, mu, ATMO_H).y, 24, L, tr);
    if (hit) {
      // Diffuse ocean albedo
      L += tr * SUN_IRRADIANCE * sunTransmittance(0.0, uSunMu) * max(uSunMu, 0.0) * airSunlit(0.0) * 0.06 / ATMO_PI;
    }
    sum += L;
  }
  fragColor = vec4(sum / 48.0, 1.0);
}
`;

export const AGX_GLSL = /* glsl */ `
// --- Display-Referred AgX Filmic Tone Mapping (Troy Sobotka / Benjamin Wrensch) ---
// Outputs final display sRGB directly (DO NOT apply extra pow(1/2.2) after calling agxToneMapSRGB!).
vec3 agxDefaultContrastApprox(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return
    + 15.5     * x4 * x2
    - 40.14    * x4 * x
    + 31.96    * x4
    - 6.868    * x2 * x
    + 0.4298   * x2
    + 0.1191   * x
    - 0.00232;
}

vec3 agxToneMapSRGB(vec3 val) {
  const mat3 agxMat = mat3(
    0.842479062253094,  0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772,  0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104
  );
  const mat3 agxMatInv = mat3(
    1.19687900512017,   -0.0528968517574562, -0.0529716355144438,
   -0.0980208811401368,  1.15190312990417,   -0.0980434501171241,
   -0.0990297440797205, -0.0989611768448433,  1.15107367264116
  );

  const float minEv = -12.47393;
  const float maxEv = 4.026069;

  vec3 v = max(val, vec3(1e-6));
  v = agxMat * v;
  v = clamp(log2(max(v, vec3(1e-10))), minEv, maxEv);
  v = (v - minEv) / (maxEv - minEv);
  v = agxDefaultContrastApprox(v);

  // Restrained photographic look: enough contrast for cloud relief, no neon twilight
  const vec3 lumaW = vec3(0.2126, 0.7152, 0.0722);
  v = pow(max(v, vec3(0.0)), vec3(1.22));
  float luma = dot(v, lumaW);
  v = mix(vec3(luma), v, 1.10);

  v = agxMatInv * v;
  return clamp(v, 0.0, 1.0);
}
`;
