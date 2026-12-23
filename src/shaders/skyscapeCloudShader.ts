/**
 * Skyscape volumetric clouds (GLSL3 / WebGL2).
 *
 *  - Shape: convective domes from the shared cloud field, displaced by rounded billows of known size (km).
 *  - March: the field is a signed depth, so rays sphere-trace through clear air, land on the cloud surface,
 *    and spend their samples inside the first optical depths instead of stepping blindly through the layer.
 *  - Light: Beer-Lambert single scattering + a wide forward lobe + a diffusion term for the high orders,
 *    all fed by the same sun transmittance and sky irradiance tables as the sky itself.
 *  - Resolve: jittered temporal upsampling (every frame samples a different sub-pixel position).
 */

import { ATMOSPHERE_COMMON_GLSL } from './atmosphereGLSL';
import { CLOUD_FIELD_GLSL } from './cloudFieldGLSL';

export const SKYSCAPE_CLOUD_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec2 vNdc;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

uniform sampler3D uShapeTex;    // RGB = billows (5 / 11 / 23 cells per tile), A = smooth field
uniform sampler3D uDetailTex;   // RGB = fine billows, A = wisps
uniform sampler3D uWispTex;     // A = turbulent filaments (Navier-Stokes volume when streamed)
uniform sampler2D uBlueNoiseTex;
uniform sampler2D uSkyIrradianceLut;

uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform vec2 uFullRes;
uniform vec2 uJitter;           // sub-pixel offset, in pixels of this target
uniform float uPixelAngle;

uniform vec3 uSunDir;
uniform float uDensity;
uniform float uDetail;
uniform float uStorminess;
uniform float uOvercast;
uniform float uRoundness;       // 0 = wind-torn edges, 1 = round billowy crowns
uniform vec3 uSeedShapeOffset;
uniform int uFrameIndex;
uniform int uMaxSteps;
uniform int uLightSteps;
uniform float uHdrEncodeScale;
uniform float uDepthRange;
uniform float uLightningIntensity;
uniform vec3 uLightningDir;

${ATMOSPHERE_COMMON_GLSL}
${CLOUD_FIELD_GLSL}

const float MAX_DIST = 285.0;
const float SHAPE_TILE_KM = 7.5;
const float DETAIL_TILE_KM = 0.95;
const float DISPLACE_MAX = 0.50;  // km, largest outward displacement

float blueNoise() {
  float f = float(uFrameIndex & 63);
  vec2 shift = vec2(mod(f * 23.0, 64.0), mod(f * 37.0, 64.0));
  float bn = textureLod(uBlueNoiseTex, (gl_FragCoord.xy + shift) / 64.0, 0.0).r;
  return fract(bn + f * 0.61803398875);
}

vec3 shapePosition(vec2 wp, float h) {
  return vec3(wp.x / uSeedWeatherScale, h, wp.y / uSeedWeatherScale);
}

// Rounded convective lobes. Zero-mean, in km, growing with the size of the parent dome
float billowDisplacement(vec3 q, CloudColumn c, float h, float footprint) {
  float lod = log2(max(footprint * 128.0 / SHAPE_TILE_KM, 1.0));
  vec4 s = textureLod(uShapeTex, q / SHAPE_TILE_KM + uSeedShapeOffset, lod);
  float size = clamp(c.radius * 0.55, 0.30, 1.0);
  float d = (s.r - 0.56) * 0.62 * size + (s.g - 0.56) * 0.30 * mix(0.6, 1.0, size) + (s.b - 0.56) * 0.13;
  d += (s.a - 0.5) * 0.38 * size;
  return min(d, DISPLACE_MAX - 0.05) * mix(0.45, 1.0, smoothstep(0.0, 0.45, h));
}

float detailDisplacement(vec3 q, CloudColumn c, float h, float t, float footprint) {
  float lod = log2(max(footprint * 96.0 / DETAIL_TILE_KM, 1.0));
  if (lod > 5.0) return 0.0;
  vec3 dp = q / DETAIL_TILE_KM + uSeedShapeOffset.zxy;
  vec3 b = textureLod(uDetailTex, dp, lod).rgb - 0.5;
  float rising = smoothstep(0.10, 0.55, h / max(c.top, 0.2));
  // Crowns bulge outwards; the sinking lower flanks are eaten inwards into wisps
  float sense = mix(-0.8, 1.0, max(rising, uRoundness * 0.8));
  float d = (b.r * 0.150 + b.g * 0.085 + b.b * 0.045) * sense;
  // Close to the lens the same lobes repeat one scale further down
  float near = 1.0 - smoothstep(2.0, 5.5, t);
  if (near > 0.01) {
    vec3 f = textureLod(uDetailTex, dp.yzx * 4.7, max(lod + 2.2, 0.0)).rgb - 0.5;
    d += (f.r * 0.055 + f.g * 0.030) * sense * near;
  }
  float torn = (1.0 - uRoundness * 0.75) * (1.0 - smoothstep(9.0, 16.0, t));
  if (torn > 0.01) {
    float w = textureLod(uWispTex, dp * vec3(0.43, 0.61, 0.43), lod).a - 0.5;
    d += w * 0.17 * torn * mix(1.0, 0.45, rising);
  }
  return d * (0.35 + 1.0 * uDetail);
}

// Extinction (1/km) from the depth under the displaced surface: a thin mixing layer, then a dense core
float extinctionFromDepth(float d, float softness) {
  if (d <= 0.0) return 0.0;
  float shell = smoothstep(0.0, softness, d);
  return uDensity * 9.0 * shell * (0.55 + 0.45 * smoothstep(0.0, 0.30, d));
}

// Optical depth towards the sun. The spacing grows with distance: near taps see the billows, far ones the domes
float sunOpticalDepth(vec2 wp, float h, vec3 sunStep, vec2 synoptic, float footprint) {
  float tau = 0.0;
  float s = 0.0;
  float ds = 0.055;
  for (int i = 0; i < 8; i++) {
    if (i >= uLightSteps) break;
    float sm = s + ds * 0.5;
    vec2 xz = wp + sunStep.xz * sm;
    float hs = h + sunStep.y * sm;
    if (hs > uLayerThickness + DISPLACE_MAX) break;
    CloudColumn c = sampleColumn(xz, synoptic, weatherLod(max(footprint, ds * 0.35)));
    float d = domeDepth(hs, c);
    if (i < 4 && d > -DISPLACE_MAX) d += billowDisplacement(shapePosition(xz, hs), c, hs, max(footprint, ds * 0.4));
    d = min(d, hs);
    tau += extinctionFromDepth(d, 0.06 + 0.4 * ds) * ds;
    s += ds;
    ds *= 2.1;
    if (tau > 90.0) break;
  }
  return tau;
}

float hg(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * ATMO_PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-3), 1.5));
}

// Next guess inside the bracket: secant and bisection in turn, so it always shrinks
const int MAX_REFINE = 8;
float refineSurface(float tLo, float dLo, float tHi, float dHi, int n) {
  return mix(tLo, tHi, (n & 1) == 1 ? clamp(dLo / min(dLo - dHi, -1e-4), 0.1, 0.9) : 0.5);
}

void main() {
  outColor = vec4(0.0, 0.0, 0.0, 1.0);
  outDepth = vec4(0.0, 0.0, 0.0, 1.0);

  vec2 ndc = vNdc + uJitter * 2.0 / uFullRes;
  vec4 vp = uInvProjection * vec4(ndc, 1.0, 1.0);
  vec3 rd = normalize((uCameraWorld * vec4(normalize(vp.xyz / vp.w), 0.0)).xyz);

  float camAlt = max(cameraPosition.y, 0.0015);
  // The row just below the sea horizon repeats the last row of sky, so upsampling never opens a gap there
  float horizon = horizonMu(camAlt);
  if (camAlt < uLayerBase && rd.y < horizon && rd.y > horizon - 2.5 * uPixelAngle) {
    rd = normalize(vec3(rd.x, horizon + 1e-5, rd.z));
  }
  float topAlt = uLayerBase + uLayerThickness + DISPLACE_MAX;
  float baseAlt = uLayerBase - 0.06;
  vec2 ground = atmoIntersectShell(camAlt, rd.y, 0.0);
  vec2 base = atmoIntersectShell(camAlt, rd.y, baseAlt);
  vec2 top = atmoIntersectShell(camAlt, rd.y, topAlt);

  float tIn = 0.0;
  float tOut;
  if (camAlt < baseAlt) {
    if (ground.x > 0.0) return;
    tIn = base.y;
    tOut = top.y;
  } else {
    if (camAlt > topAlt) {
      if (top.x <= 0.0) return;
      tIn = top.x;
    }
    tOut = base.x > 0.0 ? base.x : top.y;
  }
  tOut = min(tOut, MAX_DIST);
  if (tIn >= tOut) return;

  float cosSun = dot(rd, uSunDir);
  // Forward peak (silver linings), its once-blurred copy, and a weak back-scatter bump (glory side)
  float phase0 = min(mix(hg(cosSun, -0.22), hg(cosSun, 0.82), 0.62), 2.2);
  float phase1 = mix(hg(cosSun, -0.12), hg(cosSun, 0.45), 0.62);

  vec3 skyAbove = textureLod(uSkyIrradianceLut, vec2(0.25, 0.5), 0.0).rgb;
  vec3 skyBelow = textureLod(uSkyIrradianceLut, vec2(0.75, 0.5), 0.0).rgb;
  mat2 seedRot = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  // Below the horizon the shallow shell still sees the last rays: keep the light direction marginally rising
  vec3 sunStep = normalize(vec3(uSunDir.x, max(uSunDir.y, 0.02), uSunDir.z));
  sunStep.xz = seedRot * sunStep.xz * uSeedWeatherScale;

  float noise = blueNoise();
  float t = tIn + noise * max(0.02, tIn * 0.002);
  float T = 1.0;
  vec3 L = vec3(0.0);
  float depthSum = 0.0;
  float depthWeight = 0.0;
  float inCloudStep = 0.0;
  bool wasOutside = true;
  // Bracket of the surface being entered: last point outside, first point inside
  float tLo = t;
  float dLo = -1.0;
  float tHi = t;
  float dHi = 0.0;
  int refine = 0;
  vec3 light = vec3(0.0);
  float litAt = -1.0;
  // The extinction is integrated between neighbouring samples (trapezoid), so dithering barely shows
  float sigmaPrev = 0.0;
  float dsPrev = 0.0;

  for (int i = 0; i < 160; i++) {
    if (i >= uMaxSteps || t >= tOut || T < 0.02) break;
    float alt = altitudeAlongRay(camAlt, rd.y, t);
    float h = alt - uLayerBase;
    float footprint = t * uPixelAngle;
    vec2 wp = weatherPosition(cameraPosition.xz + rd.xz * t);
    vec2 synoptic = sampleSynoptic(wp);
    CloudColumn col = sampleColumn(wp, synoptic, weatherLod(footprint));
    float d = domeDepth(h, col);
    float minStep = max(0.018, t * 0.0032);
    // Grazing rays skim the deck for a long way: relax the search as the budget is spent
    float spent = float(i) / float(uMaxSteps);
    float hurry = minStep * (1.0 + 4.0 * spent * spent) * mix(0.8, 1.2, noise);
    // ...and always reach the far end: a ray that ran out of samples would show the sea through a closed deck
    float left = max(float(uMaxSteps - 14 - i), 1.0);
    float reach = t * (pow(tOut / max(t, 0.05), 1.0 / left) - 1.0);
    hurry = max(hurry, reach * smoothstep(0.60, 0.90, spent) * mix(0.93, 1.07, noise));

    // Small clouds carry small billows: a tighter shell means fewer full evaluations around them
    float shell = DISPLACE_MAX * mix(0.62, 1.0, smoothstep(0.30, 1.0, col.radius * 0.55));
    if (d < -shell && refine == 0) {
      tLo = t;
      dLo = d;
      // The depth is an estimate, not a bound: short strides nearby, or the ray jumps through a dome
      t += max(min((-d - shell) * 0.7 + 0.02, 0.15 + t * 0.03), hurry);
      wasOutside = true;
      continue;
    }

    vec3 q = shapePosition(wp, h);
    float lobes = billowDisplacement(q, col, h, footprint);
    d += lobes;
    float detail = 0.0;
    // Faded at both ends of its range: a hard cut-off draws contour lines on nearby clouds
    float detailFade = smoothstep(-0.25, -0.15, d) * (1.0 - smoothstep(0.30, 0.50, d));
    if (detailFade > 0.0) detail = detailDisplacement(q, col, h, t, footprint) * detailFade;
    // The condensation level is a flat pressure surface, only slightly ruffled
    d = min(d + detail, h + mix(0.10, 0.32, uOvercast) * lobes + 0.35 * detail);

    if (d <= 0.0) {
      if (!wasOutside && litAt >= 0.0) {
        // Way out: the half segment behind the last sample
        float outT = exp(-0.5 * sigmaPrev * dsPrev);
        float outA = T * (1.0 - outT);
        L += outA * light;
        depthSum += outA * t;
        depthWeight += outA;
        T *= outT;
      }
      tLo = t;
      dLo = d;
      if (refine > 0) {
        // Still closing in on a surface already found at tHi
        refine++;
        t = (refine > MAX_REFINE || tHi - tLo <= 1.5 * minStep) ? tHi : refineSurface(tLo, dLo, tHi, dHi, refine);
      } else {
        t += max(min(-d * 0.7, 0.3 + t * 0.03), hurry);
      }
      wasOutside = true;
      continue;
    }

    if (wasOutside && refine < MAX_REFINE && t - tLo > 1.5 * minStep) {
      // Long stride into the cloud: walk back until the surface is pinned down. Giving up early would start
      // the march at a depth that depends on the camera: grey facets that slide over nearby clouds in flight
      tHi = t;
      dHi = d;
      refine++;
      t = refineSurface(tLo, dLo, tHi, dHi, refine);
      continue;
    }
    refine = 0;

    if (wasOutside) {
      // Fresh surface: restart with short, dithered steps
      inCloudStep = max(0.012, minStep * 0.9);
      wasOutside = false;
      litAt = -1.0;
      sigmaPrev = 0.0;
      dsPrev = 0.0;
    }
    float softness = max(0.022 + 0.022 * (1.0 - uRoundness), footprint * 1.5);
    float sigma = extinctionFromDepth(d, softness);
    // Keeps the camera readable when it flies through cloud
    sigma *= mix(0.12, 1.0, smoothstep(0.02, 0.30, t));
    float ds = inCloudStep * mix(0.9, 1.1, noise);
    // Grow through the opaque core, but never stride over the haze around the lens
    inCloudStep = max(min(inCloudStep * 1.22, min(0.028 + 0.045 * t, 0.6 / max(sigma, 0.01)) * (1.0 + max(t - 1.5, 0.0))), minStep * 0.9);

    float stepT = exp(-0.5 * (sigmaPrev + sigma) * dsPrev);
    float alpha = T * (1.0 - stepT);

    // Light varies slowly once the view ray is deep: relight only while it still matters
    if ((litAt < 0.0 && alpha > 0.0) || (litAt >= 0.0 && T > 0.20 && t - litAt > max(minStep * 0.8, 0.03 + 0.05 * (1.0 - T)))) {
      litAt = t;
      float tau = sunOpticalDepth(wp, h, sunStep, synoptic, footprint);
      float sunMu = clamp(((ATMO_R + camAlt) * uSunDir.y + t * cosSun) / (ATMO_R + alt), -1.0, 1.0);
      vec3 E = SUN_IRRADIANCE * sunTransmittance(alt, sunMu);

      // Orders >> 1 behave like diffusion: weak at the very skin, then a slow algebraic decay with depth
      // Creases between lobes lose light to their neighbours, crowns stay clear
      float crease = clamp(0.5 - (lobes + 1.6 * detail) * 2.4, 0.0, 1.0);
      float buildUp = (1.0 - 0.38 * exp(-d * uDensity * 5.0)) * (1.0 - 0.32 * crease);
      float diffusion = 2.55 * buildUp / (1.0 + 0.17 * tau);
      vec3 sun = E * (phase0 * exp(-tau) + 0.55 * phase1 * exp(-0.32 * tau) + diffusion / (4.0 * ATMO_PI));

      // Sky light: diffuses down from the tops and up from the base, hidden by taller neighbours
      CloudColumn around = sampleColumn(wp, synoptic, 5.0);
      float valley = smoothstep(0.0, 1.6, around.top * columnCover(around) - h);
      float sigmaBulk = uDensity * 9.0;
      float down = (1.0 - 0.55 * valley) * (1.0 - 0.35 * crease) / (1.0 + 0.10 * sigmaBulk * max(col.top - h, 0.0));
      float up = 1.0 / (1.0 + 0.10 * sigmaBulk * max(h, 0.0));
      light = sun + skyAbove * down * (0.45 + 0.55 * buildUp) + skyBelow * up * 0.75;

      if (uLightningIntensity > 0.004) {
        float glow = pow(max(dot(rd, uLightningDir), 0.0), 10.0) * smoothstep(0.0, 0.6, d + 0.3);
        light += vec3(0.62, 0.74, 1.25) * uLightningIntensity * glow * 5.0;
      }
    }

    // The very skin of the cloud is invisible: not worth a march towards the sun
    if (litAt >= 0.0) {
      L += alpha * light;
      depthSum += alpha * t;
      depthWeight += alpha;
      T *= stepT;
    }
    t += ds;
    sigmaPrev = sigma;
    dsPrev = ds;
    tLo = t;
  }

  // Rain shafts under the deepest storm cells
  if (uStorminess > 0.4 && camAlt < uLayerBase && rd.y > -0.02) {
    float tBase = min(tIn, 60.0);
    float rainTau = 0.0;
    float rainT = 0.0;
    for (int i = 0; i < 6; i++) {
      float s = tBase * (float(i) + noise) / 6.0;
      vec2 wp = weatherPosition(cameraPosition.xz + rd.xz * s);
      CloudColumn c = sampleColumn(wp, sampleSynoptic(wp), 3.0);
      float rain = smoothstep(0.62, 0.86, c.top / uLayerThickness) * 0.16 * uStorminess;
      rainTau += rain * tBase / 6.0;
      rainT += rain * s;
    }
    float rainAlpha = (1.0 - exp(-rainTau)) * 0.85;
    if (rainAlpha > 0.002) {
      vec3 rainLight = skyBelow * 0.55 + skyAbove * 0.06;
      L = L * (1.0 - rainAlpha) + rainLight * rainAlpha;
      T *= 1.0 - rainAlpha;
      depthSum = mix(depthSum, tBase * 0.6, rainAlpha);
      depthWeight = mix(depthWeight, 1.0, rainAlpha);
    }
  }

  if (depthWeight < 1e-4) return;
  if (T < 0.02) { L /= 1.0 - T; T = 0.0; }
  float meanT = depthSum / depthWeight;

  // The layer dissolves before the end of the march instead of being cut
  float keep = 1.0 - smoothstep(MAX_DIST * 0.8, MAX_DIST, meanT);
  L *= keep;
  T = 1.0 - (1.0 - T) * keep;

  vec3 airL; vec3 airT;
  integrateAir(camAlt, rd.y, cosSun, uSunDir.y, meanT, 8, airL, airT);
  float opacity = 1.0 - T;
  L = L * airT + airL * opacity;

  outColor = vec4(L * uHdrEncodeScale, T);
  outDepth = vec4(clamp(meanT / uDepthRange, 0.0, 1.0) * opacity, opacity, 0.0, T);
}
`;

/**
 * Temporal upsampling. The raymarch target is smaller than the history and its rays are jittered, so over a
 * few frames the history gathers true sub-pixel detail. History stays dominant in motion (reprojection is
 * exact for rotation and depth-corrected for flight); a variance clamp in luma/chroma rejects stale colours.
 */
export const SKYSCAPE_RESOLVE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentCloud;
uniform sampler2D uCurrentDepth;
uniform sampler2D uHistoryCloud;
uniform vec2 uCurrentRes;
uniform vec2 uHistoryRes;
uniform vec2 uJitter;
uniform vec2 uWindDelta;
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform mat4 uPrevViewProj;
uniform float uMotionFactor;
uniform float uHistoryReset;
uniform float uDepthRange;

// Tone-compressed space: a bright rim cannot dominate its neighbourhood (no fireflies, no shimmering edges)
vec4 compress(vec4 c) {
  return vec4(c.rgb / (1.0 + max(c.r, max(c.g, c.b))), c.a);
}
vec4 expand(vec4 c) {
  return vec4(c.rgb / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3), c.a);
}

vec4 historyCatmullRom(vec2 uv) {
  vec2 pos = uv * uHistoryRes;
  vec2 center = floor(pos - 0.5) + 0.5;
  vec2 f = pos - center;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 tc0 = (center - 1.0) / uHistoryRes;
  vec2 tc12 = (center + w2 / w12) / uHistoryRes;
  vec2 tc3 = (center + 2.0) / uHistoryRes;
  vec4 c = textureLod(uHistoryCloud, vec2(tc12.x, tc0.y), 0.0) * (w12.x * w0.y)
         + textureLod(uHistoryCloud, vec2(tc0.x, tc12.y), 0.0) * (w0.x * w12.y)
         + textureLod(uHistoryCloud, tc12, 0.0) * (w12.x * w12.y)
         + textureLod(uHistoryCloud, vec2(tc3.x, tc12.y), 0.0) * (w3.x * w12.y)
         + textureLod(uHistoryCloud, vec2(tc12.x, tc3.y), 0.0) * (w12.x * w3.y);
  float n = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(c / n, vec4(0.0));
}

void main() {
  // Position of this output pixel in the jittered sample grid
  vec2 p = vUv * uCurrentRes - uJitter;
  ivec2 c0 = ivec2(floor(p));
  ivec2 maxTexel = ivec2(uCurrentRes) - 1;

  vec4 sum = vec4(0.0);
  float wSum = 0.0;
  float wMax = 0.0;
  vec4 m1 = vec4(0.0);
  vec4 m2 = vec4(0.0);
  float nearest = 1e9;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 q = clamp(c0 + ivec2(x, y), ivec2(0), maxTexel);
      vec2 d = vec2(c0 + ivec2(x, y)) + 0.5 - p;
      vec4 s = compress(texelFetch(uCurrentCloud, q, 0));
      float w = exp(-2.4 * dot(d, d));
      sum += s * w;
      wSum += w;
      wMax = max(wMax, w);
      m1 += s;
      m2 += s * s;
      vec2 z = texelFetch(uCurrentDepth, q, 0).rg;
      if (z.g > 0.01) nearest = min(nearest, z.r / z.g);
    }
  }
  m1 /= 9.0;
  // Cloud brushing the lens is out of reach of the history (it moves too fast) but has no fine detail either:
  // average its grain over the neighbourhood instead
  float soft = nearest < 1e8 ? 1.0 - smoothstep(0.35, 1.4, nearest * uDepthRange) : 0.0;
  vec4 cur = mix(sum / wSum, m1, soft);
  vec4 sigma = sqrt(max(m2 / 9.0 - m1 * m1, vec4(0.0)));

  if (uHistoryReset > 0.5) {
    fragColor = expand(cur);
    return;
  }

  vec4 vp = uInvProjection * vec4(vNdc, 1.0, 1.0);
  vec3 rd = normalize((uCameraWorld * vec4(normalize(vp.xyz / vp.w), 0.0)).xyz);
  float dist = nearest < 1e8 ? max(nearest * uDepthRange, 0.02) : uDepthRange;
  vec3 world = cameraPosition + rd * dist;
  if (nearest < 1e8) world.xz += uWindDelta;
  vec4 clip = uPrevViewProj * vec4(world, 1.0);
  vec2 prevUv = clip.xy / clip.w * 0.5 + 0.5;
  if (clip.w <= 0.0 || any(lessThan(prevUv, vec2(0.0))) || any(greaterThan(prevUv, vec2(1.0)))) {
    fragColor = expand(cur);
    return;
  }

  // Flying past a cloud moves it on screen by its own parallax, which no camera-wide factor can describe:
  // near clouds must drop their history quickly (ghost outlines), distant ones must keep it (grain)
  vec4 farClip = uPrevViewProj * vec4(rd, 0.0);
  vec2 parallax = (prevUv - (farClip.xy / max(farClip.w, 1e-4) * 0.5 + 0.5)) * uHistoryRes;
  float motion = max(uMotionFactor, smoothstep(0.4, 5.0, length(parallax)));

  vec4 hist = compress(historyCatmullRom(prevUv));
  float gamma = mix(2.6, 1.25, motion);
  vec4 clamped = clamp(hist, m1 - gamma * sigma - 0.002, m1 + gamma * sigma + 0.002);
  float rejected = clamp(length(hist - clamped) * 3.0, 0.0, 1.0);

  // A sample landing close to this pixel counts more than one in its neighbour
  float alpha = mix(0.055, 0.13, motion) * mix(0.35, 1.25, mix(wMax, 0.7, soft));
  alpha = mix(alpha, mix(0.30, 0.16, soft), rejected * mix(0.35, 1.0, motion));
  vec4 res = mix(clamped, cur, alpha);
  fragColor = expand(vec4(max(res.rgb, vec3(0.0)), clamp(res.a, 0.0, 1.0)));
}
`;
