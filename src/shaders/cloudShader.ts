import { COMPOSITE_SKY_AND_CIRRUS_GLSL, PHYSICAL_ATMOSPHERE_GLSL } from './atmosphereGLSL';

const SHARED_MATH_GLSL = /* glsl */ `
const float PI = 3.14159265359;

// Interleaved Gradient Noise (Jorge Jimenez) â€” 8-bit anti-banding dither
float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float remap(float v, float lo1, float hi1, float lo2, float hi2) {
  float t = clamp((v - lo1) / max(hi1 - lo1, 1e-5), 0.0, 1.0);
  return lo2 + t * (hi2 - lo2);
}
`;

export const FULLSCREEN_VERTEX_SHADER = /* glsl */ `
out vec2 vNdc;
out vec2 vUv;

void main() {
  vNdc = position.xy;
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.9999, 1.0);
}
`;

export const COMPOSITE_VERTEX_SHADER = FULLSCREEN_VERTEX_SHADER;

// Pass 2.5: Quarter-Resolution Screen-Space Crepuscular Rays (God Rays)
// Runs at 1/16th pixel count (~0.3 ms GPU), bilinearly upsampled in Composite for silky noise-free sunbeams!
export const GODRAYS_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCloudTex;
uniform vec2 uSunScreenUv;
uniform float uViewportAspect;
uniform int uFrameIndex;

${SHARED_MATH_GLSL}

void main() {
  vec2 aspectVec = vec2(uViewportAspect, 1.0);
  vec2 delta = uSunScreenUv - vUv;
  float aspectDist = length(delta * aspectVec);

  if (aspectDist > 1.45) {
    fragColor = vec4(0.0);
    return;
  }

  float maxTravel = 0.90;
  float travelScale = aspectDist > maxTravel ? (maxTravel / max(aspectDist, 1e-4)) : 1.0;
  vec2 rayVec = delta * travelScale;

  const int RAY_STEPS = 24;
  float invSteps = 1.0 / float(RAY_STEPS);
  // Deterministic midpoint sampling + bilinear upsample eliminates any 1/4-res dither pattern completely
  float jitter = 0.5;

  // March from sun outward toward vUv so opaque cloud lobes cast crisp volumetric shadow fans
  // while clear notches beside cloud rims project luminous crepuscular light shafts!
  float illum = 0.0;
  float decaySum = 0.0;
  float beamTrans = 1.0;
  float decay = 1.0;
  const float DECAY_STEP = 0.942;

  for (int i = 0; i < RAY_STEPS; i++) {
    // frac goes 0 (near sun) -> 1 (near pixel vUv)
    float frac = (float(i) + jitter) * invSteps;
    float t = 1.0 - frac * 0.96;
    vec2 sampleUv = vUv + rayVec * t;

    vec2 inBounds = step(vec2(0.001), sampleUv) * step(sampleUv, vec2(0.999));
    if (inBounds.x * inBounds.y > 0.5) {
      float sampleT = textureLod(uCloudTex, sampleUv, 0.0).a;
      float gap = smoothstep(0.08, 0.96, sampleT);
      // Cumulative cloud shadow attenuation along the radial line from sun to pixel
      beamTrans *= mix(0.78, 1.0, gap);
      float dSun = length((uSunScreenUv - sampleUv) * aspectVec);
      float corona = 0.16 + 0.84 * exp(-dSun * 3.8);
      illum += beamTrans * gap * corona * decay;
      decaySum += decay;
    }
    decay *= DECAY_STEP;
  }

  float rawShaft = decaySum > 1e-4 ? (illum / decaySum) : 0.0;
  float radialFade = exp(-aspectDist * 0.95);
  float shaft = pow(clamp(rawShaft * 1.65, 0.0, 1.0), 1.28) * radialFade;

  fragColor = vec4(shaft, beamTrans * radialFade, 0.0, 1.0);
}
`;

// Pass 2: Volumetric Temporal Reprojection & 3x3 Variance-Guided AABB Clamping (Single & Multi-Cloud Skyscape!)
export const RESOLVE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentCloud;
uniform sampler2D uCurrentDepth;
uniform sampler2D uHistoryCloud;
uniform vec2 uCloudRes;
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform mat4 uPrevViewProj;
uniform float uMotionFactor;
uniform float uHistoryReset;
uniform float uDepthRange;

void main() {
  vec4 cur = texture(uCurrentCloud, vUv);
  if (uHistoryReset > 0.5) {
    fragColor = cur;
    return;
  }

  // Decode exact opacity-weighted depth:
  // depthTex.r = sum(alpha_i * t_i / uDepthRange), depthTex.g = totalOpacity = 1 - T_total
  vec4 depthInfo = texture(uCurrentDepth, vUv);
  float tDepth = depthInfo.g > 1e-4 ? (depthInfo.r / depthInfo.g) * max(uDepthRange, 1.0) : 0.0;

  vec2 prevUv = vUv;
  if (tDepth > 0.001) {
    vec4 viewPos = uInvProjection * vec4(vNdc, 1.0, 1.0);
    vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
    vec3 rd = normalize((uCameraWorld * vec4(viewDir, 0.0)).xyz);
    vec3 worldP = cameraPosition + rd * tDepth;
    vec4 prevClip = uPrevViewProj * vec4(worldP, 1.0);
    if (prevClip.w > 1e-4) {
      prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
    } else {
      fragColor = cur;
      return;
    }
  }

  if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
    fragColor = cur;
    return;
  }

  // 3x3 Neighborhood AABB + Variance Clamping
  vec2 texel = 1.0 / max(uCloudRes, vec2(1.0));
  vec4 m1 = vec4(0.0);
  vec4 m2 = vec4(0.0);
  vec4 nMin = vec4(1e9);
  vec4 nMax = vec4(-1e9);

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec4 s = textureLod(uCurrentCloud, clamp(vUv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0)), 0.0);
      m1 += s;
      m2 += s * s;
      nMin = min(nMin, s);
      nMax = max(nMax, s);
    }
  }
  m1 /= 9.0;
  m2 /= 9.0;
  vec4 sigma = sqrt(max(m2 - m1 * m1, vec4(0.0)));

  // Relax clamp when stationary so 16-frame TAA converges to silky-smooth noise-free gradients;
  // tighten dynamically during motion to prevent any ghosting trails
  float gamma = mix(2.6, 0.90, uMotionFactor);
  vec4 expand = sigma * mix(0.35, 0.0, uMotionFactor);
  vec4 boxMin = min(nMin - expand, m1 - gamma * sigma);
  vec4 boxMax = max(nMax + expand, m1 + gamma * sigma);
  boxMin = mix(boxMin, max(nMin, m1 - gamma * sigma), smoothstep(0.05, 0.35, uMotionFactor));
  boxMax = mix(boxMax, min(nMax, m1 + gamma * sigma), smoothstep(0.05, 0.35, uMotionFactor));

  vec4 hist = texture(uHistoryCloud, prevUv);
  hist = clamp(hist, boxMin, boxMax);

  float blend = mix(0.89, 0.24, uMotionFactor);
  if (tDepth <= 0.001 && cur.a > 0.998 && hist.a > 0.998) {
    blend = 0.0;
  }

  fragColor = mix(cur, hist, blend);
}
`;

// Pass 3: Full-Resolution Enriched Physical Atmospheric Sky + Linear HDR Composite + ACES Filmic
export const COMPOSITE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCloudTex;
uniform sampler2D uCloudDepthTex;
uniform sampler2D uGodRaysTex;
uniform float uHdrDecodeScale;
uniform float uDepthRange;
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;

uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uGroundColor;
uniform float uTurbidity;
uniform float uOvercast;
uniform float uExposure;
uniform float uSkyscapeMode;
uniform float uCirrusAmount;
uniform float uStorminess;
uniform sampler2D uWeatherTex;
uniform sampler2D uOceanWaveTex;
uniform vec2 uWindOffset;
uniform vec2 uSeedWeatherOffset;
uniform float uSeedWeatherScale;
uniform vec2 uSeedRot;
uniform float uCoverage;
uniform float uBreaks;
uniform float uLayerBase;
uniform float uLayerThickness;
uniform vec2 uSunScreenUv;
uniform vec2 uGodRaysTexel;
uniform float uSunScreenWeight;
uniform float uViewportAspect;
uniform float uCloudPresence;
uniform float uLinearHdrExport;
uniform float uSampleWeight;
uniform float uTime;
uniform float uWindSpeed;
uniform vec2 uWindDir;
uniform float uPixelAngle;
uniform float uOceanQuality;

${SHARED_MATH_GLSL}
${PHYSICAL_ATMOSPHERE_GLSL}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2(vec2 p) {
  const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  float v = 0.0;
  float a = 0.52;
  for (int i = 0; i < 4; i++) {
    v += a * noise2(p);
    p = rot * p * 2.06 + vec2(4.1, 2.3);
    a *= 0.48;
  }
  return v;
}

${COMPOSITE_SKY_AND_CIRRUS_GLSL}

float organicCirrus(vec2 skyPlane) {
  vec2 p = skyPlane * 0.42 + vec2(1.7, -2.3);
  vec2 warp = vec2(fbm2(p), fbm2(p + vec2(5.2, 1.3)));
  float base = fbm2(p + warp * 1.55);
  float detail = fbm2(p * 2.4 + warp * 2.1 + vec2(2.8, -1.6));
  // Wind-sheared high-altitude ice filaments for Skyscape dome realism
  vec2 streakP = vec2(skyPlane.x * 0.24, skyPlane.y * 0.92) + warp * 0.65;
  float streaks = fbm2(streakP * 1.8 + vec2(3.1, -1.4));
  float wisps = smoothstep(0.52, 0.84, base * 0.56 + detail * 0.26 + streaks * 0.18);
  return wisps;
}

vec3 computeSkyHDR(vec3 rd) {
  float sunY = uSunDir.y;
  float sunsetFactor = clamp(1.0 - smoothstep(-0.04, 0.22, sunY), 0.0, 1.0);
  float duskFactor = clamp(smoothstep(-0.08, 0.005, sunY) * (1.0 - smoothstep(0.025, 0.095, sunY)), 0.0, 1.0);
  float twilightFactor = clamp(1.0 - smoothstep(-0.13, 0.01, sunY), 0.0, 1.0);

  vec3 zenith = mix(uSkyZenith, uSkyZenith * vec3(0.68, 0.64, 1.02), sunsetFactor * (1.0 - uOvercast));
  vec3 horizon = mix(uSkyHorizon, vec3(1.18, 0.34, 0.11), sunsetFactor * 0.55 * (1.0 - uOvercast));
  horizon = mix(horizon, vec3(1.32, 0.26, 0.11), duskFactor * 0.48 * (1.0 - uOvercast));

  zenith = mix(zenith, vec3(0.006, 0.013, 0.048), twilightFactor * 0.80);
  horizon = mix(horizon, vec3(0.045, 0.062, 0.135), twilightFactor * 0.80);

  float cosSun = dot(rd, uSunDir);
  // Physical altitude-aware curved Earth horizon dip in Skyscape (1 unit = 1 km, R = 6371 km)
  float camAlt = max(cameraPosition.y, 0.0015);
  float skyscapeHorizonDip = -sqrt(max(0.0, 2.0 * 6371.0 * camAlt + camAlt * camAlt)) / (6371.0 + camAlt);
  float horizonRef = mix(0.0, skyscapeHorizonDip, uSkyscapeMode);
  float elevAboveHorizon = rd.y - horizonRef;
  float y = max(elevAboveHorizon, 0.0);

  float antiSolar = clamp(0.5 - 0.5 * cosSun, 0.0, 1.0);
  vec3 richZenith = mix(zenith * 1.12, zenith * vec3(0.66, 0.78, 1.12), antiSolar * (1.0 - uOvercast * 0.7));

  float airmass = 1.0 - exp(-0.18 / (y + 0.055));
  float midCurve = pow(clamp(1.0 - y, 0.0, 1.0), mix(2.35, 1.65, uOvercast));

  vec3 midSky = mix(richZenith, horizon, 0.42);
  vec3 sky = mix(richZenith, midSky, midCurve);
  sky = mix(sky, horizon, pow(airmass, 1.38));

  // Subtle Belt of Venus rose-violet anti-solar twilight glow strictly at true dusk/dawn (< 5 deg)
  float beltBand = exp(-pow((y - 0.075) * 12.0, 2.0)) * duskFactor * (1.0 - uOvercast * 0.85);
  sky += vec3(0.24, 0.08, 0.19) * beltBand * antiSolar;

  vec3 sunTint = mix(uSunColor, vec3(1.0, 0.36, 0.12), sunsetFactor * 0.78 * (1.0 - uOvercast));
  float sunVis = (1.0 - uOvercast * 0.85) * smoothstep(-0.09, 0.02, sunY);

  float horizonBand = exp(-abs(elevAboveHorizon) * mix(11.0, 6.2, sunsetFactor));
  float sunAzGlow = pow(max(cosSun, 0.0), 2.6) * exp(-abs(elevAboveHorizon) * 4.2);
  sky += horizon * horizonBand * (0.14 + 0.10 * uOvercast) * (1.0 - twilightFactor * 0.76);
  sky += sunTint * sunAzGlow * (0.30 + 0.62 * sunsetFactor) * sunVis;

  // Continuous 360-deg horizontal direction (zero branch-cut seam)
  vec2 hDir = normalize(rd.xz + vec2(1e-5, 0.0));

  // Single mode ONLY: subtle high-altitude backdrop wisps & horizon haze.
  // Skyscape mode renders ZERO 2D background clouds â€” 100% pure physical atmosphere behind 3D volumetric clouds!
  if (uSkyscapeMode < 0.5 && rd.y > 0.006) {
    vec2 skyPlane = rd.xz / (rd.y + 0.16);
    float wisps = organicCirrus(skyPlane);
    float altFade = smoothstep(0.02, 0.18, rd.y) * smoothstep(0.96, 0.22, rd.y);
    vec3 cirrusCol = mix(horizon * 1.15, sunTint * 1.62, 0.28 + 0.54 * pow(max(cosSun, 0.0), 3.0));
    float cirrusAlpha = mix(0.22, 0.12, uOvercast) * (1.0 - twilightFactor * 0.72);
    sky = mix(sky, cirrusCol, clamp(wisps * altFade * cirrusAlpha, 0.0, 0.75));

    float distBand = smoothstep(0.002, 0.028, rd.y) * smoothstep(0.16, 0.022, rd.y);
    float distHaze = fbm2(hDir * 2.6 + vec2(1.3, rd.y * 14.0));
    float distMask = smoothstep(0.38, 0.82, distHaze) * distBand;
    vec3 distCol = mix(horizon * 1.08, sunTint * 1.18, 0.24 + 0.38 * max(cosSun, 0.0));
    sky = mix(sky, distCol, distMask * 0.24 * (1.0 - twilightFactor * 0.75));
  }

  float mieWide = pow(max(cosSun, 0.0), mix(6.8, 4.0, uTurbidity * 0.45)) * 0.24 * uTurbidity;
  float mieCore = pow(max(cosSun, 0.0), 72.0) * 0.88;
  float sunDisc = smoothstep(0.99948, 0.99988, cosSun) * mix(9.5, 28.0, uLinearHdrExport);

  float aboveHorizon = smoothstep(horizonRef - 0.012, horizonRef + 0.022, rd.y);
  sky += sunTint * (mieWide + (mieCore + sunDisc) * aboveHorizon) * sunVis;

  // Lower hemisphere (Earth atmosphere below curved horizon):
  // - Single mode: soft atmospheric lower haze (unchanged)
  // - Skyscape mode: pure physical Rayleigh earth haze (zero fake 2D cloud bands, naturally visible through 3D cloud holes!)
  float groundEdge = horizonRef;

  if (rd.y < groundEdge + 0.045) {
    float belowDepth = max(groundEdge - rd.y, 0.0);
    float downT = clamp(belowDepth * mix(2.1, 3.6, uSkyscapeMode), 0.0, 1.0);

    vec3 singleLower = mix(
      horizon * mix(0.96, 0.88, uOvercast),
      uGroundColor * (1.0 - twilightFactor * 0.72),
      pow(downT, 0.74)
    );

    // Clean altitude-aware atmospheric Earth curvature haze:
    // When cruising above the cloud layer (>3 km), keep the band right below horizonRef silky & luminous
    // so the distant sea-of-clouds merges seamlessly into the horizon without a dark blue moat!
    float highAlt = smoothstep(3.0, 6.0, camAlt);
    float skyDownT = clamp(belowDepth * mix(3.4, 2.1, highAlt), 0.0, 1.0);
    vec3 hazeHorizon = mix(horizon * 0.94, horizon * 1.04, highAlt);
    vec3 deepEarth = mix(
      vec3(0.065, 0.100, 0.155),
      vec3(0.11, 0.075, 0.088),
      sunsetFactor * 0.65
    ) * (1.0 - twilightFactor * 0.78) * mix(1.0, 0.80, uOvercast);
    float lowerCurve = mix(0.62, 1.05, highAlt);
    vec3 skyscapeLower = mix(hazeHorizon, deepEarth, smoothstep(0.0, 0.92, pow(skyDownT, lowerCurve)));
    skyscapeLower += sunTint * pow(max(cosSun, 0.0), 5.5) * exp(-belowDepth * 7.5) * 0.22 * sunVis;

    vec3 lowerHaze = mix(singleLower, skyscapeLower, uSkyscapeMode);
    if (uSkyscapeMode < 0.5) {
      float lowStrata = fbm2(hDir * 2.4 + vec2(-0.7, -rd.y * 12.0));
      lowerHaze = mix(lowerHaze, horizon * 0.92, smoothstep(0.45, 0.85, lowStrata) * exp(rd.y * 10.0) * 0.14);
      lowerHaze += sunTint * pow(max(cosSun, 0.0), 6.0) * exp(rd.y * 6.5) * 0.18 * sunVis;
    }

    float edgeSoft = mix(0.045, 0.022, uSkyscapeMode);
    sky = mix(sky, lowerHaze, smoothstep(groundEdge + edgeSoft, groundEdge - edgeSoft * 0.5, rd.y));
  }

  return max(sky, vec3(0.0));
}

// Local weather-map cloud cover (0..1) at a cloud-deck XZ position (km), matched 1:1 to skyscapeCloudShader.ts
float sampleWeatherCloudCover(vec2 cloudXZ) {
  mat2 sRot = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  vec2 wp = sRot * (cloudXZ + uWindOffset + uSeedWeatherOffset) * uSeedWeatherScale;

  const float W_SCALE_A = 1.0 / 85.0;
  const float W_SCALE_B = 1.0 / 210.0;
  const mat2 W_ROT_A = mat2(0.9238795, -0.3826834, 0.3826834, 0.9238795);
  const mat2 W_ROT_B = mat2(0.80, -0.60, 0.60, 0.80);

  vec4 wB = textureLod(uWeatherTex, (W_ROT_B * (wp + vec2(17.3, -9.4))) * W_SCALE_B, 0.0);
  vec2 domainWarp = (wB.ba - 0.5) * 16.5;
  vec4 wA = textureLod(uWeatherTex, (W_ROT_A * (wp + domainWarp)) * W_SCALE_A, 0.0);

  float covField = clamp(wA.r * 0.56 + wB.r * 0.44, 0.0, 1.0);
  float holeField = clamp(min(wA.g, mix(1.0, wB.g * 1.15, 0.52)), 0.0, 1.0);

  float c = clamp(uCoverage, 0.0, 1.0);
  float covShaped = pow(c, 0.88);
  float covLow = mix(0.96, 0.06, covShaped);
  float covHigh = min(1.0, covLow + mix(0.18, 0.34, c));
  float baseCov = smoothstep(covLow, covHigh, covField);
  float deckMerge = smoothstep(0.56, 0.90, c) * (0.42 + 0.58 * smoothstep(0.06, 0.68, covField));
  float stormFloor = smoothstep(0.35, 0.85, uStorminess);
  float overcastLock = max(smoothstep(0.90, 0.98, c), stormFloor * 0.82);
  float deckCov = mix(max(baseCov, deckMerge), 1.0, overcastLock);
  deckCov = max(deckCov, stormFloor * (0.84 + 0.16 * smoothstep(0.05, 0.68, covField)));

  float holeSeal = (1.0 - smoothstep(0.89, 0.96, c)) * (1.0 - stormFloor * 0.82);
  float holeActivity = smoothstep(0.22, 0.60, c) * holeSeal;
  float holeRadius = uBreaks * mix(0.12, 0.62, holeActivity) * holeSeal;
  float holeMask = holeRadius > 0.005
    ? smoothstep(holeRadius - 0.04, holeRadius + 0.10, holeField)
    : 1.0;

  return clamp(deckCov * holeMask, 0.0, 1.0);
}

// Physical sun-projected cloud shadow sampled directly from uWeatherTex + uWindOffset + uSunDir.
// Matches skyscapeCloudShader.ts weather advection & seed transform 1:1 so ground shadows glide in sync with clouds!
float sampleWeatherCloudShadow(vec2 worldXZ) {
  if (uCoverage <= 0.008) return 1.0;

  // Project ground point upward along sun direction to cloud deck mid-base altitude (km)
  float shadowAlt = uLayerBase + uLayerThickness * 0.26;
  float sunYClamped = max(uSunDir.y, 0.14);
  vec2 cloudXZ = worldXZ + uSunDir.xz * (shadowAlt / sunYClamped);

  float cloudCover = sampleWeatherCloudCover(cloudXZ);
  // Crisp sunlit clearings (1.16) vs cool deep atmospheric cloud shadows (0.24..0.40)
  float shadowMin = mix(0.24, 0.40, uOvercast);
  return mix(1.16, shadowMin, smoothstep(0.14, 0.76, cloudCover));
}

// All-Altitude Photorealistic Animated Ocean Surface (Skyscape mode)
// Uses 3 cross-scrolling, wind-aligned octaves of a GPU-baked 256x256 mipmapped 20-wave JONSWAP spectrum texture:
//   - Zero GLSL loops -> instant (< 150 ms) ANGLE/D3D11 FXC compile & < 0.6 ms GPU!
//   - Organic cross-sea waves at 2 m Ground, 320 m Below, 2.65 km Inside & 5.45 km Above (ZERO corduroy sine stripes!)
//   - Analytical mipLod + slope-variance-to-GGX roughness conversion (ZERO sparkle in motion day or night!)
//   - Seamless Fresnel sky/cloud reflections, broken golden sun-glitter path, cloud shadows & 360° .hdr continuity!
vec4 computeOceanSurfaceHDR(vec3 rd, float camAlt, float horizonRef) {
  float elev = rd.y - horizonRef;
  if (elev > 0.0025) return vec4(0.0);

  vec2 hitEarth = atmoIntersectShell(camAlt, rd, 0.0);
  if (hitEarth.x <= 0.0) return vec4(0.0);

  // Smooth horizon feather strictly below geometric horizonRef merges seamlessly into physical sky dome haze (ZERO dark hairline!)
  float planeMask = smoothstep(-0.0001, -0.0055, elev);
  if (planeMask <= 0.001) return vec4(0.0);

  float tEarth = min(hitEarth.x, 360.0);
  vec2 waterXZ = cameraPosition.xz + rd.xz * tEarth;

  // Sea state continuously coupled to wind & storminess (lively rippled ocean in Fair -> heavy dark swell in Storm)
  float windNorm = clamp(uWindSpeed / 1.45, 0.0, 1.6);
  float seaState = clamp(0.22 + windNorm * 0.50 + uStorminess * 0.60 + uOvercast * 0.06, 0.18, 1.35);
  float sea01 = clamp((seaState - 0.18) / 1.17, 0.0, 1.0);
  float slopeGain = mix(0.42, 0.82, sea01);
  float waveTime = uTime * mix(0.75, 1.35, clamp(windNorm * 0.72 + uStorminess * 0.38, 0.0, 1.25));

  // Wind-aligned orthonormal frame so ocean swells drift coherently with cloud wind direction
  vec2 wFwd = length(uWindDir) > 0.01 ? normalize(uWindDir) : vec2(0.84, 0.54);
  vec2 wRight = vec2(-wFwd.y, wFwd.x);
  vec2 pW = vec2(dot(waterXZ, wFwd), dot(waterXZ, wRight));

  // Dual incommensurate macro ocean current & wave-group envelopes (2 L1-cached taps -> zero macro tiling!)
  const mat2 ROT_M2 = mat2(0.799, -0.602, 0.602, 0.799); // +37 deg
  vec4 wMacro  = textureLod(uWeatherTex, waterXZ * 0.015 + vec2(0.31, -0.19), 0.0);
  vec4 wMacro2 = textureLod(uWeatherTex, (ROT_M2 * waterXZ) * 0.043 + vec2(-0.47, 0.23), 0.0);
  vec2 swellWarp = (wMacro.ba - 0.5) * 0.075 + (wMacro2.rg - 0.5) * 0.032; // km-scale gentle current refraction
  vec2 chopWarp  = (wMacro2.ba - 0.5) * 0.014;                            // breaks mid-scale grid alignment
  float groupEnvA  = mix(0.68, 1.30, wMacro.b * 0.65 + wMacro2.r * 0.35);
  float groupEnvA2 = mix(1.28, 0.66, wMacro2.b * 0.65 + wMacro.r * 0.35);

  // Analytical pixel footprint on the water plane (zero 2x2 quad discontinuities -> 100% seamless in 360° .hdr!)
  float pxAngle = max(uPixelAngle, 0.00045);
  float rawFoot = tEarth * pxAngle;
  float grazingFoot = rawFoot / max(-rd.y, 0.042);
  float footprint = mix(rawFoot, grazingFoot, 0.62);

  // 6 incommensurate, non-orthogonal, domain-warped octaves of the 512x512 28-wave JONSWAP mipmapped spectrum:
  //   Layer S : ~820 m ultra-macro open-ocean swell (prevents any far/Above tiling!)
  //   Layer A : ~235 m primary wind swell (counter-modulated with A2 by out-of-phase wave-group envelopes)
  //   Layer A2: ~138 m cross-swell (golden-ish ratio 1.70x + 50 deg rotation -> zero repetition at all distances!)
  //   Layer B : ~51 m wind-driven chop
  //   Layer C : ~16.5 m crisp surface wavelets
  //   Layer D : ~4.2 m near-sea-level capillary ripples (auto-skipped above 150 m)
  const float SCALE_S  = 1.0 / 0.820;
  const float SCALE_A  = 1.0 / 0.235;
  const float SCALE_A2 = 1.0 / 0.138;
  const float SCALE_B  = 1.0 / 0.051;
  const float SCALE_C  = 1.0 / 0.0165;
  const float SCALE_D  = 1.0 / 0.0042;
  const mat2 ROT_S  = mat2( 0.946,  0.326, -0.326,  0.946); // +19 deg
  const mat2 ROT_A  = mat2( 0.956, -0.292,  0.292,  0.956); // -17 deg
  const mat2 ROT_A2 = mat2( 0.839,  0.545, -0.545,  0.839); // +33 deg
  const mat2 ROT_B  = mat2( 0.799, -0.602,  0.602,  0.799); // -37 deg
  const mat2 ROT_C  = mat2( 0.891,  0.454, -0.454,  0.891); // +27 deg
  const mat2 ROT_D  = mat2( 0.588, -0.809,  0.809,  0.588); // -54 deg

  // Exact analytical mip levels (512 px texture -> texelsPerKm = SCALE * 512)
  float lodS  = clamp(log2(max(footprint * SCALE_S  * 512.0, 1.0)) + 0.15, 0.0, 8.5);
  float lodA  = clamp(log2(max(footprint * SCALE_A  * 512.0, 1.0)) + 0.22, 0.0, 8.5);
  float lodA2 = clamp(log2(max(footprint * SCALE_A2 * 512.0, 1.0)) + 0.26, 0.0, 8.5);
  float lodB  = clamp(log2(max(footprint * SCALE_B  * 512.0, 1.0)) + 0.34, 0.0, 8.5);
  float lodC  = clamp(log2(max(footprint * SCALE_C  * 512.0, 1.0)) + 0.42, 0.0, 8.5);
  float lodD  = clamp(log2(max(footprint * SCALE_D  * 512.0, 1.0)) + 0.52, 0.0, 8.5);

  vec2 pSwell = pW + swellWarp;
  vec2 pChop  = pW + chopWarp;

  vec2 uvS  = (ROT_S  * pSwell) * SCALE_S  + vec2(-waveTime * 0.017,  waveTime * 0.006) + vec2(0.11, 0.47);
  vec2 uvA  = (ROT_A  * pSwell) * SCALE_A  + vec2(-waveTime * 0.043,  waveTime * 0.015) + vec2(0.53, 0.29);
  vec2 uvA2 = (ROT_A2 * pSwell) * SCALE_A2 + vec2(-waveTime * 0.061, -waveTime * 0.029) + vec2(0.27, 0.78);
  vec2 uvB  = (ROT_B  * pChop)  * SCALE_B  + vec2(-waveTime * 0.128,  waveTime * 0.062) + vec2(0.37, 0.61);
  vec2 uvC  = (ROT_C  * pChop)  * SCALE_C  + vec2(-waveTime * 0.245, -waveTime * 0.138) + vec2(0.73, 0.19);

  // Layer S (ultra-macro open-ocean swell — always active)
  vec4 tapS = textureLod(uOceanWaveTex, uvS, lodS);
  vec2 gS = transpose(ROT_S) * (tapS.rg * 2.0 - 1.0);
  float wS = 0.34 * slopeGain * mix(0.82, 1.22, wMacro.r);
  float fadeS = exp(-max(lodS - 1.8, 0.0) * 0.52);
  vec2 gradW = gS * (wS * fadeS);
  float filteredVar = (1.0 - fadeS * fadeS) * (wS * wS) * 0.40;
  float waveCrest = tapS.b;
  float foamTurb = tapS.a;

  // Layer A (primary swell — always active)
  vec4 tapA = textureLod(uOceanWaveTex, uvA, lodA);
  vec2 gA = transpose(ROT_A) * (tapA.rg * 2.0 - 1.0);
  float wA = 0.44 * slopeGain * groupEnvA;
  float fadeA = exp(-max(lodA - 1.6, 0.0) * 0.55);
  gradW += gA * (wA * fadeA);
  filteredVar += (1.0 - fadeA * fadeA) * (wA * wA) * 0.44;
  waveCrest = mix(waveCrest, tapA.b, 0.52 * fadeA);
  foamTurb = mix(foamTurb, tapA.a, 0.45 * fadeA);

  // Layer A2 (cross-swell — out-of-phase envelope eliminates any residual swell tiling at mid/far range!)
  float wA2 = 0.40 * slopeGain * groupEnvA2;
  if (lodA2 < 7.2) {
    vec4 tapA2 = textureLod(uOceanWaveTex, uvA2, lodA2);
    vec2 gA2 = transpose(ROT_A2) * (tapA2.rg * 2.0 - 1.0);
    float fadeA2 = exp(-max(lodA2 - 1.5, 0.0) * 0.58);
    gradW += gA2 * (wA2 * fadeA2);
    filteredVar += (1.0 - fadeA2 * fadeA2) * (wA2 * wA2) * 0.45;
    waveCrest = mix(waveCrest, tapA2.b, 0.38 * fadeA2);
    foamTurb = mix(foamTurb, tapA2.a, 0.36 * fadeA2);
  } else {
    filteredVar += (wA2 * wA2) * 0.45;
  }

  // Layer B (mid wind sea — skipped cleanly when completely filtered into mip > 7.2)
  float wB = 0.44 * slopeGain * mix(0.85, 1.20, sea01);
  if (lodB < 7.2) {
    vec4 tapB = textureLod(uOceanWaveTex, uvB, lodB);
    vec2 gB = transpose(ROT_B) * (tapB.rg * 2.0 - 1.0);
    float fadeB = exp(-max(lodB - 1.3, 0.0) * 0.62);
    gradW += gB * (wB * fadeB);
    filteredVar += (1.0 - fadeB * fadeB) * (wB * wB) * 0.48;
    waveCrest = mix(waveCrest, tapB.b, 0.36 * fadeB);
    foamTurb = mix(foamTurb, tapB.a, 0.46 * fadeB);
  } else {
    filteredVar += (wB * wB) * 0.48;
  }

  // Layer C (fine wind ripples — active in Medium/High when close enough to resolve)
  float wC = 0.42 * slopeGain * mix(0.85, 1.25, sea01);
  if (uOceanQuality > 0.5 && lodC < 6.8) {
    vec4 tapC = textureLod(uOceanWaveTex, uvC, lodC);
    vec2 gC = transpose(ROT_C) * (tapC.rg * 2.0 - 1.0);
    float fadeC = exp(-max(lodC - 1.1, 0.0) * 0.68);
    gradW += gC * (wC * fadeC);
    filteredVar += (1.0 - fadeC * fadeC) * (wC * wC) * 0.50;
    foamTurb = mix(foamTurb, tapC.a, 0.38 * fadeC);
  } else {
    filteredVar += (wC * wC) * 0.50;
  }

  // Layer D (near-sea-level 4.2 m capillary/wind wavelets — resolves crisp sunlit facets at 2 m Ground, auto-skipped at 150 m+!)
  float wD = 0.36 * slopeGain;
  if (uOceanQuality > 1.5 && lodD < 5.8 && camAlt < 0.15) {
    vec2 uvD = (ROT_D * pChop) * SCALE_D + vec2(-waveTime * 0.52, waveTime * 0.31) + vec2(0.19, 0.83);
    vec4 tapD = textureLod(uOceanWaveTex, uvD, lodD);
    vec2 gD = transpose(ROT_D) * (tapD.rg * 2.0 - 1.0);
    float fadeD = exp(-max(lodD - 0.9, 0.0) * 0.76);
    gradW += gD * (wD * fadeD);
    filteredVar += (1.0 - fadeD * fadeD) * (wD * wD) * 0.45;
  } else {
    filteredVar += (wD * wD) * 0.45;
  }

  // Transform slope gradient from wind frame back into world XZ
  vec2 gradXZ = wFwd * gradW.x + wRight * gradW.y;

  // Sub-pixel capillary roughness + filtered sub-pixel slope variance -> silky anti-aliased GGX roughness!
  float capillaryVar = mix(0.0022, 0.015, sea01);
  float alpha2 = clamp(capillaryVar + filteredVar, 0.0024, 0.36);
  float alpha = sqrt(alpha2);

  vec3 N = normalize(vec3(-gradXZ.x, 1.0, -gradXZ.y));
  vec3 V = -rd;
  float NdotV = max(dot(N, V), 0.008);

  // Physical air-water Schlick Fresnel (IOR = 1.333 -> F0 = 0.02)
  const float F0 = 0.02;
  float fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
  fresnel *= mix(1.0, 0.85, clamp(alpha * 1.15, 0.0, 1.0));

  // Shared physical solar & sky-dome irradiance
  float sunY = uSunDir.y;
  float sunDaylight = smoothstep(-0.08, 0.06, sunY);
  float sunVis = (1.0 - uOvercast * 0.86) * (1.0 - uStorminess * 0.62) * smoothstep(-0.032, 0.024, sunY);
  vec3 sunT = evalSunTransmittance(0.05, sunY, uTurbidity * (1.0 + 0.55 * uOvercast + 0.35 * uStorminess));
  vec3 sunDirectCol = sunT * vec3(5.8, 5.4, 4.9) * sunVis;

  float dayLift = smoothstep(-0.08, 0.28, sunY);
  float goldenW = smoothstep(-0.02, 0.14, sunY) * (1.0 - smoothstep(0.20, 0.42, sunY));
  vec3 skyAmb = mix(vec3(0.016, 0.034, 0.088), vec3(0.22, 0.36, 0.62), dayLift);
  skyAmb += vec3(0.11, 0.054, 0.014) * goldenW * (1.0 - uOvercast * 0.85);
  vec3 ovAmb = mix(vec3(0.25, 0.29, 0.34), vec3(0.062, 0.086, 0.130), uStorminess) * (0.14 + 0.86 * dayLift);
  skyAmb = mix(skyAmb, ovAmb, clamp(uOvercast * 0.84 + uStorminess * 0.60, 0.0, 0.93));

  // Single unified physical Rayleigh + Mie + Ozone aerial perspective along [0, tEarth]
  vec3 inS;
  vec3 tr;
  evalPhysicalAerialPerspective(camAlt, rd, tEarth, uSunDir, uTurbidity, uOvercast, uStorminess, inS, tr);

  // Physical sun-projected & wind-advected cloud shadow gliding on the ocean
  float rawCloudShadow = sampleWeatherCloudShadow(waterXZ);
  float shadowStrength = mix(1.0, 0.58, smoothstep(1.2, 4.8, camAlt));
  float effShadow = mix(1.0, rawCloudShadow, shadowStrength);
  float directShadow = clamp((effShadow - 0.18) / 0.98, 0.08, 1.0);
  float ambShadow = mix(0.64, 1.0, directShadow);

  // 1. Fresnel Sky + Overhead Cloud Deck Reflection
  vec3 R = reflect(rd, N);
  R = normalize(vec3(R.x, max(R.y, 0.014), R.z));
  vec3 reflCol = evalOceanSkyReflectionHDR(R, uSunDir, sunT, skyAmb, uOvercast, uStorminess);

  if (uCoverage > 0.02) {
    float tReflCloud = min(uLayerBase / max(R.y, 0.055), 95.0);
    vec2 reflCloudXZ = waterXZ + R.xz * tReflCloud;
    float reflCov = sampleWeatherCloudCover(reflCloudXZ);
    float reflCloudFade =
      smoothstep(0.015, 0.14, R.y) *
      (1.0 - smoothstep(32.0, 130.0, tEarth)) *
      mix(1.0, 0.45, clamp(alpha * 1.4, 0.0, 1.0));
    float sunAlign = pow(max(dot(R, uSunDir), 0.0), 3.0);
    vec3 cloudReflBase = mix(
      skyAmb * vec3(0.90, 0.95, 1.05) * 0.95,
      skyAmb * vec3(0.60, 0.68, 0.80) * 0.68,
      uStorminess * 0.85
    );
    vec3 cloudReflSun = sunDirectCol * (0.24 + 0.44 * sunAlign) * (1.0 - uStorminess * 0.58);
    vec3 cloudReflCol = (cloudReflBase + cloudReflSun) * (0.14 + 0.86 * sunDaylight);
    reflCol = mix(reflCol, cloudReflCol, clamp(reflCov * reflCloudFade * 0.72, 0.0, 0.80));
  }

  // 2. Deep Oceanic Water Body Color (rich marine blue-teal, deeper & more credible from Above 5.45 km!)
  float highAltOcean = smoothstep(1.2, 4.6, camAlt);
  vec3 deepPelagic = vec3(0.0026, 0.0165, 0.0355);
  vec3 marineTeal  = vec3(0.0068, 0.0445, 0.0545);
  vec3 stormSlate  = vec3(0.0030, 0.0115, 0.0205);
  float oceanCurrentVar = smoothstep(0.24, 0.78, wMacro.r * 0.45 + wMacro.b * 0.25 + wMacro2.r * 0.30);
  vec3 waterAlbedo = mix(
    mix(deepPelagic, marineTeal, oceanCurrentVar * 0.46),
    mix(vec3(0.0035, 0.024, 0.044), vec3(0.0085, 0.052, 0.060), oceanCurrentVar * 0.78),
    highAltOcean
  );
  waterAlbedo = mix(waterAlbedo, stormSlate, clamp(uStorminess * 0.74 + uOvercast * 0.24, 0.0, 0.84));

  float NdotL = max(dot(N, uSunDir), 0.0);
  vec3 waterDiffuse = waterAlbedo * (
    skyAmb * (0.82 + 0.28 * highAltOcean) * ambShadow +
    sunDirectCol * (0.12 + 0.34 * NdotL) * directShadow
  ) * (0.14 + 0.86 * sunDaylight);

  // Subtle turquoise-emerald subsurface wave-crest glow when backlit by low sun near sea level
  vec3 sssCol = vec3(0.0);
  if (sunVis > 0.01 && camAlt < 2.2) {
    float sssBack = pow(max(dot(V, normalize(-uSunDir + N * 0.45)), 0.0), 3.2);
    float sssElev = smoothstep(0.26, 0.86, waveCrest) * (1.0 - smoothstep(0.25, 2.2, camAlt)) * (1.0 - smoothstep(0.4, 16.0, tEarth));
    sssCol = vec3(0.008, 0.070, 0.072) * sunDirectCol * (sssBack * 0.82 + 0.12) * sssElev * directShadow * (1.0 - uStorminess * 0.65);
  }

  // 3. Energy-Conserving Anti-Aliased GGX Solar Specular Glitter Path
  vec3 sunSpec = vec3(0.0);
  if (sunVis > 0.002 && sunY > -0.025) {
    vec3 H = normalize(uSunDir + V);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    float denom = NdotH * NdotH * (alpha2 - 1.0) + 1.0;
    float D = alpha2 / max(PI * denom * denom, 1e-5);
    float kG = alpha * 0.5;
    float gV = NdotV / (NdotV * (1.0 - kG) + kG);
    float gL = max(NdotL, 0.02) / (max(NdotL, 0.02) * (1.0 - kG) + kG);
    float Fspec = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    float specBrdf = (D * gV * gL * Fspec) / max(4.0 * NdotV, 0.018);

    float specCap = mix(11.0, 26.0, uLinearHdrExport);
    specBrdf = specCap * (1.0 - exp(-specBrdf / specCap));

    float lowSunBoost = mix(1.00, 1.48, 1.0 - smoothstep(0.02, 0.30, sunY));
    sunSpec = sunDirectCol * specBrdf * directShadow * lowSunBoost;
  }

  vec3 litOcean = mix(waterDiffuse + sssCol, reflCol, fresnel) + sunSpec;

  // 4. Subtle wind-blown Storm whitecap foam hints strictly on near/mid steep crests
  if (seaState > 0.70 && camAlt < 1.2 && tEarth < 4.5) {
    float foamEnv =
      smoothstep(0.70, 1.18, seaState) *
      (1.0 - smoothstep(0.30, 4.2, tEarth)) *
      (1.0 - smoothstep(0.18, 1.2, camAlt));
    float foamMask = smoothstep(0.64, 0.90, waveCrest) * smoothstep(0.42, 0.80, foamTurb);
    float foam = clamp(foamEnv * foamMask * 0.44, 0.0, 0.50);
    vec3 foamCol = (skyAmb * 0.72 + sunDirectCol * 0.28 * directShadow) * vec3(0.76, 0.80, 0.84) * (0.15 + 0.85 * sunDaylight);
    litOcean = mix(litOcean, foamCol, foam);
  }

  vec3 finalCol = litOcean * tr + inS;
  return vec4(max(finalCol, vec3(0.0)), planeMask);
}

// Subtle, physically-calibrated screen-space crepuscular rays (God Rays)
// Reads the pre-integrated quarter-resolution shaft buffer (1 bilinear tap, <= 0.4 ms total GPU cost!)
vec3 computeCrepuscularRaysHDR(vec3 rd, float groundAlpha) {
  if (uSunScreenWeight <= 0.002 || uCloudPresence <= 0.002) return vec3(0.0);
  float sunY = uSunDir.y;
  float sunAbove = smoothstep(-0.045, 0.035, sunY);
  if (sunAbove <= 0.002) return vec3(0.0);

  float cosSun = dot(rd, uSunDir);
  if (cosSun <= 0.10) return vec3(0.0);

  float overcastDamp = 1.0 - uOvercast * 0.82;
  if (overcastDamp <= 0.01) return vec3(0.0);

  float goldenBoost = 1.0 - smoothstep(0.05, 0.44, sunY);
  float sunsetFactor = clamp(1.0 - smoothstep(-0.04, 0.24, sunY), 0.0, 1.0);

  // 2-tap diagonal bilinear upsample cancels 1/4-res texel dither at half the bandwidth
  float shaft = (
    texture(uGodRaysTex, clamp(vUv + uGodRaysTexel * vec2(-0.45, -0.45), 0.0, 1.0)).r +
    texture(uGodRaysTex, clamp(vUv + uGodRaysTexel * vec2( 0.45,  0.45), 0.0, 1.0)).r
  ) * 0.5;
  if (shaft <= 0.001) return vec3(0.0);

  // Naturally emphasize sunbeams when the sun disc is tucked near or behind a cumulus edge
  vec2 sunClamped = clamp(uSunScreenUv, vec2(0.002), vec2(0.998));
  float sunInFrame =
    step(0.0, uSunScreenUv.x) * step(uSunScreenUv.x, 1.0) *
    step(0.0, uSunScreenUv.y) * step(uSunScreenUv.y, 1.0);
  float sunOcc = (1.0 - texture(uCloudTex, sunClamped).a) * sunInFrame;
  float rimDrama = 1.0 + 0.85 * sunOcc;

  float coneWide = pow(max(cosSun, 0.0), 2.5);
  float coneMid = pow(max(cosSun, 0.0), 8.5);
  float phase = coneWide * 0.58 + coneMid * 0.42;

  // Prevent overexposing the core sun disc itself
  float discSoft = 1.0 - smoothstep(0.993, 0.9994, cosSun) * 0.65;
  // Subtle aerial beam wash over distant hills/plain without crushing meadow contrast
  float groundMod = mix(1.0, 0.38, groundAlpha);

  float baseGain = mix(0.46, 0.22, uSkyscapeMode);
  float strength =
    baseGain *
    (0.32 + 0.82 * goldenBoost) *
    rimDrama *
    uSunScreenWeight *
    sunAbove *
    overcastDamp *
    uCloudPresence *
    discSoft *
    groundMod;

  vec3 rayTint = uSkyscapeMode > 0.5
    ? evalSunTransmittance(max(cameraPosition.y, 0.1), sunY, uTurbidity) * vec3(1.45, 1.38, 1.25)
    : mix(uSunColor, vec3(1.0, 0.48, 0.16), sunsetFactor * 0.78 * (1.0 - uOvercast));
  rayTint = mix(rayTint, rayTint * vec3(1.04, 0.94, 0.82), 0.28);

  return rayTint * (shaft * phase * strength);
}

// Near-plane mist veil when the camera is genuinely touching/immersed in cloud (Inside viewpoint).
// Driven strictly by actual per-pixel near-field cloud depth (tDepth < 0.78 km from uCloudDepthTex)
// AND local weather cover so clear canyon walls (> 0.8 km) & sky openings stay 100% crisp and legible!
vec4 computeInsideCloudVeilHDR(vec3 rd, float transmittance, vec2 sampleUv) {
  float camAlt = cameraPosition.y;
  float topAlt = uLayerBase + uLayerThickness;
  float layerBand =
    smoothstep(uLayerBase - 0.12, uLayerBase + 0.28, camAlt) *
    (1.0 - smoothstep(topAlt - 0.55, topAlt + 0.15, camAlt));
  if (layerBand <= 0.002) return vec4(0.0);

  vec4 depthInfo = texture(uCloudDepthTex, sampleUv);
  float tDepth = depthInfo.g > 1e-4 ? clamp(depthInfo.r / depthInfo.g, 0.0, 1.0) * max(uDepthRange, 1.0) : 999.0;
  float nearProximity = 1.0 - smoothstep(0.08, 0.78, tDepth);
  if (nearProximity <= 0.002) return vec4(0.0);

  float localCover = sampleWeatherCloudCover(cameraPosition.xz);
  float immersion = layerBand * smoothstep(0.32, 0.86, localCover) * smoothstep(0.12, 0.45, uCoverage);
  if (immersion <= 0.002) return vec4(0.0);

  float surroundCloud = clamp(1.0 - transmittance, 0.0, 1.0);
  float veilAlpha = clamp(immersion * nearProximity * smoothstep(0.10, 0.85, surroundCloud) * 0.36, 0.0, 0.36);

  float sunY = uSunDir.y;
  float sunsetFactor = clamp(1.0 - smoothstep(-0.04, 0.24, sunY), 0.0, 1.0);
  float sunDaylight = smoothstep(-0.08, 0.06, sunY);
  float cosSun = dot(rd, uSunDir);
  float fwdScatter = pow(max(cosSun, 0.0), 4.5) * 0.68 + pow(max(cosSun, 0.0), 16.0) * 0.38;

  vec3 sunTint = mix(uSunColor, vec3(1.0, 0.46, 0.16), sunsetFactor * 0.76 * (1.0 - uOvercast));
  vec3 horizonCol = mix(uSkyHorizon, vec3(1.14, 0.42, 0.16), sunsetFactor * 0.50 * (1.0 - uOvercast));
  vec3 baseMist = mix(uSkyZenith * 0.42 + horizonCol * 0.58, horizonCol * 0.85, 0.54 + 0.26 * uOvercast);
  baseMist *= (0.16 + 0.84 * sunDaylight) * (1.0 - uStorminess * 0.46);
  vec3 mistHDR = baseMist * 0.78 + sunTint * fwdScatter * (0.36 + 0.30 * sunsetFactor) * sunDaylight * (1.0 - uOvercast * 0.65);

  return vec4(max(mistHDR, vec3(0.0)), veilAlpha);
}

vec3 acesFilmic(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  bool isHdrCubeFace = (uLinearHdrExport > 0.5);
  vec2 sampleUv = isHdrCubeFace ? vec2(1.0 - vUv.x, 1.0 - vUv.y) : vUv;
  vec2 sampleNdc = isHdrCubeFace ? (sampleUv * 2.0 - 1.0) : vNdc;

  vec4 cloudSample = texture(uCloudTex, sampleUv);
  vec3 cloudHDR = cloudSample.rgb * uHdrDecodeScale;
  float transmittance = clamp(cloudSample.a, 0.0, 1.0);

  // Evaluate ray direction when sky, ground, or crepuscular rays are active
  vec3 finalHDR = cloudHDR;
  vec3 rd = vec3(0.0, 1.0, 0.0);
  float camAlt = max(cameraPosition.y, 0.0015);
  bool isSky = (uSkyscapeMode > 0.5);
  bool needGround = (isSky && (transmittance > 0.002 || camAlt < 0.95));
  bool needInsideVeil =
    (!isHdrCubeFace && isSky && uCoverage > 0.08 &&
     cameraPosition.y > uLayerBase - 0.35 && cameraPosition.y < uLayerBase + uLayerThickness + 0.35);
  bool needRays = (!isHdrCubeFace && uSunScreenWeight > 0.002 && uCloudPresence > 0.002 && uSunDir.y > -0.045);
  float groundAlpha = 0.0;
  if (transmittance > 0.002 || needGround || needRays || needInsideVeil) {
    vec4 viewPos = uInvProjection * vec4(sampleNdc, 1.0, 1.0);
    vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
    rd = normalize((uCameraWorld * vec4(viewDir, 0.0)).xyz);

    float horizonRef = isSky
      ? -sqrt(max(0.0, 2.0 * ATMO_EARTH_R * camAlt + camAlt * camAlt)) / (ATMO_EARTH_R + camAlt)
      : 0.0;
    float groundInFront = isSky ? (1.0 - smoothstep(uLayerBase - 0.35, uLayerBase + 0.15, camAlt)) : 0.0;
    // Free zero-visual-change skip: below cloud deck, opaque ocean sits 100% in front of sky dome & cirrus!
    bool oceanFullyOpaque = isSky && groundInFront > 0.999 && (rd.y - horizonRef) < -0.0058;

    if (transmittance > 0.002 && !oceanFullyOpaque) {
      vec3 bgSky;
      if (isSky) {
        bgSky = evalPhysicalSkyDomeHDR(
          camAlt,
          rd,
          uSunDir,
          uTurbidity,
          uOvercast,
          uStorminess,
          true,
          uLinearHdrExport
        );
        // High-altitude ice-crystal Cirrus layer (9.6 km curved shell) behind lower volumetric clouds
        vec4 cirrus = evalHighAltitudeCirrusHDR(
          camAlt,
          rd,
          uSunDir,
          uTurbidity,
          uOvercast,
          uStorminess,
          uCirrusAmount,
          uWindOffset,
          uSeedWeatherOffset,
          uSeedRot
        );
        if (cirrus.a > 0.001) {
          bgSky = mix(bgSky, cirrus.rgb, cirrus.a);
        }
      } else {
        bgSky = computeSkyHDR(rd);
      }
      finalHDR += transmittance * bgSky;
    }

    if (needGround) {
      vec4 ocean = computeOceanSurfaceHDR(rd, camAlt, horizonRef);
      if (ocean.a > 0.001) {
        // Below cloud deck: ocean sits in front of far horizon clouds;
        // Inside/Above cloud deck: ocean sits behind the volumetric clouds (attenuated by transmittance!)
        float effGAlpha = ocean.a * mix(transmittance, 1.0, groundInFront);
        finalHDR = mix(finalHDR, ocean.rgb, effGAlpha);
        groundAlpha = effGAlpha;
      }
    }
    if (needInsideVeil) {
      vec4 veil = computeInsideCloudVeilHDR(rd, transmittance, sampleUv);
      if (veil.a > 0.001) {
        finalHDR = mix(finalHDR, veil.rgb, veil.a);
      }
    }
    if (needRays) {
      finalHDR += computeCrepuscularRaysHDR(rd, groundAlpha);
    }
  }

  if (isHdrCubeFace) {
    fragColor = vec4(max(finalHDR, vec3(0.0)) * uSampleWeight, uSampleWeight);
    return;
  }

  float vig = 1.0 - dot(vNdc, vNdc) * (isSky ? 0.048 : 0.038);
  vec3 exposed = finalHDR * uExposure * vig;
  // Skyscape uses display-referred AgX directly (ZERO double-gamma!); Single mode keeps exact ACES + 1/2.2!
  vec3 srgb = isSky ? agxToneMapSRGB(exposed) : pow(acesFilmic(exposed), vec3(1.0 / 2.2));

  float dither = (ign(gl_FragCoord.xy) - 0.5) / 255.0;
  fragColor = vec4(clamp(srgb + vec3(dither), 0.0, 1.0), 1.0);
}
`;

// Seamless Linear HDR Cubemap -> 360x180 Equirectangular Reprojection Shader (for Radiance .hdr export)
export const CUBE_TO_EQUIRECT_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform samplerCube uCubeTex;
uniform float uInvEncodeScale;

void main() {
  float phi = (vUv.x - 0.5) * 6.28318530718;
  float theta = (vUv.y - 0.5) * 3.14159265359;
  float cosT = cos(theta);
  vec3 rd = normalize(vec3(sin(phi) * cosT, sin(theta), -cos(phi) * cosT));
  vec3 linearHdr = max(texture(uCubeTex, rd).rgb * uInvEncodeScale, vec3(0.0));
  fragColor = vec4(linearHdr, 1.0);
}
`;

export const CLOUD_VERTEX_SHADER = /* glsl */ `
out vec3 vWorldPos;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

// Pass 1: Rigid-Transform Volumetric Raymarcher (Supports both Single origin box & rotated/translated Skyscape clouds!)
export const CLOUD_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

uniform sampler3D uVolume;
uniform sampler3D uDetailVolume;
uniform sampler2D uBlueNoiseTex;
uniform sampler2D uWeatherTex;
uniform sampler2D uOceanWaveTex;
uniform mat4 uInvModel;       // Rigid inverse (translation + Y-rotation only, preserving exact world meters!)
uniform vec3 uBoxHalf;        // Oriented half-extents in world meters
uniform vec3 uDetailOffset;   // Per-instance Worley seed offset so instanced Skyscape clouds look unique
uniform float uAerialScale;   // Physical aerial perspective extinction rate (stronger for Skyscape horizon depth)
uniform float uZoomScale;     // Optical zoom factor (referenceFov / currentFov) so telephoto close-ups stay razor-sharp

uniform float uDensity;
uniform float uDetail;
uniform float uDetailFreq;
uniform float uWispyShear;
uniform float uTime;
uniform int uFrameIndex;
uniform int uPrimarySteps;
uniform int uLightSteps;
uniform float uHdrEncodeScale;

uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uSunIntensity;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uAmbientTop;
uniform vec3 uAmbientBottom;
uniform float uOvercast;
uniform float uTurbidity;
uniform float uOpacityScale;
uniform float uDepthRange;
uniform float uLightningIntensity;
uniform vec3 uLightningDir;
uniform float uStormAnvil;
uniform float uStorminess;
uniform float uSkyscapeHero;
uniform vec2 uWindOffset;
uniform vec2 uSeedWeatherOffset;
uniform float uSeedWeatherScale;
uniform vec2 uSeedRot;
uniform float uCoverage;
uniform float uBreaks;
uniform float uLayerBase;
uniform float uLayerThickness;

${SHARED_MATH_GLSL}
${PHYSICAL_ATMOSPHERE_GLSL}
float sampleHeroBlueNoise(vec2 fragCoord, int frameIdx) {
  float f = float(frameIdx & 63);
  vec2 shift = vec2(mod(f * 23.0, 64.0), mod(f * 37.0, 64.0));
  float bn = textureLod(uBlueNoiseTex, (fragCoord + shift + 0.5) * (1.0 / 64.0), 0.0).r;
  return fract(bn + f * 0.61803398875);
}

// Samples Skyscape macro weather cover (0..1) at world XZ so Hero clouds inherit surrounding deck shadows!
float sampleHeroDeckCover(vec2 worldXZ) {
  mat2 sRot = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  vec2 wp = sRot * (worldXZ + uWindOffset + uSeedWeatherOffset) * uSeedWeatherScale;

  const float W_SCALE_A = 1.0 / 85.0;
  const float W_SCALE_B = 1.0 / 210.0;
  const mat2 W_ROT_A = mat2(0.9238795, -0.3826834, 0.3826834, 0.9238795);
  const mat2 W_ROT_B = mat2(0.80, -0.60, 0.60, 0.80);

  vec4 wB = textureLod(uWeatherTex, (W_ROT_B * (wp + vec2(17.3, -9.4))) * W_SCALE_B, 0.0);
  vec2 domainWarp = (wB.ba - 0.5) * 16.5;
  vec4 wA = textureLod(uWeatherTex, (W_ROT_A * (wp + domainWarp)) * W_SCALE_A, 0.0);

  float covField = clamp(wA.r * 0.56 + wB.r * 0.44, 0.0, 1.0);
  float holeField = clamp(min(wA.g, mix(1.0, wB.g * 1.15, 0.52)), 0.0, 1.0);

  float c = clamp(uCoverage, 0.0, 1.0);
  float covShaped = pow(c, 0.88);
  float covLow = mix(0.96, 0.06, covShaped);
  float covHigh = min(1.0, covLow + mix(0.18, 0.34, c));
  float baseCov = smoothstep(covLow, covHigh, covField);
  float deckMerge = smoothstep(0.56, 0.90, c) * (0.42 + 0.58 * smoothstep(0.06, 0.68, covField));
  float stormFloor = smoothstep(0.35, 0.85, uStorminess);
  float overcastLock = max(smoothstep(0.90, 0.98, c), stormFloor * 0.82);
  float deckCov = mix(max(baseCov, deckMerge), 1.0, overcastLock);
  deckCov = max(deckCov, stormFloor * (0.84 + 0.16 * smoothstep(0.05, 0.68, covField)));

  float holeSeal = (1.0 - smoothstep(0.89, 0.96, c)) * (1.0 - stormFloor * 0.82);
  float holeActivity = smoothstep(0.22, 0.60, c) * holeSeal;
  float holeRadius = uBreaks * mix(0.12, 0.62, holeActivity) * holeSeal;
  float holeMask = holeRadius > 0.005
    ? smoothstep(holeRadius - 0.04, holeRadius + 0.10, holeField)
    : 1.0;

  return clamp(deckCov * holeMask, 0.0, 1.0);
}

// Volumetric threshold erosion for Hero hand-off fades (replaces holographic extinction fading!)
float applyOpacityErosion(float rawBase) {
  if (uOpacityScale >= 0.998) return rawBase;
  float cut = (1.0 - uOpacityScale) * 0.70;
  float eroded = remap(rawBase, cut, 1.0, 0.0, 1.0);
  return eroded * smoothstep(0.0, 0.24, uOpacityScale);
}

vec2 intersectBox(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax) {
  vec3 safeRd = vec3(
    abs(rd.x) < 1e-6 ? (rd.x >= 0.0 ? 1e-6 : -1e-6) : rd.x,
    abs(rd.y) < 1e-6 ? (rd.y >= 0.0 ? 1e-6 : -1e-6) : rd.y,
    abs(rd.z) < 1e-6 ? (rd.z >= 0.0 ? 1e-6 : -1e-6) : rd.z
  );
  vec3 invRd = 1.0 / safeRd;
  vec3 t0 = (bMin - ro) * invRd;
  vec3 t1 = (bMax - ro) * invRd;
  vec3 tMin = min(t0, t1);
  vec3 tMax = max(t0, t1);
  float tNear = max(max(tMin.x, tMin.y), tMin.z);
  float tFar = min(min(tMax.x, tMax.y), tMax.z);
  return vec2(tNear, tFar);
}

float sampleBaseOnly(vec3 uvw) {
  return applyOpacityErosion(textureLod(uVolume, uvw, 0.0).r);
}

// Dual-Regime Physical Cloud Density in oriented cloud-local meter space with close-up micro-detail LOD
float sampleSculptedDensity(vec3 localP, vec3 invBoxSize, float detailStrength, float effectiveCamDist) {
  vec3 rawUvw = (localP + uBoxHalf) * invBoxSize;
  float hNorm = clamp(rawUvw.y, 0.0, 1.0);
  float warpGate = smoothstep(0.03, 0.25, detailStrength);

  // Unwarped bounding-box feather for Skyscape Hero volumes: guarantees density & warp reach 0 BEFORE box faces
  // (completely eliminates razor-sharp vertical/top bounding-box cuts in live view & 360° .hdr export!)
  float rawBoxFeather = 1.0;
  if (uSkyscapeHero > 0.5) {
    vec3 rawEdge = min(rawUvw, 1.0 - rawUvw);
    rawBoxFeather =
      smoothstep(0.0, 0.115, min(rawEdge.x, rawEdge.z)) *
      smoothstep(0.0, 0.075, 1.0 - rawUvw.y);
    if (rawBoxFeather <= 0.002) return 0.0;
  }

  // Normalize macro detail coordinates gently so scale-3..6 Skyscape clouds keep authentic macro billowing
  float scaleNorm = max(1.0, max(uBoxHalf.x, max(uBoxHalf.y, uBoxHalf.z)) * 0.62);
  vec3 dCoord = localP / scaleNorm + uDetailOffset;
  float heroTimeScale = mix(1.0, 0.25, uSkyscapeHero);
  vec3 warpedP = localP;
  if (warpGate > 0.001) {
    vec3 warpLo = textureLod(uDetailVolume, dCoord * (0.36 * uDetailFreq), 0.0).rgb - 0.5;
    float warpHiLod = uSkyscapeHero > 0.5 ? smoothstep(22.0, 4.5, effectiveCamDist) : 1.0;
    vec3 warpHi = warpHiLod > 0.01
      ? (textureLod(uDetailVolume, dCoord * (1.95 * uDetailFreq) + vec3(uTime * 0.008 * heroTimeScale, 0.0, 0.0), 0.0).rgb - 0.5) * warpHiLod
      : vec3(0.0);
    vec3 warp = (warpLo * 0.068 + warpHi * 0.022) * scaleNorm * vec3(1.0, 0.55 * smoothstep(0.12, 0.36, hNorm), 1.0) * warpGate * rawBoxFeather;
    warpedP += warp;
  }

  vec3 uvw = (warpedP + uBoxHalf) * invBoxSize;
  if (
    uvw.x < 0.0 || uvw.x > 1.0 ||
    uvw.y < 0.0 || uvw.y > 1.0 ||
    uvw.z < 0.0 || uvw.z > 1.0
  ) {
    return 0.0;
  }

  float base = applyOpacityErosion(textureLod(uVolume, uvw, 0.0).r);
  if (uSkyscapeHero > 0.5) {
    vec3 edgeDist = min(uvw, 1.0 - uvw);
    float uvwFeather = smoothstep(0.0, 0.065, min(edgeDist.x, edgeDist.z)) * smoothstep(0.0, 0.045, 1.0 - uvw.y);
    base *= rawBoxFeather * uvwFeather;
  }
  if (base <= 0.003) return 0.0;

  if (detailStrength > 0.015) {
    float shearMix = uWispyShear * smoothstep(0.24, 0.78, hNorm);
    vec3 aniso = mix(vec3(1.0), vec3(0.54, 1.88, 0.84), shearMix);
    vec3 drift = vec3(uTime * 0.012, uTime * 0.006, -uTime * 0.005) * heroTimeScale;
    vec3 wCoord = (warpedP / scaleNorm + uDetailOffset) * aniso;

    vec3 medW = textureLod(uDetailVolume, wCoord * (1.42 * uDetailFreq) + drift * 0.35, 0.0).rgb;
    float medBillow = dot(medW, vec3(0.55, 0.30, 0.15));

    // Distance band-limited high-frequency erosion in Skyscape Hero mode (eliminates border pixel sparkling!)
    float hiLod = uSkyscapeHero > 0.5 ? smoothstep(22.0, 4.5, effectiveCamDist) : 1.0;
    float hiBillow = medBillow;
    if (hiLod > 0.01) {
      vec3 hiW = textureLod(uDetailVolume, wCoord * (4.35 * uDetailFreq) + drift, 0.0).rgb;
      hiBillow = mix(medBillow, dot(hiW, vec3(0.50, 0.32, 0.18)), hiLod);
    }

    // Close-up 3rd ultra-fine octave: full detail in Single mode; skipped past 4.5 km in Skyscape Hero (saves ~2ms GPU!)
    float closeLod = uSkyscapeHero > 0.5
      ? smoothstep(4.5, 1.2, effectiveCamDist)
      : smoothstep(5.5, 1.1, effectiveCamDist);
    float microBillow = hiBillow;
    if (closeLod > 0.01) {
      vec3 microCoord = (warpedP / max(1.0, scaleNorm * 0.45) + uDetailOffset) * aniso;
      vec3 microW = textureLod(uDetailVolume, microCoord * (9.2 * uDetailFreq) + drift * 1.4, 0.0).rgb;
      microBillow = dot(microW, vec3(0.45, 0.35, 0.20));
    }

    // Regime A: Firm turbulent convective core
    float medErode = (1.0 - medBillow) * mix(0.10, 0.48, detailStrength);
    float core = remap(base, medErode, 1.0, 0.0, 1.0);
    float shellMask = smoothstep(0.86, 0.06, core);
    float hiErode = (1.0 - hiBillow) * detailStrength * 0.40 * shellMask;
    core = remap(core, hiErode, 1.0, 0.0, 1.0);

    // Zero-mean micro-carving up close adds crisp cauliflower wisps without eating away cloud size
    if (closeLod > 0.01) {
      float microRelief = (microBillow - 0.48) * 0.34 * detailStrength * shellMask * closeLod;
      core = clamp(core + microRelief, 0.0, 1.0);
    }

    float edgeHi = mix(mix(0.42, 0.26, smoothstep(0.16, 0.75, uvw.y)), 0.56, shearMix);
    float firmCore = smoothstep(0.01, edgeHi, core) * mix(0.76, 1.0, core);

    // Regime B: Soft water-vapor fringe — preserved in Single mode, strictly bound to core > 0 in Skyscape Hero mode
    // so Hero clouds never show ghostly translucent caps or haloes!
    float vaporTex = mix(hiBillow, microBillow, closeLod * 0.55);
    float vaporNoise = mix(0.28, 0.94, vaporTex * 0.65 + medBillow * 0.35);
    float vaporSrc = mix(base, core, uSkyscapeHero);
    float vaporEnvelope =
      smoothstep(0.004, mix(0.40, 0.16, uSkyscapeHero), vaporSrc) *
      (1.0 - smoothstep(mix(0.35, 0.20, uSkyscapeHero), mix(0.85, 0.68, uSkyscapeHero), firmCore));
    float vaporStrength =
      mix(mix(0.34, 0.52, shearMix), mix(0.14, 0.24, shearMix), uSkyscapeHero) *
      (1.0 - 0.28 * smoothstep(0.55, 0.92, uvw.y));
    float vaporFringe = vaporSrc * vaporEnvelope * vaporNoise * vaporStrength;

    return clamp(firmCore + vaporFringe * (1.0 - firmCore * 0.88), 0.0, 1.0);
  }

  return smoothstep(0.004, 0.52, base) * mix(0.65, 1.0, base);
}

float hgPhase(float cosTheta, float g) {
  float g2 = g * g;
  float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-3);
  return (1.0 - g2) / (denom * sqrt(denom));
}

float dualLobePhase(float cosTheta, float eccScale) {
  float fwd = hgPhase(cosTheta, 0.78 * eccScale);
  float back = hgPhase(cosTheta, -0.25 * eccScale);
  return mix(back, min(fwd, 9.5), 0.45);
}

void main() {
  vec3 rdWorld = normalize(vWorldPos - cameraPosition);

  // Transform ray and sun into rigid cloud-local meter space (exact distances preserved!)
  vec3 ro = (uInvModel * vec4(cameraPosition, 1.0)).xyz;
  vec3 rd = normalize((uInvModel * vec4(rdWorld, 0.0)).xyz);
  vec3 sunLocal = normalize((uInvModel * vec4(uSunDir, 0.0)).xyz);

  vec2 hit = intersectBox(ro, rd, -uBoxHalf, uBoxHalf);
  float tStart = max(hit.x, 0.0);
  float tEnd = hit.y;
  if (tEnd <= tStart) {
    outColor = vec4(0.0, 0.0, 0.0, 1.0);
    outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  float marchDist = tEnd - tStart;
  float fineStep = marchDist / float(uPrimarySteps);

  // Spatiotemporal Blue Noise jitter (matches Skyscape STBN -> zero slicing / moire)
  float rayJitter = sampleHeroBlueNoise(gl_FragCoord.xy, uFrameIndex);

  // Per-ray Skyscape macro deck shadow & storm environment check (3 cheap 2D weather taps per pixel!)
  float heroDeckCover = 0.0;
  float heroDeckSunOcc = 0.0;
  if (uSkyscapeHero > 0.5) {
    float tMid = (tStart + tEnd) * 0.5;
    vec3 worldMid = cameraPosition + rdWorld * tMid;
    vec3 sunStep = normalize(vec3(uSunDir.x, max(uSunDir.y, 0.08), uSunDir.z));
    heroDeckCover = sampleHeroDeckCover(worldMid.xz);
    float sunDeck1 = sampleHeroDeckCover(worldMid.xz + sunStep.xz * 7.5);
    float sunDeck2 = sampleHeroDeckCover(worldMid.xz + sunStep.xz * 20.0);
    heroDeckSunOcc = (sunDeck1 * 0.55 + sunDeck2 * 0.45) * smoothstep(0.38, 0.88, uCoverage);
  }

  vec3 invBoxSize = 1.0 / (2.0 * uBoxHalf);
  float maxDim = max(uBoxHalf.x, max(uBoxHalf.y, uBoxHalf.z));
  float cosTheta = dot(rdWorld, uSunDir);

  float sunElevFactor = clamp(1.0 - smoothstep(-0.04, 0.26, uSunDir.y), 0.0, 1.0) * (1.0 - uOvercast);
  float sunDaylight = smoothstep(-0.08, 0.05, uSunDir.y);
  vec3 effSunColor = mix(uSunColor, vec3(1.0, 0.42, 0.13), sunElevFactor * 0.74);
  vec3 sunRadiance = effSunColor * uSunIntensity * sunDaylight * (1.0 - uOvercast * 0.62);

  // Match Skyscape Hero lighting 1:1 to physical solar transmittance (Rayleigh + Mie + Ozone) while preserving Single mode!
  if (uSkyscapeHero > 0.5) {
    float cloudMidAlt = uLayerBase + uLayerThickness * 0.45;
    vec3 physSunT = evalSunTransmittance(
      cloudMidAlt,
      uSunDir.y,
      uTurbidity * (1.0 + 0.45 * uOvercast + 0.25 * uStorminess)
    );
    sunRadiance =
      physSunT *
      vec3(4.35, 4.18, 3.98) *
      (1.0 - uOvercast * 0.56) *
      (1.0 - uStorminess * 0.30);
  }

  float p0 = dualLobePhase(cosTheta, 1.00);
  float p1 = dualLobePhase(cosTheta, 0.50);
  float p2 = mix(1.0, dualLobePhase(cosTheta, 0.25), 0.65);
  float p3 = mix(1.0, dualLobePhase(cosTheta, 0.12), 0.35);
  float silverLobe = uSkyscapeHero > 0.5
    ? (min(hgPhase(cosTheta, 0.90), 26.0) * smoothstep(0.25, 0.92, cosTheta) +
       min(hgPhase(cosTheta, 0.955), 42.0) * smoothstep(0.80, 0.996, cosTheta) * 0.55)
    : (min(hgPhase(cosTheta, 0.87), 22.0) * smoothstep(0.15, 0.92, cosTheta));

  float powderWeight = smoothstep(0.45, -0.35, cosTheta);
  vec3 spectralExt = uSkyscapeHero > 0.5
    ? mix(vec3(1.06, 1.00, 0.92), vec3(1.02, 1.00, 0.98), uOvercast)
    : mix(vec3(1.13, 1.00, 0.86), vec3(1.04, 1.00, 0.96), uOvercast);

  // Keep physical optical thickness invariant across both 1x Single clouds and 3x..7x Skyscape cumulus!
  float sizeNorm = clamp(1.25 / max(maxDim, 0.65), 0.16, 1.35);
  float sigmaT = uDensity * 6.2 * sizeNorm;
  float lightSigma = uDensity * (6.9 - uDetail * 0.35) * sizeNorm;

  vec3 scatteredLight = vec3(0.0);
  float transmittance = 1.0;

  float depthNum = 0.0;
  float depthDen = 0.0;

  bool inCloud = false;
  int emptyStreak = 0;
  float stepIdx = 0.0;
  float hitStepIdx = -1.0;
  float skipStride = mix(2.0, 1.6, uSkyscapeHero);

  for (int i = 0; i < 128; i++) {
    float t = tStart + fineStep * (stepIdx + rayJitter);
    if (t >= tEnd || transmittance < 0.012) break;

    vec3 p = ro + rd * t;
    vec3 uvw = (p + uBoxHalf) * invBoxSize;

    float baseProbe = sampleBaseOnly(uvw);

    if (!inCloud) {
      if (baseProbe > 0.003) {
        inCloud = true;
        emptyStreak = 0;
        hitStepIdx = stepIdx;
        stepIdx = max(0.0, stepIdx - skipStride);
        continue;
      }
      stepIdx += skipStride;
      continue;
    }

    if (baseProbe <= 0.003) {
      if (stepIdx >= hitStepIdx) {
        emptyStreak++;
        if (emptyStreak >= 3) {
          inCloud = false;
          stepIdx += 1.0;
          continue;
        }
      }
    } else {
      emptyStreak = 0;
    }

    float effectiveCamDist = t / max(uZoomScale, 0.5);
    float density = sampleSculptedDensity(p, invBoxSize, uDetail, effectiveCamDist);

    if (density > 0.002) {
      vec2 sunBoxHit = intersectBox(p, sunLocal, -uBoxHalf, uBoxHalf);
      float sunDist = max(sunBoxHit.y, 0.04);

      float microDist = min(0.025 * maxDim, sunDist * 0.22);
      float microD = sampleSculptedDensity(p + sunLocal * microDist, invBoxSize, uDetail, effectiveCamDist);
      float lightOpticalDepth = microD * microDist * 2.3;

      float prevT = microDist;
      float macroSpan = max(sunDist - microDist, 0.001);
      int macroSteps = max(uLightSteps - 1, 1);
      float invMacro = 1.0 / float(macroSteps);

      for (int j = 0; j < 5; j++) {
        if (j >= macroSteps) break;
        float nextT = microDist + macroSpan * pow((float(j) + 1.0) * invMacro, 2.2);
        float sampleT = mix(prevT, nextT, 0.45);
        float segLen = nextT - prevT;
        prevT = nextT;

        vec3 luvw = (p + sunLocal * sampleT + uBoxHalf) * invBoxSize;
        if (
          luvw.x < 0.0 || luvw.x > 1.0 ||
          luvw.y < 0.0 || luvw.y > 1.0 ||
          luvw.z < 0.0 || luvw.z > 1.0
        ) {
          break;
        }
        lightOpticalDepth += sampleBaseOnly(luvw) * segLen;
      }

      float h = clamp(uvw.y, 0.0, 1.0);
      // Macro Skyscape deck shadow prevents Hero clouds from glowing like bright unshadowed stickers in Broken/Storm skies!
      float heroMacroShadow = uSkyscapeHero * heroDeckSunOcc * (1.0 - smoothstep(0.45, 0.96, h)) * mix(1.45, 2.85, uStorminess);
      float tau = lightOpticalDepth * lightSigma + heroMacroShadow;

      float ridgeRelief = clamp((density - microD) * 2.5, -0.52, 0.58);
      float microMod = 1.0 + ridgeRelief * 0.65 * exp(-tau * 0.65);

      vec3 ms0 = 1.000 * exp(-tau * 1.000 * spectralExt) * p0;
      vec3 ms1 = 0.460 * exp(-tau * 0.410 * spectralExt) * p1;
      vec3 ms2 = 0.210 * exp(-tau * 0.165 * spectralExt) * p2;
      vec3 ms3 = 0.092 * exp(-tau * 0.068 * spectralExt) * p3;

      float thinEdgeMask = exp(-tau * 1.55) * smoothstep(0.002, 0.18, density) * (1.0 - 0.55 * smoothstep(0.35, 0.90, density));
      vec3 silverRim = vec3(1.0, 0.97, 0.91) * silverLobe * thinEdgeMask * 0.34 * (1.0 - uOvercast * 0.82);

      float powder = 1.0 - 0.46 * exp(-tau * 2.4);
      float powderMod = mix(1.0, powder, powderWeight);

      vec3 directLight = sunRadiance * 0.52 * (ms0 * powderMod * microMod + ms1 + ms2 + ms3 + silverRim);

      float upOcc =
        sampleBaseOnly(clamp(uvw + vec3(0.0, 0.10, 0.0), 0.0, 1.0)) * 0.55 +
        sampleBaseOnly(clamp(uvw + vec3(0.0, 0.28, 0.0), 0.0, 1.0)) * 0.45;
      float downOcc = sampleBaseOnly(clamp(uvw - vec3(0.0, 0.13, 0.0), 0.0, 1.0));

      float skyVis = exp(-upOcc * uDensity * 1.95);
      float groundVis = exp(-downOcc * uDensity * 1.15);

      // Match Skyscape bellyDarken & storm gloom when Hero sits inside a dense Broken/Storm deck
      float deckEnv = max(heroDeckCover, uOvercast) * uSkyscapeHero;
      float heroBelly = exp(-deckEnv * mix(0.65, 1.85, uStorminess) * pow(1.0 - h, 1.25));
      float heroUnderFloor = mix(1.0, mix(0.52, 0.24, uStorminess), uSkyscapeHero * smoothstep(0.45, 0.85, uCoverage));
      float heroUnderShadow = mix(heroUnderFloor + (1.0 - heroUnderFloor) * heroBelly, 1.0, smoothstep(0.08, 0.56, h));
      directLight *= heroUnderShadow;

      vec3 skyDiffuseTint = mix(uAmbientTop * vec3(0.84, 0.96, 1.18), uAmbientTop, uOvercast);
      vec3 topAmb = skyDiffuseTint * (0.20 + 0.80 * h) * (0.24 + 0.76 * skyVis) * mix(1.0, 0.45 + 0.55 * heroBelly, uSkyscapeHero);

      vec3 warmBounce = mix(
        uAmbientBottom,
        uAmbientBottom * vec3(1.26, 1.08, 0.86),
        0.38 * sunDaylight * (1.0 - uOvercast)
      );
      vec3 botAmb = warmBounce * (0.32 + 0.68 * (1.0 - h)) * (0.35 + 0.65 * groundVis) * mix(1.0, 0.42 + 0.58 * heroBelly, uSkyscapeHero);

      float creviceAo = mix(0.38, 1.0, exp(-(density * 0.65 + microD * 0.55)));
      vec3 ambientLight = (topAmb + botAmb) * creviceAo * (0.58 + 0.38 * uOvercast) * (0.20 + 0.80 * sunDaylight);

      // Volumetric erosion already handled in density & tau -> primary extinction stays physically solid!
      float stepExtinction = density * sigmaT * fineStep;
      float stepTrans = exp(-stepExtinction);
      float alphaStep = transmittance * (1.0 - stepTrans);

      // Intra-cloud sheet lightning illuminating storm clouds & convective anvil trunk from within
      vec3 lightningGlow = vec3(0.0);
      if (uLightningIntensity > 0.005) {
        float lAlign = pow(max(dot(rdWorld, uLightningDir), 0.0), 3.8);
        float radial2 = dot(uvw.xz - vec2(0.5), uvw.xz - vec2(0.5));
        float trunkBand = smoothstep(0.02, 0.34, h) * smoothstep(0.88, 0.30, h);
        float coreGlow = exp(-radial2 * 8.5) * trunkBand * uStormAnvil;
        lightningGlow = vec3(0.76, 0.88, 1.54) * (
          uLightningIntensity * (2.4 * lAlign + 4.4 * coreGlow) * (0.38 + 0.62 * exp(-tau * 0.28))
        );
      }

      vec3 stepLuminance = directLight + ambientLight + lightningGlow;
      scatteredLight += alphaStep * stepLuminance;
      transmittance *= stepTrans;

      depthNum += alphaStep * t;
      depthDen += alphaStep;
    }

    stepIdx += 1.0;
  }

  if (transmittance < 0.012) {
    transmittance = 0.0;
  }

  float opacity = 1.0 - transmittance;
  float tWeighted = depthDen > 1e-4 ? (depthNum / depthDen) : 0.0;

  // Physical aerial perspective matched 1:1 to Skyscape Rayleigh + Mie + Ozone atmosphere (Single mode untouched!)
  if (tWeighted > 0.001 && opacity > 0.001) {
    if (uSkyscapeHero > 0.5) {
      vec3 inScat;
      vec3 aerTrans;
      evalPhysicalAerialPerspective(
        max(cameraPosition.y, 0.002),
        rdWorld,
        tWeighted,
        uSunDir,
        uTurbidity,
        uOvercast,
        uStorminess,
        inScat,
        aerTrans
      );
      scatteredLight = scatteredLight * aerTrans + inScat * opacity;
    } else {
      float sunsetF = clamp(1.0 - smoothstep(-0.04, 0.22, uSunDir.y), 0.0, 1.0) * (1.0 - uOvercast);
      float duskF = clamp(smoothstep(-0.08, 0.005, uSunDir.y) * (1.0 - smoothstep(0.025, 0.095, uSunDir.y)), 0.0, 1.0);
      float twiF = clamp(1.0 - smoothstep(-0.13, 0.01, uSunDir.y), 0.0, 1.0);
      vec3 horCol = mix(uSkyHorizon, vec3(1.18, 0.34, 0.11), sunsetF * 0.55);
      horCol = mix(horCol, vec3(1.32, 0.26, 0.11), duskF * 0.48 * (1.0 - uOvercast));
      horCol = mix(horCol, vec3(0.045, 0.062, 0.135), twiF * 0.80);
      vec3 zenCol = mix(uSkyZenith, vec3(0.006, 0.013, 0.048), twiF * 0.80);
      float horizBias = pow(1.0 - max(rdWorld.y, 0.0), 2.5);
      vec3 aerialCol = mix(zenCol * 0.85 + horCol * 0.28, horCol, horizBias);
      aerialCol += effSunColor * pow(max(cosTheta, 0.0), 4.0) * (0.20 + 0.36 * sunsetF) * (1.0 - uOvercast * 0.8) * sunDaylight;
      float aerialMix = (1.0 - exp(-tWeighted * uAerialScale)) * 0.92;
      scatteredLight = mix(scatteredLight, aerialCol * opacity, aerialMix);
    }
  }

  outColor = vec4(scatteredLight * uHdrEncodeScale, transmittance);
  // Premultiplied depth for exact multi-cloud hardware alpha blending (RGB: 1*src + A_src*dst)
  outDepth = vec4((tWeighted / max(uDepthRange, 1.0)) * opacity, opacity, 0.0, transmittance);
}
`;

// Dedicated ultra-lightweight Storm Virga (rain curtain) shader rendered strictly beneath Cumulonimbus Anvil bases
export const VIRGA_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

uniform sampler3D uVolume;
uniform sampler3D uDetailVolume;
uniform sampler2D uBlueNoiseTex;
uniform mat4 uInvModel;
uniform vec3 uBoxHalf;
uniform vec3 uDetailOffset;
uniform float uTime;
uniform int uFrameIndex;
uniform float uHdrEncodeScale;
uniform float uOpacityScale;
uniform float uStorminess;
uniform float uDepthRange;
uniform float uAerialScale;

uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyHorizon;
uniform vec3 uAmbientBottom;
uniform float uOvercast;
uniform float uLightningIntensity;

${SHARED_MATH_GLSL}

vec2 intersectBox(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax) {
  vec3 safeRd = vec3(
    abs(rd.x) < 1e-6 ? (rd.x >= 0.0 ? 1e-6 : -1e-6) : rd.x,
    abs(rd.y) < 1e-6 ? (rd.y >= 0.0 ? 1e-6 : -1e-6) : rd.y,
    abs(rd.z) < 1e-6 ? (rd.z >= 0.0 ? 1e-6 : -1e-6) : rd.z
  );
  vec3 invRd = 1.0 / safeRd;
  vec3 t0 = (bMin - ro) * invRd;
  vec3 t1 = (bMax - ro) * invRd;
  vec3 tMin = min(t0, t1);
  vec3 tMax = max(t0, t1);
  return vec2(max(max(tMin.x, tMin.y), tMin.z), min(min(tMax.x, tMax.y), tMax.z));
}

void main() {
  vec3 rdWorld = normalize(vWorldPos - cameraPosition);
  vec3 ro = (uInvModel * vec4(cameraPosition, 1.0)).xyz;
  vec3 rd = normalize((uInvModel * vec4(rdWorld, 0.0)).xyz);

  vec2 hit = intersectBox(ro, rd, -uBoxHalf, uBoxHalf);
  float tStart = max(hit.x, 0.0);
  float tEnd = hit.y;
  if (tEnd <= tStart) {
    outColor = vec4(0.0, 0.0, 0.0, 1.0);
    outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  const int STEPS = 10;
  float stepLen = (tEnd - tStart) / float(STEPS);
  float fIdx = float(uFrameIndex & 63);
  vec2 bnShift = vec2(mod(fIdx * 23.0, 64.0), mod(fIdx * 37.0, 64.0));
  float jitter = fract(textureLod(uBlueNoiseTex, (gl_FragCoord.xy + bnShift + 0.5) * (1.0 / 64.0), 0.0).r + fIdx * 0.61803398875);
  vec3 invBoxSize = 1.0 / (2.0 * uBoxHalf);

  float sunDaylight = smoothstep(-0.08, 0.06, uSunDir.y);
  float cosTheta = dot(rdWorld, uSunDir);
  vec3 rainCol = mix(uAmbientBottom * 0.72, uSkyHorizon * 0.34, 0.38) * (0.24 + 0.76 * sunDaylight);
  rainCol += uSunColor * pow(max(cosTheta, 0.0), 5.5) * 0.24 * sunDaylight * (1.0 - uOvercast * 0.55);
  rainCol += vec3(0.68, 0.82, 1.45) * (uLightningIntensity * 0.72 * uStorminess);

  vec3 scattered = vec3(0.0);
  float transmittance = 1.0;
  float depthNum = 0.0;
  float depthDen = 0.0;

  for (int i = 0; i < STEPS; i++) {
    float t = tStart + (float(i) + jitter) * stepLen;
    vec3 p = ro + rd * t;
    vec3 uvw = (p + uBoxHalf) * invBoxSize;

    // Anchor rain curtains strictly underneath the dense core of the Cumulonimbus Anvil above
    float overhead = textureLod(uVolume, vec3(uvw.x, 0.24, uvw.z), 0.0).r;
    float coreMask = smoothstep(0.14, 0.52, overhead);
    if (coreMask > 0.01) {
      vec3 streakP = vec3(
        (p.x + p.y * 0.28) * 0.72,
        p.y * 0.14 + uTime * 0.18,
        (p.z + p.y * 0.16) * 0.72
      ) + uDetailOffset * 0.65;
      float streak = smoothstep(0.24, 0.82, textureLod(uDetailVolume, streakP, 0.0).r);
      // Evaporates softly toward the ground (uvw.y = 0) and blends smoothly into the dark base (uvw.y = 1)
      float vertFade = smoothstep(0.0, 0.52, uvw.y) * smoothstep(1.0, 0.78, uvw.y);
      float dens = coreMask * streak * vertFade * 0.42 * uStorminess;
      float sTrans = exp(-dens * stepLen * uOpacityScale);
      float alpha = transmittance * (1.0 - sTrans);
      scattered += alpha * rainCol;
      transmittance *= sTrans;
      depthNum += alpha * t;
      depthDen += alpha;
    }
  }

  float opacity = 1.0 - transmittance;
  float tWeighted = depthDen > 1e-4 ? (depthNum / depthDen) : 0.0;
  if (tWeighted > 0.001 && opacity > 0.001) {
    float aerialMix = (1.0 - exp(-tWeighted * uAerialScale)) * 0.88;
    scattered = mix(scattered, uSkyHorizon * 0.65 * opacity, aerialMix);
  }

  outColor = vec4(scattered * uHdrEncodeScale, transmittance);
  outDepth = vec4((tWeighted / max(uDepthRange, 1.0)) * opacity, opacity, 0.0, transmittance);
}
`;
