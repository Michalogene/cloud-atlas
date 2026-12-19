/**
 * Game-Ready Continuous Spherical-Shell Volumetric Cloud Shader (GLSL3 / WebGL2)
 *
 * Performance & Quality Architecture (Horizon Zero Dawn / RDR2 / MSFS + Cloud Atlas Single parity):
 *  - 2x2 Interleaved Sub-Pixel Temporal Reconstruction with Wind-Compensated Reprojection & 3x3 AABB Clamp
 *  - Exact Continuous Quadratic Step Mapping t(s) = segStart + d0*s + q*s^2 with s = stepIdx + rayJitter:
 *      mathematically eliminates all horizon strata / parallel contour bands at every distance & grazing angle
 *  - Domain-Warped Dual-Octave Rotated Weather & Rotated 3D Shape Coordinates (zero horizon tiling, zero stretching)
 *  - Crisp Convective Density Curve (opaque masses, zero soft semi-transparent smoke veils)
 *  - Single-Mode-Grade 3D Cauliflower Relief & Lighting (directional Worley lobe sun-derivative, luminous cool
 *    slate-blue crevices & LCL bases, non-blown ivory crests, 4-octave multiple scattering, silver lining)
 *  - Full 0% -> 100% Meteorological Coverage Spectrum (including true continuous 100% volumetric overcast)
 */

export const SKYSCAPE_CLOUD_VERTEX_SHADER = /* glsl */ `
out vec2 vNdc;
out vec2 vUv;

void main() {
  vNdc = position.xy;
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.9999, 1.0);
}
`;

export const SKYSCAPE_CLOUD_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec2 vNdc;
in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

uniform sampler3D uShapeTex;
uniform sampler3D uDetailTex;
uniform sampler2D uWeatherTex;

uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform vec2 uFullRes;          // Full-resolution history target dimensions
uniform vec2 uSubPixelOffset;   // Bayer 2x2 sub-pixel offset in {0, 1} x {0, 1}

uniform float uCoverage;        // 0..1 continuous cloud cover (0 = clear, 1 = 100% solid overcast)
uniform float uBreaks;          // 0..1 volumetric 3D holes / openings punched through dense layers
uniform float uCloudType;       // 0..1 stratus -> stratocumulus -> tall cumulus
uniform float uLayerBase;       // km (default ~1.6)
uniform float uLayerThickness;  // km (default ~2.7)
uniform float uStorminess;      // 0..1
uniform float uDensity;         // optical density multiplier
uniform float uDetail;          // detail erosion strength 0..1
uniform vec2 uWindOffset;       // km advected horizontal drift
uniform vec2 uSeedWeatherOffset;// km deterministic per-seed weather shift
uniform vec3 uSeedShapeOffset;  // 3D deterministic per-seed cloud volume offset
uniform float uSeedWeatherScale;// per-seed mesoscale cloud size multiplier
uniform vec2 uSeedRot;          // (cos, sin) per-seed cloud street orientation
uniform float uEquirectangular; // > 0.5 renders 360x180 linear HDR equirectangular map directly
uniform float uHdrSampleOffset; // jitter phase for multi-sample HDRI accumulation
uniform float uTime;
uniform int uFrameIndex;
uniform int uMaxSteps;
uniform int uLightSteps;
uniform float uHdrEncodeScale;
uniform float uDepthRange;      // km max depth encoding for temporal reprojection

uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uSunIntensity;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uGroundColor;
uniform vec3 uAmbientTop;
uniform vec3 uAmbientBottom;
uniform float uTurbidity;
uniform float uOvercast;
uniform float uLightningIntensity;
uniform vec3 uLightningDir;

const float EARTH_R = 6371.0;
const float MAX_MARCH_DIST = 205.0;

// Incommensurate wavelengths + non-aligned orthonormal rotations eliminate all distant horizon tiling
const float WEATHER_SCALE_A = 1.0 / 37.0;
const float WEATHER_SCALE_B = 1.0 / 89.0;
const mat2 WEATHER_ROT_A = mat2(0.9238795, -0.3826834, 0.3826834, 0.9238795); // 22.5 deg
const mat2 WEATHER_ROT_B = mat2(0.80, -0.60, 0.60, 0.80);                     // 36.87 deg

// Interleaved Gradient Noise (Jorge Jimenez) — blue-noise spatial spectrum for silky TAA
float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float remap(float v, float lo1, float hi1, float lo2, float hi2) {
  float t = clamp((v - lo1) / max(hi1 - lo1, 1e-5), 0.0, 1.0);
  return lo2 + t * (hi2 - lo2);
}

// Numerically stable ray-sphere intersection centered directly beneath camera XZ at (cam.x, -EARTH_R, cam.z)
vec2 intersectAtmoShell(float camY, vec3 rd, float shellAlt) {
  float b = (EARTH_R + camY) * rd.y;
  float c = (camY - shellAlt) * (2.0 * EARTH_R + camY + shellAlt);
  float disc = b * b - c;
  if (disc < 0.0) return vec2(-1.0);
  float s = sqrt(disc);
  return vec2(-b - s, -b + s);
}

// Numerically stable altitude above curved Earth for any point p relative to camera XZ
float computePointAltitude(vec3 p, vec3 camPos) {
  vec2 hVec = p.xz - camPos.xz;
  float horiz2 = dot(hVec, hVec);
  float a = EARTH_R + p.y;
  return (2.0 * EARTH_R * p.y + p.y * p.y + horiz2) / (sqrt(a * a + horiz2) + EARTH_R);
}

// Full-spectrum meteorological coverage mapping:
//  0%      -> clear sky
//  20-55%  -> isolated cumulus -> partial banks
//  70-90%  -> overcast deck pierced with navigable 3D holes
//  95-100% -> 100% solid volumetric overcast ceiling (weather floor raised cleanly to 1.0)
vec4 combineWeather(vec4 wA, vec4 wB) {
  float covField = clamp(wA.r * 0.68 + wB.r * 0.32, 0.0, 1.0);
  float holeField = clamp(min(wA.g, mix(1.0, wB.g * 1.15, 0.52)), 0.0, 1.0);
  float heightField = clamp(wA.b * 0.65 + wB.b * 0.35, 0.0, 1.0);
  float localType = clamp(mix(uCloudType, wA.a, 0.24), 0.0, 1.0);

  float c = clamp(uCoverage, 0.0, 1.0);
  float covShaped = pow(c, 0.86);
  float covLow = mix(0.96, 0.06, covShaped);
  float covHigh = min(1.0, covLow + mix(0.20, 0.36, c));
  float baseCov = smoothstep(covLow, covHigh, covField);

  // Merge isolated banks into a broad overcast deck across 55%..90%
  float deckMerge = smoothstep(0.55, 0.90, c) * (0.42 + 0.58 * smoothstep(0.06, 0.68, covField));
  float deckCov = max(baseCov, deckMerge);

  // Raise weather map floor smoothly to 100% between 90% and 98% for true zero-gap overcast
  float overcastLock = smoothstep(0.90, 0.98, c);
  deckCov = mix(deckCov, 1.0, overcastLock);

  return vec4(deckCov, holeField, heightField, localType);
}

// Anti-tiled 2-octave gently domain-warped weather lookup with per-seed street rotation & scale
vec2 applySeedTransform(vec2 wp) {
  mat2 sRot = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  return sRot * (wp + uSeedWeatherOffset) * uSeedWeatherScale;
}

vec4 sampleWeatherMacro(vec2 xz, out vec4 outWB) {
  vec2 wp = applySeedTransform(xz + uWindOffset);
  outWB = texture(uWeatherTex, (WEATHER_ROT_B * (wp + vec2(17.3, -9.4))) * WEATHER_SCALE_B);
  vec2 domainWarp = (outWB.ba - 0.5) * 5.2;
  vec4 wA = texture(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A);
  return combineWeather(wA, outWB);
}

// Fast 1-tap weather lookup for sun shadow steps (reuses cached 89 km synoptic wB + exact same domain warp)
vec4 sampleWeatherFast(vec2 xz, vec4 cachedWB) {
  vec2 wp = applySeedTransform(xz + uWindOffset);
  vec2 domainWarp = (cachedWB.ba - 0.5) * 5.2;
  vec4 wA = texture(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A);
  return combineWeather(wA, cachedWB);
}

// Vertical density gradient sculpted by cloud type (crisp flat LCL condensation base + towering cumulus domes)
float heightGradient(float h, float maxH, float cloudType) {
  float hRel = h / max(maxH, 0.22);
  if (hRel <= 0.0 || hRel >= 1.0) return 0.0;
  // Crisp flat condensation shelf at LCL base for cumulus (hRel 0..0.045) vs softer stratus base
  float botGrad = smoothstep(0.0, mix(0.11, 0.042, cloudType), hRel);
  float topStart = mix(0.76, 0.44, cloudType);
  float topGrad = smoothstep(1.0, topStart, hRel);
  return botGrad * topGrad;
}

// Full 3D Volumetric Cloud Density at world position p (km)
// Also returns outDetFbm and outDetCoord for Single-mode directional cauliflower lobe micro-shading!
float sampleCloudDensityFromWeather(
  vec3 p,
  float hNorm,
  vec4 wm,
  vec4 cachedWB,
  float overcastLock,
  float holeActivity,
  float holeRadius,
  float detailLod,
  out vec4 infoOut,
  out float outDetFbm,
  out vec3 outDetCoord
) {
  outDetFbm = 0.5;
  outDetCoord = vec3(0.0);

  float deckCov = wm.x;
  float rawHole = wm.y;
  float heightField = wm.z;
  float localType = wm.w;

  // Quick height ceiling reject before 3D fetch
  float maxPossibleH = mix(0.64, 1.00, localType) + 0.28;
  if (deckCov <= 0.004 || hNorm >= maxPossibleH) {
    infoOut = vec4(0.0, 1.0, 0.5, localType);
    return 0.0;
  }
  if (holeRadius > 0.015 && rawHole < holeRadius - 0.27) {
    infoOut = vec4(0.0, 0.0, 0.5, localType);
    return 0.0;
  }

  vec3 windShear = vec3(0.28, 0.0, 0.16) * (hNorm * hNorm);
  vec3 animDrift = vec3(uWindOffset.x, -uTime * 0.012, uWindOffset.y);
  // Gentle synoptic warp (<0.8 km) breaks 3D repetition without ever stretching cauliflower billows!
  vec3 macroWarp = vec3(
    (cachedWB.r - 0.5) * 0.72,
    (cachedWB.b - 0.5) * 0.18,
    (cachedWB.a - 0.5) * 0.72
  );
  vec3 pShifted = p + animDrift + windShear + macroWarp + uSeedShapeOffset;
  vec2 rotXZ = WEATHER_ROT_A * pShifted.xz;
  vec3 shapeCoord = vec3(rotXZ.x, pShifted.y * 0.96, rotXZ.y) * 0.235;

  vec4 shape = texture(uShapeTex, shapeCoord);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  // 3D turbulent perturbation of volumetric hole walls (sealed cleanly as overcastLock -> 1.0)
  float hole3DWarp = (shape.r - 0.5) * 0.17 + (lowFbm - 0.5) * 0.11 + (hNorm - 0.42) * 0.05;
  float holeEdge = rawHole + hole3DWarp;
  float holeMask = (holeRadius > 0.005)
    ? smoothstep(holeRadius - 0.04, holeRadius + 0.10, holeEdge)
    : 1.0;

  if (holeMask <= 0.004) {
    infoOut = vec4(0.0, 0.0, 0.5, localType);
    return 0.0;
  }

  float rimBoost =
    smoothstep(holeRadius - 0.02, holeRadius + 0.09, holeEdge) *
    (1.0 - smoothstep(holeRadius + 0.09, holeRadius + 0.28, holeEdge)) *
    uBreaks * holeActivity;

  float effCov = clamp(deckCov * holeMask, 0.0, 1.0);

  // Undulating dome/tower tops even at 100% overcast so ceiling thickness & shadows vary dramatically
  float minH = mix(mix(0.30, 0.42, localType), 0.44, overcastLock);
  float maxH = mix(0.68, 1.00, localType);
  float hScale = clamp(mix(minH, maxH, heightField) + rimBoost * 0.16 + (shape.r - 0.5) * 0.12, 0.26, 1.0);
  infoOut = vec4(effCov, holeMask, hScale, localType);

  if (hNorm >= hScale) return 0.0;
  float hGrad = heightGradient(hNorm, hScale, localType);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hNorm / max(hScale, 0.24), 0.0, 1.0);

  // Continuous overcast core ceiling band (hRel 0.06..0.58) ensures ZERO blue-sky pinholes at 95-100%
  // while leaving underside (hRel < 0.24) and top domes (hRel > 0.45) richly sculpted in 3D!
  float coreCeilingBand = smoothstep(0.04, 0.24, hRel) * smoothstep(0.92, 0.46, hRel);
  float overcastBaseFloor = (0.48 + 0.34 * lowFbm + 0.18 * heightField) * coreCeilingBand;

  float shapeErode = (1.0 - lowFbm) * mix(0.42, 0.54, localType) * (1.0 - overcastLock * 0.72 * coreCeilingBand);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;

  float covCut = mix(0.66, 0.05, effCov);
  float shapeDensity = remap(baseCloud, covCut * (1.0 - effCov * 0.78), 1.0, 0.0, 1.0);
  shapeDensity = clamp(shapeDensity * mix(0.90, 1.12, effCov), 0.0, 1.0);
  if (shapeDensity <= 0.006) return 0.0;

  // High-frequency 3D Worley cauliflower erosion (crisp cumulus edges, ZERO soft smoke veil!)
  if (detailLod > 0.02 && uDetail > 0.01) {
    vec3 swirlWarp = (shape.gba - 0.5) * 0.22;
    vec3 detailPos = p + animDrift * 1.04 + windShear * 1.1 + swirlWarp + uSeedShapeOffset * 0.5;
    vec2 detRotXZ = WEATHER_ROT_B * detailPos.xz;
    vec3 detailCoord = vec3(detRotXZ.x, detailPos.y, detRotXZ.y) * 1.14;
    outDetCoord = detailCoord;

    vec4 det = texture(uDetailTex, detailCoord);
    float detFbm = det.r * 0.54 + det.g * 0.30 + det.b * 0.16;
    outDetFbm = detFbm;

    // Crisp cauliflower billows on flanks/crowns while keeping LCL underside flat & sculpted
    float flatBaseProtect = smoothstep(0.02, 0.18, hRel);
    float detCarve = mix(1.0 - detFbm * 0.78, 1.0 - detFbm, flatBaseProtect);
    float shellMask = smoothstep(0.95, 0.05, shapeDensity) * (1.0 - overcastLock * 0.65 * coreCeilingBand);
    float erodeAmt = detCarve * 0.68 * uDetail * detailLod * shellMask;
    float carved = remap(shapeDensity, erodeAmt, 1.0, 0.0, 1.0);

    // Close-range micro-cauliflower octave (< 16 km) for crisp cumulus crowns up close
    if (detailLod > 0.50 && shellMask > 0.05) {
      float microW = smoothstep(0.50, 1.0, detailLod);
      vec3 microCoord = detailCoord * 2.65 + vec3(0.17, -0.09, 0.23);
      vec4 micro = texture(uDetailTex, microCoord);
      float microFbm = micro.r * 0.50 + micro.g * 0.32 + micro.b * 0.18;
      float microCarve = (microFbm - 0.46) * 0.46 * uDetail * shellMask * microW;
      carved = clamp(carved + microCarve, 0.0, 1.0);
      outDetFbm = mix(detFbm, detFbm * 0.60 + microFbm * 0.40, microW);
    }

    // Crisp, firm convective cumulus boundary (sharper edges, zero horizontal step-slicing!)
    shapeDensity = smoothstep(0.032, 0.23, carved) * mix(0.85, 1.0, carved);
  } else {
    shapeDensity = smoothstep(0.030, 0.25, shapeDensity) * mix(0.83, 1.0, shapeDensity);
  }

  float verticalMass = mix(0.92, 1.16, smoothstep(0.04, 0.58, hRel));
  return clamp(shapeDensity * verticalMass, 0.0, 1.0);
}

// Fast coarse density for sun light marching (reuses cached synoptic wB -> only 1x 2D + 1x 3D fetch!)
float sampleCloudShadowCached(
  vec3 p,
  float hNorm,
  vec4 cachedWB,
  float overcastLock,
  float holeRadius
) {
  if (hNorm <= 0.001 || hNorm >= 0.999) return 0.0;
  vec4 wm = sampleWeatherFast(p.xz, cachedWB);
  if (wm.x <= 0.004) return 0.0;

  if (holeRadius > 0.015 && wm.y < holeRadius - 0.27) return 0.0;

  float minH = mix(mix(0.30, 0.42, wm.w), 0.44, overcastLock);
  float maxH = mix(0.68, 1.00, wm.w);
  float hApprox = mix(minH, maxH, wm.z);
  if (hNorm >= hApprox + 0.28) return 0.0;

  vec3 windShear = vec3(0.28, 0.0, 0.16) * (hNorm * hNorm);
  vec3 animDrift = vec3(uWindOffset.x, -uTime * 0.012, uWindOffset.y);
  vec3 macroWarp = vec3(
    (cachedWB.r - 0.5) * 0.72,
    (cachedWB.b - 0.5) * 0.18,
    (cachedWB.a - 0.5) * 0.72
  );
  vec3 pShifted = p + animDrift + windShear + macroWarp + uSeedShapeOffset;
  vec2 rotXZ = WEATHER_ROT_A * pShifted.xz;
  vec4 shape = texture(uShapeTex, vec3(rotXZ.x, pShifted.y * 0.96, rotXZ.y) * 0.235);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  float hole3DWarp = (shape.r - 0.5) * 0.17 + (lowFbm - 0.5) * 0.11 + (hNorm - 0.42) * 0.05;
  float holeMask = (holeRadius > 0.005)
    ? smoothstep(holeRadius - 0.04, holeRadius + 0.10, wm.y + hole3DWarp)
    : 1.0;
  if (holeMask <= 0.004) return 0.0;

  float effCov = clamp(wm.x * holeMask, 0.0, 1.0);
  float hScale = clamp(hApprox + (shape.r - 0.5) * 0.12, 0.26, 1.0);
  if (hNorm >= hScale) return 0.0;

  float hGrad = heightGradient(hNorm, hScale, wm.w);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hNorm / max(hScale, 0.24), 0.0, 1.0);
  float coreCeilingBand = smoothstep(0.04, 0.24, hRel) * smoothstep(0.92, 0.46, hRel);
  float overcastBaseFloor = (0.48 + 0.34 * lowFbm + 0.18 * wm.z) * coreCeilingBand;

  float shapeErode = (1.0 - lowFbm) * mix(0.42, 0.54, wm.w) * (1.0 - overcastLock * 0.72 * coreCeilingBand);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;
  float covCut = mix(0.66, 0.05, effCov);
  float d = remap(baseCloud, covCut * (1.0 - effCov * 0.78), 1.0, 0.0, 1.0) * mix(0.90, 1.12, effCov);
  d = smoothstep(0.03, 0.28, d) * mix(0.80, 1.0, d);
  return clamp(d, 0.0, 1.0);
}

float hgPhase(float cosTheta, float g) {
  float g2 = g * g;
  float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-3);
  return (1.0 - g2) / (denom * sqrt(denom));
}

float dualLobePhase(float cosTheta, float eccScale) {
  float fwd = min(hgPhase(cosTheta, 0.78 * eccScale), 9.5);
  float back = hgPhase(cosTheta, -0.25 * eccScale);
  return mix(back, fwd, 0.45);
}

// Exact horizon-matched atmospheric sky color (with optional crisp sun disc for 360 HDRI output)
vec3 computeAerialSkyHDR(vec3 rd, float camAlt, bool includeSunAndGround) {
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
  float horizonRef = -sqrt(max(0.0, 2.0 * EARTH_R * camAlt + camAlt * camAlt)) / (EARTH_R + camAlt);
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

  float mieWide = pow(max(cosSun, 0.0), mix(6.8, 4.0, uTurbidity * 0.45)) * 0.25 * uTurbidity;
  sky += sunTint * mieWide * sunVis;

  if (includeSunAndGround) {
    float mieCore = pow(max(cosSun, 0.0), 72.0) * 0.95;
    float sunDisc = smoothstep(0.99945, 0.99988, cosSun) * 28.0; // True HDR sun radiance for game-engine IBL shadows!
    float aboveHorizon = smoothstep(horizonRef - 0.012, horizonRef + 0.022, rd.y);
    sky += sunTint * (mieCore + sunDisc) * aboveHorizon * sunVis;

    if (rd.y < horizonRef + 0.025) {
      float belowDepth = max(horizonRef - rd.y, 0.0);
      float downT = clamp(belowDepth * 3.6, 0.0, 1.0);
      vec3 hazeHorizon = mix(horizon * 0.90, uSkyZenith * 0.30 + horizon * 0.52, 0.45);
      vec3 deepEarth = mix(
        vec3(0.055, 0.085, 0.125),
        vec3(0.095, 0.068, 0.082),
        sunsetFactor * 0.65
      ) * (1.0 - twilightFactor * 0.78) * mix(1.0, 0.76, uOvercast);
      vec3 lower = mix(hazeHorizon, deepEarth, smoothstep(0.0, 0.85, pow(downT, 0.58)));
      lower += sunTint * pow(max(cosSun, 0.0), 6.0) * exp(-belowDepth * 9.0) * 0.20 * sunVis;
      sky = mix(sky, lower, smoothstep(horizonRef + 0.022, horizonRef - 0.011, rd.y));
    }
  }

  return max(sky, vec3(0.0));
}

void main() {
  bool isEquirect = uEquirectangular > 0.5;
  vec2 fullPixel = isEquirect
    ? (gl_FragCoord.xy)
    : (floor(gl_FragCoord.xy) * 2.0 + uSubPixelOffset + 0.5);

  vec3 rd;
  if (isEquirect) {
    float phi = (vUv.x - 0.5) * 6.28318530718;
    float theta = (vUv.y - 0.5) * 3.14159265359;
    float cosT = cos(theta);
    rd = normalize(vec3(sin(phi) * cosT, sin(theta), -cos(phi) * cosT));
  } else {
    vec2 exactNdc = (fullPixel / max(uFullRes, vec2(1.0))) * 2.0 - 1.0;
    vec4 viewPos = uInvProjection * vec4(exactNdc, 1.0, 1.0);
    vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
    rd = normalize((uCameraWorld * vec4(viewDir, 0.0)).xyz);
  }

  float camY = max(cameraPosition.y, 0.02);

  if (uCoverage <= 0.008) {
    if (isEquirect) {
      outColor = vec4(computeAerialSkyHDR(rd, camY, true), 1.0);
      outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
      outColor = vec4(0.0, 0.0, 0.0, 1.0);
      outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    }
    return;
  }

  float baseAlt = uLayerBase;
  float topAlt = uLayerBase + uLayerThickness;

  vec2 hitEarth = intersectAtmoShell(camY, rd, -0.04);
  vec2 hitIn = intersectAtmoShell(camY, rd, baseAlt);
  vec2 hitOut = intersectAtmoShell(camY, rd, topAlt);

  float seg0Start = -1.0;
  float seg0End = -1.0;
  float seg1Start = -1.0;
  float seg1End = -1.0;

  if (camY < baseAlt) {
    if (hitEarth.x > 0.0 && (hitIn.y < 0.0 || hitEarth.x < hitIn.y)) {
      if (isEquirect) {
        outColor = vec4(computeAerialSkyHDR(rd, camY, true), 1.0);
        outDepth = vec4(0.0, 0.0, 0.0, 1.0);
      } else {
        outColor = vec4(0.0, 0.0, 0.0, 1.0);
        outDepth = vec4(0.0, 0.0, 0.0, 1.0);
      }
      return;
    }
    seg0Start = max(hitIn.y, 0.0);
    seg0End = max(hitOut.y, 0.0);
  } else if (camY <= topAlt) {
    seg0Start = 0.0;
    if (hitIn.x > 0.0) {
      seg0End = min(hitIn.x, hitOut.y);
      if (hitEarth.x < 0.0 && hitIn.y > hitIn.x && hitIn.y < MAX_MARCH_DIST) {
        seg1Start = hitIn.y;
        seg1End = hitOut.y;
      }
    } else {
      seg0End = hitOut.y;
    }
  } else {
    if (hitOut.x < 0.0) {
      if (isEquirect) {
        outColor = vec4(computeAerialSkyHDR(rd, camY, true), 1.0);
        outDepth = vec4(0.0, 0.0, 0.0, 1.0);
      } else {
        outColor = vec4(0.0, 0.0, 0.0, 1.0);
        outDepth = vec4(0.0, 0.0, 0.0, 1.0);
      }
      return;
    }
    seg0Start = max(hitOut.x, 0.0);
    seg0End = (hitIn.x > 0.0) ? hitIn.x : hitOut.y;
  }

  seg0End = min(seg0End, MAX_MARCH_DIST);
  if (seg0End <= seg0Start + 0.01 || seg0Start >= MAX_MARCH_DIST) {
    if (isEquirect) {
      outColor = vec4(computeAerialSkyHDR(rd, camY, true), 1.0);
      outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
      outColor = vec4(0.0, 0.0, 0.0, 1.0);
      outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    }
    return;
  }
  if (seg1Start > 0.0) {
    seg1End = min(seg1End, MAX_MARCH_DIST);
    if (seg1End <= seg1Start + 0.05) seg1Start = -1.0;
  }

  float overcastLock = smoothstep(0.90, 0.98, uCoverage);
  // Holes open naturally across 55-90% broken/overcast-with-holes, and seal completely by 96-100%
  float holeSeal = 1.0 - smoothstep(0.89, 0.96, uCoverage);
  float holeActivity = smoothstep(0.22, 0.60, uCoverage) * holeSeal;
  float holeRadius = uBreaks * mix(0.12, 0.62, holeActivity) * holeSeal;

  float cosTheta = dot(rd, uSunDir);
  float sunElevFactor = clamp(1.0 - smoothstep(-0.04, 0.26, uSunDir.y), 0.0, 1.0) * (1.0 - uOvercast * 0.72);
  float sunDaylight = smoothstep(-0.08, 0.05, uSunDir.y);
  vec3 effSunColor = mix(uSunColor, vec3(1.0, 0.43, 0.13), sunElevFactor * 0.74);
  vec3 sunRadiance = effSunColor * uSunIntensity * sunDaylight * (1.0 - uOvercast * 0.36);

  // Single-mode calibrated dual-lobe HG + 4-octave multiple scattering + crisp silver/gold edge piercing
  float p0 = dualLobePhase(cosTheta, 1.00);
  float p1 = dualLobePhase(cosTheta, 0.50);
  float p2 = mix(1.0, dualLobePhase(cosTheta, 0.25), 0.62);
  float p3 = mix(1.0, dualLobePhase(cosTheta, 0.12), 0.35);
  float silverLobe =
    min(hgPhase(cosTheta, 0.895), 28.0) * smoothstep(0.10, 0.90, cosTheta) +
    min(hgPhase(cosTheta, 0.94), 40.0) * smoothstep(0.72, 0.995, cosTheta) * 0.55;
  float powderWeight = smoothstep(0.45, -0.35, cosTheta);

  // Balanced extinction & self-shadowing (solid opaque clouds + deep internal convective shadows!)
  vec3 spectralExt = mix(vec3(1.14, 1.00, 0.85), vec3(1.04, 1.00, 0.96), uOvercast);
  float sigmaT = uDensity * mix(1.62, 2.15, uStorminess);
  float lightSigma = uDensity * mix(1.58, 2.18, uStorminess);

  vec3 sunStepDir = normalize(vec3(uSunDir.x, max(uSunDir.y, 0.065), uSunDir.z));
  vec2 detSunRotXZ = WEATHER_ROT_B * sunStepDir.xz;
  vec3 detSunStep = vec3(detSunRotXZ.x, sunStepDir.y, detSunRotXZ.y) * 0.088;
  float lAlign = uLightningIntensity > 0.005 ? pow(max(dot(rd, uLightningDir), 0.0), 5.0) : 0.0;

  // Uncorrelated quarter-res + sub-pixel blue-noise jitter (eliminates horizontal slicing on Fast/mobile!)
  float temporalCycle = float(uFrameIndex >> 2);
  vec2 qCoord = floor(gl_FragCoord.xy);
  float baseNoise = ign(qCoord + uSubPixelOffset * 11.37);
  float rayJitter = isEquirect
    ? fract(ign(fullPixel) + uHdrSampleOffset)
    : fract(baseNoise + fract(temporalCycle * 0.61803398875));

  float invLayerThickness = 1.0 / max(uLayerThickness, 0.1);
  float maxShadowOD = 6.2 / max(lightSigma, 0.1);

  float grazing = 1.0 - smoothstep(0.0, 0.32, abs(rd.y));

  vec3 scatteredLight = vec3(0.0);
  float transmittance = 1.0;
  float depthNum = 0.0;
  float depthDen = 0.0;

  bool inCloud = false;
  int emptyStreak = 0;

  // Geometric 5-step sun shadow march spans 0.12 -> 5.6 km for rich cumulus self-shadowing
  float lightStepLens[5] = float[5](0.12, 0.32, 0.82, 1.75, 2.60);

  for (int seg = 0; seg < 2; seg++) {
    float segStart = (seg == 0) ? seg0Start : seg1Start;
    float tLim = (seg == 0) ? seg0End : seg1End;
    if (segStart < 0.0 || transmittance < 0.015) break;

    // Exact continuous quadratic step mapping t(s) = segStart + d0*s + q*s^2 with s = stepIdx + rayJitter!
    // Guarantees 100% gapless continuous jitter coverage at EVERY distance -> ZERO parallel horizon lines!
    float segLen = tLim - segStart;
    float nSteps = (seg == 0)
      ? mix(float(uMaxSteps), float(uMaxSteps) * 1.48, grazing)
      : 22.0;
    float avgStep = segLen / max(nSteps, 8.0);
    float d0 = clamp(avgStep * mix(0.68, 0.22, grazing), 0.036, mix(0.24, 0.15, grazing));
    if (camY >= baseAlt - 0.8 && camY <= topAlt + 1.4) {
      d0 = min(d0, 0.058);
    }
    if (d0 * nSteps > segLen) {
      d0 = segLen / max(nSteps, 8.0);
    }
    float q = max(0.0, (segLen - d0 * nSteps) / max(nSteps * nSteps, 1.0));

    float stepIdx = 0.0;
    float lastSkip = 1.0;
    int iterBudget = (seg == 0) ? min(124, int(nSteps) + 22) : 24;

    for (int i = 0; i < 124; i++) {
      if (i >= iterBudget || transmittance < 0.015) break;

      float s = stepIdx + rayJitter;
      float tSample = segStart + d0 * s + q * s * s;
      if (tSample >= tLim) break;

      // Exact derivative dt/ds for unbiased optical integration along quadratic ray schedule
      float stepDist = max(0.02, d0 + 2.0 * q * s);

      vec3 p = cameraPosition + rd * tSample;
      float alt = computePointAltitude(p, cameraPosition);
      float hNorm = (alt - baseAlt) * invLayerThickness;

      // Weather-first evaluation (cheap 2D taps) — rejects clear air & deep holes with ZERO 3D fetches!
      vec4 cachedWB;
      vec4 wm = sampleWeatherMacro(p.xz, cachedWB);
      float roughMaxH = mix(0.68, 1.00, wm.w) + 0.28;
      bool weatherEmpty =
        (wm.x <= 0.004) ||
        (hNorm <= 0.001) ||
        (hNorm >= roughMaxH) ||
        (holeRadius > 0.015 && wm.y < holeRadius - 0.27);

      if (!inCloud) {
        if (weatherEmpty) {
          // Exact integer step skip keeps rayJitter phase 100% uniform (zero comb artifacts!)
          float skip = (tSample < 16.0) ? 2.0 : 3.0;
          stepIdx += skip;
          lastSkip = skip;
          continue;
        }
        float coarseD = sampleCloudShadowCached(p, hNorm, cachedWB, overcastLock, holeRadius);
        if (coarseD > 0.004) {
          inCloud = true;
          emptyStreak = 0;
          // Backtrack in exact integer stepIdx space -> rayJitter stays 100% continuous!
          stepIdx = max(0.0, stepIdx - lastSkip);
          lastSkip = 1.0;
          continue;
        }
        // Inside cloud weather footprint: step cleanly by 1.0 so small isolated puffs never comb or alias
        stepIdx += 1.0;
        lastSkip = 1.0;
        continue;
      }

      if (weatherEmpty) {
        emptyStreak++;
        if (emptyStreak >= 2) inCloud = false;
        stepIdx += 1.0;
        lastSkip = 1.0;
        continue;
      }

      // High-freq Worley detail active across foreground & midground (skipped past 56 km where sub-pixel)
      float effDetailLod = 0.0;
      if (transmittance > 0.08 && tSample < 56.0) {
        float detailLod = 1.0 - smoothstep(12.0, 56.0, tSample);
        float closeDetail = smoothstep(14.0, 2.2, tSample);
        effDetailLod = max(detailLod * 0.85, closeDetail);
      }

      vec4 weatherInfo;
      float detFbm;
      vec3 detCoord;
      float density = sampleCloudDensityFromWeather(
        p,
        hNorm,
        wm,
        cachedWB,
        overcastLock,
        holeActivity,
        holeRadius,
        effDetailLod,
        weatherInfo,
        detFbm,
        detCoord
      );

      if (density <= 0.004) {
        emptyStreak++;
        if (emptyStreak >= 3) {
          inCloud = false;
        }
        stepIdx += 1.0;
        lastSkip = 1.0;
        continue;
      }
      emptyStreak = 0;

      // Lossless fast sun light march
      float lightOD = 0.0;
      float nearSunD = density;

      if (tSample > 105.0) {
        float lh0 = (alt + sunStepDir.y * 0.50 - baseAlt) * invLayerThickness;
        if (lh0 < 1.0) {
          nearSunD = sampleCloudShadowCached(p + sunStepDir * 0.50, lh0, cachedWB, overcastLock, holeRadius);
          lightOD = nearSunD * 1.15 + weatherInfo.x * max(0.0, weatherInfo.z - hNorm) * 1.35;
        }
      } else {
        float accSunT = 0.0;
        int lSteps = (tSample > 68.0 || density < 0.03 || transmittance < 0.12)
          ? min(uLightSteps, 2)
          : uLightSteps;

        for (int j = 0; j < 5; j++) {
          if (j >= lSteps || lightOD >= maxShadowOD) break;
          float segL = lightStepLens[j];
          accSunT += segL;
          float lh = (alt + sunStepDir.y * accSunT - baseAlt) * invLayerThickness;
          if (lh >= 1.0) break;
          float ld = sampleCloudShadowCached(p + sunStepDir * accSunT, lh, cachedWB, overcastLock, holeRadius);
          if (j == 0) nearSunD = ld;
          lightOD += ld * segL;
        }

        // Far tower shadow tap when not already saturated
        if (lightOD < maxShadowOD * 0.80 && tSample < 80.0 && transmittance > 0.14 && density > 0.04) {
          float farH = (alt + sunStepDir.y * 6.5 - baseAlt) * invLayerThickness;
          if (farH > 0.0 && farH < 1.0) {
            lightOD += sampleCloudShadowCached(p + sunStepDir * 6.5, farH, cachedWB, overcastLock, holeRadius) * 1.85;
          }
        }
      }

      // Single-mode directional Worley cauliflower lobe derivative (1 L2-cached tap on visible surfaces!)
      float lobeSunDiff = 0.0;
      if (effDetailLod > 0.10 && transmittance > 0.12 && uDetail > 0.02) {
        vec4 detSun = texture(uDetailTex, detCoord + detSunStep);
        float detSunFbm = detSun.r * 0.56 + detSun.g * 0.29 + detSun.b * 0.15;
        lobeSunDiff = (detFbm - detSunFbm) * effDetailLod * uDetail;
      }

      float tau = max(0.0, lightOD * lightSigma - lobeSunDiff * 0.95);

      // Crisp cauliflower ridge & crevice micro-shading (deep internal cumulus relief)
      float ridgeRelief = clamp((density - nearSunD) * 1.85 + lobeSunDiff * 4.45, -0.62, 0.62);
      float microMod = 1.0 + ridgeRelief * 0.82 * exp(-tau * 0.48);

      // Single-mode calibrated 4-octave multiple scattering (rich sunlit ivory crests, zero blown white!)
      vec3 ms0 = 1.000 * exp(-tau * 1.000 * spectralExt) * p0;
      vec3 ms1 = 0.440 * exp(-tau * 0.410 * spectralExt) * p1;
      vec3 ms2 = 0.195 * exp(-tau * 0.165 * spectralExt) * p2;
      vec3 ms3 = 0.085 * exp(-tau * 0.068 * spectralExt) * p3;

      // Beer-Powder depth on sunlit faces & sea-of-clouds topography
      float localTau = density * uLayerThickness * 0.62 * uDensity;
      float powder = 1.0 - 0.50 * exp(-localTau * 2.1 - tau * 0.78);
      float powderMod = mix(1.0, powder, powderWeight * smoothstep(0.06, 0.52, hNorm));

      // Luminous silver / golden lining when sun pierces thin cumulus borders & hole rims
      float holeRimProximity = (1.0 - smoothstep(0.04, 0.86, weatherInfo.y)) * (1.0 - overcastLock);
      float thinEdgeMask =
        exp(-tau * 1.42) *
        smoothstep(0.02, 0.24, density) *
        (1.0 - 0.62 * smoothstep(0.32, 0.84, density));
      vec3 rimTint = mix(vec3(1.0, 0.98, 0.93), vec3(1.0, 0.62, 0.22), sunElevFactor * 0.82);
      vec3 silverRim =
        rimTint *
        min(silverLobe, 22.0) *
        thinEdgeMask *
        (0.42 + 0.24 * holeRimProximity);

      vec3 directLight = sunRadiance * 0.32 * (ms0 * powderMod * microMod + ms1 + ms2 + ms3 + silverRim);

      // Luminous cool slate-blue crevices & credible dark flat LCL bases
      float hLocal = clamp(hNorm / max(weatherInfo.z, 0.24), 0.0, 1.0);
      float overheadMass = weatherInfo.x * max(0.0, 1.0 - hLocal) * mix(0.66, 1.12, density) * (0.64 + 0.48 * weatherInfo.z);
      float skyVis = exp(-overheadMass * uDensity * 0.96);

      // Thicker cumulus domes & storm towers produce crisp cool steel-blue bases
      float thickBelly = weatherInfo.x * mix(0.88, 1.48, uStorminess) * (0.60 + 0.56 * weatherInfo.z);
      float bellyDarken = exp(-thickBelly * (1.45 + uStorminess * 0.95) * pow(1.0 - hLocal, 1.32));
      float holeRimLift = mix(1.0, 1.15, holeRimProximity);

      // Worley crevice AO deepens pockets between cauliflower puffs into cool slate-blue
      float worleyAo = mix(0.58, 1.16, detFbm);
      float creviceAo = mix(0.36, 1.0, clamp(exp(-(density * 0.74 + nearSunD * 0.54)) * worleyAo, 0.0, 1.0));

      vec3 skyTint = mix(uAmbientTop * vec3(0.84, 0.96, 1.20), uAmbientTop * vec3(1.02, 1.05, 1.10), uOvercast);
      vec3 topAmb = skyTint * (0.24 + 0.76 * pow(hLocal, 0.85)) * (0.30 + 0.70 * skyVis) * (0.48 + 0.52 * bellyDarken);

      vec3 warmBounce = mix(
        uAmbientBottom * 1.05,
        uAmbientBottom * vec3(1.24, 1.08, 0.88),
        0.34 * sunDaylight * (1.0 - uOvercast)
      );
      vec3 botAmb = warmBounce * (0.38 + 0.62 * (1.0 - hLocal)) * (0.42 + 0.58 * bellyDarken);

      // Daytime overcast diffuse sky penetration through variable ceiling thickness (silver-slate billows, never black!)
      float overcastDiffuse =
        uOvercast *
        (1.0 - uStorminess * 0.58) *
        (0.45 + 0.55 * (1.0 - weatherInfo.z * 0.52)) *
        mix(0.76, 1.22, detFbm);
      vec3 ovGlow = mix(uAmbientTop, uSkyHorizon * 0.82, 0.42) * overcastDiffuse * 0.42;

      float undersideShadow = mix(0.56 + 0.44 * bellyDarken, 1.0, smoothstep(0.04, 0.48, hLocal) + holeRimProximity * 0.30);
      directLight *= clamp(undersideShadow, 0.46, 1.0);

      vec3 ambientLight =
        ((topAmb + botAmb) * (0.64 + 0.42 * uOvercast) + ovGlow) *
        creviceAo *
        holeRimLift *
        (0.20 + 0.80 * sunDaylight);

      vec3 lightningGlow = vec3(0.0);
      if (lAlign > 0.005) {
        lightningGlow =
          vec3(0.76, 0.88, 1.42) *
          (uLightningIntensity * 2.6 * lAlign * (0.28 + 0.72 * exp(-tau * 0.30)));
      }

      float stepExt = density * sigmaT * stepDist;
      float stepTrans = exp(-stepExt);
      float alphaStep = transmittance * (1.0 - stepTrans);

      scatteredLight += alphaStep * (directLight + ambientLight + lightningGlow);
      transmittance *= stepTrans;

      depthNum += alphaStep * tSample;
      depthDen += alphaStep;

      stepIdx += 1.0;
      lastSkip = 1.0;
    }
  }

  if (transmittance < 0.015) {
    transmittance = 0.0;
  }

  float opacity = 1.0 - transmittance;
  float tWeighted = depthDen > 1e-4 ? (depthNum / depthDen) : 0.0;

  // Seamless physical aerial perspective matched 1:1 to COMPOSITE computeSkyHDR(rd) + smooth far horizon dissolve
  if (tWeighted > 0.001 && opacity > 0.001) {
    vec3 aerialCol = computeAerialSkyHDR(rd, camY, false);

    float airDensity = exp(-camY * 0.14);
    float aerialRate = mix(0.0085, 0.0155, airDensity) * mix(1.0, 1.18, uOvercast);
    float aerialMix = (1.0 - exp(-tWeighted * aerialRate)) * 0.96;
    float farBlend = smoothstep(MAX_MARCH_DIST * 0.44, MAX_MARCH_DIST * 0.86, tWeighted);
    aerialMix = max(aerialMix, farBlend * 0.98);

    scatteredLight = mix(scatteredLight, aerialCol * opacity, aerialMix);

    // Smoothly dissolve far-edge opacity into the exact sky horizon to prevent distant grazing banding
    float farOpacityFade = 1.0 - smoothstep(MAX_MARCH_DIST * 0.54, MAX_MARCH_DIST * 0.93, tWeighted);
    float effOpacity = opacity * farOpacityFade;
    scatteredLight *= farOpacityFade;
    transmittance = 1.0 - effOpacity;
    opacity = effOpacity;
  }

  if (isEquirect) {
    vec3 bgSky = computeAerialSkyHDR(rd, camY, true);
    vec3 linearHdr = max(scatteredLight + transmittance * bgSky, vec3(0.0));
    outColor = vec4(linearHdr, 1.0);
    outDepth = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  outColor = vec4(max(scatteredLight * uHdrEncodeScale, vec3(0.0)), clamp(transmittance, 0.0, 1.0));
  outDepth = vec4((tWeighted / max(uDepthRange, 1.0)) * opacity, opacity, 0.0, clamp(transmittance, 0.0, 1.0));
}
`;

/**
 * Full-Resolution 2x2 Interleaved Temporal Reconstruction Resolve Pass (Skyscape)
 * Reconstructs silky-smooth 100% native resolution with zero edge pixelation or checkerboard aliasing:
 *  - Full 3x3 quarter-res neighborhood (eliminates diagonal edge clipping!)
 *  - Wind-compensated world-space reprojection (drifting clouds reproject to exact sub-pixel!)
 *  - Outlier-suppressed fresh sample integration + smooth edge-aware disocclusion fallback
 */
export const SKYSCAPE_RESOLVE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentCloud;   // Quarter-res raymarched cloud RT (qW x qH)
uniform sampler2D uCurrentDepth;   // Quarter-res weighted depth RT (qW x qH)
uniform sampler2D uHistoryCloud;   // Full-res accumulated cloud RT (fullW x fullH)
uniform vec2 uQuarterRes;
uniform vec2 uFullRes;
uniform vec2 uSubPixelCoord;       // Current frame's active Bayer 2x2 sub-pixel {0,1}x{0,1}
uniform vec2 uWindDelta;           // Per-frame wind advection delta (km) for exact cloud reprojection
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform mat4 uPrevViewProj;
uniform float uMotionFactor;
uniform float uHistoryReset;
uniform float uDepthRange;

void main() {
  ivec2 fullPix = ivec2(gl_FragCoord.xy);
  ivec2 qMax = max(ivec2(uQuarterRes) - ivec2(1), ivec2(0));
  ivec2 qPix = clamp(fullPix >> 1, ivec2(0), qMax);
  ivec2 subCoord = ivec2(floor(uSubPixelCoord + 0.5));
  ivec2 localSub = fullPix & 1;
  bool isFreshPixel = (localSub == subCoord);

  // Full 3x3 quarter-res neighborhood eliminates diagonal silhouette clipping & checkerboard steps
  vec4 curExact = texelFetch(uCurrentCloud, qPix, 0);
  vec4 m1 = vec4(0.0);
  vec4 m2 = vec4(0.0);
  vec4 nMin = vec4(1e9);
  vec4 nMax = vec4(-1e9);
  float minAlpha = 1.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      ivec2 coord = clamp(qPix + ivec2(dx, dy), ivec2(0), qMax);
      vec4 s = texelFetch(uCurrentCloud, coord, 0);
      m1 += s;
      m2 += s * s;
      nMin = min(nMin, s);
      nMax = max(nMax, s);
      minAlpha = min(minAlpha, s.a);
    }
  }

  // Instant pure clear-sky early-out (safe across full 3x3 including diagonals!)
  if (minAlpha > 0.999) {
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  m1 /= 9.0;
  m2 /= 9.0;
  vec4 sigma = sqrt(max(m2 - m1 * m1, vec4(0.0)));

  // Sub-pixel aligned UV into quarter-res RT so bilinear fallback has ZERO half-texel shift
  vec2 alignedQCoord = (vec2(fullPix) - uSubPixelCoord) * 0.5 + 0.5;
  vec2 alignedQUv = clamp(alignedQCoord / max(uQuarterRes, vec2(1.0)), vec2(0.0), vec2(1.0));
  vec4 curBilinear = texture(uCurrentCloud, alignedQUv);

  if (uHistoryReset > 0.5) {
    vec4 initRes = isFreshPixel ? mix(curExact, curBilinear, 0.25) : curBilinear;
    fragColor = vec4(max(initRes.rgb, vec3(0.0)), clamp(initRes.a, 0.0, 1.0));
    return;
  }

  // Pick max-opacity depth across full 3x3 neighborhood so cloud edges reproject at cloud depth
  vec4 bestD = vec4(0.0);
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      ivec2 coord = clamp(qPix + ivec2(dx, dy), ivec2(0), qMax);
      vec4 d = texelFetch(uCurrentDepth, coord, 0);
      if (d.g > bestD.g) bestD = d;
    }
  }
  float tDepth = bestD.g > 1e-4 ? (bestD.r / bestD.g) * max(uDepthRange, 1.0) : 0.0;

  // World-space + wind-compensated temporal reprojection to previous full-resolution frame
  vec2 prevUv = vUv;
  vec4 viewPos = uInvProjection * vec4(vNdc, 1.0, 1.0);
  vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
  vec3 rd = normalize((uCameraWorld * vec4(viewDir, 0.0)).xyz);
  float reprojDist = tDepth > 0.001 ? tDepth : 205.0;
  vec3 worldP = cameraPosition + rd * reprojDist;
  if (tDepth > 0.001) {
    worldP.xz += uWindDelta;
  }
  vec4 prevClip = uPrevViewProj * vec4(worldP, 1.0);
  if (prevClip.w > 1e-4) {
    prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
  } else {
    fragColor = vec4(max(curBilinear.rgb, vec3(0.0)), clamp(curBilinear.a, 0.0, 1.0));
    return;
  }

  if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
    fragColor = vec4(max(curBilinear.rgb, vec3(0.0)), clamp(curBilinear.a, 0.0, 1.0));
    return;
  }

  vec4 hist = texture(uHistoryCloud, prevUv);

  // Variance-guided AABB clamp: relaxed when still for full native sharpness, tight in motion to kill trails
  float gamma = mix(2.55, 1.10, uMotionFactor);
  vec4 expand = sigma * mix(0.45, 0.0, uMotionFactor);
  vec4 boxMin = min(nMin - expand, m1 - gamma * sigma);
  vec4 boxMax = max(nMax + expand, m1 + gamma * sigma);
  boxMin = mix(boxMin, max(nMin, m1 - gamma * sigma), smoothstep(0.08, 0.42, uMotionFactor));
  boxMax = mix(boxMax, min(nMax, m1 + gamma * sigma), smoothstep(0.08, 0.42, uMotionFactor));
  vec4 clampedHist = clamp(hist, boxMin, boxMax);

  vec4 res;
  if (isFreshPixel) {
    // Suppress isolated single-ray edge fireflies without softening real cauliflower structure
    vec4 curClean = mix(curExact, clamp(curExact, m1 - 1.60 * sigma, m1 + 1.60 * sigma), 0.30);
    float histWeight = mix(0.89, 0.30, uMotionFactor);
    if (tDepth <= 0.001 && curExact.a > 0.998 && clampedHist.a > 0.998) {
      histWeight = 0.0;
    }
    res = mix(curClean, clampedHist, histWeight);
  } else {
    // Reprojected full-res pixel: preserve crisp converged history when still, smoothly fill disocclusions
    float disocc = length(hist - clampedHist);
    float disoccFill = smoothstep(0.05, 0.28, disocc) * 0.62;
    float motionFill = smoothstep(0.12, 0.85, uMotionFactor) * 0.34;
    float fallbackMix = clamp(max(disoccFill, motionFill), 0.0, 0.68);
    res = mix(clampedHist, curBilinear, fallbackMix);
  }

  // Enforce clean premultiplied alpha consistency (zero clear-sky dust or edge halo pixels)
  res.a = clamp(res.a, 0.0, 1.0);
  res.rgb = max(res.rgb, vec3(0.0));
  if (res.a > 0.9985) {
    res = vec4(0.0, 0.0, 0.0, 1.0);
  }
  fragColor = res;
}
`;
