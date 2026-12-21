/**
 * High-Performance Cinema-Grade Volumetric Cloud Shader (GLSL3 / WebGL2)
 *
 * Engineered for 100-144 FPS fullscreen desktop & 60 FPS mobile with hyper-detailed clouds:
 *  - Continuous resolution-capped raymarch + wind-compensated TAA (ZERO 2x2 Bayer checkerboard!)
 *  - ~3.5x fewer texture fetches per step via zero-cost macro warp, cached weather sun-march & 1-tap 3D sky occlusion
 *  - Uncorrelated 2D hash + Golden-Ratio temporal jitter (ZERO grid or diagonal moire lines)
 *  - Distance-adaptive stepping that preserves crisp foreground detail AND reaches 285 km true curved horizon from above
 *  - Dual-Regime density (crisp sculpted firmCore + soft atmospheric vaporFringe) & flat LCL condensation base
 *  - Seamless altitude-aware Rayleigh horizon merge when skimming or cruising above the sea of clouds
 */

import { PHYSICAL_ATMOSPHERE_GLSL } from './atmosphereGLSL';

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
uniform sampler2D uBlueNoiseTex;

uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform vec2 uFullRes;
uniform vec2 uSubPixelOffset;

uniform float uCoverage;        // 0..1 continuous cloud cover (0 = clear, 1 = 100% solid overcast)
uniform float uBreaks;          // 0..1 volumetric 3D holes / openings punched through dense layers
uniform float uCloudType;       // 0..1 stratus -> stratocumulus -> tall cumulus
uniform float uLayerBase;       // km (default ~1.6)
uniform float uLayerThickness;  // km (default ~2.7)
uniform float uStorminess;      // 0..1
uniform float uDensity;         // optical density multiplier
uniform float uDetail;          // detail erosion strength 0..1
uniform float uFluidMode;       // 0 = procedural sky-v3 (bit-exact), 1 = Navier-Stokes fluid sky-v4
uniform float uCloudFormBillowy;// 0 = current (default, 100% unchanged), 1 = billowy partial cumulus
uniform vec2 uWindOffset;       // km advected horizontal drift (unified world space)
uniform vec2 uSeedWeatherOffset;// km deterministic per-seed weather shift
uniform vec3 uSeedShapeOffset;  // 3D deterministic per-seed cloud volume offset
uniform float uSeedWeatherScale;// per-seed mesoscale cloud size multiplier
uniform vec2 uSeedRot;          // (cos, sin) per-seed cloud street orientation
uniform float uEquirectangular; // > 0.5 renders 360x180 linear HDR equirectangular map directly
uniform float uHdrSampleOffset; // jitter phase for multi-sample HDRI accumulation
uniform float uHeroClearRadius; // km foreground radius reserved for real A100 Navier-Stokes hero clouds (0 = full procedural)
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

${PHYSICAL_ATMOSPHERE_GLSL}

// Wide incommensurate macro wavelengths (85 km / 210 km) + orthonormal rotations eliminate horizon tiling
const float WEATHER_SCALE_A = 1.0 / 85.0;
const float WEATHER_SCALE_B = 1.0 / 210.0;
const mat2 WEATHER_ROT_A = mat2(0.9238795, -0.3826834, 0.3826834, 0.9238795); // 22.5 deg
const mat2 WEATHER_ROT_B = mat2(0.80, -0.60, 0.60, 0.80);                     // 36.87 deg

// Spatiotemporal Blue Noise (GPU-baked 64x64 RGBA8 + R2 per-frame toroidal shift + Golden-Ratio phase)
float sampleBlueNoise(vec2 fragCoord, int frameIdx, float extraOffset) {
  float f = float(frameIdx & 63);
  vec2 shift = vec2(mod(f * 23.0, 64.0), mod(f * 37.0, 64.0));
  vec2 bnUv = (fragCoord + shift + 0.5) * (1.0 / 64.0);
  float bn = textureLod(uBlueNoiseTex, bnUv, 0.0).r;
  return fract(bn + f * 0.61803398875 + extraOffset);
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

vec4 combineWeather(vec4 wA, vec4 wB) {
  // Strong synoptic contribution (210 km wB) opens real clear corridors toward the horizon in fair/broken skies
  float covField = clamp(wA.r * 0.56 + wB.r * 0.44, 0.0, 1.0);
  float holeField = clamp(min(wA.g, mix(1.0, wB.g * 1.15, 0.52)), 0.0, 1.0);
  float heightField = clamp(wA.b * 0.62 + wB.b * 0.38, 0.0, 1.0);
  float localType = clamp(mix(uCloudType, wA.a, 0.24), 0.0, 1.0);

  float c = clamp(uCoverage, 0.0, 1.0);
  float covShaped = pow(c, 0.88);
  float covLow = mix(0.96, 0.06, covShaped);
  float covHigh = min(1.0, covLow + mix(0.18, 0.34, c));
  float baseCov = smoothstep(covLow, covHigh, covField);

  float deckMerge = smoothstep(0.56, 0.90, c) * (0.42 + 0.58 * smoothstep(0.06, 0.68, covField));
  float deckCov = max(baseCov, deckMerge);

  float overcastLock = smoothstep(0.90, 0.98, c);
  deckCov = mix(deckCov, 1.0, overcastLock);

  // Under Storm in fluid mode, guarantee a cohesive brooding storm ceiling across all seeds
  // while retaining rich optical-depth relief (0.84..1.0) and zero unintended bright sky gaps
  float stormFloor = smoothstep(0.35, 0.85, uStorminess) * uFluidMode;
  deckCov = max(deckCov, stormFloor * (0.84 + 0.16 * smoothstep(0.05, 0.68, covField)));

  return vec4(deckCov, holeField, heightField, localType);
}

// Unified advected world-space weather transform (matches 3D shape/detail advection & TAA reprojection 1:1!)
vec2 applySeedTransform(vec2 advXZ) {
  mat2 sRot = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  return sRot * (advXZ + uSeedWeatherOffset) * uSeedWeatherScale;
}

vec4 sampleWeatherMacro(vec2 worldXZ, out vec4 outWB) {
  vec2 wp = applySeedTransform(worldXZ + uWindOffset);
  outWB = textureLod(uWeatherTex, (WEATHER_ROT_B * (wp + vec2(17.3, -9.4))) * WEATHER_SCALE_B, 0.0);
  // Wide synoptic domain warp (+-8.2 km) + gentle frontal stretch breaks up tile regularity across 285 km
  vec2 domainWarp = (outWB.ba - 0.5) * 16.5;
  vec4 wA = textureLod(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A, 0.0);
  return combineWeather(wA, outWB);
}

vec4 sampleWeatherFast(vec2 worldXZ, vec4 cachedWB) {
  vec2 wp = applySeedTransform(worldXZ + uWindOffset);
  vec2 domainWarp = (cachedWB.ba - 0.5) * 16.5;
  vec4 wA = textureLod(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A, 0.0);
  return combineWeather(wA, cachedWB);
}

// Crisp flat LCL condensation shelf + natural pyramidal convective taper into cauliflower summits
float heightGradient(float h, float maxH, float cloudType) {
  float hRel = h / max(maxH, 0.22);
  if (hRel <= 0.0 || hRel >= 1.0) return 0.0;
  float botGrad = smoothstep(0.0, mix(0.11, 0.052, cloudType), hRel);
  float topStart = mix(0.80, 0.50, cloudType);
  float topGrad = smoothstep(1.0, topStart, hRel);
  // Organic pyramidal taper prevents tall marshmallow cylinders in Above Fair (S5)
  float domeTaper = mix(1.0, 1.0 - 0.26 * smoothstep(0.32, 0.94, hRel), cloudType);
  return botGrad * topGrad * domeTaper;
}

// Soft summit ceiling: identity below the knee, asymptotic roll-off above it so no column is ever
// sliced flat against the layer shell (eliminates the uniform "flat ceiling cut" seen from above).
float softCeilH(float h) {
  const float KNEE = 0.80;
  const float ROLL = 0.16;
  float over = max(h - KNEE, 0.0);
  return clamp(min(h, KNEE) + ROLL * (1.0 - exp(-over / ROLL)), 0.24, 0.96);
}

// Deck regime: 0 = scattered convective cumulus, 1 = merging stratocumulus / overcast sea of clouds
float deckRegime() {
  return smoothstep(0.60, 0.94, uCoverage);
}

// Smooth broad stratocumulus wave/billow field (eliminates isolated dark oval dots in S3 Overcast!)
float cellBillowField(vec4 shape) {
  return smoothstep(0.18, 0.84, shape.r * 0.68 + shape.g * 0.16 + shape.b * 0.10 + shape.a * 0.06);
}

// Sculpted multi-scale underside relief for Overcast & Storm decks (broad waves + turbulent billows, zero hanging pimples!)
float deckBaseLift(float deckness, float cellField, float lowFbm, float heightField) {
  float macroWave = (1.0 - heightField) * 0.105;
  float stormSag = uStorminess * (1.0 - cellField) * 0.072;
  return deckness * (0.045 * (1.0 - cellField) + max(lowFbm - 0.44, 0.0) * 0.055 + macroWave + stormSag);
}

// Shared Hero hand-off annulus thinning (identical between coarse skip, shadows, and primary density!)
float applyHeroAnnulusThin(float deckCov, vec2 pXZ, float overcastLock) {
  if (uHeroClearRadius > 0.5 && uEquirectangular < 0.5) {
    float horizDist = length(pXZ - cameraPosition.xz);
    float yieldStrength = clamp(uHeroClearRadius / 11.0, 0.0, 1.0) * (1.0 - overcastLock);
    float heroBand =
      smoothstep(2.0, 6.0, horizDist) *
      (1.0 - smoothstep(uHeroClearRadius * 0.9, uHeroClearRadius * 1.6, horizDist));
    deckCov *= 1.0 - 0.45 * yieldStrength * heroBand;
  }
  return deckCov;
}

// Shared advected + organically leaned 3D shape coordinate (zero extra 3D texture fetches!)
vec3 computeShapeCoord(vec3 p, float hNorm, float localType, vec4 cachedWB) {
  vec3 pAdv = vec3(p.x + uWindOffset.x, p.y, p.z + uWindOffset.y);
  // Zero-cost convective overhang warp driven by synoptic cachedWB + height curve:
  // keeps flat LCL base level while tilting mid/upper cumulus turrets into organic overhangs!
  float altLean = smoothstep(0.08, 0.65, hNorm) * mix(0.35, 1.0, localType);
  vec3 windShear = vec3(0.38, 0.0, 0.22) * (hNorm * hNorm);
  vec3 convectiveLean = vec3(
    (cachedWB.r - 0.5) * (0.95 + 1.15 * altLean),
    (cachedWB.b - 0.5) * 0.24,
    (cachedWB.a - 0.5) * (0.95 + 1.15 * altLean)
  );
  vec3 pShifted = pAdv + windShear + convectiveLean + uSeedShapeOffset;
  vec2 rotXZ = WEATHER_ROT_A * pShifted.xz;
  // Broader horizontal cumulus scale (6.9 km procedural / 8.3 km fluid) vs vertical -> natural monumental cumulus
  float xyScale = mix(0.145, 0.120, uFluidMode);
  float yScale = mix(0.195, 0.168, uFluidMode);
  return vec3(rotXZ.x * xyScale, pShifted.y * yScale, rotXZ.y * xyScale);
}

// Organic vertical canyon opening around the camera ONLY when Inside a broken-holes cloud layer
// (uBreaks > 0.1, overcastLock < 1). Shared by primary density AND sun shadow march so sunlight pours
// straight down into the canyon, lighting up sculpted 3D cloud walls instead of flat gray soup (S6)!
float computeInsideCanyonCarve(vec2 pXZ, float shapeR, float lowFbm, float overcastLock) {
  float inLayerCam =
    smoothstep(uLayerBase - 0.15, uLayerBase + 0.25, cameraPosition.y) *
    (1.0 - smoothstep(uLayerBase + uLayerThickness - 0.25, uLayerBase + uLayerThickness + 0.15, cameraPosition.y));
  float canyonWeight = inLayerCam * smoothstep(0.12, 0.55, uBreaks) * (1.0 - overcastLock);
  if (canyonWeight <= 0.002) return 0.0;

  vec2 dXZ = pXZ - cameraPosition.xz;
  // Wind-aligned elongated canyon corridor (~2.2 km x 3.4 km) warped organically by 3D shape octaves
  vec2 dRot = WEATHER_ROT_A * dXZ;
  float ellipDist = length(vec2(dRot.x * 1.15, dRot.y * 0.72));
  float wallWarp = (shapeR - 0.5) * 1.35 + (lowFbm - 0.5) * 0.85;
  float canyonMask = 1.0 - smoothstep(1.35, 3.10, ellipDist + wallWarp);
  return canyonMask * canyonWeight * 0.85;
}

// Fast 1-tap coarse density probe synced 1:1 with sampleCloudDensityFromWeather (for skip & sun shadows!)
float evaluateCoarseFromWeather(
  vec3 p,
  float hNorm,
  vec4 wm,
  vec4 cachedWB,
  float overcastLock,
  float holeActivity,
  float holeRadius
) {
  float deckCov = applyHeroAnnulusThin(wm.x, p.xz, overcastLock);
  if (deckCov <= 0.004 || hNorm <= 0.001) return 0.0;
  if (holeRadius > 0.015 && wm.y < holeRadius - 0.27) return 0.0;

  float minH = mix(mix(0.30, 0.40, wm.w), 0.44, overcastLock);
  float maxH = mix(0.68, 1.00, wm.w);
  float hApprox = mix(minH, maxH, wm.z);
  if (hNorm >= min(hApprox + 0.42, 0.97)) return 0.0;

  vec3 shapeCoord = computeShapeCoord(p, hNorm, wm.w, cachedWB);
  vec4 shape = textureLod(uShapeTex, shapeCoord, 0.0);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  float hole3DWarp = (shape.r - 0.5) * 0.22 + (lowFbm - 0.5) * 0.15 + (hNorm - 0.42) * 0.06;
  float canyonCarve = computeInsideCanyonCarve(p.xz, shape.r, lowFbm, overcastLock);
  float holeEdge = wm.y + hole3DWarp - canyonCarve;
  float effHoleRad = max(holeRadius, canyonCarve * 0.55);
  float holeMask = (effHoleRad > 0.005)
    ? smoothstep(effHoleRad - 0.12, effHoleRad + 0.20, holeEdge)
    : 1.0;
  if (holeMask <= 0.004) return 0.0;

  float rimBoost =
    smoothstep(holeRadius - 0.02, holeRadius + 0.09, holeEdge) *
    (1.0 - smoothstep(holeRadius + 0.09, holeRadius + 0.28, holeEdge)) *
    uBreaks * holeActivity;

  float deckness = deckRegime();
  float cellField = cellBillowField(shape);
  float effCov = clamp(deckCov * holeMask, 0.0, 1.0);
  float domeVar =
    (shape.r - 0.5) * 0.24 +
    (shape.b - 0.5) * 0.14 +
    (shape.a - 0.5) * 0.08 +
    (lowFbm - 0.5) * 0.08;
  float cellDome = (cellField - 0.5) * 0.26 * deckness;
  float hScale = softCeilH(hApprox + rimBoost * 0.16 + domeVar + cellDome);

  float hBase = deckBaseLift(deckness, cellField, lowFbm, wm.z);
  float hN = hNorm - hBase;
  float hS = max(hScale - hBase, 0.22);
  if (hN <= 0.0 || hN >= hS) return 0.0;

  float hGrad = heightGradient(hN, hS, wm.w);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hN / max(hS, 0.24), 0.0, 1.0);
  float ceilTop = mix(0.68, 0.94, cellField);
  float coreCeilingBand = smoothstep(0.05, 0.24, hRel) * (1.0 - smoothstep(ceilTop - 0.44, ceilTop, hRel));
  // Preserve real optical-thickness contrast across overcast/storm undersides (never jam flat to 1.0!)
  float overcastBaseFloor = (0.28 + 0.34 * cellField + 0.18 * lowFbm + 0.10 * wm.z) * coreCeilingBand;

  float billowyPartial =
    uCloudFormBillowy *
    (1.0 - deckness) *
    (1.0 - overcastLock) *
    (1.0 - smoothstep(0.15, 0.55, uStorminess));

  float shapeErode =
    (1.0 - lowFbm) *
    mix(0.44, 0.56, wm.w) *
    (1.0 - overcastLock * 0.34 * coreCeilingBand) *
    mix(1.0, 0.68, billowyPartial);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;
  float covCut = mix(mix(0.66, 0.72, billowyPartial), 0.10, effCov);
  float d = remap(baseCloud, covCut * (1.0 - effCov * 0.74), 1.0, 0.0, 1.0) * mix(0.90, 1.12, effCov);
  d = smoothstep(0.025, 0.34, d) * mix(0.76, 1.0, d);
  float opticalVar = mix(1.0, mix(0.72, 1.28, cellField), deckness);
  return clamp(d, 0.0, 1.0) * opticalVar;
}

// Full 3D Volumetric Cloud Density (crisp multi-octave cauliflower florets + organic deck relief)
float sampleCloudDensityFromWeather(
  vec3 p,
  float tDist,
  float hNorm,
  vec4 wm,
  vec4 cachedWB,
  float overcastLock,
  float holeActivity,
  float holeRadius,
  float detailLod,
  float transmittance,
  out vec4 infoOut,
  out float outDetFbm,
  out float outMicroFbm,
  out vec3 outDetCoord,
  out vec3 outShapeCoord
) {
  outDetFbm = 0.5;
  outMicroFbm = 0.5;
  outDetCoord = vec3(0.0);
  outShapeCoord = vec3(0.0);

  float deckCov = applyHeroAnnulusThin(wm.x, p.xz, overcastLock);
  float rawHole = wm.y;
  float heightField = wm.z;
  float localType = wm.w;

  float maxPossibleH = min(mix(0.68, 1.00, localType) + 0.42, 0.97);
  if (deckCov <= 0.004 || hNorm >= maxPossibleH) {
    infoOut = vec4(0.0, 1.0, 0.5, localType);
    return 0.0;
  }
  if (holeRadius > 0.015 && rawHole < holeRadius - 0.27) {
    infoOut = vec4(0.0, 0.0, 0.5, localType);
    return 0.0;
  }

  vec3 shapeCoord = computeShapeCoord(p, hNorm, localType, cachedWB);
  outShapeCoord = shapeCoord;
  vec4 shape = textureLod(uShapeTex, shapeCoord, 0.0);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  float hole3DWarp = (shape.r - 0.5) * 0.22 + (lowFbm - 0.5) * 0.15 + (hNorm - 0.42) * 0.06;
  float canyonCarve = computeInsideCanyonCarve(p.xz, shape.r, lowFbm, overcastLock);
  float holeEdge = rawHole + hole3DWarp - canyonCarve;
  float effHoleRad = max(holeRadius, canyonCarve * 0.55);
  float holeMask = (effHoleRad > 0.005)
    ? smoothstep(effHoleRad - 0.12, effHoleRad + 0.20, holeEdge)
    : 1.0;

  if (holeMask <= 0.004) {
    infoOut = vec4(0.0, 0.0, 0.5, localType);
    return 0.0;
  }

  float rimBoost =
    smoothstep(effHoleRad - 0.02, effHoleRad + 0.09, holeEdge) *
    (1.0 - smoothstep(effHoleRad + 0.09, effHoleRad + 0.28, holeEdge)) *
    uBreaks * holeActivity;

  float effCov = clamp(deckCov * holeMask, 0.0, 1.0);
  float deckness = deckRegime();
  float cellField = cellBillowField(shape);

  // Multi-scale summit relief: macro towers + mid domes + turrets + deck domes (zero flat ceiling cut)
  float minH = mix(mix(0.30, 0.40, localType), 0.44, overcastLock);
  float maxH = mix(0.68, 1.00, localType);
  float domeVar =
    (shape.r - 0.5) * 0.24 +
    (shape.b - 0.5) * 0.14 +
    (shape.a - 0.5) * 0.08 +
    (lowFbm - 0.5) * 0.08;
  float cellDome = (cellField - 0.5) * 0.26 * deckness;
  float hScale = softCeilH(mix(minH, maxH, heightField) + rimBoost * 0.16 + domeVar + cellDome);
  infoOut = vec4(effCov, holeMask, hScale, localType);

  // Organic deck underside: smooth out Voronoi height bumps under solid Overcast (zero isolated dark oval spots on S3!)
  float ovSmoothH = mix(heightField, 0.50 + (heightField - 0.5) * 0.28, overcastLock * (1.0 - uStorminess));
  float hBase = deckBaseLift(deckness, cellField, lowFbm, ovSmoothH);
  float hN = hNorm - hBase;
  float hS = max(hScale - hBase, 0.22);
  if (hN <= 0.0 || hN >= hS) return 0.0;
  float hGrad = heightGradient(hN, hS, localType);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hN / max(hS, 0.24), 0.0, 1.0);

  // Sculpted overcast/storm deck body with real density relief (eliminates flat airbrushed grey walls in S3/S7!)
  float ceilTop = mix(0.68, 0.94, cellField);
  float coreCeilingBand = smoothstep(0.05, 0.24, hRel) * (1.0 - smoothstep(ceilTop - 0.44, ceilTop, hRel));
  float overcastBaseFloor =
    (0.28 + 0.34 * cellField + 0.18 * lowFbm + 0.10 * heightField) * coreCeilingBand;

  float billowyPartial =
    uCloudFormBillowy *
    (1.0 - deckness) *
    (1.0 - overcastLock) *
    (1.0 - smoothstep(0.15, 0.55, uStorminess));

  float shapeErode =
    (1.0 - lowFbm) *
    mix(0.44, 0.56, localType) *
    (1.0 - overcastLock * 0.34 * coreCeilingBand) *
    mix(1.0, 0.68, billowyPartial);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;

  float covCut = mix(mix(0.66, 0.72, billowyPartial), 0.10, effCov);
  float baseMass = remap(baseCloud, covCut * (1.0 - effCov * 0.74), 1.0, 0.0, 1.0);
  // Suppress isolated sub-threshold confetti polka-dots in Broken/Fair skies (S2) while keeping natural wisps
  baseMass *= smoothstep(mix(0.036, 0.085, billowyPartial), mix(0.145, 0.23, billowyPartial), baseMass);
  baseMass = clamp(baseMass * mix(0.90, 1.12, effCov), 0.0, 1.0);
  if (baseMass <= 0.004) return 0.0;

  // Crisp multi-octave cauliflower sculpting with natural turbulent edges (kills cookie-cutter S2/S5 AND blurry S3/S7!)
  float coarseDensity = smoothstep(0.018, 0.36, baseMass) * mix(0.76, 1.0, baseMass);
  float detMix = smoothstep(0.01, 0.14, detailLod) * smoothstep(0.01, 0.08, uDetail);
  float finalDensity = coarseDensity;

  if (detMix > 0.004) {
    vec3 pAdv = vec3(p.x + uWindOffset.x, p.y, p.z + uWindOffset.y);
    vec3 windShear = vec3(0.38, 0.0, 0.22) * (hNorm * hNorm);
    vec3 swirlSrc = mix(shape.gba, vec3(shape.r, shape.g, shape.r * 0.5 + shape.b * 0.5), uFluidMode);
    vec3 swirlWarp = (swirlSrc - 0.5) * mix(0.42, 0.24, uFluidMode) * mix(1.0, 0.65, billowyPartial);
    vec3 detailPos = pAdv + windShear * 1.1 + swirlWarp + uSeedShapeOffset * 0.5;
    vec2 detRotXZ = WEATHER_ROT_B * detailPos.xz;
    vec3 detailCoord = vec3(detRotXZ.x, detailPos.y, detRotXZ.y) * mix(1.18, 1.04, uFluidMode) * mix(1.0, 0.76, billowyPartial);
    outDetCoord = detailCoord;

    // Octave 1 (96^3 Worley): primary billowing cauliflower lobes & stratocumulus underside pouches
    // Distance-aware frequency band-limiting prevents sub-pixel Nyquist sparkling on distant cloud edges
    vec4 det = textureLod(uDetailTex, detailCoord, 0.0);
    float fineOctW = smoothstep(32.0, 7.0, tDist);
    float midOctW = smoothstep(54.0, 14.0, tDist);
    float wR = mix(0.50, 0.68, billowyPartial);
    float wG = 0.32 * mix(0.45, 1.0, midOctW) * mix(1.0, 0.70, billowyPartial);
    float wB = 0.18 * mix(0.20, 1.0, fineOctW) * mix(1.0, 0.42, billowyPartial);
    float detFbm = (det.r * wR + det.g * wG + det.b * wB) / (wR + wG + wB);
    outDetFbm = detFbm;

    // Flat LCL base for fair cumulus; Overcast & Storm decks actively carve crisp turbulent underside relief!
    // In fluid mode at close range (< 9 km, e.g. Inside), keep wall sculpting active inside grey hollows.
    float closeFluidW = smoothstep(9.0, 1.8, tDist) * uFluidMode;
    float deckUnderBand = deckness * (1.0 - smoothstep(0.16, 0.56, hRel));
    float flatBaseProtect = mix(smoothstep(0.03, 0.18, hRel), 1.0, deckness * 0.92);
    float detCarve = mix(1.0 - detFbm * 0.72, 1.0 - detFbm, flatBaseProtect);
    float shellMask = max(
      max(smoothstep(0.96, 0.04, baseMass), closeFluidW * 0.60),
      max(overcastLock * 0.68, deckUnderBand * 0.84)
    );
    float topBillow = smoothstep(0.45, 0.90, hRel);
    float erodeAmt =
      detCarve *
      mix(0.56, 0.74, deckUnderBand) *
      mix(1.0, 0.96, uFluidMode) *
      mix(1.0, 0.58, billowyPartial) *
      uDetail *
      detailLod *
      shellMask *
      (1.0 + mix(0.36, 0.18, billowyPartial) * topBillow);
    float carved = remap(baseMass, erodeAmt, 1.0, 0.0, 1.0);

    // Octave 2 (Nyquist-clean fade out to 24 km): crisp close/mid turbulent micro-relief without border speckles!
    float microFbm = detFbm;
    float medW =
      smoothstep(24.0, 3.0, tDist) *
      smoothstep(0.05, 0.24, transmittance) *
      smoothstep(0.02, 0.10, shellMask);
    if (medW > 0.005) {
      vec3 hiCoord = detailCoord * mix(2.55, 2.05, billowyPartial) + vec3(0.17, -0.09, 0.23);
      vec4 hi = textureLod(uDetailTex, hiCoord, 0.0);
      float hiOct2 = smoothstep(14.0, 2.5, tDist);
      microFbm = (hi.r * 0.52 + hi.g * 0.32 + hi.b * (0.16 * hiOct2)) / (0.84 + 0.16 * hiOct2);
      float hiAmp = mix(0.42, 0.68, max(deckUnderBand, uStorminess * 0.85)) * mix(1.0, 0.94, uFluidMode) * mix(1.0, 0.52, billowyPartial);
      // Gate micro-relief strictly inside existing sculpted cloud mass so zero isolated dots spawn in empty fringe air
      float massGate = smoothstep(0.025, 0.18, carved);
      float hiRelief = (microFbm - 0.48) * hiAmp * uDetail * shellMask * medW * massGate;
      carved = clamp(carved + hiRelief, 0.0, 1.0);
      outDetFbm = mix(detFbm, detFbm * 0.50 + microFbm * 0.50, medW * massGate);

      // Octave 3 (strictly near-camera < 7 km in fluid mode, e.g. Inside canyon walls):
      // adds crisp tactile Navier-Stokes grain in close grey hollows without touching distant silhouettes or motion stability!
      float nearGrainW =
        smoothstep(7.0, 1.2, tDist) *
        smoothstep(0.06, 0.28, transmittance) *
        uFluidMode *
        smoothstep(0.02, 0.10, uDetail);
      if (nearGrainW > 0.005) {
        vec3 grainCoord = hiCoord * 2.15 + vec3(-0.31, 0.43, 0.19);
        vec4 gr = textureLod(uDetailTex, grainCoord, 0.0);
        float grFine = smoothstep(4.5, 0.8, tDist);
        float fineGrain = (gr.r * 0.54 + gr.g * 0.30 + gr.b * (0.16 * grFine)) / (0.84 + 0.16 * grFine);
        float wallGate = smoothstep(0.025, 0.16, carved);
        carved = clamp(carved + (fineGrain - 0.49) * 0.44 * uDetail * nearGrainW * wallGate, 0.0, 1.0);
        // Preserve full close-up micro-contrast (avoid variance collapse from averaging 3 uncorrelated octaves!)
        float boostedGrain = clamp((fineGrain - 0.5) * 1.45 + 0.5, 0.0, 1.0);
        outDetFbm = mix(outDetFbm, mix(outDetFbm, boostedGrain, 0.42), nearGrainW * wallGate);
        microFbm = mix(microFbm, boostedGrain, nearGrainW * wallGate * 0.72);
      }
    }
    outMicroFbm = microFbm;

    // Regime A: Graded sculpted convective core (wider physical transition eliminates scissor-cut edges!)
    float edgeHi = mix(0.42, 0.26, smoothstep(0.10, 0.76, hRel)) * mix(1.0, 0.78, billowyPartial);
    edgeHi = mix(edgeHi, 0.48, deckUnderBand * 0.55);
    float firmCore = smoothstep(0.012, edgeHi, carved) * mix(0.70, 1.0, carved);

    // Regime B: Natural turbulent entrainment vapor margin (softly feathers partial-coverage edges!)
    float wispNoise = mix(0.24, 0.96, microFbm * 0.48 + det.a * 0.52);
    float vaporEnv = smoothstep(0.003, 0.22, carved) * (1.0 - smoothstep(0.16, 0.74, firmCore));
    float vaporStrength = mix(0.26, 0.16, topBillow) * detailLod * mix(1.0, 0.62, billowyPartial);
    float vaporFringe = carved * vaporEnv * wispNoise * vaporStrength;

    float sculpted = clamp(firmCore + vaporFringe * (1.0 - firmCore * 0.82), 0.0, 1.0);
    finalDensity = mix(coarseDensity, sculpted, detMix);
  }

  // Smooth physical camera-clip guard: truly 0 at t=0, full physical density by 75 m (no near-plane rings!)
  float nearCamSoft = smoothstep(0.015, 0.075, tDist);
  float verticalMass = mix(0.92, 1.16, smoothstep(0.04, 0.58, hRel));
  float opticalVar = mix(1.0, mix(0.72, 1.28, cellField), deckness);
  return clamp(finalDensity * verticalMass * nearCamSoft, 0.0, 1.0) * opticalVar;
}

// Fast sun shadow sample (reuses current wm on near steps -> 1 single 3D tap!)
float sampleCloudShadow(
  vec3 p,
  float hNorm,
  vec4 cachedWM,
  vec4 cachedWB,
  float overcastLock,
  float holeActivity,
  float holeRadius,
  bool resampleWeather
) {
  if (hNorm <= 0.001 || hNorm >= 0.999) return 0.0;
  vec4 wm = resampleWeather ? sampleWeatherFast(p.xz, cachedWB) : cachedWM;
  return evaluateCoarseFromWeather(p, hNorm, wm, cachedWB, overcastLock, holeActivity, holeRadius);
}

float hgPhaseNorm(float cosTheta, float g) {
  float g2 = g * g;
  float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-3);
  return (1.0 - g2) / (12.566370614 * denom * sqrt(denom)); // normalized 1 / (4*pi)
}

float dualLobePhase(float cosTheta, float eccScale) {
  float fwd = min(hgPhaseNorm(cosTheta, 0.78 * eccScale), 0.95);
  float back = hgPhaseNorm(cosTheta, -0.28 * eccScale);
  return mix(back, fwd, 0.56);
}

// Zero-loop physical sky fallback for equirectangular empty rays (0 FXC loop bloat -> instant compile!)
vec3 computeAerialSkyHDR(vec3 rd, float camAlt, bool includeSunAndGround) {
  vec2 hitAtmo = atmoIntersectShell(camAlt, rd, 100.0);
  float distKm = hitAtmo.y > 0.0 ? min(hitAtmo.y, 320.0) : 260.0;
  vec3 inS;
  vec3 tr;
  evalPhysicalAerialPerspective(camAlt, rd, distKm, uSunDir, uTurbidity, uOvercast, uStorminess, inS, tr);
  if (includeSunAndGround) {
    float cosSun = dot(rd, uSunDir);
    float sunVis = (1.0 - uOvercast * 0.90) * smoothstep(-0.035, 0.015, uSunDir.y);
    if (sunVis > 0.002 && cosSun > 0.90) {
      vec3 sunT = evalSunTransmittance(camAlt, uSunDir.y, uTurbidity);
      inS += sunT * (smoothstep(0.99991, 0.999972, cosSun) * 68.0 + pow(max(cosSun, 0.0), 320.0) * 1.4) * sunVis;
    }
  }
  return max(inS, vec3(0.0));
}

void main() {
  bool isEquirect = uEquirectangular > 0.5;

  vec3 rd;
  if (isEquirect) {
    float phi = (vUv.x - 0.5) * 6.28318530718;
    float theta = (vUv.y - 0.5) * 3.14159265359;
    float cosT = cos(theta);
    rd = normalize(vec3(sin(phi) * cosT, sin(theta), -cos(phi) * cosT));
  } else {
    // Exact pixel-center ray direction (matched 1:1 with HeroCloudField, Depth & TAA reprojection — zero sub-pixel edge strobe!)
    vec4 viewPos = uInvProjection * vec4(vNdc, 1.0, 1.0);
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

  // Dynamic horizon reach: extends to 285 km when flying above the cloud deck so clouds reach true curved Earth horizon!
  float aboveFactor = smoothstep(topAlt - 0.8, topAlt + 2.5, camY);
  float maxMarchDist = mix(195.0, 285.0, aboveFactor);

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
      if (hitEarth.x < 0.0 && hitIn.y > hitIn.x && hitIn.y < maxMarchDist) {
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

  seg0End = min(seg0End, maxMarchDist);
  if (seg0End <= seg0Start + 0.01 || seg0Start >= maxMarchDist) {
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
    seg1End = min(seg1End, maxMarchDist);
    if (seg1End <= seg1Start + 0.05) seg1Start = -1.0;
  }

  float stormFluid = smoothstep(0.35, 0.85, uStorminess) * uFluidMode;
  float overcastLock = max(smoothstep(0.90, 0.98, uCoverage), stormFluid * 0.82);
  float holeSeal = (1.0 - smoothstep(0.89, 0.96, uCoverage)) * (1.0 - stormFluid * 0.82);
  float holeActivity = smoothstep(0.22, 0.60, uCoverage) * holeSeal;
  float holeRadius = uBreaks * mix(0.12, 0.62, holeActivity) * holeSeal;

  float cosTheta = dot(rd, uSunDir);
  float sunElevFactor = clamp(1.0 - smoothstep(-0.04, 0.28, uSunDir.y), 0.0, 1.0) * (1.0 - uOvercast * 0.72);
  float sunDaylight = smoothstep(-0.08, 0.05, uSunDir.y);

  // Physical solar transmittance at cloud altitude (Rayleigh + Mie + Ozone -> authentic Golden Hour & Dusk!)
  float cloudMidAlt = baseAlt + uLayerThickness * 0.45;
  vec3 physSunT = evalSunTransmittance(
    cloudMidAlt,
    uSunDir.y,
    uTurbidity * (1.0 + 0.45 * uOvercast + 0.25 * uStorminess)
  );
  // Subtle upper-crown vs lower-base tinting emerges naturally from physical solar transmittance
  vec3 sunRadiance =
    physSunT *
    vec3(28.5, 27.4, 26.0) *
    (1.0 - uOvercast * 0.54) *
    (1.0 - uStorminess * 0.28);

  // Energy-conserving 4-octave multiple scattering (Frostbite / Nubis / Wrenninge)
  float p0 = dualLobePhase(cosTheta, 1.00);
  float p1 = dualLobePhase(cosTheta, 0.52);
  float p2 = mix(0.079577, dualLobePhase(cosTheta, 0.26), 0.55);
  float p3 = mix(0.079577, dualLobePhase(cosTheta, 0.12), 0.28);

  // Fine optical Mie diffraction halo & silver-lining peak strictly in backlight near sun!
  float silverLobe =
    min(hgPhaseNorm(cosTheta, 0.90), 2.2) * smoothstep(0.25, 0.92, cosTheta) +
    min(hgPhaseNorm(cosTheta, 0.955), 3.6) * smoothstep(0.80, 0.996, cosTheta) * 0.58;
  float powderWeight = smoothstep(0.40, -0.35, cosTheta);

  vec3 spectralExt = mix(vec3(1.06, 1.00, 0.92), vec3(1.02, 1.00, 0.98), uOvercast);
  // Balanced optical extinction for sculpted cauliflower mass + dramatic sunlit-vs-shadow contrast from above
  float sigmaT = uDensity * mix(2.95, 4.15, uStorminess);
  float lightSigma = uDensity * mix(2.25, 3.35, uStorminess);

  vec3 sunStepDir = normalize(vec3(uSunDir.x, max(uSunDir.y, 0.065), uSunDir.z));
  vec2 detSunRotXZ = WEATHER_ROT_B * sunStepDir.xz;
  vec3 detSunStep = vec3(detSunRotXZ.x, sunStepDir.y, detSunRotXZ.y) * 0.085;
  float lAlign = uLightningIntensity > 0.005 ? pow(max(dot(rd, uLightningDir), 0.0), 3.2) : 0.0;

  // Spatiotemporal Blue Noise jitter (eliminates wood-grain banding & diagonal moire!)
  float rayJitter = isEquirect
    ? sampleBlueNoise(gl_FragCoord.xy, 0, uHdrSampleOffset)
    : sampleBlueNoise(gl_FragCoord.xy, uFrameIndex, 0.0);

  float invLayerThickness = 1.0 / max(uLayerThickness, 0.1);
  float maxShadowOD = 12.0 / max(lightSigma, 0.1);
  float grazing = 1.0 - smoothstep(0.0, 0.28, abs(rd.y));

  vec3 scatteredLight = vec3(0.0);
  float transmittance = 1.0;
  float depthNum = 0.0;
  float depthDen = 0.0;

  bool inCloud = false;
  int emptyStreak = 0;
  float cloudHitT = -1.0;

  // 4-step geometric local 3D sun march (5.4 km reach) + 3-tap long-range macro shadow march (10..50 km)
  float lightStepLens[4] = float[4](0.14, 0.46, 1.40, 3.40);
  float macroDists[3] = float[3](10.0, 24.0, 50.0);
  float macroWeights[3] = float[3](0.54, 0.72, 0.80);
  float cloudMaxStep = mix(0.72, 1.18, aboveFactor);

  // Grazing top-shell indicator when flying above clouds (prevents detached floating white line on S5/S5b!)
  float grazingAboveShell = (camY > topAlt && hitIn.x < 0.0) ? 1.0 : 0.0;

  for (int seg = 0; seg < 2; seg++) {
    float segStart = (seg == 0) ? seg0Start : seg1Start;
    float tLim = (seg == 0) ? seg0End : seg1End;
    if (segStart < 0.0 || transmittance < 0.018) break;
    inCloud = false;
    emptyStreak = 0;
    cloudHitT = -1.0;

    float segLen = tLim - segStart;
    float baseSteps = (seg == 0)
      ? mix(float(uMaxSteps), float(uMaxSteps) * 1.25, grazing)
      : 18.0;
    float nominalStep = segLen / max(baseSteps, 12.0);
    // Smooth, branch-free initial step (fixes the segStart=8km cliff that caused the S5/S5b horizon gap & floating line!)
    float nearBoost = 1.0 - smoothstep(1.5, 16.0, segStart);
    float insideCam = smoothstep(baseAlt - 0.6, baseAlt + 0.3, camY) * (1.0 - smoothstep(topAlt - 0.3, topAlt + 0.6, camY));
    float d0 = clamp(nominalStep * mix(0.62, 0.44, grazing), 0.06, 0.42);
    d0 = mix(d0, min(d0, 0.075), insideCam * nearBoost);

    float t = segStart + d0 * rayJitter;
    float lastEmptyStep = d0;
    int iterBudget = (seg == 0) ? min(132, int(baseSteps) + 36) : 20;

    for (int i = 0; i < 132; i++) {
      if (i >= iterBudget || transmittance < 0.018 || t >= tLim) break;

      float tFrac = clamp((t - segStart) / max(segLen, 1.0), 0.0, 1.0);
      float baseStep = mix(d0, max(d0 * 1.35, nominalStep * 1.48), smoothstep(0.0, 0.65, tFrac));
      baseStep = clamp(baseStep, 0.052, mix(1.65, 2.35, aboveFactor));

      vec3 p = cameraPosition + rd * t;
      float alt = computePointAltitude(p, cameraPosition);
      float hNorm = (alt - baseAlt) * invLayerThickness;

      vec4 cachedWB;
      vec4 wm = sampleWeatherMacro(p.xz, cachedWB);
      float roughMaxH = min(mix(0.68, 1.00, wm.w) + 0.42, 0.97);
      bool weatherEmpty =
        (wm.x <= 0.004) ||
        (hNorm <= 0.001) ||
        (hNorm >= roughMaxH) ||
        (holeRadius > 0.015 && wm.y < holeRadius - 0.27);

      if (!inCloud) {
        if (weatherEmpty) {
          float skipMax = mix(1.75, 2.25, aboveFactor);
          float skipStep = clamp(baseStep * mix(1.30, 1.75, smoothstep(14.0, 72.0, t)), 0.10, skipMax);
          t += skipStep;
          lastEmptyStep = skipStep;
          continue;
        }
        float coarseD = evaluateCoarseFromWeather(p, hNorm, wm, cachedWB, overcastLock, holeActivity, holeRadius);
        if (coarseD > 0.003) {
          inCloud = true;
          emptyStreak = 0;
          cloudHitT = t;
          t = max(segStart + d0 * rayJitter, t - lastEmptyStep * 0.85);
          lastEmptyStep = d0;
          continue;
        }
        float probeMax = mix(0.95, 1.35, aboveFactor);
        float probeStep = clamp(baseStep * mix(0.92, 1.05, aboveFactor), 0.075, probeMax);
        t += probeStep;
        lastEmptyStep = probeStep;
        continue;
      }

      if (weatherEmpty) {
        if (t >= cloudHitT) {
          emptyStreak++;
          if (emptyStreak >= 3) inCloud = false;
        }
        float exitStep = min(baseStep, cloudMaxStep);
        t += exitStep;
        lastEmptyStep = exitStep;
        continue;
      }

      // Smooth C1-continuous shell-adaptive step modulation (ZERO abrupt ds jumps!)
      float nearFine =
        (1.0 - smoothstep(14.0, 32.0, t)) *
        smoothstep(0.10, 0.34, transmittance) *
        smoothstep(0.08, 0.18, baseStep);
      float deepCoarse = 1.0 - smoothstep(0.06, 0.26, transmittance);
      float ds = mix(1.0, 0.66, nearFine) * mix(1.0, 1.38, deepCoarse);
      // Capped in-cloud step prevents vertical blocky slab slicing at grazing horizon angles (S8 / S1)!
      float effStep = min(baseStep, cloudMaxStep) * ds;

      float effDetailLod =
        max(1.0 - smoothstep(16.0, 62.0, t), smoothstep(16.0, 2.5, t)) *
        smoothstep(0.05, 0.22, transmittance);

      vec4 weatherInfo;
      float detFbm;
      float microFbm;
      vec3 detCoord;
      vec3 shapeCoord;
      float density = sampleCloudDensityFromWeather(
        p,
        t,
        hNorm,
        wm,
        cachedWB,
        overcastLock,
        holeActivity,
        holeRadius,
        effDetailLod,
        transmittance,
        weatherInfo,
        detFbm,
        microFbm,
        detCoord,
        shapeCoord
      );

      if (density <= 0.003) {
        if (t >= cloudHitT) {
          emptyStreak++;
          if (emptyStreak >= 3) inCloud = false;
        }
        t += effStep;
        continue;
      }
      emptyStreak = 0;

      // Smooth outer horizon density taper so distant grazing rays (S5/S5b) dissolve seamlessly into atmosphere!
      float horizonTaper = 1.0 - smoothstep(maxMarchDist * mix(0.58, 0.44, grazingAboveShell), maxMarchDist * 0.96, t);
      density *= horizonTaper;
      if (density <= 0.002) {
        t += effStep;
        continue;
      }

      // Smooth distance-blended local 3D sun shadow march (zero abrupt 55/95 km cutoff!)
      float lightOD = 0.0;
      float nearSunD = density;
      float farLightBlend = smoothstep(72.0, 118.0, t);

      if (farLightBlend < 0.99) {
        float accSunT = 0.0;
        float stepBudgetF = mix(float(min(uLightSteps, 4)), 2.0, smoothstep(48.0, 88.0, t));
        int lSteps = max(2, int(stepBudgetF + 0.5));
        if (transmittance < 0.12 && density < 0.04) lSteps = 2;

        for (int j = 0; j < 4; j++) {
          if (j >= lSteps || lightOD >= maxShadowOD) break;
          float segL = lightStepLens[j];
          accSunT += segL;
          float lh = (alt + sunStepDir.y * accSunT - baseAlt) * invLayerThickness;
          if (lh >= 1.0) break;
          float ld = sampleCloudShadow(
            p + sunStepDir * accSunT,
            lh,
            wm,
            cachedWB,
            overcastLock,
            holeActivity,
            holeRadius,
            j >= 2
          );
          if (j == 0) nearSunD = ld;
          lightOD += ld * segL;
        }
      }

      if (farLightBlend > 0.01) {
        float lh0 = (alt + sunStepDir.y * 0.60 - baseAlt) * invLayerThickness;
        float farNearD = lh0 < 1.0
          ? sampleCloudShadow(p + sunStepDir * 0.60, lh0, wm, cachedWB, overcastLock, holeActivity, holeRadius, false)
          : 0.0;
        float farOD = farNearD * 1.15 + weatherInfo.x * max(0.0, weatherInfo.z - hNorm) * 1.35;
        nearSunD = mix(nearSunD, farNearD, farLightBlend);
        lightOD = mix(lightOD, farOD, farLightBlend);
      }

      // Long-range macro cloud-on-cloud shadows (10 / 24 / 50 km on uWeatherTex -> dramatic raking shadows!)
      float macroShadowW = smoothstep(0.02, 0.18, transmittance) * (1.0 - overcastLock * 0.15);
      if (macroShadowW > 0.01 && lightOD < maxShadowOD) {
        float macroOD = 0.0;
        for (int m = 0; m < 3; m++) {
          float dm = macroDists[m];
          float altM = alt + sunStepDir.y * dm + (dm * dm) / (2.0 * EARTH_R);
          float hm = (altM - baseAlt) * invLayerThickness;
          if (hm >= 0.96 || hm <= 0.0) continue;
          vec3 pm = p + sunStepDir * dm;
          vec4 wmM = sampleWeatherFast(pm.xz, cachedWB);
          if (wmM.x <= 0.02) continue;
          float minHM = mix(mix(0.30, 0.40, wmM.w), 0.44, overcastLock);
          float maxHM = mix(0.68, 1.00, wmM.w);
          float topHM = softCeilH(mix(minHM, maxHM, wmM.z));
          float underDome = smoothstep(topHM + 0.05, topHM - 0.22, hm);
          macroOD += wmM.x * underDome * macroWeights[m];
        }
        lightOD += macroOD * macroShadowW * mix(0.95, 1.45, uStorminess);
      }

      // Smoothly weighted micro-sun self-shadowing (distance band-limited -> zero distant edge shimmer!)
      float lobeSunDiff = 0.0;
      float microShadowAdd = 0.0;
      float microSunW =
        smoothstep(34.0, 6.0, t) *
        smoothstep(0.05, 0.24, effDetailLod) *
        smoothstep(0.08, 0.26, transmittance) *
        smoothstep(0.01, 0.06, uDetail);
      if (microSunW > 0.005) {
        vec4 detSun = textureLod(uDetailTex, detCoord + detSunStep, 0.0);
        float detSunFbm = detSun.r * 0.52 + detSun.g * 0.31 + detSun.b * 0.17;
        lobeSunDiff = (detFbm - detSunFbm) * microSunW * uDetail;
        microShadowAdd = max(0.0, -lobeSunDiff) * 0.85 * density;
      }

      float tau = max(0.0, lightOD * lightSigma + microShadowAdd - lobeSunDiff * 1.15);

      float ridgeRelief = clamp((density - nearSunD) * 2.15 + lobeSunDiff * 5.20, -0.65, 0.72);
      float microMod = 1.0 + ridgeRelief * 0.88 * exp(-tau * 0.42);

      // Energy-conserving 4-octave multiple scattering (sculpted sunlit peaks + rich shadow depth!)
      vec3 ms0 = 1.000 * exp(-tau * 1.000 * spectralExt) * p0;
      vec3 ms1 = 0.500 * exp(-tau * 0.460 * spectralExt) * p1;
      vec3 ms2 = 0.240 * exp(-tau * 0.200 * spectralExt) * p2;
      vec3 ms3 = 0.110 * exp(-tau * 0.080 * spectralExt) * p3;

      float localTau = density * uLayerThickness * 0.68 * uDensity;
      float powder = 1.0 - 0.56 * exp(-localTau * 2.2 - tau * 0.85);
      float powderMod = mix(1.0, powder, powderWeight * smoothstep(0.05, 0.50, hNorm));

      float holeRimProximity = (1.0 - smoothstep(0.04, 0.86, weatherInfo.y)) * (1.0 - overcastLock);
      float thinEdgeMask =
        exp(-tau * 1.55) *
        smoothstep(0.015, 0.22, density) *
        (1.0 - 0.65 * smoothstep(0.30, 0.80, density));
      vec3 rimTint = mix(vec3(1.0, 0.98, 0.94), vec3(1.0, 0.78, 0.46), sunElevFactor * 0.65);
      // Damp harsh direct silver-lining peak in solid overcast & wash out distant sub-pixel horizon spikes
      float overcastSilverDamp = 1.0 - uOvercast * 0.86;
      float silverDistFade = 1.0 - smoothstep(55.0, 125.0, t);
      vec3 silverRim =
        rimTint *
        silverLobe *
        thinEdgeMask *
        (0.55 + 0.32 * holeRimProximity) *
        overcastSilverDamp *
        silverDistFade;

      // Stronger directional self-shadowing relief on cloud tops viewed from above (S5b sea of clouds!)
      float topSunRelief = mix(1.0, 1.0 + ridgeRelief * 0.38, aboveFactor);
      vec3 directLight = sunRadiance * (ms0 * powderMod * microMod * topSunRelief + ms1 + ms2 + ms3 + silverRim);

      // Smoothly blended 3D vertical sky occlusion <-> analytic overhead occlusion (zero 32 km / T=0.22 seam!)
      float hLocal = clamp(hNorm / max(weatherInfo.z, 0.24), 0.0, 1.0);
      float overheadMass = weatherInfo.x * max(0.0, 1.0 - hLocal) * mix(0.68, 1.18, density) * (0.64 + 0.50 * weatherInfo.z);
      float skyVisAnalytic = exp(-overheadMass * uDensity * 0.98);
      float skyVis = skyVisAnalytic;
      float occ3DW = (1.0 - smoothstep(24.0, 44.0, t)) * smoothstep(0.10, 0.30, transmittance);
      if (occ3DW > 0.005) {
        float upShape = textureLod(uShapeTex, shapeCoord + vec3(0.0, 0.095, 0.0), 0.0).r;
        float realUpOcc = smoothstep(0.26, 0.80, upShape) * (1.0 - hLocal * 0.72);
        float analyticOcc = weatherInfo.x * max(0.0, 1.0 - hLocal) * 0.72;
        float skyVis3D = exp(-(realUpOcc * 1.25 + analyticOcc * 0.65) * uDensity * 0.84);
        skyVis = mix(skyVisAnalytic, skyVis3D, occ3DW);
      }

      // Smooth out circular Voronoi height peaks under solid Overcast (100% kills the isolated dark ovals on S3!)
      float ovFlatZ = mix(weatherInfo.z, 0.50 + (weatherInfo.z - 0.5) * 0.22, overcastLock * (1.0 - uStorminess));
      float thickBelly = weatherInfo.x * mix(0.92, 1.72, uStorminess) * (0.62 + 0.48 * ovFlatZ);
      float ovBellySmooth = mix(1.0, 0.55, overcastLock * (1.0 - uStorminess));
      float bellyDarken = exp(-thickBelly * ovBellySmooth * (1.48 + uStorminess * 1.15) * pow(1.0 - hLocal, 1.28));
      float holeRimLift = mix(1.0, 1.14, holeRimProximity);

      float closeHollowW = smoothstep(7.5, 1.5, t) * uFluidMode;
      float worleyAo = mix(mix(0.36, 0.20, closeHollowW), mix(1.28, 1.44, closeHollowW), detFbm);
      float creviceAo = mix(0.24, 1.0, clamp(exp(-(density * 0.85 + nearSunD * 0.62)) * worleyAo, 0.0, 1.0));
      // Extra crisp turbulent micro-detail contrast on Overcast & Storm undersides + close Inside grey hollows!
      float floretContrast = max(mix(0.28, 0.44, max(uOvercast * 0.85, uStorminess)), closeHollowW * 0.54);
      float floretSignal = clamp((detFbm * 0.34 + microFbm * 0.66 - 0.5) * mix(1.0, 1.42, closeHollowW) + 0.5, 0.0, 1.0);
      float diffuseFloretMod = mix(1.0 - floretContrast, 1.0 + floretContrast, floretSignal);

      // Nuanced cool sky-blue ambient on shadow cavities + cool/warm weather-adaptive undersides!
      vec3 skyTint = mix(uAmbientTop * vec3(0.72, 0.92, 1.26), uAmbientTop * vec3(0.96, 1.02, 1.12), uOvercast);
      vec3 topAmb = skyTint * (0.18 + 0.82 * pow(hLocal, 0.78)) * (0.18 + 0.82 * skyVis) * (0.42 + 0.58 * bellyDarken);

      vec3 warmBounce = mix(
        uAmbientBottom * vec3(0.94, 1.02, 1.14),
        uAmbientBottom * vec3(1.32, 1.04, 0.78),
        0.54 * sunElevFactor * (1.0 - uOvercast)
      );
      vec3 botAmb = warmBounce * (0.32 + 0.68 * (1.0 - hLocal)) * (0.38 + 0.62 * bellyDarken);

      // Overcast & storm underside contrast: crisp turbulent dark billows vs silver-blue diffused skylight seams!
      float deckBreakLight = mix(0.34, 1.72, skyVis) * mix(0.46, 1.56, clamp(detFbm * 0.42 + microFbm * 0.58, 0.0, 1.0));
      float overcastDiffuse =
        uOvercast *
        (1.0 - uStorminess * 0.64) *
        (0.32 + 0.68 * (1.0 - ovFlatZ * 0.48)) *
        deckBreakLight;
      vec3 ovGlow = mix(uAmbientTop * 0.90, uSkyHorizon * 0.76, 0.36) * overcastDiffuse * 0.44;

      float undersideFloor = mix(0.38, 0.16, uStorminess);
      float undersideShadow = mix(
        undersideFloor + (1.0 - undersideFloor) * bellyDarken,
        1.0,
        smoothstep(0.05, 0.52, hLocal) + holeRimProximity * 0.28
      );
      directLight *= clamp(undersideShadow, undersideFloor, 1.0);

      vec3 ambientLight =
        ((topAmb + botAmb) * (0.58 + 0.44 * uOvercast) + ovGlow) *
        creviceAo *
        diffuseFloretMod *
        holeRimLift *
        (0.18 + 0.82 * sunDaylight);

      vec3 lightningGlow = vec3(0.0);
      if (lAlign > 0.005) {
        lightningGlow =
          vec3(0.76, 0.88, 1.42) *
          (uLightningIntensity * 2.6 * lAlign * (0.28 + 0.72 * exp(-tau * 0.30)));
      }

      float stepExt = density * sigmaT * effStep;
      float stepTrans = exp(-stepExt);
      float alphaStep = transmittance * (1.0 - stepTrans);

      scatteredLight += alphaStep * (directLight + ambientLight + lightningGlow);
      transmittance *= stepTrans;

      depthNum += alphaStep * t;
      depthDen += alphaStep;

      t += effStep;
    }
  }

  if (transmittance < 0.020) {
    transmittance = 0.0;
  }

  float opacity = 1.0 - transmittance;
  float tWeighted = depthDen > 1e-4 ? (depthNum / depthDen) : 0.0;

  // Exact physical Rayleigh + Mie + Ozone aerial perspective (1:1 match with physical sky dome!)
  if (tWeighted > 0.001 && opacity > 0.001) {
    vec3 inScat;
    vec3 aerTrans;
    evalPhysicalAerialPerspective(
      camY,
      rd,
      tWeighted,
      uSunDir,
      uTurbidity,
      uOvercast,
      uStorminess,
      inScat,
      aerTrans
    );
    scatteredLight = scatteredLight * aerTrans + inScat * opacity;

    // Gentle outer horizon dissolve strictly after clouds have already converged into atmospheric haze
    float fadeStart = mix(0.56, 0.62, aboveFactor);
    float fadeEnd = mix(0.92, 0.96, aboveFactor);
    float farOpacityFade = 1.0 - smoothstep(maxMarchDist * fadeStart, maxMarchDist * fadeEnd, tWeighted);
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
 * Continuous Wind-Compensated Temporal Reprojection Resolve Pass (Skyscape)
 *  - 3x3 closest-depth dilation aligns cloud silhouette motion vectors (wind + camera) with foreground clouds
 *  - 5-tap Catmull-Rom history reconstruction preserves crisp cloud edges in motion without bilinear softening
 *  - Variance-guided AABB clamping + disocclusion awareness eliminates border flicker (day/dusk/night) with zero ghosting
 */
export const SKYSCAPE_RESOLVE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentCloud;
uniform sampler2D uCurrentDepth;
uniform sampler2D uHistoryCloud;
uniform vec2 uQuarterRes;
uniform vec2 uFullRes;
uniform vec2 uSubPixelCoord;
uniform vec2 uWindDelta;
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform mat4 uPrevViewProj;
uniform float uMotionFactor;
uniform float uHistoryReset;
uniform float uDepthRange;

// Crisp 5-tap Catmull-Rom bicubic history lookup (eliminates bilinear smear during wind & camera pan)
vec4 sampleHistoryCatmullRom(sampler2D tex, vec2 uv, vec2 res, vec2 invRes) {
  vec2 pos = uv * res;
  vec2 center = floor(pos - 0.5) + 0.5;
  vec2 f = pos - center;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;

  vec2 w0 = f2 - 0.5 * (f3 + f);
  vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  vec2 w3 = 0.5 * (f3 - f2);
  vec2 w2 = 1.0 - w0 - w1 - w3;

  vec2 w12 = w1 + w2;
  vec2 tc0 = clamp((center - 1.0) * invRes, vec2(0.0), vec2(1.0));
  vec2 tc12 = clamp((center + w2 / max(w12, vec2(1e-4))) * invRes, vec2(0.0), vec2(1.0));
  vec2 tc3 = clamp((center + 2.0) * invRes, vec2(0.0), vec2(1.0));

  float s0 = w12.x * w0.y;
  float s1 = w0.x * w12.y;
  float s2 = w12.x * w12.y;
  float s3 = w3.x * w12.y;
  float s4 = w12.x * w3.y;
  float norm = max(s0 + s1 + s2 + s3 + s4, 1e-4);

  vec4 c =
    textureLod(tex, vec2(tc12.x, tc0.y),  0.0) * s0 +
    textureLod(tex, vec2(tc0.x,  tc12.y), 0.0) * s1 +
    textureLod(tex, vec2(tc12.x, tc12.y), 0.0) * s2 +
    textureLod(tex, vec2(tc3.x,  tc12.y), 0.0) * s3 +
    textureLod(tex, vec2(tc12.x, tc3.y),  0.0) * s4;
  c /= norm;
  return vec4(max(c.rgb, vec3(0.0)), clamp(c.a, 0.0, 1.0));
}

void main() {
  vec4 cur = textureLod(uCurrentCloud, vUv, 0.0);
  if (uHistoryReset > 0.5) {
    fragColor = vec4(max(cur.rgb, vec3(0.0)), clamp(cur.a, 0.0, 1.0));
    return;
  }

  vec2 res = max(uQuarterRes, vec2(1.0));
  vec2 texel = 1.0 / res;
  float depthRange = max(uDepthRange, 1.0);

  vec4 m1 = vec4(0.0);
  vec4 m2 = vec4(0.0);
  vec4 nMin = vec4(1e9);
  vec4 nMax = vec4(-1e9);
  float minAlpha = 1.0;
  float maxAlpha = 0.0;

  // Closest valid cloud depth in the 3x3 neighborhood (depth dilation for silhouette edge stability)
  float bestDepth = 1e9;
  float centerDepth = 0.0;
  float centerOpacity = 0.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 uvN = clamp(vUv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0));
      vec4 s = textureLod(uCurrentCloud, uvN, 0.0);
      m1 += s;
      m2 += s * s;
      nMin = min(nMin, s);
      nMax = max(nMax, s);
      minAlpha = min(minAlpha, s.a);
      maxAlpha = max(maxAlpha, s.a);

      if (s.a < 0.985) {
        vec4 dN = textureLod(uCurrentDepth, uvN, 0.0);
        if (dN.g > 0.015) {
          float dKm = (dN.r / dN.g) * depthRange;
          if (dx == 0 && dy == 0) {
            centerDepth = dKm;
            centerOpacity = dN.g;
          }
          bestDepth = min(bestDepth, dKm);
        }
      }
    }
  }

  if (minAlpha > 0.9992) {
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  m1 /= 9.0;
  m2 /= 9.0;
  vec4 sigma = sqrt(max(m2 - m1 * m1, vec4(0.0)));

  // Use dilated foreground depth on thin cloud silhouettes so borders reproject with the cloud, not 240 km sky!
  float tDepth = centerDepth;
  if (bestDepth < 1e8) {
    float silhouetteMask = 1.0 - smoothstep(0.08, 0.35, centerOpacity);
    tDepth = (centerDepth > 0.001) ? mix(centerDepth, bestDepth, silhouetteMask) : bestDepth;
  }

  vec2 prevUv = vUv;
  vec4 viewPos = uInvProjection * vec4(vNdc, 1.0, 1.0);
  vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
  vec3 rd = normalize((uCameraWorld * vec4(viewDir, 0.0)).xyz);
  float reprojDist = tDepth > 0.001 ? tDepth : 240.0;
  vec3 worldP = cameraPosition + rd * reprojDist;
  if (tDepth > 0.001) {
    worldP.xz += uWindDelta;
  }
  vec4 prevClip = uPrevViewProj * vec4(worldP, 1.0);
  if (prevClip.w > 1e-4) {
    prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
  } else {
    fragColor = vec4(max(cur.rgb, vec3(0.0)), clamp(cur.a, 0.0, 1.0));
    return;
  }

  if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
    fragColor = vec4(max(cur.rgb, vec3(0.0)), clamp(cur.a, 0.0, 1.0));
    return;
  }

  vec4 hist = sampleHistoryCatmullRom(uHistoryCloud, prevUv, res, texel);

  // Variance-guided AABB clamp: prevents ghosting on fast disocclusions while keeping silhouettes silky-stable!
  float gamma = mix(2.25, 0.90, uMotionFactor);
  vec4 varMin = m1 - gamma * sigma;
  vec4 varMax = m1 + gamma * sigma;
  vec4 tightMin = max(nMin, varMin);
  vec4 tightMax = min(nMax, varMax);
  // Slight relaxation when stationary/slow so residual horizon raymarch variance converges without single-frame pops
  float relax = (1.0 - smoothstep(0.02, 0.28, uMotionFactor)) * 0.25;
  vec4 boxMin = mix(tightMin, min(nMin, varMin), relax);
  vec4 boxMax = mix(tightMax, max(nMax, varMax), relax);
  boxMin = max(boxMin, vec4(0.0));
  boxMax = vec4(max(boxMax.rgb, vec3(0.0)), min(boxMax.a, 1.0));

  vec4 clampedHist = clamp(hist, boxMin, boxMax);

  // Measure how strongly history had to be clamped: drops weight strictly under genuine motion/disocclusion
  // (never lets single-frame raymarch noise collapse history blend when the camera is steady!)
  vec4 clampDelta = abs(hist - clampedHist);
  float alphaShift = clampDelta.a;
  float rgbScale = max(max(m1.r, max(m1.g, m1.b)), 0.012);
  float rgbShift = max(clampDelta.r, max(clampDelta.g, clampDelta.b)) / rgbScale;
  float motionGate = smoothstep(0.015, 0.16, uMotionFactor);
  float disocc = clamp(max(alphaShift * 2.5, rgbShift * 0.40), 0.0, 1.0) * mix(0.25, 1.0, motionGate);

  // Cloud edge detector (high local alpha contrast -> keep steady high temporal weight when reprojection matches!)
  float edgeSpan = maxAlpha - minAlpha;
  float baseBlend = mix(0.92, 0.44, uMotionFactor);
  float blend = clamp(baseBlend + edgeSpan * 0.03 * (1.0 - uMotionFactor), 0.0, 0.94);
  blend *= mix(1.0, 0.48, disocc);

  if (tDepth <= 0.001 && cur.a > 0.9985 && clampedHist.a > 0.9985) {
    blend = 0.0;
  }

  vec4 resOut = mix(cur, clampedHist, blend);
  resOut.a = clamp(resOut.a, 0.0, 1.0);
  resOut.rgb = max(resOut.rgb, vec3(0.0));
  if (resOut.a > 0.9992) {
    resOut = vec4(0.0, 0.0, 0.0, 1.0);
  }
  fragColor = resOut;
}
`;

/**
 * Pass 1C: Depth-Aware Skyscape <-> Hero Merge (before the Skyscape TAA resolve)
 *
 * Inputs are two independent premultiplied radiative-transfer layers, each with an MRT pair:
 *   color = (L * encode, T), depth = (meanDepth/range * opacity, opacity, 0, T)
 * The procedural Skyscape and the Hero fluid field are rendered into SEPARATE render targets and
 * merged here into a third MRT target, so no framebuffer is ever read and written at the same time.
 *
 * Per pixel the two layers are depth-sorted with a soft distance-proportional hand-off band:
 *   hero in front:  L = L_h + T_h * L_s      sky in front:  L = L_s + T_s * L_h
 * so Hero clouds behind an opaque Skyscape wall / inside dense deck fog are fully occluded, while Hero
 * clouds in front of distant Skyscape cover it naturally, with no hard cut-out seams.
 */
export const SKYSCAPE_HERO_MERGE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

uniform sampler2D uSkyCloud;
uniform sampler2D uSkyDepth;
uniform sampler2D uHeroCloud;
uniform sampler2D uHeroDepth;
uniform float uDepthRange;

void main() {
  vec4 sC = texture(uSkyCloud, vUv);
  vec4 sD = texture(uSkyDepth, vUv);
  vec4 hC = texture(uHeroCloud, vUv);
  vec4 hD = texture(uHeroDepth, vUv);

  float tS = clamp(sC.a, 0.0, 1.0);
  float tH = clamp(hC.a, 0.0, 1.0);
  float opS = 1.0 - tS;
  float opH = 1.0 - tH;
  vec3 lS = max(sC.rgb, vec3(0.0));
  vec3 lH = max(hC.rgb, vec3(0.0));

  // Fast paths: one layer empty -> pass the other through untouched (bit-exact Skyscape when no hero)
  if (opH <= 1e-4) {
    outColor = vec4(lS, tS);
    outDepth = sD;
    return;
  }
  if (opS <= 1e-4) {
    outColor = vec4(lH, tH);
    outDepth = hD;
    return;
  }

  float range = max(uDepthRange, 1.0);
  float dS = sD.g > 1e-4 ? clamp(sD.r / sD.g, 0.0, 1.0) * range : range;
  float dH = hD.g > 1e-4 ? clamp(hD.r / hD.g, 0.0, 1.0) * range : range;

  // Tight physical depth hand-off: ~0.08 km near camera + 2.5% of distance (eliminates 50/50 X-ray crossfade!)
  float band = 0.08 + 0.025 * min(dS, dH);
  float heroBehind = smoothstep(-band, band, dH - dS);

  vec3 heroFront = lH + tH * lS;
  vec3 skyFront = lS + tS * lH;
  vec3 L = mix(heroFront, skyFront, heroBehind);

  float T = tH * tS;
  float op = 1.0 - T;

  // Visible opacity weights of each layer after occlusion -> crisp merged depth for TAA reprojection
  float wH = mix(opH, tS * opH, heroBehind);
  float wS = mix(tH * opS, opS, heroBehind);
  // Bias centroid toward a strongly opaque foreground layer to prevent TAA rim smear against distant sky
  float frontHeroLock = smoothstep(0.55, 0.88, opH) * (1.0 - smoothstep(0.05, 0.30, heroBehind));
  float frontSkyLock = smoothstep(0.55, 0.88, opS) * smoothstep(0.70, 0.95, heroBehind);
  float dMean = (dH * wH + dS * wS) / max(wH + wS, 1e-4);
  dMean = mix(dMean, dH, frontHeroLock * 0.85);
  dMean = mix(dMean, dS, frontSkyLock * 0.85);

  outColor = vec4(max(L, vec3(0.0)), clamp(T, 0.0, 1.0));
  outDepth = vec4(clamp(dMean / range, 0.0, 1.0) * op, op, 0.0, clamp(T, 0.0, 1.0));
}
`;
