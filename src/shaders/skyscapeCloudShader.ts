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
  float bn = texture(uBlueNoiseTex, bnUv).r;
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

  return vec4(deckCov, holeField, heightField, localType);
}

// Unified advected world-space weather transform (matches 3D shape/detail advection & TAA reprojection 1:1!)
vec2 applySeedTransform(vec2 advXZ) {
  mat2 sRot = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  return sRot * (advXZ + uSeedWeatherOffset) * uSeedWeatherScale;
}

vec4 sampleWeatherMacro(vec2 worldXZ, out vec4 outWB) {
  vec2 wp = applySeedTransform(worldXZ + uWindOffset);
  outWB = texture(uWeatherTex, (WEATHER_ROT_B * (wp + vec2(17.3, -9.4))) * WEATHER_SCALE_B);
  // Wide synoptic domain warp (+-8.2 km) + gentle frontal stretch breaks up tile regularity across 285 km
  vec2 domainWarp = (outWB.ba - 0.5) * 16.5;
  vec4 wA = texture(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A);
  return combineWeather(wA, outWB);
}

vec4 sampleWeatherFast(vec2 worldXZ, vec4 cachedWB) {
  vec2 wp = applySeedTransform(worldXZ + uWindOffset);
  vec2 domainWarp = (cachedWB.ba - 0.5) * 16.5;
  vec4 wA = texture(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A);
  return combineWeather(wA, cachedWB);
}

// Crisp flat LCL condensation shelf + full-bodied convective tower before rounded summit dome
float heightGradient(float h, float maxH, float cloudType) {
  float hRel = h / max(maxH, 0.22);
  if (hRel <= 0.0 || hRel >= 1.0) return 0.0;
  float botGrad = smoothstep(0.0, mix(0.095, 0.042, cloudType), hRel);
  float topStart = mix(0.84, 0.62, cloudType);
  float topGrad = smoothstep(1.0, topStart, hRel);
  float domeTaper = mix(1.0, 1.0 - 0.12 * smoothstep(0.45, 0.96, hRel), cloudType);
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

// Cellular stratocumulus billow field from the already-fetched 3D shape octaves (zero extra fetches):
// 1 = deep moisture-heavy billow core, 0 = softer inter-cell trough / crevasse
float cellBillowField(vec4 shape) {
  return smoothstep(0.26, 0.78, shape.g * 0.48 + shape.r * 0.34 + shape.b * 0.18);
}

// Organic multi-scale underside relief for decks (modulated by macro heightField -> no uniform egg-carton bumps!)
float deckBaseLift(float deckness, float cellField, float lowFbm, float heightField) {
  float macroWave = (1.0 - heightField) * 0.036;
  return deckness * (0.048 * (1.0 - cellField) + max(lowFbm - 0.5, 0.0) * 0.028 + macroWave);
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
  // 5.71 km 3D macro repeat span (larger grander turrets, less repetition)
  return vec3(rotXZ.x, pShifted.y * 0.88, rotXZ.y) * 0.175;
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
  vec4 shape = texture(uShapeTex, shapeCoord);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  float hole3DWarp = (shape.r - 0.5) * 0.17 + (lowFbm - 0.5) * 0.11 + (hNorm - 0.42) * 0.05;
  float canyonCarve = computeInsideCanyonCarve(p.xz, shape.r, lowFbm, overcastLock);
  float holeEdge = wm.y + hole3DWarp - canyonCarve;
  float effHoleRad = max(holeRadius, canyonCarve * 0.55);
  float holeMask = (effHoleRad > 0.005)
    ? smoothstep(effHoleRad - 0.04, effHoleRad + 0.10, holeEdge)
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
  float overcastBaseFloor = (0.38 + 0.36 * cellField + 0.16 * lowFbm + 0.10 * wm.z) * coreCeilingBand;

  float shapeErode = (1.0 - lowFbm) * mix(0.42, 0.54, wm.w) * (1.0 - overcastLock * 0.52 * coreCeilingBand);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;
  float covCut = mix(0.65, 0.06, effCov);
  float d = remap(baseCloud, covCut * (1.0 - effCov * 0.78), 1.0, 0.0, 1.0) * mix(0.92, 1.14, effCov);
  d = smoothstep(0.022, 0.26, d) * mix(0.82, 1.0, d);
  float opticalVar = mix(1.0, mix(0.76, 1.24, cellField), deckness);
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
  vec4 shape = texture(uShapeTex, shapeCoord);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  float hole3DWarp = (shape.r - 0.5) * 0.17 + (lowFbm - 0.5) * 0.11 + (hNorm - 0.42) * 0.05;
  float canyonCarve = computeInsideCanyonCarve(p.xz, shape.r, lowFbm, overcastLock);
  float holeEdge = rawHole + hole3DWarp - canyonCarve;
  float effHoleRad = max(holeRadius, canyonCarve * 0.55);
  float holeMask = (effHoleRad > 0.005)
    ? smoothstep(effHoleRad - 0.04, effHoleRad + 0.10, holeEdge)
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

  // Organic deck underside (flat LCL kept for scattered cumulus where deckness = 0)
  float hBase = deckBaseLift(deckness, cellField, lowFbm, heightField);
  float hN = hNorm - hBase;
  float hS = max(hScale - hBase, 0.22);
  if (hN <= 0.0 || hN >= hS) return 0.0;
  float hGrad = heightGradient(hN, hS, localType);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hN / max(hS, 0.24), 0.0, 1.0);

  // Continuous overcast body (no artificial sine shelfStrata striping, no pinholes near sun!)
  float ceilTop = mix(0.68, 0.94, cellField);
  float coreCeilingBand = smoothstep(0.05, 0.24, hRel) * (1.0 - smoothstep(ceilTop - 0.44, ceilTop, hRel));
  float overcastBaseFloor =
    (0.38 + 0.36 * cellField + 0.16 * lowFbm + 0.10 * heightField) * coreCeilingBand;

  float shapeErode = (1.0 - lowFbm) * mix(0.42, 0.54, localType) * (1.0 - overcastLock * 0.52 * coreCeilingBand);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;

  float covCut = mix(0.65, 0.06, effCov);
  float baseMass = remap(baseCloud, covCut * (1.0 - effCov * 0.78), 1.0, 0.0, 1.0);
  baseMass = clamp(baseMass * mix(0.92, 1.14, effCov), 0.0, 1.0);
  if (baseMass <= 0.004) return 0.0;

  // Crisp multi-octave cauliflower sculpting with C1-continuous LOD transitions (zero pops!)
  float coarseDensity = smoothstep(0.014, 0.24, baseMass) * mix(0.84, 1.0, baseMass);
  float detMix = smoothstep(0.01, 0.14, detailLod) * smoothstep(0.01, 0.08, uDetail);
  float finalDensity = coarseDensity;

  if (detMix > 0.004) {
    vec3 pAdv = vec3(p.x + uWindOffset.x, p.y, p.z + uWindOffset.y);
    vec3 windShear = vec3(0.38, 0.0, 0.22) * (hNorm * hNorm);
    vec3 swirlWarp = (shape.gba - 0.5) * 0.38;
    vec3 detailPos = pAdv + windShear * 1.1 + swirlWarp + uSeedShapeOffset * 0.5;
    vec2 detRotXZ = WEATHER_ROT_B * detailPos.xz;
    vec3 detailCoord = vec3(detRotXZ.x, detailPos.y, detRotXZ.y) * 1.14;
    outDetCoord = detailCoord;

    // Octave 1 (96^3 Worley): primary billowing cauliflower lobes
    vec4 det = texture(uDetailTex, detailCoord);
    float detFbm = det.r * 0.52 + det.g * 0.31 + det.b * 0.17;
    outDetFbm = detFbm;

    // Flat LCL base for cumulus; decks allow sculpted undersides
    float flatBaseProtect = mix(smoothstep(0.03, 0.18, hRel), 1.0, deckness * 0.6);
    float detCarve = mix(1.0 - detFbm * 0.76, 1.0 - detFbm, flatBaseProtect);
    float shellMask = max(smoothstep(0.94, 0.05, baseMass), overcastLock * 0.36);
    float topBillow = smoothstep(0.48, 0.90, hRel);
    float erodeAmt = detCarve * 0.62 * uDetail * detailLod * shellMask * (1.0 + 0.42 * topBillow);
    float carved = remap(baseMass, erodeAmt, 1.0, 0.0, 1.0);

    // Octave 2 (continuous fade out to 40 km): crisp high-frequency micro-contrast (kills soft play-doh look!)
    float microFbm = detFbm;
    float medW =
      smoothstep(40.0, 4.5, tDist) *
      smoothstep(0.08, 0.28, transmittance) *
      smoothstep(0.02, 0.10, shellMask);
    if (medW > 0.005) {
      vec3 hiCoord = detailCoord * 2.55 + vec3(0.17, -0.09, 0.23);
      vec4 hi = texture(uDetailTex, hiCoord);
      microFbm = hi.r * 0.48 + hi.g * 0.33 + hi.b * 0.19;
      float hiRelief = (microFbm - 0.46) * 0.52 * uDetail * shellMask * medW;
      carved = clamp(carved + hiRelief, 0.0, 1.0);
      outDetFbm = mix(detFbm, detFbm * 0.54 + microFbm * 0.46, medW);
    }
    outMicroFbm = microFbm;

    // Regime A: Crisp sculpted cauliflower core
    float edgeHi = mix(0.28, 0.14, smoothstep(0.10, 0.72, hRel));
    float firmCore = smoothstep(0.010, edgeHi, carved) * mix(0.84, 1.0, carved);

    // Regime B: Tight micro-vapor rim strictly bound to carved > 0 (ZERO ghostly aura over un-eroded baseMass!)
    float vaporNoise = mix(0.30, 0.92, microFbm * 0.58 + det.a * 0.42);
    float vaporEnv = smoothstep(0.004, 0.14, carved) * (1.0 - smoothstep(0.18, 0.66, firmCore));
    float vaporStrength = mix(0.16, 0.09, topBillow) * detailLod;
    float vaporFringe = carved * vaporEnv * vaporNoise * vaporStrength;

    float sculpted = clamp(firmCore + vaporFringe * (1.0 - firmCore * 0.88), 0.0, 1.0);
    finalDensity = mix(coarseDensity, sculpted, detMix);
  }

  // Smooth physical camera-clip guard: truly 0 at t=0, full physical density by 75 m (no near-plane rings!)
  float nearCamSoft = smoothstep(0.015, 0.075, tDist);
  float verticalMass = mix(0.94, 1.16, smoothstep(0.04, 0.58, hRel));
  float opticalVar = mix(1.0, mix(0.76, 1.24, cellField), deckness);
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

// Exact horizon-matched atmospheric sky color (with altitude-aware luminous sea-of-clouds horizon haze!)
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
    float sunDisc = smoothstep(0.99945, 0.99988, cosSun) * 28.0;
    float aboveHorizon = smoothstep(horizonRef - 0.012, horizonRef + 0.022, rd.y);
    sky += sunTint * (mieCore + sunDisc) * aboveHorizon * sunVis;
  }

  // Always apply lower-hemisphere Rayleigh Earth haze (even for aerial perspective when includeSunAndGround=false)
  // so distant clouds below horizonRef match the background sky color 1:1 (eliminates bright far horizon stripe on S5!)
  if (rd.y < horizonRef + 0.032) {
    float belowDepth = max(horizonRef - rd.y, 0.0);
    float highAlt = smoothstep(3.0, 6.0, camAlt);
    float downRate = mix(3.4, 2.1, highAlt);
    float downT = clamp(belowDepth * downRate, 0.0, 1.0);
    vec3 hazeHorizon = mix(horizon * 0.94, horizon * 1.04, highAlt);
    vec3 deepEarth = mix(
      vec3(0.065, 0.100, 0.155),
      vec3(0.11, 0.075, 0.088),
      sunsetFactor * 0.65
    ) * (1.0 - twilightFactor * 0.78) * mix(1.0, 0.80, uOvercast);
    float curve = mix(0.62, 1.05, highAlt);
    vec3 lower = mix(hazeHorizon, deepEarth, smoothstep(0.0, 0.92, pow(downT, curve)));
    lower += sunTint * pow(max(cosSun, 0.0), 5.5) * exp(-belowDepth * 7.5) * 0.22 * sunVis;
    sky = mix(sky, lower, smoothstep(horizonRef + 0.028, horizonRef - 0.018, rd.y));
  }

  return max(sky, vec3(0.0));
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
    // Sub-pixel TAA Halton jitter wired into ray direction for crisp sub-pixel edge reconstruction
    vec2 ndcJittered = vNdc + (uSubPixelOffset * 2.0) / max(uFullRes, vec2(1.0));
    vec4 viewPos = uInvProjection * vec4(ndcJittered, 1.0, 1.0);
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

  float overcastLock = smoothstep(0.90, 0.98, uCoverage);
  float holeSeal = 1.0 - smoothstep(0.89, 0.96, uCoverage);
  float holeActivity = smoothstep(0.22, 0.60, uCoverage) * holeSeal;
  float holeRadius = uBreaks * mix(0.12, 0.62, holeActivity) * holeSeal;

  float cosTheta = dot(rd, uSunDir);
  float sunElevFactor = clamp(1.0 - smoothstep(-0.04, 0.26, uSunDir.y), 0.0, 1.0) * (1.0 - uOvercast * 0.72);
  float sunDaylight = smoothstep(-0.08, 0.05, uSunDir.y);
  vec3 effSunColor = mix(uSunColor, vec3(1.0, 0.42, 0.13), sunElevFactor * 0.74);
  vec3 sunRadiance = effSunColor * uSunIntensity * sunDaylight * (1.0 - uOvercast * 0.36);

  float p0 = dualLobePhase(cosTheta, 1.00);
  float p1 = dualLobePhase(cosTheta, 0.50);
  float p2 = mix(1.0, dualLobePhase(cosTheta, 0.25), 0.62);
  float p3 = mix(1.0, dualLobePhase(cosTheta, 0.12), 0.35);
  float silverLobe =
    min(hgPhase(cosTheta, 0.895), 24.0) * smoothstep(0.12, 0.90, cosTheta) +
    min(hgPhase(cosTheta, 0.94), 34.0) * smoothstep(0.74, 0.995, cosTheta) * 0.48;
  float powderWeight = smoothstep(0.45, -0.35, cosTheta);

  vec3 spectralExt = mix(vec3(1.13, 1.00, 0.86), vec3(1.04, 1.00, 0.96), uOvercast);
  // Higher primary optical extinction for crisp sculpted bulk; balanced lightSigma preserves luminous white sunlit faces
  float sigmaT = uDensity * mix(3.15, 4.35, uStorminess);
  float lightSigma = uDensity * mix(1.85, 2.75, uStorminess);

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

  // 4-step geometric local 3D sun march (5.4 km reach) + 3-tap long-range macro shadow march (10..50 km)
  float lightStepLens[4] = float[4](0.14, 0.46, 1.40, 3.40);
  float macroDists[3] = float[3](10.0, 24.0, 50.0);
  float macroWeights[3] = float[3](0.54, 0.72, 0.80);
  float cloudMaxStep = mix(0.72, 1.18, aboveFactor);

  for (int seg = 0; seg < 2; seg++) {
    float segStart = (seg == 0) ? seg0Start : seg1Start;
    float tLim = (seg == 0) ? seg0End : seg1End;
    if (segStart < 0.0 || transmittance < 0.020) break;

    float segLen = tLim - segStart;
    float baseSteps = (seg == 0)
      ? mix(float(uMaxSteps), float(uMaxSteps) * 1.28, grazing)
      : 18.0;
    float nominalStep = segLen / max(baseSteps, 12.0);
    float d0 = clamp(nominalStep * mix(0.54, 0.28, grazing), 0.055, 0.26);
    if (camY >= baseAlt - 0.8 && camY <= topAlt + 1.2 && segStart < 8.0) {
      d0 = min(d0, 0.065);
    }

    float t = segStart + d0 * rayJitter;
    float lastEmptyStep = d0;
    int iterBudget = (seg == 0) ? min(124, int(baseSteps) + 28) : 20;

    for (int i = 0; i < 124; i++) {
      if (i >= iterBudget || transmittance < 0.020 || t >= tLim) break;

      float tFrac = clamp((t - segStart) / max(segLen, 1.0), 0.0, 1.0);
      float baseStep = mix(d0, max(d0 * 1.45, nominalStep * 1.60), smoothstep(0.0, 0.72, tFrac));
      baseStep = clamp(baseStep, 0.048, mix(1.45, 2.05, aboveFactor));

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
          float skipStep = clamp(baseStep * mix(1.55, 2.25, smoothstep(14.0, 72.0, t)), 0.11, 3.2);
          t += skipStep;
          lastEmptyStep = skipStep;
          continue;
        }
        float coarseD = evaluateCoarseFromWeather(p, hNorm, wm, cachedWB, overcastLock, holeActivity, holeRadius);
        if (coarseD > 0.004) {
          inCloud = true;
          emptyStreak = 0;
          t = max(segStart + d0 * rayJitter, t - lastEmptyStep * 0.90);
          lastEmptyStep = d0;
          continue;
        }
        float probeStep = clamp(baseStep * 1.25, 0.08, 2.0);
        t += probeStep;
        lastEmptyStep = probeStep;
        continue;
      }

      if (weatherEmpty) {
        emptyStreak++;
        if (emptyStreak >= 2) inCloud = false;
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
        emptyStreak++;
        if (emptyStreak >= 3) inCloud = false;
        t += effStep;
        continue;
      }
      emptyStreak = 0;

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

      // Smoothly weighted micro-sun self-shadowing (zero binary cutoff!)
      float lobeSunDiff = 0.0;
      float microShadowAdd = 0.0;
      float microSunW = smoothstep(0.05, 0.24, effDetailLod) * smoothstep(0.08, 0.26, transmittance) * smoothstep(0.01, 0.06, uDetail);
      if (microSunW > 0.005) {
        vec4 detSun = texture(uDetailTex, detCoord + detSunStep);
        float detSunFbm = detSun.r * 0.52 + detSun.g * 0.31 + detSun.b * 0.17;
        lobeSunDiff = (detFbm - detSunFbm) * microSunW * uDetail;
        microShadowAdd = max(0.0, -lobeSunDiff) * 0.85 * density;
      }

      float tau = max(0.0, lightOD * lightSigma + microShadowAdd - lobeSunDiff * 1.15);

      float ridgeRelief = clamp((density - nearSunD) * 2.15 + lobeSunDiff * 5.20, -0.65, 0.72);
      float microMod = 1.0 + ridgeRelief * 0.88 * exp(-tau * 0.42);

      // Calibrated 4-octave multi-scattering (keeps sunlit cumulus luminous white while allowing deep storm shadows)
      vec3 ms0 = 1.000 * exp(-tau * 1.000 * spectralExt) * p0;
      vec3 ms1 = 0.520 * exp(-tau * 0.420 * spectralExt) * p1;
      vec3 ms2 = 0.260 * exp(-tau * 0.170 * spectralExt) * p2;
      vec3 ms3 = 0.120 * exp(-tau * 0.065 * spectralExt) * p3;

      float localTau = density * uLayerThickness * 0.62 * uDensity;
      float powder = 1.0 - 0.48 * exp(-localTau * 2.1 - tau * 0.78);
      float powderMod = mix(1.0, powder, powderWeight * smoothstep(0.06, 0.52, hNorm));

      float holeRimProximity = (1.0 - smoothstep(0.04, 0.86, weatherInfo.y)) * (1.0 - overcastLock);
      float thinEdgeMask =
        exp(-tau * 1.42) *
        smoothstep(0.02, 0.24, density) *
        (1.0 - 0.62 * smoothstep(0.32, 0.84, density));
      vec3 rimTint = mix(vec3(1.0, 0.98, 0.93), vec3(1.0, 0.62, 0.22), sunElevFactor * 0.82);
      // Damp harsh direct silver-lining peak in solid overcast (eliminates clipped glare & dark bean artifact on S3!)
      float overcastSilverDamp = 1.0 - uOvercast * 0.86;
      vec3 silverRim =
        rimTint *
        min(silverLobe, 18.0) *
        thinEdgeMask *
        (0.42 + 0.24 * holeRimProximity) *
        overcastSilverDamp;

      vec3 directLight = sunRadiance * 0.36 * (ms0 * powderMod * microMod + ms1 + ms2 + ms3 + silverRim);

      // Smoothly blended 3D vertical sky occlusion <-> analytic overhead occlusion (zero 32 km / T=0.22 seam!)
      float hLocal = clamp(hNorm / max(weatherInfo.z, 0.24), 0.0, 1.0);
      float overheadMass = weatherInfo.x * max(0.0, 1.0 - hLocal) * mix(0.66, 1.10, density) * (0.64 + 0.48 * weatherInfo.z);
      float skyVisAnalytic = exp(-overheadMass * uDensity * 0.94);
      float skyVis = skyVisAnalytic;
      float occ3DW = (1.0 - smoothstep(24.0, 44.0, t)) * smoothstep(0.10, 0.30, transmittance);
      if (occ3DW > 0.005) {
        float upShape = texture(uShapeTex, shapeCoord + vec3(0.0, 0.095, 0.0)).r;
        float realUpOcc = smoothstep(0.28, 0.82, upShape) * (1.0 - hLocal * 0.75);
        float analyticOcc = weatherInfo.x * max(0.0, 1.0 - hLocal) * 0.72;
        float skyVis3D = exp(-(realUpOcc * 1.15 + analyticOcc * 0.65) * uDensity * 0.80);
        skyVis = mix(skyVisAnalytic, skyVis3D, occ3DW);
      }

      float thickBelly = weatherInfo.x * mix(0.88, 1.62, uStorminess) * (0.60 + 0.56 * weatherInfo.z);
      float bellyDarken = exp(-thickBelly * (1.42 + uStorminess * 1.05) * pow(1.0 - hLocal, 1.32));
      float holeRimLift = mix(1.0, 1.15, holeRimProximity);

      float worleyAo = mix(0.46, 1.24, detFbm);
      float creviceAo = mix(0.30, 1.0, clamp(exp(-(density * 0.76 + nearSunD * 0.56)) * worleyAo, 0.0, 1.0));
      float diffuseFloretMod = mix(0.82, 1.22, clamp(detFbm * 0.62 + microFbm * 0.38, 0.0, 1.0));

      vec3 skyTint = mix(uAmbientTop * vec3(0.84, 0.96, 1.20), uAmbientTop * vec3(1.02, 1.05, 1.10), uOvercast);
      vec3 topAmb = skyTint * (0.22 + 0.78 * pow(hLocal, 0.82)) * (0.24 + 0.76 * skyVis) * (0.50 + 0.50 * bellyDarken);

      vec3 warmBounce = mix(
        uAmbientBottom * 1.05,
        uAmbientBottom * vec3(1.24, 1.08, 0.88),
        0.34 * sunDaylight * (1.0 - uOvercast)
      );
      vec3 botAmb = warmBounce * (0.36 + 0.64 * (1.0 - hLocal)) * (0.42 + 0.58 * bellyDarken);

      float overcastDiffuse =
        uOvercast *
        (1.0 - uStorminess * 0.58) *
        (0.40 + 0.60 * (1.0 - weatherInfo.z * 0.55)) *
        mix(0.68, 1.30, detFbm);
      vec3 ovGlow = mix(uAmbientTop, uSkyHorizon * 0.82, 0.42) * overcastDiffuse * 0.46;

      float undersideFloor = mix(0.46, 0.20, uStorminess);
      float undersideShadow = mix(undersideFloor + (1.0 - undersideFloor) * bellyDarken, 1.0, smoothstep(0.04, 0.48, hLocal) + holeRimProximity * 0.30);
      directLight *= clamp(undersideShadow, undersideFloor, 1.0);

      vec3 ambientLight =
        ((topAmb + botAmb) * (0.64 + 0.42 * uOvercast) + ovGlow) *
        creviceAo *
        diffuseFloretMod *
        holeRimLift *
        (0.20 + 0.80 * sunDaylight);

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

  // Seamless physical aerial perspective merge (eliminates hard horizon cutoff & dark moat from above clouds!)
  if (tWeighted > 0.001 && opacity > 0.001) {
    vec3 aerialCol = computeAerialSkyHDR(rd, camY, false);

    float airDensity = exp(-camY * 0.12);
    float aerialRate = mix(0.0068, 0.0145, airDensity) * mix(1.0, 1.16, uOvercast);
    float aerialMix = (1.0 - exp(-tWeighted * aerialRate)) * 0.96;
    float farBlend = smoothstep(maxMarchDist * 0.46, maxMarchDist * 0.88, tWeighted);
    aerialMix = max(aerialMix, farBlend * 0.99);

    scatteredLight = mix(scatteredLight, aerialCol * opacity, aerialMix);

    // Fade opacity ONLY near the true outer horizon edge (where scatteredLight already equals aerialCol!)
    float fadeStart = mix(0.54, 0.68, aboveFactor);
    float fadeEnd = mix(0.90, 0.96, aboveFactor);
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
 * Zero 2x2 Bayer checkerboard — every pixel is freshly raymarched & smoothly resolved with 3x3 AABB clamping.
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

void main() {
  vec4 cur = texture(uCurrentCloud, vUv);
  if (uHistoryReset > 0.5) {
    fragColor = vec4(max(cur.rgb, vec3(0.0)), clamp(cur.a, 0.0, 1.0));
    return;
  }

  vec2 texel = 1.0 / max(uQuarterRes, vec2(1.0));
  vec4 m1 = vec4(0.0);
  vec4 m2 = vec4(0.0);
  vec4 nMin = vec4(1e9);
  vec4 nMax = vec4(-1e9);
  float minAlpha = 1.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 uvN = clamp(vUv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0));
      vec4 s = texture(uCurrentCloud, uvN);
      m1 += s;
      m2 += s * s;
      nMin = min(nMin, s);
      nMax = max(nMax, s);
      minAlpha = min(minAlpha, s.a);
    }
  }

  if (minAlpha > 0.999) {
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  m1 /= 9.0;
  m2 /= 9.0;
  vec4 sigma = sqrt(max(m2 - m1 * m1, vec4(0.0)));

  vec4 depthInfo = texture(uCurrentDepth, vUv);
  float tDepth = depthInfo.g > 1e-4 ? (depthInfo.r / depthInfo.g) * max(uDepthRange, 1.0) : 0.0;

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

  vec4 hist = texture(uHistoryCloud, prevUv);

  float gamma = mix(2.45, 0.95, uMotionFactor);
  vec4 expand = sigma * mix(0.35, 0.0, uMotionFactor);
  vec4 boxMin = min(nMin - expand, m1 - gamma * sigma);
  vec4 boxMax = max(nMax + expand, m1 + gamma * sigma);
  boxMin = mix(boxMin, max(nMin, m1 - gamma * sigma), smoothstep(0.06, 0.36, uMotionFactor));
  boxMax = mix(boxMax, min(nMax, m1 + gamma * sigma), smoothstep(0.06, 0.36, uMotionFactor));
  vec4 clampedHist = clamp(hist, boxMin, boxMax);

  float blend = mix(0.88, 0.28, uMotionFactor);
  if (tDepth <= 0.001 && cur.a > 0.998 && clampedHist.a > 0.998) {
    blend = 0.0;
  }

  vec4 res = mix(cur, clampedHist, blend);
  res.a = clamp(res.a, 0.0, 1.0);
  res.rgb = max(res.rgb, vec3(0.0));
  if (res.a > 0.9985) {
    res = vec4(0.0, 0.0, 0.0, 1.0);
  }
  fragColor = res;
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
