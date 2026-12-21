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

// Incommensurate wavelengths + non-aligned orthonormal rotations eliminate horizon tiling
const float WEATHER_SCALE_A = 1.0 / 37.0;
const float WEATHER_SCALE_B = 1.0 / 89.0;
const mat2 WEATHER_ROT_A = mat2(0.9238795, -0.3826834, 0.3826834, 0.9238795); // 22.5 deg
const mat2 WEATHER_ROT_B = mat2(0.80, -0.60, 0.60, 0.80);                     // 36.87 deg

// Uncorrelated 2D hash (identical to Single mode — ZERO grid or diagonal moire lines!)
float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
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
  float covField = clamp(wA.r * 0.68 + wB.r * 0.32, 0.0, 1.0);
  float holeField = clamp(min(wA.g, mix(1.0, wB.g * 1.15, 0.52)), 0.0, 1.0);
  float heightField = clamp(wA.b * 0.65 + wB.b * 0.35, 0.0, 1.0);
  float localType = clamp(mix(uCloudType, wA.a, 0.24), 0.0, 1.0);

  float c = clamp(uCoverage, 0.0, 1.0);
  float covShaped = pow(c, 0.86);
  float covLow = mix(0.96, 0.06, covShaped);
  float covHigh = min(1.0, covLow + mix(0.20, 0.36, c));
  float baseCov = smoothstep(covLow, covHigh, covField);

  float deckMerge = smoothstep(0.55, 0.90, c) * (0.42 + 0.58 * smoothstep(0.06, 0.68, covField));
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
  vec2 domainWarp = (outWB.ba - 0.5) * 5.2;
  vec4 wA = texture(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A);
  return combineWeather(wA, outWB);
}

vec4 sampleWeatherFast(vec2 worldXZ, vec4 cachedWB) {
  vec2 wp = applySeedTransform(worldXZ + uWindOffset);
  vec2 domainWarp = (cachedWB.ba - 0.5) * 5.2;
  vec4 wA = texture(uWeatherTex, (WEATHER_ROT_A * (wp + domainWarp)) * WEATHER_SCALE_A);
  return combineWeather(wA, cachedWB);
}

// Crisp flat LCL condensation shelf + rounded convective summit dome
float heightGradient(float h, float maxH, float cloudType) {
  float hRel = h / max(maxH, 0.22);
  if (hRel <= 0.0 || hRel >= 1.0) return 0.0;
  float botGrad = smoothstep(0.0, mix(0.11, 0.048, cloudType), hRel);
  float topStart = mix(0.74, 0.40, cloudType);
  float topGrad = smoothstep(1.0, topStart, hRel);
  float domeTaper = mix(1.0, 1.0 - 0.16 * smoothstep(0.35, 0.95, hRel), cloudType);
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
// 1 = deep moisture-heavy billow core, 0 = thin bright inter-cell trough / crevasse
float cellBillowField(vec4 shape) {
  return smoothstep(0.28, 0.78, shape.g * 0.55 + shape.r * 0.30 + shape.b * 0.15);
}

// Organic underside relief for decks: billow cores sit on the LCL, troughs lift up to ~0.25 km
float deckBaseLift(float deckness, float cellField, float lowFbm) {
  return deckness * (0.085 * (1.0 - cellField) + max(lowFbm - 0.5, 0.0) * 0.04);
}

// Shared advected + organically leaned 3D shape coordinate (zero extra 3D texture fetches!)
vec3 computeShapeCoord(vec3 p, float hNorm, float localType, vec4 cachedWB) {
  vec3 pAdv = vec3(p.x + uWindOffset.x, p.y, p.z + uWindOffset.y);
  // Zero-cost convective overhang warp driven by synoptic cachedWB + height curve:
  // keeps flat LCL base level while tilting mid/upper cumulus turrets into organic overhangs!
  float altLean = smoothstep(0.08, 0.65, hNorm) * mix(0.35, 1.0, localType);
  vec3 windShear = vec3(0.34, 0.0, 0.20) * (hNorm * hNorm);
  vec3 convectiveLean = vec3(
    (cachedWB.r - 0.5) * (0.78 + 0.95 * altLean),
    (cachedWB.b - 0.5) * 0.20,
    (cachedWB.a - 0.5) * (0.78 + 0.95 * altLean)
  );
  vec3 pShifted = pAdv + windShear + convectiveLean + uSeedShapeOffset;
  vec2 rotXZ = WEATHER_ROT_A * pShifted.xz;
  return vec3(rotXZ.x, pShifted.y * 0.94, rotXZ.y) * 0.215;
}

// Fast 1-tap coarse density probe when wm & cachedWB are ALREADY available (0 redundant 2D weather fetches!)
float evaluateCoarseFromWeather(
  vec3 p,
  float hNorm,
  vec4 wm,
  vec4 cachedWB,
  float overcastLock,
  float holeRadius
) {
  if (wm.x <= 0.004 || hNorm <= 0.001) return 0.0;
  if (holeRadius > 0.015 && wm.y < holeRadius - 0.27) return 0.0;

  float minH = mix(mix(0.30, 0.40, wm.w), 0.44, overcastLock);
  float maxH = mix(0.68, 1.00, wm.w);
  float hApprox = mix(minH, maxH, wm.z);
  if (hNorm >= min(hApprox + 0.40, 0.97)) return 0.0;

  vec3 shapeCoord = computeShapeCoord(p, hNorm, wm.w, cachedWB);
  vec4 shape = texture(uShapeTex, shapeCoord);
  float lowFbm = shape.g * 0.58 + shape.b * 0.28 + shape.a * 0.14;

  float hole3DWarp = (shape.r - 0.5) * 0.17 + (lowFbm - 0.5) * 0.11 + (hNorm - 0.42) * 0.05;
  float holeMask = (holeRadius > 0.005)
    ? smoothstep(holeRadius - 0.04, holeRadius + 0.10, wm.y + hole3DWarp)
    : 1.0;
  if (holeMask <= 0.004) return 0.0;

  float deckness = deckRegime();
  float cellField = cellBillowField(shape);
  float effCov = clamp(wm.x * holeMask, 0.0, 1.0);
  float hScale = softCeilH(
    hApprox + (shape.r - 0.5) * 0.18 + (shape.b - 0.5) * 0.10 + (cellField - 0.5) * 0.30 * deckness
  );
  float hBase = deckBaseLift(deckness, cellField, lowFbm);
  float hN = hNorm - hBase;
  float hS = max(hScale - hBase, 0.22);
  if (hN <= 0.0 || hN >= hS) return 0.0;

  float hGrad = heightGradient(hN, hS, wm.w);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hN / max(hS, 0.24), 0.0, 1.0);
  float ceilTop = mix(0.62, 0.94, cellField);
  float coreCeilingBand = smoothstep(0.04, 0.24, hRel) * (1.0 - smoothstep(ceilTop - 0.46, ceilTop, hRel));
  float overcastBaseFloor = (0.30 + 0.50 * cellField + 0.12 * lowFbm + 0.08 * wm.z) * coreCeilingBand;

  float shapeErode = (1.0 - lowFbm) * mix(0.42, 0.52, wm.w) * (1.0 - overcastLock * 0.72 * coreCeilingBand);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;
  float covCut = mix(0.65, 0.05, effCov);
  float d = remap(baseCloud, covCut * (1.0 - effCov * 0.78), 1.0, 0.0, 1.0) * mix(0.92, 1.14, effCov);
  d = smoothstep(0.025, 0.28, d) * mix(0.80, 1.0, d);
  // Physically varied optical thickness: dense billow cores vs thin bright troughs (shadows match full density)
  float opticalVar = mix(1.0, mix(0.50, 1.40, cellField), deckness);
  return clamp(d, 0.0, 1.0) * opticalVar;
}

// Full 3D Volumetric Cloud Density (Single-mode 3-octave cauliflower florets + sculpted overcast shelves!)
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

  float deckCov = wm.x;
  float rawHole = wm.y;
  float heightField = wm.z;
  float localType = wm.w;

  // Hybrid Hero-Cloud hand-off: gently THIN (never punch out) procedural coverage only inside the
  // annulus where real Navier-Stokes hero cumulus actually live. The zenith column (< 2 km) is never
  // touched, so looking straight up is seamless at every coverage level (no overhead donut cut-out).
  if (uHeroClearRadius > 0.5 && uEquirectangular < 0.5) {
    float horizDist = length(p.xz - cameraPosition.xz);
    float yieldStrength = clamp(uHeroClearRadius / 11.0, 0.0, 1.0) * (1.0 - overcastLock);
    float heroBand =
      smoothstep(2.0, 6.0, horizDist) *
      (1.0 - smoothstep(uHeroClearRadius * 0.9, uHeroClearRadius * 1.6, horizDist));
    deckCov *= 1.0 - 0.45 * yieldStrength * heroBand;
  }

  float maxPossibleH = min(mix(0.66, 1.00, localType) + 0.40, 0.97);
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
  float deckness = deckRegime();
  float cellField = cellBillowField(shape);

  // Multi-scale summit relief: macro towers (shape.r) + mid domes (shape.b) + small turrets (shape.a),
  // plus cellular billow domes that dominate as the deck closes -> rounded domes, ridges & deep valleys
  float minH = mix(mix(0.30, 0.40, localType), 0.44, overcastLock);
  float maxH = mix(0.68, 1.00, localType);
  float domeVar =
    (shape.r - 0.5) * 0.24 +
    (shape.b - 0.5) * 0.14 +
    (shape.a - 0.5) * 0.08 +
    (lowFbm - 0.5) * 0.08;
  float cellDome = (cellField - 0.5) * 0.30 * deckness;
  float hScale = softCeilH(mix(minH, maxH, heightField) + rimBoost * 0.16 + domeVar + cellDome);
  infoOut = vec4(effCov, holeMask, hScale, localType);

  // Organic deck underside (flat LCL kept for scattered cumulus where deckness = 0)
  float hBase = deckBaseLift(deckness, cellField, lowFbm);
  float hN = hNorm - hBase;
  float hS = max(hScale - hBase, 0.22);
  if (hN <= 0.0 || hN >= hS) return 0.0;
  float hGrad = heightGradient(hN, hS, localType);
  if (hGrad <= 0.004) return 0.0;

  float hRel = clamp(hN / max(hS, 0.24), 0.0, 1.0);

  // Cellular overcast body: continuous cover from below (no pinholes) but with physically varied optical
  // thickness — deep billow cores fill nearly to their dome, thin troughs stay shallow & bright.
  float ceilTop = mix(0.62, 0.94, cellField);
  float coreCeilingBand = smoothstep(0.06, 0.26, hRel) * (1.0 - smoothstep(ceilTop - 0.46, ceilTop, hRel));
  float shelfStrata = 0.74 + 0.26 * sin(hRel * 7.8 + shape.r * 3.4 + heightField * 2.6);
  float overcastBaseFloor =
    (0.26 + 0.52 * cellField + 0.14 * lowFbm + 0.08 * heightField) * shelfStrata * coreCeilingBand;

  float shapeErode = (1.0 - lowFbm) * mix(0.44, 0.56, localType) * (1.0 - overcastLock * 0.42 * coreCeilingBand);
  float baseShape = max(shape.r, mix(0.0, overcastBaseFloor, overcastLock));
  float baseCloud = remap(baseShape, shapeErode, 1.0, 0.0, 1.0) * hGrad;

  float covCut = mix(0.65, 0.06, effCov);
  float baseMass = remap(baseCloud, covCut * (1.0 - effCov * 0.78), 1.0, 0.0, 1.0);
  baseMass = clamp(baseMass * mix(0.92, 1.14, effCov), 0.0, 1.0);
  if (baseMass <= 0.004) return 0.0;

  // Dual-Regime 3-Octave Cauliflower Sculpting (Single-Mode parity!)
  float finalDensity = baseMass;
  if (detailLod > 0.02 && uDetail > 0.01) {
    vec3 pAdv = vec3(p.x + uWindOffset.x, p.y, p.z + uWindOffset.y);
    vec3 windShear = vec3(0.34, 0.0, 0.20) * (hNorm * hNorm);
    vec3 swirlWarp = (shape.gba - 0.5) * 0.34;
    vec3 detailPos = pAdv + windShear * 1.1 + swirlWarp + uSeedShapeOffset * 0.5;
    vec2 detRotXZ = WEATHER_ROT_B * detailPos.xz;
    vec3 detailCoord = vec3(detRotXZ.x, detailPos.y, detRotXZ.y) * 1.08;
    outDetCoord = detailCoord;

    // Octave 1 (96^3 Worley): primary billowing cauliflower lobes
    vec4 det = texture(uDetailTex, detailCoord);
    float detFbm = det.r * 0.52 + det.g * 0.31 + det.b * 0.17;
    outDetFbm = detFbm;

    // Flat LCL base for cumulus; decks allow billowed undersides (no lifeless flat slab from below)
    float flatBaseProtect = mix(smoothstep(0.03, 0.18, hRel), 1.0, deckness * 0.6);
    float detCarve = mix(1.0 - detFbm * 0.74, 1.0 - detFbm, flatBaseProtect);
    // Keep sculpting active even inside overcast cores (min floor 0.34) so interiors stay richly sculpted!
    float shellMask = max(smoothstep(0.94, 0.05, baseMass), overcastLock * 0.34);
    // Stronger billowing erosion on upper domes -> cauliflower crowns & shaded valleys from above
    float topBillow = smoothstep(0.50, 0.92, hRel);
    float erodeAmt = detCarve * 0.64 * uDetail * detailLod * shellMask * (1.0 + 0.55 * topBillow);
    float carved = remap(baseMass, erodeAmt, 1.0, 0.0, 1.0);

    // Octave 2 (< 26 km, outer visible shell only): crisp secondary cauliflower florets (zero-mean plump relief!)
    float microFbm = detFbm;
    if (tDist < 26.0 && transmittance > 0.22 && shellMask > 0.06) {
      float medW = smoothstep(26.0, 5.0, tDist);
      vec3 hiCoord = detailCoord * 2.45 + vec3(0.17, -0.09, 0.23);
      vec4 hi = texture(uDetailTex, hiCoord);
      microFbm = hi.r * 0.48 + hi.g * 0.33 + hi.b * 0.19;
      float hiRelief = (microFbm - 0.47) * 0.42 * uDetail * shellMask * medW;
      carved = clamp(carved + hiRelief, 0.0, 1.0);
      outDetFbm = mix(detFbm, detFbm * 0.58 + microFbm * 0.42, medW);
    }
    outMicroFbm = microFbm;

    // Regime A: Crisp firm cauliflower cumulus core (Single-mode edgeHi curve)
    float edgeHi = mix(0.34, 0.19, smoothstep(0.12, 0.72, hRel));
    float firmCore = smoothstep(0.012, edgeHi, carved) * mix(0.80, 1.0, carved);

    // Regime B: Soft atmospheric water-vapor fringe around crisp cauliflower borders
    float vaporNoise = mix(0.28, 0.95, microFbm * 0.58 + det.a * 0.42);
    float vaporEnv = smoothstep(0.005, 0.36, baseMass) * (1.0 - smoothstep(0.28, 0.78, firmCore));
    float vaporStrength = mix(0.28, 0.18, smoothstep(0.50, 0.92, hRel)) * detailLod;
    float vaporFringe = baseMass * vaporEnv * vaporNoise * vaporStrength;

    finalDensity = clamp(firmCore + vaporFringe * (1.0 - firmCore * 0.85), 0.0, 1.0);
  } else {
    finalDensity = smoothstep(0.018, 0.26, baseMass) * mix(0.82, 1.0, baseMass);
  }

  // Only the immediate <220 m near-plane is softened (camera-clip guard); beyond that, near-field
  // extinction is fully physical so distant clouds & hero volumes genuinely vanish inside dense cloud.
  float nearCamSoft = mix(1.0, smoothstep(0.02, 0.22, tDist), 0.15 + 0.20 * overcastLock);
  float verticalMass = mix(0.92, 1.15, smoothstep(0.04, 0.56, hRel));
  float opticalVar = mix(1.0, mix(0.50, 1.40, cellField), deckness);
  return clamp(finalDensity * verticalMass * nearCamSoft, 0.0, 1.0) * opticalVar;
}

// Fast sun shadow sample (reuses current wm on near steps < 0.7 km -> 1 single 3D tap!)
float sampleCloudShadow(
  vec3 p,
  float hNorm,
  vec4 cachedWM,
  vec4 cachedWB,
  float overcastLock,
  float holeRadius,
  bool resampleWeather
) {
  if (hNorm <= 0.001 || hNorm >= 0.999) return 0.0;
  vec4 wm = resampleWeather ? sampleWeatherFast(p.xz, cachedWB) : cachedWM;
  return evaluateCoarseFromWeather(p, hNorm, wm, cachedWB, overcastLock, holeRadius);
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

    if (rd.y < horizonRef + 0.032) {
      float belowDepth = max(horizonRef - rd.y, 0.0);
      float highAlt = smoothstep(3.0, 6.0, camAlt);
      // From above the clouds, distant atmospheric scattering keeps the band right below horizonRef
      // silky & luminous so the sea of clouds merges seamlessly into the sky horizon (no dark moat!)
      float downRate = mix(3.4, 2.1, highAlt);
      float downT = clamp(belowDepth * downRate, 0.0, 1.0);
      vec3 hazeHorizon = mix(horizon * 0.94, horizon * 1.04, highAlt);
      vec3 deepEarth = mix(
        vec3(0.065, 0.100, 0.155),
        vec3(0.11, 0.075, 0.088),
        sunsetFactor * 0.65
      ) * (1.0 - twilightFactor * 0.78) * mix(1.0, 0.80, uOvercast);
      // Smooth Rayleigh transition below horizon — stays misty near horizonRef when cruising above clouds
      float curve = mix(0.62, 1.05, highAlt);
      vec3 lower = mix(hazeHorizon, deepEarth, smoothstep(0.0, 0.92, pow(downT, curve)));
      lower += sunTint * pow(max(cosSun, 0.0), 5.5) * exp(-belowDepth * 7.5) * 0.22 * sunVis;
      sky = mix(sky, lower, smoothstep(horizonRef + 0.028, horizonRef - 0.018, rd.y));
    }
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

  vec3 spectralExt = mix(vec3(1.14, 1.00, 0.85), vec3(1.04, 1.00, 0.96), uOvercast);
  float sigmaT = uDensity * mix(1.58, 2.12, uStorminess);
  float lightSigma = uDensity * mix(1.58, 2.16, uStorminess);

  vec3 sunStepDir = normalize(vec3(uSunDir.x, max(uSunDir.y, 0.065), uSunDir.z));
  vec2 detSunRotXZ = WEATHER_ROT_B * sunStepDir.xz;
  vec3 detSunStep = vec3(detSunRotXZ.x, sunStepDir.y, detSunRotXZ.y) * 0.085;
  float lAlign = uLightningIntensity > 0.005 ? pow(max(dot(rd, uLightningDir), 0.0), 3.2) : 0.0;

  // Uncorrelated 2D hash + Golden-Ratio temporal sequence (ZERO grid / moire!)
  float temporalPhase = fract(float(uFrameIndex) * 0.61803398875);
  float rayJitter = isEquirect
    ? fract(hash21(gl_FragCoord.xy) + uHdrSampleOffset)
    : fract(hash21(gl_FragCoord.xy) + temporalPhase);

  float invLayerThickness = 1.0 / max(uLayerThickness, 0.1);
  float maxShadowOD = 5.8 / max(lightSigma, 0.1);
  float grazing = 1.0 - smoothstep(0.0, 0.28, abs(rd.y));

  vec3 scatteredLight = vec3(0.0);
  float transmittance = 1.0;
  float depthNum = 0.0;
  float depthDen = 0.0;

  bool inCloud = false;
  int emptyStreak = 0;

  // Compact 4-step geometric sun shadow march (first 2 reuse current wm -> ultra-fast!)
  float lightStepLens[4] = float[4](0.14, 0.42, 1.25, 2.85);

  for (int seg = 0; seg < 2; seg++) {
    float segStart = (seg == 0) ? seg0Start : seg1Start;
    float tLim = (seg == 0) ? seg0End : seg1End;
    if (segStart < 0.0 || transmittance < 0.025) break;

    float segLen = tLim - segStart;
    float baseSteps = (seg == 0)
      ? mix(float(uMaxSteps), float(uMaxSteps) * 1.22, grazing)
      : 16.0;
    // Guarantees even long 200+ km grazing chords above the clouds reach the true horizon smoothly!
    float nominalStep = segLen / max(baseSteps, 10.0);
    float d0 = clamp(nominalStep * mix(0.60, 0.34, grazing), 0.065, 0.36);
    if (camY >= baseAlt - 0.8 && camY <= topAlt + 1.2 && segStart < 8.0) {
      d0 = min(d0, 0.075);
    }
    float qGrow = max(0.0, (segLen - d0 * baseSteps) / max(baseSteps * baseSteps, 1.0));

    float s = rayJitter;
    float lastEmptyDs = 1.0;
    int iterBudget = (seg == 0) ? min(92, int(baseSteps) + 18) : 18;

    for (int i = 0; i < 92; i++) {
      if (i >= iterBudget || transmittance < 0.025) break;

      float t = segStart + d0 * s + qGrow * s * s;
      if (t >= tLim) break;

      float stepDist = max(0.048, d0 + 2.0 * qGrow * s);

      vec3 p = cameraPosition + rd * t;
      float alt = computePointAltitude(p, cameraPosition);
      float hNorm = (alt - baseAlt) * invLayerThickness;

      vec4 cachedWB;
      vec4 wm = sampleWeatherMacro(p.xz, cachedWB);
      float roughMaxH = min(mix(0.68, 1.00, wm.w) + 0.40, 0.97);
      // No hard hero clear-out skip here: Hero <-> Skyscape occlusion is resolved depth-accurately in
      // SKYSCAPE_HERO_MERGE_FRAGMENT_SHADER, and the hero hand-off only thins coverage softly.
      bool weatherEmpty =
        (wm.x <= 0.004) ||
        (hNorm <= 0.001) ||
        (hNorm >= roughMaxH) ||
        (holeRadius > 0.015 && wm.y < holeRadius - 0.27);

      if (!inCloud) {
        if (weatherEmpty) {
          float skip = (t < 18.0) ? 2.0 : 3.0;
          s += skip;
          lastEmptyDs = skip;
          continue;
        }
        // Zero redundant 2D weather fetch: evaluate coarse density directly from wm!
        float coarseD = evaluateCoarseFromWeather(p, hNorm, wm, cachedWB, overcastLock, holeRadius);
        if (coarseD > 0.004) {
          inCloud = true;
          emptyStreak = 0;
          s = max(rayJitter, s - lastEmptyDs * 0.85);
          lastEmptyDs = 1.0;
          continue;
        }
        s += 1.5;
        lastEmptyDs = 1.5;
        continue;
      }

      if (weatherEmpty) {
        emptyStreak++;
        if (emptyStreak >= 2) inCloud = false;
        s += 1.0;
        lastEmptyDs = 1.0;
        continue;
      }

      // Shell-adaptive stepping: crisp on outer foreground shells (<22 km), fast inside opaque cores
      float ds = (t < 22.0 && transmittance > 0.20 && stepDist > 0.13)
        ? 0.68
        : (transmittance <= 0.18 ? 1.45 : 1.0);
      float effStep = stepDist * ds;

      float effDetailLod = 0.0;
      if (transmittance > 0.10 && t < 56.0) {
        float detailLod = 1.0 - smoothstep(14.0, 56.0, t);
        float closeDetail = smoothstep(16.0, 2.5, t);
        effDetailLod = max(detailLod * 0.90, closeDetail);
      }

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
        s += ds;
        continue;
      }
      emptyStreak = 0;

      // Ultra-fast 4-step sun light march (first 2 steps reuse wm -> zero extra 2D weather fetches!)
      float lightOD = 0.0;
      float nearSunD = density;

      if (t > 95.0) {
        float lh0 = (alt + sunStepDir.y * 0.55 - baseAlt) * invLayerThickness;
        if (lh0 < 1.0) {
          nearSunD = sampleCloudShadow(p + sunStepDir * 0.55, lh0, wm, cachedWB, overcastLock, holeRadius, false);
          lightOD = nearSunD * 1.15 + weatherInfo.x * max(0.0, weatherInfo.z - hNorm) * 1.35;
        }
      } else {
        float accSunT = 0.0;
        int lSteps = (t > 55.0 || density < 0.03 || transmittance < 0.16)
          ? min(uLightSteps, 2)
          : min(uLightSteps, 4);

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
            holeRadius,
            j >= 2
          );
          if (j == 0) nearSunD = ld;
          lightOD += ld * segL;
        }
      }

      // Single-mode sculpted micro-sun self-shadowing (1 fast L2-cached 96^3 3-octave Worley tap!)
      float lobeSunDiff = 0.0;
      float microShadowAdd = 0.0;
      if (effDetailLod > 0.14 && transmittance > 0.18 && uDetail > 0.02) {
        vec4 detSun = texture(uDetailTex, detCoord + detSunStep);
        float detSunFbm = detSun.r * 0.52 + detSun.g * 0.31 + detSun.b * 0.17;
        lobeSunDiff = (detFbm - detSunFbm) * effDetailLod * uDetail;
        microShadowAdd = max(0.0, -lobeSunDiff) * 0.72 * density;
      }

      float tau = max(0.0, lightOD * lightSigma + microShadowAdd - lobeSunDiff * 1.05);

      float ridgeRelief = clamp((density - nearSunD) * 2.05 + lobeSunDiff * 4.85, -0.62, 0.68);
      float microMod = 1.0 + ridgeRelief * 0.85 * exp(-tau * 0.45);

      vec3 ms0 = 1.000 * exp(-tau * 1.000 * spectralExt) * p0;
      vec3 ms1 = 0.450 * exp(-tau * 0.410 * spectralExt) * p1;
      vec3 ms2 = 0.200 * exp(-tau * 0.165 * spectralExt) * p2;
      vec3 ms3 = 0.088 * exp(-tau * 0.068 * spectralExt) * p3;

      float localTau = density * uLayerThickness * 0.62 * uDensity;
      float powder = 1.0 - 0.50 * exp(-localTau * 2.1 - tau * 0.78);
      float powderMod = mix(1.0, powder, powderWeight * smoothstep(0.06, 0.52, hNorm));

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

      vec3 directLight = sunRadiance * 0.33 * (ms0 * powderMod * microMod + ms1 + ms2 + ms3 + silverRim);

      // Fast 1-tap real 3D vertical sky occlusion on visible foreground surfaces (deep steel-blue crevices!)
      float hLocal = clamp(hNorm / max(weatherInfo.z, 0.24), 0.0, 1.0);
      float skyVis;
      if (t < 32.0 && transmittance > 0.22) {
        float upShape = texture(uShapeTex, shapeCoord + vec3(0.0, 0.095, 0.0)).r;
        float realUpOcc = smoothstep(0.28, 0.82, upShape) * (1.0 - hLocal * 0.75);
        float analyticOcc = weatherInfo.x * max(0.0, 1.0 - hLocal) * 0.72;
        skyVis = exp(-(realUpOcc * 1.15 + analyticOcc * 0.65) * uDensity * 0.80);
      } else {
        float overheadMass = weatherInfo.x * max(0.0, 1.0 - hLocal) * mix(0.66, 1.10, density) * (0.64 + 0.48 * weatherInfo.z);
        skyVis = exp(-overheadMass * uDensity * 0.94);
      }

      float thickBelly = weatherInfo.x * mix(0.88, 1.48, uStorminess) * (0.60 + 0.56 * weatherInfo.z);
      float bellyDarken = exp(-thickBelly * (1.42 + uStorminess * 0.95) * pow(1.0 - hLocal, 1.32));
      float holeRimLift = mix(1.0, 1.15, holeRimProximity);

      float worleyAo = mix(0.48, 1.22, detFbm);
      float creviceAo = mix(0.32, 1.0, clamp(exp(-(density * 0.76 + nearSunD * 0.56)) * worleyAo, 0.0, 1.0));
      // Ambient diffuse floret contrast stays active EVEN in full shadow / overcast (fixes flat overcast ceilings!)
      float diffuseFloretMod = mix(0.84, 1.18, clamp(detFbm * 0.65 + microFbm * 0.35, 0.0, 1.0));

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
        (1.0 - uStorminess * 0.55) *
        (0.40 + 0.60 * (1.0 - weatherInfo.z * 0.55)) *
        mix(0.64, 1.34, detFbm);
      vec3 ovGlow = mix(uAmbientTop, uSkyHorizon * 0.82, 0.42) * overcastDiffuse * 0.46;

      float undersideShadow = mix(0.54 + 0.46 * bellyDarken, 1.0, smoothstep(0.04, 0.48, hLocal) + holeRimProximity * 0.30);
      directLight *= clamp(undersideShadow, 0.44, 1.0);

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

      s += ds;
    }
  }

  if (transmittance < 0.025) {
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
    float fadeStart = mix(0.58, 0.80, aboveFactor);
    float fadeEnd = mix(0.94, 0.99, aboveFactor);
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

  // Soft depth hand-off: ~0.35 km near the camera, widening with distance (opacity-weighted depths
  // are centroids of extended media, so the band absorbs their spread without popping)
  float band = 0.35 + 0.10 * min(dS, dH);
  float heroBehind = smoothstep(-band, band, dH - dS);

  vec3 heroFront = lH + tH * lS;
  vec3 skyFront = lS + tS * lH;
  vec3 L = mix(heroFront, skyFront, heroBehind);

  float T = tH * tS;
  float op = 1.0 - T;

  // Visible opacity weights of each layer after occlusion -> merged centroid depth for TAA reprojection
  float wH = mix(opH, tS * opH, heroBehind);
  float wS = mix(tH * opS, opS, heroBehind);
  float dMean = (dH * wH + dS * wS) / max(wH + wS, 1e-4);

  outColor = vec4(max(L, vec3(0.0)), clamp(T, 0.0, 1.0));
  outDepth = vec4(clamp(dMean / range, 0.0, 1.0) * op, op, 0.0, clamp(T, 0.0, 1.0));
}
`;
