/**
 * Skyscape composite: sky dome, sun, cirrus, ocean and clouds, in one linear-light pass.
 *
 * Sky, haze over the sea and reflections all come from the atmosphere look-up tables, and the ocean reads
 * the same cloud field as the raymarcher, so the horizon line, shadows and reflections match by construction.
 */
import { AGX_GLSL, ATMOSPHERE_COMMON_GLSL, SKY_VIEW_GLSL } from './atmosphereGLSL';
import { CLOUD_FIELD_GLSL } from './cloudFieldGLSL';

export const SKY_COMPOSITE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vNdc;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCloudTex;
uniform sampler2D uGodRaysTex;
uniform sampler2D uSkyViewLut;
uniform sampler2D uSkyIrradianceLut;
uniform sampler2D uCirrusTex;
uniform sampler2D uOceanWaveTex;

uniform float uHdrDecodeScale;
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform vec3 uSunDir;
uniform float uExposure;
uniform float uDensity;
uniform float uOvercast;
uniform float uStorminess;
uniform float uCirrusAmount;
uniform float uSunScreenWeight;
uniform vec2 uGodRaysTexel;
uniform float uLinearHdrExport;
uniform float uSampleWeight;
uniform float uTime;
uniform float uWindSpeed;
uniform vec2 uWindDir;
uniform float uPixelAngle;
uniform float uOceanQuality;

${ATMOSPHERE_COMMON_GLSL}
${SKY_VIEW_GLSL}
${CLOUD_FIELD_GLSL}
${AGX_GLSL}

const float PI = ATMO_PI;
const float CIRRUS_ALT = 9.6;
const float CIRRUS_TILE_KM = 92.0;

float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// --- Clouds as seen by the ocean -------------------------------------------------------------------

CloudColumn columnAt(vec2 worldXZ, float lod) {
  vec2 wp = weatherPosition(worldXZ);
  return sampleColumn(wp, sampleSynoptic(wp), lod);
}

// Direct sunlight reaching sea level through the layer
float cloudSunlight(vec2 worldXZ) {
  vec2 toLayer = uSunDir.xz / max(uSunDir.y, 0.10) * (uLayerBase + 0.35);
  CloudColumn c = columnAt(worldXZ + toLayer, 1.0);
  // Billowed outlines and thin edges give shadows ragged, soft borders
  c.e += (textureLod(uWeatherTex, worldXZ / 7.3, 1.0).b - 0.5) * 0.55 + (textureLod(uWeatherTex, worldXZ / 2.9, 2.0).a - 0.5) * 0.30;
  return mix(1.0, 0.04, smoothstep(-0.12, 0.42, c.e));
}

// Radiance of a cloud base above the sea, same diffusion law as the raymarcher
vec3 cloudBaseRadiance(float depthKm, vec3 sunE, vec3 skyAbove, vec3 skyBelow) {
  float tau = uDensity * 9.0 * depthKm;
  float mu = max(uSunDir.y, 0.05);
  return sunE * 2.55 / (4.0 * PI) / (1.0 + 0.17 * tau / mu)
       + skyAbove / (1.0 + 0.10 * tau) + skyBelow * 0.55;
}

// --- Cirrus ----------------------------------------------------------------------------------------

// Thin ice sheet on a curved shell. rgb = premultiplied radiance, a = opacity
vec4 cirrusLayer(vec3 rd, float camAlt) {
  if (camAlt > CIRRUS_ALT - 0.05 || uCirrusAmount <= 0.001) return vec4(0.0);
  float t = atmoIntersectShell(camAlt, rd.y, CIRRUS_ALT).y;
  if (t <= 0.0 || (rd.y < 0.0 && atmoIntersectShell(camAlt, rd.y, 0.0).x > 0.0)) return vec4(0.0);
  // The high wind moves the ice faster than the low cloud
  vec2 xz = cameraPosition.xz + rd.xz * t + uWindOffset * 1.6 + uSeedWeatherOffset * 3.1;
  vec2 p = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x) * xz / CIRRUS_TILE_KM;
  float slant = max(rd.y + t / ATMO_R, 0.03);
  float lod = log2(max(t * uPixelAngle / sqrt(slant) * 1024.0 / CIRRUS_TILE_KM, 1.0));
  vec3 c = textureLod(uCirrusTex, p, lod).rgb;
  // Second, slower-varying copy hides the tile and modulates where veils appear at all
  vec3 c2 = textureLod(uCirrusTex, p.yx * vec2(0.37, -0.37) + 0.21, max(lod - 1.4, 0.0)).rgb;
  float region = smoothstep(0.44, 0.86, c.b * 0.55 + c2.b * 0.45);
  float fibres = c.r * mix(0.55, 1.25, c2.g);
  float tau = uCirrusAmount * region * (fibres * fibres * 0.85 + c.g * 0.05);
  tau *= min(1.0 / slant, 5.0) * 0.5;
  float alpha = 1.0 - exp(-tau);
  if (alpha < 0.001) return vec4(0.0);

  float cosSun = dot(rd, uSunDir);
  float sunMu = clamp(((ATMO_R + camAlt) * uSunDir.y + t * cosSun) / (ATMO_R + CIRRUS_ALT), -1.0, 1.0);
  vec3 E = SUN_IRRADIANCE * sunTransmittance(CIRRUS_ALT, sunMu);
  // Ice: strong forward peak over a nearly flat side-scatter
  float g = 0.72;
  float fwd = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cosSun, 1.5));
  vec3 radiance = E * (0.30 * min(fwd, 1.2) + 0.085) + textureLod(uSkyIrradianceLut, vec2(0.25, 0.5), 0.0).rgb * 0.55;

  vec3 airL; vec3 airT;
  integrateAir(camAlt, rd.y, cosSun, uSunDir.y, t, 6, airL, airT);
  // The sky behind already holds the air in front of the ice: add only what the ice contributes
  return vec4((radiance * airT + airL) * alpha, alpha);
}

// --- Sky -------------------------------------------------------------------------------------------

vec3 skyRadiance(vec3 rd, float camAlt) {
  return textureLod(uSkyViewLut, skyViewUv(rd, uSunDir, camAlt), 0.0).rgb;
}

vec3 sunDisc(vec3 rd, float camAlt) {
  float c = dot(rd, uSunDir);
  // Angular radius 0.27 deg, with limb darkening. Radiance is capped to what a half-float cube face can hold
  float ang = acos(clamp(c, -1.0, 1.0));
  float edge = max(uPixelAngle, 0.0006);
  // Glare of the eye / lens around the disc
  vec3 sun = SUN_IRRADIANCE * sunTransmittance(camAlt, uSunDir.y);
  vec3 glare = sun * (0.0011 / (ang * ang + 0.0009) - 0.004) * (1.0 - uLinearHdrExport);
  float disc = 1.0 - smoothstep(0.0047 - edge * 0.5, 0.0047 + edge * 0.5, ang);
  float limb = 0.45 + 0.55 * sqrt(max(1.0 - ang * ang / 3.0e-5, 0.0));
  return max(glare, vec3(0.0)) + sun * disc * limb * 90.0;
}

// --- Ocean -----------------------------------------------------------------------------------------

vec3 oceanRadiance(vec3 rd, float camAlt, float tEarth) {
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
  vec2 swellWarp = (wMacro.ba - 0.5) * 0.075 + (wMacro2.ab - 0.5) * 0.032; // km-scale gentle current refraction
  vec2 chopWarp  = (wMacro2.ba - 0.5) * 0.014;                            // breaks mid-scale grid alignment
  float groupEnvA  = mix(0.68, 1.30, wMacro.b * 0.65 + wMacro2.a * 0.35);
  float groupEnvA2 = mix(1.28, 0.66, wMacro2.b * 0.65 + wMacro.a * 0.35);

  // Analytical pixel footprint on the water plane (zero 2x2 quad discontinuities -> 100% seamless in 360° .hdr!)
  float pxAngle = max(uPixelAngle, 0.00045);
  float rawFoot = tEarth * pxAngle;
  float grazingFoot = rawFoot / max(-rd.y, 0.042);
  float footprint = mix(rawFoot, grazingFoot, 0.62);

  // 6 incommensurate, non-orthogonal, domain-warped octaves of the 512x512 28-wave JONSWAP mipmapped spectrum:
  //   Layer S : ~820 m ultra-macro open-ocean swell (prevents any far/Above tiling!)
  //   Layer A : ~235 m primary wind swell (counter-modulated with A2 by out-of-phase wave-group envelopes)
  //   Layer A2: ~138 m cross-swell (golden-ish ratio 1.70x + 50 deg rotation)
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
  float wS = 0.34 * slopeGain * mix(0.82, 1.22, wMacro.a);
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

  // Light: same tables as everything else
  float cosSun = dot(rd, uSunDir);
  float sunMu = clamp((ATMO_R * uSunDir.y + tEarth * (cosSun - rd.y * uSunDir.y)) / ATMO_R, -1.0, 1.0);
  vec3 sunE = SUN_IRRADIANCE * sunTransmittance(0.0, sunMu);
  vec3 sunAbove = SUN_IRRADIANCE * sunTransmittance(uLayerBase + 1.5, sunMu);
  vec3 skyAbove = textureLod(uSkyIrradianceLut, vec2(0.25, 0.5), 0.0).rgb;
  vec3 skyBelow = textureLod(uSkyIrradianceLut, vec2(0.75, 0.5), 0.0).rgb;

  // Clouds overhead, blurred: how much open sky lights this patch of sea
  CloudColumn over = columnAt(waterXZ, 5.0);
  float overCover = columnCover(over);
  vec3 skyLight = mix(skyAbove, cloudBaseRadiance(over.top, sunAbove, skyAbove, skyBelow), overCover);
  float sunlit = cloudSunlight(waterXZ);

  // 1. Reflection of the sky dome and of the cloud bases
  vec3 R = reflect(rd, N);
  R = normalize(vec3(R.x, abs(R.y) + 0.012 + alpha * 0.10, R.z));
  vec3 reflCol = skyRadiance(R, 0.05);
  float tRefl = min(uLayerBase / max(R.y, 0.03), 70.0);
  float reflLod = log2(1.0 + tRefl * (alpha * 0.5 + footprint) * 16.0) + 2.0;
  CloudColumn refl = columnAt(waterXZ + R.xz * tRefl, reflLod);
  vec3 reflAir = exp(-(BETA_RAYLEIGH * 0.9 + BETA_MIE_EXT * uTurbidity * 0.5) * tRefl);
  vec3 reflBase = cloudBaseRadiance(refl.top, sunAbove, skyAbove, skyBelow);
  // Haze in front of the reflected cloud is sky-lit in fair weather, cloud-lit under a closed deck
  vec3 reflCloud = mix(mix(reflCol, reflBase, uOvercast), reflBase, reflAir);
  reflCol = mix(reflCol, reflCloud, columnCover(refl));

  // 2. Water body: light scattered back up from below the surface
  float current = smoothstep(0.24, 0.78, wMacro.a * 0.45 + wMacro.b * 0.25 + wMacro2.a * 0.30);
  vec3 waterAlbedo = mix(vec3(0.0035, 0.0185, 0.0370), vec3(0.0070, 0.0400, 0.0510), current * 0.6);
  waterAlbedo = mix(waterAlbedo, vec3(0.0050, 0.0160, 0.0240), clamp(uStorminess * 0.8, 0.0, 1.0));
  vec3 irradiance = skyLight + sunE * max(sunMu, 0.0) / PI * sunlit;
  vec3 body = waterAlbedo * irradiance;

  // Backlit crests near the camera let some green light through
  float nearCrest = (1.0 - smoothstep(0.25, 2.0, camAlt)) * (1.0 - smoothstep(0.4, 12.0, tEarth));
  if (nearCrest > 0.001) {
    float back = pow(max(dot(V, normalize(-uSunDir + N * 0.45)), 0.0), 3.0);
    body += vec3(0.002, 0.016, 0.015) * sunE * sunlit * back * smoothstep(0.3, 0.9, waveCrest) * nearCrest;
  }

  // 3. Sun glitter (GGX on the filtered wave slopes)
  vec3 H = normalize(uSunDir + V);
  float NdotH = max(dot(N, H), 0.0);
  float NdotL = max(dot(N, uSunDir), 0.0);
  float dn = NdotH * NdotH * (alpha2 - 1.0) + 1.0;
  float D = alpha2 / (PI * dn * dn);
  float k = alpha * 0.5;
  float gv = NdotV * (1.0 - k) + k;
  float gl = NdotL * (1.0 - k) + k;
  float F = F0 + (1.0 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  float spec = D * F * NdotL / (4.0 * gv * gl);
  spec = 5.0 * (1.0 - exp(-spec / 5.0));
  vec3 glitter = sunE * spec * sunlit;

  vec3 col = mix(body, reflCol, fresnel) + glitter;

  // 4. Whitecaps on steep crests in heavy seas
  if (seaState > 0.70 && camAlt < 1.2 && tEarth < 4.5) {
    float env = smoothstep(0.70, 1.18, seaState) * (1.0 - smoothstep(0.30, 4.2, tEarth)) * (1.0 - smoothstep(0.18, 1.2, camAlt));
    float foam = env * smoothstep(0.64, 0.90, waveCrest) * smoothstep(0.42, 0.80, foamTurb) * 0.5;
    col = mix(col, irradiance * 0.55, foam);
  }

  vec3 airL; vec3 airT;
  integrateAir(camAlt, rd.y, cosSun, uSunDir.y, tEarth, 10, airL, airT);
  return max(col, vec3(0.0)) * airT + airL;
}

// --- Crepuscular rays ------------------------------------------------------------------------------

vec3 crepuscularRays(vec3 rd, float camAlt) {
  float shaft = 0.5 * (texture(uGodRaysTex, vUv - uGodRaysTexel * 0.45).r + texture(uGodRaysTex, vUv + uGodRaysTexel * 0.45).r);
  float cosSun = max(dot(rd, uSunDir), 0.0);
  float low = 1.0 - smoothstep(0.05, 0.50, uSunDir.y);
  vec3 tint = SUN_IRRADIANCE * sunTransmittance(max(camAlt, 0.1), uSunDir.y);
  return tint * shaft * pow(cosSun, 5.0) * mix(0.010, 0.030, low) * uSunScreenWeight * (1.0 - uOvercast * 0.85);
}

void main() {
  bool cubeFace = uLinearHdrExport > 0.5;
  vec2 uv = cubeFace ? 1.0 - vUv : vUv;
  vec4 cloud = texture(uCloudTex, uv);
  vec3 col = cloud.rgb * uHdrDecodeScale;
  float T = clamp(cloud.a, 0.0, 1.0);

  vec4 vp = uInvProjection * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
  vec3 rd = normalize((uCameraWorld * vec4(normalize(vp.xyz / vp.w), 0.0)).xyz);
  float camAlt = max(cameraPosition.y, 0.0015);

  if (T > 0.002 || rd.y < horizonMu(camAlt) + uPixelAngle) {
    // Coverage of the sea in this pixel, antialiased on the geometric horizon
    float el = asin(clamp(rd.y, -1.0, 1.0)) - asin(horizonMu(camAlt));
    float sea = 1.0 - smoothstep(-uPixelAngle, 0.0, el);
    vec3 back = vec3(0.0);
    if (sea < 1.0) {
      vec3 sky = skyRadiance(rd, camAlt) + sunDisc(rd, camAlt);
      vec4 ice = cirrusLayer(rd, camAlt);
      back = sky * (1.0 - ice.a) + ice.rgb;
    }
    if (sea > 0.0) {
      vec2 hit = atmoIntersectShell(camAlt, min(rd.y, horizonMu(camAlt) - 1e-6), 0.0);
      if (hit.x > 0.0) back = mix(back, oceanRadiance(rd, camAlt, hit.x), sea);
    }
    // Below the layer the sea is always nearer than the clouds
    float cloudFront = camAlt < uLayerBase ? 1.0 - sea : 1.0;
    col = col * cloudFront + mix(1.0, T, cloudFront) * back;
  }

  if (!cubeFace && uSunScreenWeight > 0.002) col += crepuscularRays(rd, camAlt);

  // Exposure is part of the exported radiance too, so an .hdr has the brightness seen on screen
  col = max(col, vec3(0.0)) * uExposure;
  if (cubeFace) {
    fragColor = vec4(min(col, vec3(60000.0)) * uSampleWeight, uSampleWeight);
    return;
  }

  col *= 1.0 - dot(vNdc, vNdc) * 0.045;
  vec3 srgb = agxToneMapSRGB(col);
  fragColor = vec4(clamp(srgb + (ign(gl_FragCoord.xy) - 0.5) / 255.0, 0.0, 1.0), 1.0);
}
`;
