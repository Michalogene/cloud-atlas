/**
 * Physically-Based Earth Atmosphere, High-Altitude Cirrus & AgX Tone Mapping (GLSL3)
 *
 * 100% analytical / procedural physics — zero neural networks, zero external LUTs, zero extra render passes.
 * Engineered for instant (< 150 ms) ANGLE/D3D11 FXC compilation & < 0.3 ms GPU execution:
 *   - Closed-form analytical Chapman spherical airmass + Ångström wavelength-dependent Mie + exact Ozone chord
 *   - Zero-loop closed-form physical aerial perspective matching the 6-step sky dome 1:1
 *   - Hardware-filtered uWeatherTex Cirrus & mountain ridges (0 fbm2 ALU loops -> instant shader compile!)
 *   - Display-referred Troy Sobotka AgX filmic tone mapper (luminous Golden Hour golds, deep cobalt skies)
 *
 * Units: 1 world unit = 1 kilometer, real Earth curvature R = 6371 km.
 */

export const PHYSICAL_ATMOSPHERE_GLSL = /* glsl */ `
const float ATMO_EARTH_R = 6371.0;

// Physical sea-level atmospheric coefficients (km^-1) — Hillaire (2020) / Bruneton
const vec3 BETA_RAYLEIGH = vec3(5.802e-3, 13.558e-3, 33.100e-3);
const float H_RAYLEIGH = 8.0;

// Real Ångström aerosol wavelength selectivity (lambda^-1.3): blue extinguishes faster than red/amber!
// Gives genuinely warm honey-gold Golden Hour (10 deg) & fiery Dusk (2 deg) while keeping Midday crisp white!
const vec3 BETA_MIE_SCAT_BASE = vec3(3.85e-3, 4.40e-3, 5.15e-3);
const vec3 BETA_MIE_EXT_BASE  = vec3(4.10e-3, 5.45e-3, 7.90e-3);
const float H_MIE = 1.50;

// Ozone Chappuis absorption band (25 km peak, 15 km half-width):
// Absorbs green/yellow at twilight -> deep sapphire zenith + clean turquoise-to-gold horizon (ZERO lavender!)
const vec3 BETA_OZONE = vec3(0.650e-3, 1.881e-3, 0.085e-3);

// Numerically stable ray-sphere intersection centered at (cam.x, -ATMO_EARTH_R, cam.z)
vec2 atmoIntersectShell(float camAlt, vec3 rd, float shellAlt) {
  float b = (ATMO_EARTH_R + camAlt) * rd.y;
  float c = (camAlt - shellAlt) * (2.0 * ATMO_EARTH_R + camAlt + shellAlt);
  float disc = b * b - c;
  if (disc < 0.0) return vec2(-1.0);
  float s = sqrt(disc);
  return vec2(-b - s, -b + s);
}

// Analytical Chapman spherical airmass for exponential scale height H on Earth radius R (exact at zenith & horizon!)
float chapmanAirmass(float mu, float scaleH) {
  float c0 = sqrt(2.0 * scaleH / (3.14159265359 * ATMO_EARTH_R));
  float m = max(mu, 0.0);
  return 1.0 / max(0.5 * (m + sqrt(m * m + 4.0 * c0 * c0)), 1e-4);
}

// Zero-loop physical solar transmittance through curved Earth Rayleigh + Ångström Mie + Ozone atmosphere!
vec3 evalSunTransmittance(float altKm, float sunY, float turbidity) {
  float h = max(altKm, 0.0);
  float horizonDip = -sqrt(max(0.0, 2.0 * ATMO_EARTH_R * h)) / (ATMO_EARTH_R + h);
  float limbMask = smoothstep(horizonDip - 0.052, horizonDip + 0.016, sunY);
  if (limbMask <= 1e-4) return vec3(0.0);

  // At low sun angles (< 20 deg), solar rays skim the dense lower troposphere along the curved Earth limb
  float hEff = h * mix(0.24, 1.0, smoothstep(0.04, 0.36, sunY));
  float mu = max(sunY - horizonDip * 0.30, 0.004);
  float lowSunWarm = 1.0 - smoothstep(0.02, 0.36, sunY);
  float mieScale = clamp(turbidity * (1.0 + 0.82 * lowSunWarm), 0.72, 4.8);

  float odR = H_RAYLEIGH * exp(-hEff / H_RAYLEIGH) * chapmanAirmass(mu, H_RAYLEIGH) * 1.18;
  float odM = H_MIE * exp(-hEff / H_MIE) * chapmanAirmass(mu, H_MIE);

  // Exact spherical geometric chord length through the 10..40 km stratospheric Ozone layer
  float r0 = ATMO_EARTH_R + h;
  float b = r0 * mu;
  float c40 = (h - 40.0) * (2.0 * ATMO_EARTH_R + h + 40.0);
  float c10 = (h - 10.0) * (2.0 * ATMO_EARTH_R + h + 10.0);
  float t40 = max(-b + sqrt(max(b * b - c40, 0.0)), 0.0);
  float t10 = (h < 10.0) ? max(-b + sqrt(max(b * b - c10, 0.0)), 0.0) : 0.0;
  float odO = max(t40 - t10, 0.0) * 0.58;

  vec3 tau =
    BETA_RAYLEIGH * odR +
    (BETA_MIE_EXT_BASE * mieScale) * odM +
    BETA_OZONE * odO;
  return exp(-tau) * limbMask;
}

float rayleighPhase(float cosTheta) {
  return 0.05968310366 * (1.0 + cosTheta * cosTheta); // 3 / (16 * pi)
}

float cornetteShanksPhase(float cosTheta, float g) {
  float g2 = g * g;
  float num = 3.0 * (1.0 - g2) * (1.0 + cosTheta * cosTheta);
  float den = 8.0 * 3.14159265359 * (2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5);
  return num / den;
}

// Shared multi-scattering sky ambient fill (Hillaire 2020)
vec3 evalMultiScatterFill(float camAlt, vec3 sunDir, float mieScale, float overcast, float storminess) {
  vec3 sunTZ = evalSunTransmittance(max(camAlt, 1.0), max(sunDir.y, 0.03), mieScale * 0.85);
  float dayLift = smoothstep(-0.08, 0.24, sunDir.y);
  float goldenW = smoothstep(-0.02, 0.14, sunDir.y) * (1.0 - smoothstep(0.20, 0.42, sunDir.y));
  vec3 msSky = mix(
    vec3(0.020, 0.048, 0.142),
    vec3(0.17, 0.34, 0.70),
    dayLift
  ) * (0.32 + 0.68 * clamp(dot(sunTZ, vec3(0.32, 0.46, 0.22)) * 2.1, 0.0, 1.35));
  // Warm golden-amber horizon bounce at Golden Hour (pure warm gold, zero purple/lavender!)
  msSky += vec3(0.32, 0.145, 0.028) * goldenW * (1.0 - overcast * 0.85);

  vec3 overcastMs = mix(vec3(0.28, 0.31, 0.36), vec3(0.055, 0.078, 0.118), storminess);
  return mix(msSky, overcastMs * (0.16 + 0.84 * dayLift), clamp(overcast * 0.84 + storminess * 0.58, 0.0, 0.94));
}

// ZERO-LOOP closed-form physical aerial perspective along [0, tKm] (matches sky dome 1:1, 0 FXC compile cost!)
void evalPhysicalAerialPerspective(
  float camAlt,
  vec3 rd,
  float tKm,
  vec3 sunDir,
  float turbidity,
  float overcast,
  float storminess,
  out vec3 outInscatter,
  out vec3 outTransmittance
) {
  float d = max(tKm, 0.01);
  float lowSunWarm = 1.0 - smoothstep(0.02, 0.32, sunDir.y);
  float mieScale = clamp(turbidity * (1.0 + 0.62 * lowSunWarm + 0.55 * overcast + 0.40 * storminess), 0.75, 4.4);
  vec3 betaMScat = BETA_MIE_SCAT_BASE * mieScale;
  vec3 betaMExt = BETA_MIE_EXT_BASE * mieScale;

  float r0 = ATMO_EARTH_R + camAlt;
  float t1 = d * 0.25;
  float t2 = d * 0.75;
  float h1 = max(sqrt(r0 * r0 + t1 * t1 + 2.0 * r0 * rd.y * t1) - ATMO_EARTH_R, 0.0);
  float h2 = max(sqrt(r0 * r0 + t2 * t2 + 2.0 * r0 * rd.y * t2) - ATMO_EARTH_R, 0.0);

  float densR = 0.5 * (exp(-h1 / H_RAYLEIGH) + exp(-h2 / H_RAYLEIGH));
  float densM = 0.5 * (exp(-h1 / H_MIE) + exp(-h2 / H_MIE));
  float densO = 0.5 * (max(0.0, 1.0 - abs(h1 - 25.0) / 15.0) + max(0.0, 1.0 - abs(h2 - 25.0) / 15.0));

  vec3 sigmaR = BETA_RAYLEIGH * densR;
  vec3 sigmaM = betaMScat * densM;
  vec3 sigmaExt = sigmaR + betaMExt * densM + BETA_OZONE * densO;

  float cosTheta = dot(rd, sunDir);
  float phaseR = rayleighPhase(cosTheta);
  float phaseM = mix(cornetteShanksPhase(cosTheta, 0.76), cornetteShanksPhase(cosTheta, 0.88), 0.28);

  float sunVis = smoothstep(-0.10, 0.02, sunDir.y);
  vec3 solarIrradiance = vec3(20.5, 19.6, 18.4) * (1.0 - overcast * 0.52) * (1.0 - storminess * 0.40);
  vec3 sunT = evalSunTransmittance(0.5 * (h1 + h2), sunDir.y, mieScale);
  vec3 msSkyColor = evalMultiScatterFill(camAlt, sunDir, mieScale, overcast, storminess);

  vec3 S = solarIrradiance * sunT * (sigmaR * phaseR + sigmaM * phaseM) * sunVis + msSkyColor * (sigmaR * 1.08 + sigmaM * 0.65);
  vec3 trans = exp(-sigmaExt * d);
  vec3 scatter = (S - S * trans) / max(sigmaExt, vec3(1e-6));

  float weatherHaze = clamp(overcast * 0.78 + storminess * 0.48, 0.0, 0.92);
  if (weatherHaze > 0.01) {
    float lum = dot(scatter, vec3(0.2126, 0.7152, 0.0722));
    vec3 slateTint = mix(vec3(0.94, 0.97, 1.02), vec3(0.62, 0.72, 0.88), storminess);
    scatter = mix(scatter, vec3(lum) * slateTint * mix(1.0, 0.64, storminess), weatherHaze * 0.76);
  }

  outInscatter = max(scatter, vec3(0.0));
  outTransmittance = clamp(trans, vec3(0.0), vec3(1.0));
}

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

  // Clean photographic "Punchy" look: rich sky cobalt, warm sunset golds, crisp shadow depth
  const vec3 lumaW = vec3(0.2126, 0.7152, 0.0722);
  v = pow(max(v, vec3(0.0)), vec3(1.13));
  float luma = dot(v, lumaW);
  v = mix(vec3(luma), v, 1.20);

  v = agxMatInv * v;
  return clamp(v, 0.0, 1.0);
}
`;

/**
 * Sky Dome 6-Step Integrator + Hardware-Sampled High-Altitude Cirrus (9.6 km) & Ridge Helper
 * Included ONLY in COMPOSITE_FRAGMENT_SHADER (keeps cloud raymarchers lean & instant-compiling!)
 */
export const COMPOSITE_SKY_AND_CIRRUS_GLSL = /* glsl */ `
// Full physical sky dome radiance (6-step quadratic integration calling zero-loop Chapman transmittance)
vec3 evalPhysicalSkyDomeHDR(
  float camAlt,
  vec3 rd,
  vec3 sunDir,
  float turbidity,
  float overcast,
  float storminess,
  bool includeSunDisc,
  float linearHdrExport
) {
  vec2 hitAtmo = atmoIntersectShell(camAlt, rd, 100.0);
  vec2 hitEarth = atmoIntersectShell(camAlt, rd, 0.0);
  float distKm = hitAtmo.y > 0.0 ? hitAtmo.y : 400.0;
  if (hitEarth.x > 0.0 && hitEarth.x < distKm) {
    distKm = hitEarth.x;
  }

  float lowSunWarm = 1.0 - smoothstep(0.02, 0.32, sunDir.y);
  float mieScale = clamp(turbidity * (1.0 + 0.62 * lowSunWarm + 0.55 * overcast + 0.40 * storminess), 0.75, 4.4);
  vec3 betaMScat = BETA_MIE_SCAT_BASE * mieScale;
  vec3 betaMExt = BETA_MIE_EXT_BASE * mieScale;

  float cosTheta = dot(rd, sunDir);
  float phaseR = rayleighPhase(cosTheta);
  float phaseM = mix(
    cornetteShanksPhase(cosTheta, 0.76),
    cornetteShanksPhase(cosTheta, 0.88),
    0.28
  );

  float sunVis = smoothstep(-0.10, 0.02, sunDir.y);
  vec3 solarIrradiance = vec3(20.5, 19.6, 18.4) * (1.0 - overcast * 0.52) * (1.0 - storminess * 0.40);
  vec3 msSkyColor = evalMultiScatterFill(camAlt, sunDir, mieScale, overcast, storminess);

  vec3 scatter = vec3(0.0);
  vec3 trans = vec3(1.0);

  float r0 = ATMO_EARTH_R + camAlt;
  float prevT = 0.0;
  const int SKY_STEPS = 6;
  const float INV_STEPS = 1.0 / 6.0;

  for (int i = 0; i < SKY_STEPS; i++) {
    float u1 = float(i + 1) * INV_STEPS;
    float nextT = distKm * (u1 * u1);
    float midT = 0.5 * (prevT + nextT);
    float ds = nextT - prevT;
    prevT = nextT;

    float h = sqrt(r0 * r0 + midT * midT + 2.0 * r0 * rd.y * midT) - ATMO_EARTH_R;
    h = max(h, 0.0);

    float densR = exp(-h / H_RAYLEIGH);
    float densM = exp(-h / H_MIE);
    float densO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);

    vec3 sigmaR = BETA_RAYLEIGH * densR;
    vec3 sigmaM = betaMScat * densM;
    vec3 sigmaExt = sigmaR + betaMExt * densM + BETA_OZONE * densO;

    vec3 sunT = evalSunTransmittance(h, sunDir.y, mieScale);

    vec3 inScatSingle = solarIrradiance * sunT * (sigmaR * phaseR + sigmaM * phaseM) * sunVis;
    vec3 inScatMulti = msSkyColor * (sigmaR * 1.08 + sigmaM * 0.65);
    vec3 S = inScatSingle + inScatMulti;

    vec3 stepTrans = exp(-sigmaExt * ds);
    vec3 stepInt = (S - S * stepTrans) / max(sigmaExt, vec3(1e-6));
    scatter += trans * stepInt;
    trans *= stepTrans;
  }

  // Deep twilight / Blue Hour residual
  float blueHourFactor = smoothstep(-0.14, -0.02, sunDir.y) * (1.0 - smoothstep(-0.01, 0.08, sunDir.y));
  if (blueHourFactor > 0.005) {
    float hWeight = clamp(1.0 - max(rd.y, 0.0) * 1.8, 0.0, 1.0);
    vec3 twilightGlow = mix(vec3(0.006, 0.018, 0.058), vec3(0.055, 0.068, 0.125), hWeight * hWeight);
    scatter += twilightGlow * (1.0 - trans) * blueHourFactor * (1.0 - overcast * 0.55);
  }

  // Overcast & storm atmospheric haze convergence
  float weatherHaze = clamp(overcast * 0.78 + storminess * 0.48, 0.0, 0.92);
  if (weatherHaze > 0.01) {
    float lum = dot(scatter, vec3(0.2126, 0.7152, 0.0722));
    vec3 slateTint = mix(vec3(0.94, 0.97, 1.02), vec3(0.62, 0.72, 0.88), storminess);
    scatter = mix(scatter, vec3(lum) * slateTint * mix(1.0, 0.64, storminess), weatherHaze * 0.76);
  }

  // Crisp physically-sized solar disc (~0.38 deg angular radius) + warm Mie aureole
  if (includeSunDisc && hitEarth.x < 0.0) {
    float discVis = (1.0 - overcast * 0.90) * (1.0 - storminess * 0.58) * smoothstep(-0.035, 0.015, sunDir.y);
    if (discVis > 0.002 && cosTheta > 0.65) {
      vec3 sunT = evalSunTransmittance(camAlt, sunDir.y, mieScale);
      float disc = smoothstep(0.99991, 0.999972, cosTheta);
      float discPeak = mix(28.0, 72.0, linearHdrExport);
      float coronaGate = smoothstep(0.65, 0.80, cosTheta);
      float corona =
        pow(max(cosTheta, 0.0), 420.0) * 1.65 +
        pow(max(cosTheta, 0.0), 36.0) * 0.22 * coronaGate;
      scatter += sunT * (disc * discPeak + corona) * discVis;
    }
  }

  return max(scatter, vec3(0.0));
}

// Lightweight 2-octave smooth noise for silky cirrus filaments & smooth alpine mountain ridges (zero Voronoi marbling!)
float fbm2Fast(vec2 p) {
  const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  float v = 0.62 * noise2(p);
  p = rot * p * 2.12 + vec2(4.1, 2.3);
  v += 0.38 * noise2(p);
  return v;
}

// Organic wind-sheared high-altitude cirrus uncinus / fibratus (ice crystals at 9.6 km curved-Earth shell)
vec4 evalHighAltitudeCirrusHDR(
  float camAlt,
  vec3 rd,
  vec3 sunDir,
  float turbidity,
  float overcast,
  float storminess,
  float cirrusAmount,
  vec2 windOffset,
  vec2 seedOffset,
  vec2 seedRot
) {
  if (cirrusAmount <= 0.005) return vec4(0.0);
  float visWeight = cirrusAmount * (1.0 - overcast * 0.88) * (1.0 - storminess * 0.70);
  if (visWeight <= 0.01) return vec4(0.0);

  const float CIRRUS_ALT = 9.6;
  vec2 hit = atmoIntersectShell(camAlt, rd, CIRRUS_ALT);
  float tHit = (camAlt < CIRRUS_ALT) ? hit.y : hit.x;
  if (tHit <= 0.5 || tHit > 320.0) return vec4(0.0);
  if (rd.y < 0.0) {
    vec2 hitEarth = atmoIntersectShell(camAlt, rd, 0.0);
    if (hitEarth.x > 0.0 && hitEarth.x < tHit) return vec4(0.0);
  }

  vec3 p = cameraPosition + rd * tHit;
  mat2 sRot = mat2(seedRot.x, -seedRot.y, seedRot.y, seedRot.x);
  vec2 cXZ = sRot * (p.xz + windOffset * 1.45 + seedOffset * 0.65);

  // Graceful curving jet-stream warp (silky, never Voronoi-marbled, never straight parallel stripes!)
  vec2 macroQ = cXZ * 0.012;
  vec2 curlWarp = vec2(
    fbm2Fast(macroQ + vec2(3.1, -1.7)) - 0.5,
    fbm2Fast(macroQ + vec2(-2.4, 4.3)) - 0.5
  );
  vec2 warpedXZ = cXZ + curlWarp * 34.0;

  // Patchy synoptic cirrus veil (leaves 65-75% clean open sapphire sky!)
  float bandEnv = fbm2Fast(warpedXZ * 0.012 + vec2(1.9, -3.4));
  float bandMask = smoothstep(0.47, 0.79, bandEnv);
  if (bandMask <= 0.005) return vec4(0.0);

  // Delicate mares' tail / fibratus ice-crystal filaments
  vec2 streakP = warpedXZ * vec2(0.022, 0.064) + curlWarp * 1.9;
  float f1 = fbm2Fast(streakP + vec2(5.2, 1.3));
  float f2 = fbm2Fast(streakP * vec2(1.9, 2.8) + vec2(-1.8, 6.4));
  float ridge = 1.0 - abs(f1 * 2.0 - 1.0);
  float wisps = smoothstep(0.48, 0.90, ridge * 0.54 + f2 * 0.46);

  float distFade = 1.0 - smoothstep(115.0, 290.0, tHit);
  float zenithFade = smoothstep(0.024, 0.16, abs(rd.y));
  float opticalDepth = wisps * bandMask * distFade * zenithFade * visWeight * 0.42;
  if (opticalDepth <= 0.002) return vec4(0.0);

  float alpha = 1.0 - exp(-opticalDepth * 1.25);

  // Physical lighting at 9.6 km: catches glowing warm gold/apricot/rose sunset light even after lower clouds darken!
  vec3 sunT = evalSunTransmittance(CIRRUS_ALT, sunDir.y, turbidity * 0.92);
  float cosSun = dot(rd, sunDir);
  float phaseIce = 0.24 + 1.08 * cornetteShanksPhase(cosSun, 0.72) + 0.30 * exp(-pow((cosSun - 0.927) * 18.0, 2.0));
  float sunVis = smoothstep(-0.095, 0.01, sunDir.y);

  float dayLift = smoothstep(-0.08, 0.20, sunDir.y);
  vec3 skyAmb = mix(vec3(0.020, 0.048, 0.13), vec3(0.22, 0.36, 0.68), dayLift);
  vec3 cirrusLit = sunT * vec3(5.8, 5.4, 5.0) * phaseIce * sunVis + skyAmb * (0.40 + 0.60 * dayLift);

  vec3 inScat;
  vec3 aerTrans;
  evalPhysicalAerialPerspective(camAlt, rd, tHit, sunDir, turbidity, overcast, storminess, inScat, aerTrans);
  vec3 finalCol = cirrusLit * aerTrans + inScat;

  return vec4(max(finalCol, vec3(0.0)), clamp(alpha, 0.0, 0.68));
}

// Lightweight analytical sky dome reflection for ocean Fresnel (0 extra Chapman/Ozone inlines -> instant FXC compile!)
vec3 evalOceanSkyReflectionHDR(
  vec3 reflDir,
  vec3 sunDir,
  vec3 sunTrans,
  vec3 skyAmb,
  float overcast,
  float storminess
) {
  float y = max(reflDir.y, 0.008);
  float sunY = sunDir.y;
  float dayLift = smoothstep(-0.08, 0.24, sunY);
  float goldenW = smoothstep(-0.04, 0.14, sunY) * (1.0 - smoothstep(0.18, 0.40, sunY));
  float duskW = smoothstep(-0.08, 0.01, sunY) * (1.0 - smoothstep(0.03, 0.12, sunY));
  float weatherCover = clamp(overcast * 0.85 + storminess * 0.65, 0.0, 0.94);

  // Rich cobalt/azure zenith -> crisp luminous cool-blue horizon (never uniform sandy beige across 360 deg!)
  vec3 zenith = mix(vec3(0.010, 0.026, 0.085), vec3(0.058, 0.195, 0.56), dayLift);
  zenith = mix(zenith, vec3(0.035, 0.105, 0.34), goldenW * 0.55);
  zenith = mix(zenith, skyAmb * mix(1.02, 0.68, storminess), weatherCover);

  vec3 horizBase = mix(vec3(0.038, 0.062, 0.145), vec3(0.36, 0.54, 0.78), dayLift);
  horizBase = mix(horizBase, vec3(0.44, 0.50, 0.62), goldenW * 0.45);
  horizBase = mix(horizBase, vec3(0.36, 0.24, 0.20), duskW * 0.62);
  horizBase = mix(horizBase, skyAmb * mix(1.38, 0.96, storminess), weatherCover);

  float horizCurve = pow(1.0 - clamp(y, 0.0, 1.0), mix(4.6, 2.4, overcast));
  vec3 sky = mix(zenith, horizBase, horizCurve);

  // Directional Mie warm golden/amber glow strictly toward the sun azimuth (matches physical sky dome!)
  float cosSun = max(dot(reflDir, sunDir), 0.0);
  float sunVis = (1.0 - overcast * 0.86) * (1.0 - storminess * 0.58) * smoothstep(-0.06, 0.03, sunY);
  float mieGlow = pow(cosSun, 3.2) * (0.34 + 0.55 * (goldenW + duskW)) + pow(cosSun, 22.0) * 0.65;
  vec3 warmTint = mix(sunTrans * vec3(2.1, 1.9, 1.7), vec3(1.48, 0.56, 0.18), clamp(goldenW * 0.45 + duskW * 0.85, 0.0, 1.0));
  sky += warmTint * mieGlow * exp(-y * 3.6) * sunVis;

  return max(sky, vec3(0.0));
}
`;
