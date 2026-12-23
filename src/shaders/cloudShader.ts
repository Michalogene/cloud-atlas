
const SHARED_MATH_GLSL = /* glsl */ `
const float PI = 3.14159265359;

// Interleaved Gradient Noise (Jorge Jimenez) — 8-bit anti-banding dither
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

// Pass 2: Volumetric Temporal Reprojection & 3x3 Variance-Guided AABB Clamping (Single mode)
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
uniform sampler2D uGodRaysTex;
uniform float uHdrDecodeScale;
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
uniform vec2 uSunScreenUv;
uniform vec2 uGodRaysTexel;
uniform float uSunScreenWeight;
uniform float uViewportAspect;
uniform float uCloudPresence;

${SHARED_MATH_GLSL}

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

float organicCirrus(vec2 skyPlane) {
  vec2 p = skyPlane * 0.42 + vec2(1.7, -2.3);
  vec2 warp = vec2(fbm2(p), fbm2(p + vec2(5.2, 1.3)));
  float base = fbm2(p + warp * 1.55);
  float detail = fbm2(p * 2.4 + warp * 2.1 + vec2(2.8, -1.6));
  // Wind-sheared high-altitude ice filaments in the Single backdrop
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
  float y = max(rd.y, 0.0);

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

  float horizonBand = exp(-abs(rd.y) * mix(11.0, 6.2, sunsetFactor));
  float sunAzGlow = pow(max(cosSun, 0.0), 2.6) * exp(-abs(rd.y) * 4.2);
  sky += horizon * horizonBand * (0.14 + 0.10 * uOvercast) * (1.0 - twilightFactor * 0.76);
  sky += sunTint * sunAzGlow * (0.30 + 0.62 * sunsetFactor) * sunVis;

  // Continuous 360-deg horizontal direction (zero branch-cut seam)
  vec2 hDir = normalize(rd.xz + vec2(1e-5, 0.0));

  // Subtle high-altitude backdrop wisps & horizon haze
  if (rd.y > 0.006) {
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
  float sunDisc = smoothstep(0.99948, 0.99988, cosSun) * 9.5;

  float aboveHorizon = smoothstep(-0.012, 0.022, rd.y);
  sky += sunTint * (mieWide + (mieCore + sunDisc) * aboveHorizon) * sunVis;

  // Lower hemisphere: soft atmospheric haze
  if (rd.y < 0.045) {
    float downT = clamp(max(-rd.y, 0.0) * 2.1, 0.0, 1.0);
    vec3 lowerHaze = mix(
      horizon * mix(0.96, 0.88, uOvercast),
      uGroundColor * (1.0 - twilightFactor * 0.72),
      pow(downT, 0.74)
    );
    float lowStrata = fbm2(hDir * 2.4 + vec2(-0.7, -rd.y * 12.0));
    lowerHaze = mix(lowerHaze, horizon * 0.92, smoothstep(0.45, 0.85, lowStrata) * exp(rd.y * 10.0) * 0.14);
    lowerHaze += sunTint * pow(max(cosSun, 0.0), 6.0) * exp(rd.y * 6.5) * 0.18 * sunVis;
    sky = mix(sky, lowerHaze, smoothstep(0.045, -0.0225, rd.y));
  }

  return max(sky, vec3(0.0));
}

// Subtle, physically-calibrated screen-space crepuscular rays (God Rays)
// Reads the pre-integrated quarter-resolution shaft buffer (1 bilinear tap, <= 0.4 ms total GPU cost!)
vec3 computeCrepuscularRaysHDR(vec3 rd) {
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
  float strength =
    0.46 *
    (0.32 + 0.82 * goldenBoost) *
    rimDrama *
    uSunScreenWeight *
    sunAbove *
    overcastDamp *
    uCloudPresence *
    discSoft;

  vec3 rayTint = mix(uSunColor, vec3(1.0, 0.48, 0.16), sunsetFactor * 0.78 * (1.0 - uOvercast));
  rayTint = mix(rayTint, rayTint * vec3(1.04, 0.94, 0.82), 0.28);

  return rayTint * (shaft * phase * strength);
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
  vec4 cloudSample = texture(uCloudTex, vUv);
  vec3 finalHDR = cloudSample.rgb * uHdrDecodeScale;
  float transmittance = clamp(cloudSample.a, 0.0, 1.0);

  bool needRays = (uSunScreenWeight > 0.002 && uCloudPresence > 0.002 && uSunDir.y > -0.045);
  if (transmittance > 0.002 || needRays) {
    vec4 viewPos = uInvProjection * vec4(vNdc, 1.0, 1.0);
    vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
    vec3 rd = normalize((uCameraWorld * vec4(viewDir, 0.0)).xyz);
    if (transmittance > 0.002) finalHDR += transmittance * computeSkyHDR(rd);
    if (needRays) finalHDR += computeCrepuscularRaysHDR(rd);
  }

  float vig = 1.0 - dot(vNdc, vNdc) * 0.038;
  vec3 srgb = pow(acesFilmic(finalHDR * uExposure * vig), vec3(1.0 / 2.2));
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

// Pass 1: Rigid-Transform Volumetric Raymarcher (Single mode)
export const CLOUD_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

uniform sampler3D uVolume;
uniform sampler3D uDetailVolume;
uniform sampler2D uBlueNoiseTex;
uniform mat4 uInvModel;       // Rigid inverse (translation + Y-rotation only, preserving exact world meters!)
uniform vec3 uBoxHalf;        // Oriented half-extents in world meters
uniform vec3 uDetailOffset;   // Per-instance Worley seed offset 
uniform float uAerialScale;   // Physical aerial perspective extinction rate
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
uniform float uDepthRange;

${SHARED_MATH_GLSL}
float sampleBlueNoise(vec2 fragCoord, int frameIdx) {
  float f = float(frameIdx & 63);
  vec2 shift = vec2(mod(f * 23.0, 64.0), mod(f * 37.0, 64.0));
  float bn = textureLod(uBlueNoiseTex, (fragCoord + shift + 0.5) * (1.0 / 64.0), 0.0).r;
  return fract(bn + f * 0.61803398875);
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
  return textureLod(uVolume, uvw, 0.0).r;
}

// Dual-Regime Physical Cloud Density in oriented cloud-local meter space with close-up micro-detail LOD
float sampleSculptedDensity(vec3 localP, vec3 invBoxSize, float detailStrength, float effectiveCamDist) {
  vec3 rawUvw = (localP + uBoxHalf) * invBoxSize;
  float hNorm = clamp(rawUvw.y, 0.0, 1.0);
  float warpGate = smoothstep(0.03, 0.25, detailStrength);

  // Normalize macro detail coordinates gently so scaled-up clouds keep authentic macro billowing
  float scaleNorm = max(1.0, max(uBoxHalf.x, max(uBoxHalf.y, uBoxHalf.z)) * 0.62);
  vec3 dCoord = localP / scaleNorm + uDetailOffset;
  vec3 warpedP = localP;
  if (warpGate > 0.001) {
    vec3 warpLo = textureLod(uDetailVolume, dCoord * (0.36 * uDetailFreq), 0.0).rgb - 0.5;
    vec3 warpHi = textureLod(uDetailVolume, dCoord * (1.95 * uDetailFreq) + vec3(uTime * 0.008, 0.0, 0.0), 0.0).rgb - 0.5;
    vec3 warp = (warpLo * 0.068 + warpHi * 0.022) * scaleNorm * vec3(1.0, 0.55 * smoothstep(0.12, 0.36, hNorm), 1.0) * warpGate;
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

  float base = textureLod(uVolume, uvw, 0.0).r;
  if (base <= 0.003) return 0.0;

  if (detailStrength > 0.015) {
    float shearMix = uWispyShear * smoothstep(0.24, 0.78, hNorm);
    vec3 aniso = mix(vec3(1.0), vec3(0.54, 1.88, 0.84), shearMix);
    vec3 drift = vec3(uTime * 0.012, uTime * 0.006, -uTime * 0.005);
    vec3 wCoord = (warpedP / scaleNorm + uDetailOffset) * aniso;

    vec3 medW = textureLod(uDetailVolume, wCoord * (1.42 * uDetailFreq) + drift * 0.35, 0.0).rgb;
    float medBillow = dot(medW, vec3(0.55, 0.30, 0.15));

    vec3 hiW = textureLod(uDetailVolume, wCoord * (4.35 * uDetailFreq) + drift, 0.0).rgb;
    float hiBillow = dot(hiW, vec3(0.50, 0.32, 0.18));

    // Close-up 3rd ultra-fine octave: fades in as the camera closes up
    float closeLod = smoothstep(5.5, 1.1, effectiveCamDist);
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

    // Regime B: Soft water-vapor fringe
    float vaporTex = mix(hiBillow, microBillow, closeLod * 0.55);
    float vaporNoise = mix(0.28, 0.94, vaporTex * 0.65 + medBillow * 0.35);
    float vaporEnvelope = smoothstep(0.004, 0.40, base) * (1.0 - smoothstep(0.35, 0.85, firmCore));
    float vaporStrength = mix(0.34, 0.52, shearMix) * (1.0 - 0.28 * smoothstep(0.55, 0.92, uvw.y));
    float vaporFringe = base * vaporEnvelope * vaporNoise * vaporStrength;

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

  // Spatiotemporal Blue Noise jitter (no slicing / moire)
  float rayJitter = sampleBlueNoise(gl_FragCoord.xy, uFrameIndex);

  vec3 invBoxSize = 1.0 / (2.0 * uBoxHalf);
  float maxDim = max(uBoxHalf.x, max(uBoxHalf.y, uBoxHalf.z));
  float cosTheta = dot(rdWorld, uSunDir);

  float sunElevFactor = clamp(1.0 - smoothstep(-0.04, 0.26, uSunDir.y), 0.0, 1.0) * (1.0 - uOvercast);
  float sunDaylight = smoothstep(-0.08, 0.05, uSunDir.y);
  vec3 effSunColor = mix(uSunColor, vec3(1.0, 0.42, 0.13), sunElevFactor * 0.74);
  vec3 sunRadiance = effSunColor * uSunIntensity * sunDaylight * (1.0 - uOvercast * 0.62);

  float p0 = dualLobePhase(cosTheta, 1.00);
  float p1 = dualLobePhase(cosTheta, 0.50);
  float p2 = mix(1.0, dualLobePhase(cosTheta, 0.25), 0.65);
  float p3 = mix(1.0, dualLobePhase(cosTheta, 0.12), 0.35);
  float silverLobe = min(hgPhase(cosTheta, 0.87), 22.0) * smoothstep(0.15, 0.92, cosTheta);

  float powderWeight = smoothstep(0.45, -0.35, cosTheta);
  vec3 spectralExt = mix(vec3(1.13, 1.00, 0.86), vec3(1.04, 1.00, 0.96), uOvercast);

  // Keep physical optical thickness invariant with cloud scale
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
  const float skipStride = 2.0;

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
      float tau = lightOpticalDepth * lightSigma;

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

      vec3 skyDiffuseTint = mix(uAmbientTop * vec3(0.84, 0.96, 1.18), uAmbientTop, uOvercast);
      vec3 topAmb = skyDiffuseTint * (0.20 + 0.80 * h) * (0.24 + 0.76 * skyVis);

      vec3 warmBounce = mix(
        uAmbientBottom,
        uAmbientBottom * vec3(1.26, 1.08, 0.86),
        0.38 * sunDaylight * (1.0 - uOvercast)
      );
      vec3 botAmb = warmBounce * (0.32 + 0.68 * (1.0 - h)) * (0.35 + 0.65 * groundVis);

      float creviceAo = mix(0.38, 1.0, exp(-(density * 0.65 + microD * 0.55)));
      vec3 ambientLight = (topAmb + botAmb) * creviceAo * (0.58 + 0.38 * uOvercast) * (0.20 + 0.80 * sunDaylight);

      // Volumetric erosion already handled in density & tau -> primary extinction stays physically solid!
      float stepExtinction = density * sigmaT * fineStep;
      float stepTrans = exp(-stepExtinction);
      float alphaStep = transmittance * (1.0 - stepTrans);

      vec3 stepLuminance = directLight + ambientLight;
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

  // Aerial perspective
  if (tWeighted > 0.001 && opacity > 0.001) {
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

  outColor = vec4(scatteredLight * uHdrEncodeScale, transmittance);
  // Premultiplied depth for exact multi-cloud hardware alpha blending (RGB: 1*src + A_src*dst)
  outDepth = vec4((tWeighted / max(uDepthRange, 1.0)) * opacity, opacity, 0.0, transmittance);
}
`;
