/**
 * The Skyscape cloud field: ONE definition of where clouds are, shared by the raymarcher, the sun
 * shadows, the ocean reflections and the ocean cloud shadows.
 *
 * Clouds are convective domes, not thresholded noise. The weather map (CloudTextures.ts) stores, per column:
 *   R = dome potential: for a dome of radius r, s - (d/r)^2. The column is cloudy where R exceeds the
 *       coverage threshold, so raising coverage grows, then merges, rounded domes.
 *   G = radius (km) of the dome that owns the column: it sets the height, so width and height stay coupled.
 *   B = synoptic field (banks and clear corridors), A = hole field (breaks through a deck).
 * The excess e = R - threshold is quadratic, so a cloud top at height ~ sqrt(e) is an exact half-ellipsoid
 * with a flat condensation base. The same quadratic yields a signed depth in KILOMETRES, which lets the
 * raymarcher sphere-trace to the surface and lets billows be added as real displacements of known size.
 */
export const CLOUD_FIELD_GLSL = /* glsl */ `
uniform sampler2D uWeatherTex;
uniform vec2 uWindOffset;         // km
uniform vec2 uSeedWeatherOffset;  // km
uniform float uSeedWeatherScale;
uniform vec2 uSeedRot;            // cos, sin
uniform float uLayerBase;         // km, condensation level
uniform float uLayerThickness;    // km
uniform float uDomeThreshold;     // from coverage
uniform float uDomeAspect;        // height / radius, from cloud type
uniform float uDeckKm;            // minimum depth of a closed deck
uniform float uSynopticAmount;    // strength of banks vs clear corridors
uniform float uHoleAmount;        // strength of the breaks

const float WEATHER_TILE_KM = 64.0;
const float WEATHER_TEXELS = 1024.0;

struct CloudColumn {
  float e;       // dome excess (> 0: cloudy column)
  float radius;  // km, horizontal size of the dome
  float rise;    // km, dome height per sqrt(e)
  float top;     // km above base
};

vec2 weatherPosition(vec2 worldXZ) {
  mat2 r = mat2(uSeedRot.x, -uSeedRot.y, uSeedRot.y, uSeedRot.x);
  return r * (worldXZ + uWindOffset + uSeedWeatherOffset) * uSeedWeatherScale;
}

// Slow field on an incommensurate 187 km period: breaks the 64 km tile up to the horizon
vec2 sampleSynoptic(vec2 wp) {
  const mat2 ROT = mat2(0.7986, -0.6018, 0.6018, 0.7986);
  return textureLod(uWeatherTex, (ROT * wp) / 187.0 + vec2(0.31, 0.17), 2.0).ba;
}

float weatherLod(float footprintKm) {
  return log2(max(footprintKm * WEATHER_TEXELS / WEATHER_TILE_KM, 1.0));
}

// Soft inversion lid: tall domes spread under it instead of being cut flat
float softLid(float h) {
  return uLayerThickness * (1.0 - exp(-h / uLayerThickness));
}

CloudColumn sampleColumn(vec2 wp, vec2 synoptic, float lod) {
  vec2 warp = (synoptic - 0.5) * 9.0;
  vec4 w = textureLod(uWeatherTex, (wp + warp) / WEATHER_TILE_KM, lod);
  CloudColumn c;
  float hole = smoothstep(0.42, 0.86, mix(w.a, synoptic.y, 0.22));
  c.e = w.r - uDomeThreshold + (synoptic.x - 0.5) * uSynopticAmount - hole * uHoleAmount;
  c.radius = max(w.g / uSeedWeatherScale, 0.15);
  // Big cells are deeper, but less than proportionally: they entrain and flatten
  c.rise = uDomeAspect * pow(c.radius, 0.75);
  c.top = softLid(c.rise * sqrt(max(c.e, 0.0)) + uDeckKm * step(0.0, c.e));
  return c;
}

// Signed depth inside the undisplaced dome (km, > 0 inside). h = km above the condensation level.
// The flat base (h > 0) is left to the caller, so billows never lift it.
// The dome is the implicit surface e = (height / rise)^2, seen through the inversion lid.
float domeDepth(float h, CloudColumn c) {
  float lidded = clamp(h / uLayerThickness, 0.0, 0.96);
  float y = max(-uLayerThickness * log(1.0 - lidded) - uDeckKm, 0.0) / c.rise;
  float F = c.e - y * y;
  float d;
  if (F > 0.0 && h < 0.96 * uLayerThickness) {
    // Inside: first-order distance F / |grad F|
    float gx = 2.0 * sqrt(max(0.8 - c.e, 0.12)) / c.radius;
    float gy = 2.0 * y / (c.rise * (1.0 - lidded));
    d = F / sqrt(gx * gx + gy * gy);
  } else {
    // Outside: horizontal run to the paraboloid, and vertical drop onto it when there is cloud below
    float run = c.radius * (sqrt(max(0.8 - c.e, 0.05)) - sqrt(clamp(0.8 - y * y, 0.0, max(0.8 - c.e, 0.05))));
    float drop = max(h - c.top, 0.0);
    d = c.e > 0.0 ? -0.8 * run * drop / sqrt(run * run + drop * drop + 1e-6) : -run;
    // Over the dome centre only the drop counts. Blended in: a threshold here draws its contour on the cloud
    d = mix(d, min(d, -0.6 * drop), smoothstep(0.15, 0.6, c.e));
  }
  return d;
}

// 0..1 opacity of the layer seen vertically
float columnCover(CloudColumn c) {
  return smoothstep(0.0, 0.22, c.e);
}
`;
