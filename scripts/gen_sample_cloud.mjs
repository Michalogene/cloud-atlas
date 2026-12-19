import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { performance } from 'node:perf_hooks';

const RES = 128;
const BOUNDS = [2.25, 1.38, 1.65]; // Cohesive, broad-based asymmetric cumulus congestus
const OUT_DIR = path.resolve(process.cwd(), 'public', 'volumes');
const BIN_PATH = path.join(OUT_DIR, 'cumulus_sample.bin.gz');
const MANIFEST_PATH = path.join(OUT_DIR, 'manifest.json');

// Deterministic PRNG (Mulberry32)
function createRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rng = createRng(884219);

// Permutation table & 12-direction 3D gradients
const PERM = new Uint8Array(512);
const P = new Uint8Array(256);
for (let i = 0; i < 256; i++) P[i] = i;
for (let i = 255; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  const tmp = P[i];
  P[i] = P[j];
  P[j] = tmp;
}
for (let i = 0; i < 512; i++) PERM[i] = P[i & 255];

const GRAD3 = new Float32Array([
  1, 1, 0, -1, 1, 0, 1, -1, 0, -1, -1, 0,
  1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, -1,
  0, 1, 1, 0, -1, 1, 0, 1, -1, 0, -1, -1,
]);

function gradDot(hash, x, y, z) {
  const idx = (hash % 12) * 3;
  return GRAD3[idx] * x + GRAD3[idx + 1] * y + GRAD3[idx + 2] * z;
}

function fade(t) {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function remap(v, lo1, hi1, lo2, hi2) {
  const t = clamp((v - lo1) / (hi1 - lo1), 0, 1);
  return lo2 + t * (hi2 - lo2);
}

function perlin3(x, y, z) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const X = xi & 255;
  const Y = yi & 255;
  const Z = zi & 255;

  const fx = x - xi;
  const fy = y - yi;
  const fz = z - zi;

  const u = fade(fx);
  const v = fade(fy);
  const w = fade(fz);

  const A = PERM[X] + Y;
  const AA = PERM[A] + Z;
  const AB = PERM[A + 1] + Z;
  const B = PERM[X + 1] + Y;
  const BA = PERM[B] + Z;
  const BB = PERM[B + 1] + Z;

  const x1 = lerp(gradDot(PERM[AA], fx, fy, fz), gradDot(PERM[BA], fx - 1, fy, fz), u);
  const x2 = lerp(gradDot(PERM[AB], fx, fy - 1, fz), gradDot(PERM[BB], fx - 1, fy - 1, fz), u);
  const y1 = lerp(x1, x2, v);

  const x3 = lerp(gradDot(PERM[AA + 1], fx, fy, fz - 1), gradDot(PERM[BA + 1], fx - 1, fy, fz - 1), u);
  const x4 = lerp(gradDot(PERM[AB + 1], fx, fy - 1, fz - 1), gradDot(PERM[BB + 1], fx - 1, fy - 1, fz - 1), u);
  const y2 = lerp(x3, x4, v);

  return lerp(y1, y2, w) * 0.5 + 0.5;
}

function perlinFbm(x, y, z) {
  let val = 0;
  let amp = 0.52;
  let freq = 1.0;
  for (let i = 0; i < 4; i++) {
    val += amp * perlin3(x * freq, y * freq, z * freq);
    freq *= 2.02;
    amp *= 0.48;
  }
  return clamp(val, 0, 1);
}

// Precomputed periodic 3D Worley grids for plump rounded cauliflower billows
function createWorleyGrid(period, jitter = 0.88) {
  const total = period * period * period * 3;
  const grid = new Float32Array(total);
  const pad = (1 - jitter) * 0.5;
  for (let i = 0; i < total; i++) {
    grid[i] = pad + rng() * jitter;
  }
  return { period, grid };
}

function worleyBillow(x, y, z, wg) {
  const p = wg.period;
  const grid = wg.grid;
  const sx = x * p;
  const sy = y * p;
  const sz = z * p;

  const cx = Math.floor(sx);
  const cy = Math.floor(sy);
  const cz = Math.floor(sz);
  const fx = sx - cx;
  const fy = sy - cy;
  const fz = sz - cz;

  let minD2 = 4.0;
  const p2 = p * p;

  for (let dz = -1; dz <= 1; dz++) {
    let nz = (cz + dz) % p;
    if (nz < 0) nz += p;
    const zOff = nz * p2;

    for (let dy = -1; dy <= 1; dy++) {
      let ny = (cy + dy) % p;
      if (ny < 0) ny += p;
      const yzOff = zOff + ny * p;

      for (let dx = -1; dx <= 1; dx++) {
        let nx = (cx + dx) % p;
        if (nx < 0) nx += p;
        const idx = (yzOff + nx) * 3;

        const px = dx + grid[idx] - fx;
        const py = dy + grid[idx + 1] - fy;
        const pz = dz + grid[idx + 2] - fz;
        const d2 = px * px + py * py + pz * pz;
        if (d2 < minD2) minD2 = d2;
      }
    }
  }

  // Plump rounded dome profile with sharp crevices between lobes
  const raw = remap(1.0 - Math.sqrt(minD2), 0.08, 0.94, 0.0, 1.0);
  return Math.pow(raw, 0.8);
}

const W_LO = createWorleyGrid(5, 0.90);
const W_MID = createWorleyGrid(10, 0.92);
const W_HI = createWorleyGrid(20, 0.92);

// Cohesive terraced Cumulus Congestus silhouette:
// Built from a rich cluster of 24 overlapping convective puffs cascading down from a dominant
// boiling summit into multi-tier shoulders & a broad flat condensation deck (NO isolated bowling-pin fingers!)
const PUFFS = [
  // Broad low condensation shelf (forms flat-bottomed cumulus deck)
  { x: -0.62, y: 0.30, z: 0.08, r: 0.38 },
  { x: -0.34, y: 0.32, z: -0.14, r: 0.44 },
  { x: -0.26, y: 0.33, z: 0.22, r: 0.40 },
  { x: 0.04, y: 0.34, z: 0.04, r: 0.48 },
  { x: 0.36, y: 0.31, z: -0.12, r: 0.42 },
  { x: 0.42, y: 0.30, z: 0.20, r: 0.37 },
  { x: 0.70, y: 0.28, z: -0.04, r: 0.31 },
  { x: -0.82, y: 0.27, z: -0.05, r: 0.27 },

  // Mid convective body (cohesive terraced mass bridging base to upper towers)
  { x: -0.44, y: 0.50, z: 0.06, r: 0.36 },
  { x: -0.16, y: 0.54, z: -0.08, r: 0.40 },
  { x: 0.02, y: 0.52, z: 0.18, r: 0.35 },
  { x: 0.24, y: 0.50, z: -0.16, r: 0.34 },
  { x: 0.36, y: 0.49, z: 0.08, r: 0.34 },
  { x: 0.58, y: 0.42, z: -0.06, r: 0.26 },
  { x: -0.64, y: 0.44, z: 0.14, r: 0.25 },

  // Dominant boiling congestus summit (asymmetric left-center terraced cauliflower head)
  { x: -0.22, y: 0.74, z: -0.02, r: 0.34 },
  { x: -0.04, y: 0.72, z: 0.10, r: 0.30 },
  { x: -0.34, y: 0.68, z: -0.14, r: 0.27 },
  { x: -0.16, y: 0.93, z: -0.04, r: 0.27 },
  { x: -0.28, y: 0.88, z: 0.09, r: 0.22 },
  { x: -0.09, y: 1.06, z: -0.06, r: 0.21 },
  { x: -0.22, y: 1.03, z: 0.04, r: 0.18 },

  // Cascading secondary convective shoulder on the right (lower than main head for natural hierarchy)
  { x: 0.26, y: 0.68, z: 0.04, r: 0.29 },
  { x: 0.36, y: 0.78, z: 0.11, r: 0.22 },
  { x: 0.16, y: 0.79, z: -0.12, r: 0.23 },
];

// Soft-gradient macro density field (leaves generous 0..1 gradient band so the real-time shader's
// dual-frequency Worley texture can deeply sculpt protruding cauliflower florets!)
function evaluateSoftEnvelope(px, py, pz) {
  let maxVal = 0;
  let sumOverlap = 0;
  for (let i = 0; i < PUFFS.length; i++) {
    const p = PUFFS[i];
    const dx = px - p.x;
    const dy = (py - p.y) * 1.08;
    const dz = pz - p.z;
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) / p.r;
    if (dist < 1.25) {
      // Wide linear-smooth falloff (0 at r=1.25 -> 1 at center) gives deep sculptural margin!
      const v = smoothstep(1.25, 0.0, dist);
      if (v > maxVal) maxVal = v;
      sumOverlap += v * v;
    }
  }
  return clamp(maxVal * 0.82 + Math.sqrt(sumOverlap) * 0.28, 0, 1);
}

const t0 = performance.now();
const voxels = new Uint8Array(RES * RES * RES);
const [bx, by, bz] = BOUNDS;
const invResMinus1 = 1.0 / (RES - 1);
let nonZeroCount = 0;

for (let z = 0; z < RES; z++) {
  const vz = z * invResMinus1;
  const pzBase = (vz - 0.5) * bz;
  const edgeZ = smoothstep(0.0, 0.055, vz) * smoothstep(1.0, 0.945, vz);
  if (edgeZ <= 0) continue;

  const zOffset = z * RES * RES;

  for (let y = 0; y < RES; y++) {
    const vy = y * invResMinus1;
    const pyBase = vy * by;
    const edgeY = smoothstep(0.03, 0.09, vy) * smoothstep(1.0, 0.935, vy);
    if (edgeY <= 0) continue;

    const yzOffset = zOffset + y * RES;

    for (let x = 0; x < RES; x++) {
      const vx = x * invResMinus1;
      const pxBase = (vx - 0.5) * bx;
      const edgeX = smoothstep(0.0, 0.055, vx) * smoothstep(1.0, 0.945, vx);
      if (edgeX <= 0) continue;

      if (Math.abs(pxBase) > 1.08 || Math.abs(pzBase) > 0.78 || pyBase > 1.32) continue;

      // Multi-scale turbulent domain warping breaks any puff symmetry
      const wx =
        (perlin3(pxBase * 1.35 + 2.9, pyBase * 1.35, pzBase * 1.35 + 1.1) - 0.5) * 0.24 +
        (perlin3(pxBase * 3.1 + 6.4, pyBase * 3.1 + 1.8, pzBase * 3.1) - 0.5) * 0.09;
      const wy =
        (perlin3(pxBase * 1.35 + 8.3, pyBase * 1.35 + 2.1, pzBase * 1.35) - 0.5) * 0.14;
      const wz =
        (perlin3(pxBase * 1.35, pyBase * 1.35 + 5.7, pzBase * 1.35 + 4.3) - 0.5) * 0.24 +
        (perlin3(pxBase * 3.1, pyBase * 3.1 + 4.9, pzBase * 3.1 + 8.7) - 0.5) * 0.09;

      const px = pxBase + wx + smoothstep(0.2, 0.9, vy) * 0.07;
      const py = pyBase + wy * smoothstep(0.14, 0.35, vy);
      const pz = pzBase + wz;

      let baseShape = evaluateSoftEnvelope(px, py, pz);
      if (baseShape <= 0.015) continue;

      // Flat-yet-rugged LCL condensation base
      const baseNoise =
        (perlin3(px * 2.0 + 4.7, 0.5, pz * 2.0 + 2.1) - 0.5) * 0.075 +
        (perlin3(px * 4.6 + 1.3, 1.6, pz * 4.6 + 6.8) - 0.5) * 0.036;
      const lcl = 0.185 + baseNoise;
      const flatBase = smoothstep(lcl - 0.015, lcl + 0.095, pyBase);
      baseShape *= flatBase;
      if (baseShape <= 0.01) continue;

      // Aspect-corrected isotropic 3D Perlin-Worley cauliflower field
      const sx = px * 0.45 + 0.5;
      const sy = py * 0.45 + 0.5;
      const sz = pz * 0.45 + 0.5;

      const wLo = worleyBillow(sx, sy, sz, W_LO);
      const wMid = worleyBillow(sx, sy, sz, W_MID);
      const wHi = worleyBillow(sx, sy, sz, W_HI);
      const worleyFbm = wLo * 0.52 + wMid * 0.32 + wHi * 0.16;

      const pFbm = perlinFbm(px * 2.0 + 1.5, py * 2.0 + 3.8, pz * 2.0 + 2.9);
      const perlinWorley = remap(pFbm, 0.0, 1.0, worleyFbm * 0.68, 1.0);

      // Nubis remap sculpting: carves bold convective lobes while PRESERVING a smooth 0..1 gradient
      // (no hard smoothstep wall!) so the GPU shader can deeply sculpt crisp cauliflower florets!
      const macroErode = (1.0 - perlinWorley) * lerp(0.38, 0.58, smoothstep(0.16, 0.85, vy));
      let density = remap(baseShape, macroErode, 1.0, 0.0, 1.0);

      if (density > 0.002) {
        // Fine cauliflower breakup baked into outer half
        const shellWeight = smoothstep(0.92, 0.05, density);
        const fineBillow = wMid * 0.46 + wHi * 0.54;
        density = remap(density, (1.0 - fineBillow) * 0.28 * shellWeight, 1.0, 0.0, 1.0);

        // Internal convective core heterogeneity
        const coreVar = lerp(0.65, 1.15, clamp(wLo * 0.58 + pFbm * 0.42, 0, 1));
        density = clamp(density * coreVar, 0, 1);

        // Preserve smooth gradient for real-time Nubis shader erosion
        density = Math.pow(density, 0.88) * edgeX * edgeY * edgeZ;

        const q = Math.round(clamp(density, 0, 1) * 255);
        if (q > 0) {
          voxels[yzOffset + x] = q;
          nonZeroCount++;
        }
      }
    }
  }
}

fs.mkdirSync(OUT_DIR, { recursive: true });
const compressed = zlib.gzipSync(voxels, { level: 9 });
fs.writeFileSync(BIN_PATH, compressed);

const manifest = {
  version: 1,
  volumes: [
    {
      id: 'cumulus_sample',
      name: 'Cumulus Congestus',
      category: 'Cumulus',
      description: 'Cohesive terraced Perlin-Worley cumulus congestus with flat LCL base',
      url: './volumes/cumulus_sample.bin.gz',
      resolution: [RES, RES, RES],
      bounds: BOUNDS,
      format: 'uint8-gzip',
      defaultDensity: 3.2,
      vdbUrl: null,
    },
  ],
};

fs.writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + '\n', 'utf8');

const elapsedMs = (performance.now() - t0).toFixed(0);
const fillPct = ((nonZeroCount / voxels.length) * 100).toFixed(1);
const sizeKB = (compressed.length / 1024).toFixed(1);
console.log(
  `[Cloud Atlas] Generated ${RES}³ cumulus congestus in ${elapsedMs} ms ` +
    `(fill: ${fillPct}%, gzip: ${sizeKB} KB) -> ${path.relative(process.cwd(), BIN_PATH)}`
);
