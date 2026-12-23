/**
 * Regenerates every README image and the social card from the production build (`npm run build` first).
 * Frames come straight out of the WebGL2 engine in a local headless Chrome or Edge: no retouching.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { withHeadlessSkySession } from '../cli/render-headless.mjs';
import { computeSolarAngles } from '../cli/sky-recipe.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MEDIA_DIR = path.join(ROOT, 'docs', 'media');
const OG_CARD = path.join(ROOT, 'public', 'og-card-v2.jpg');

fs.mkdirSync(MEDIA_DIR, { recursive: true });

const VIEWS = {
  ground: { altitudeKm: 0.002, yawDeg: 3.4, pitchDeg: 12, fov: 66 },
  below: { altitudeKm: 0.32, yawDeg: -13.8, pitchDeg: 12, fov: 62 },
  above: { altitudeKm: 5.45, yawDeg: 16, pitchDeg: -12, fov: 58 },
};
const FAIR = { regime: 'fair', coverage: 0.42, breaks: 0.2, cloudType: 0.9, density: 2.95, detail: 0.68, windSpeed: 0.65 };
const BROKEN = { regime: 'broken', coverage: 0.82, breaks: 0.76, cloudType: 0.68, density: 2.85, detail: 0.64, windSpeed: 0.85 };
const STORM = { regime: 'storm', coverage: 0.88, breaks: 0.34, cloudType: 0.82, density: 3.2, detail: 0.64, windSpeed: 1.55 };

const sky = (seed, timeOfDay, view, weather) => ({
  seed,
  timeOfDay,
  ...computeSolarAngles(timeOfDay),
  manualSun: false,
  ...weather,
  ...view,
});

const HERO = sky(29813, 6.4, VIEWS.below, FAIR);
const SKIES = {
  'sky-ground': sky(42017, 17.7, VIEWS.ground, FAIR),
  'sky-midday': sky(29813, 14.5, VIEWS.below, FAIR),
  'sky-above': sky(42017, 17.4, VIEWS.above, BROKEN),
  'sky-storm': sky(96215, 16.6, VIEWS.below, STORM),
  'sky-dusk': sky(88421, 18.7, VIEWS.ground, FAIR),
  'sky-blue-hour': sky(88421, 19.2, VIEWS.below, FAIR),
};

const CLOUDS = {
  'cloud-cumulus': { id: 'cumulus_congestus_01', preset: 'midday', yaw: 0.44, pitch: -0.09, dist: 2.3 },
  'cloud-supercell': { id: 'cumulonimbus_anvil_01', preset: 'storm', yaw: 0.26, pitch: -0.06, dist: 2.8 },
  'cloud-kelvin-helmholtz': { id: 'kelvin_helmholtz_01', preset: 'golden', yaw: 0.16, pitch: 0.06, dist: 2.3 },
  'cloud-lenticular': { id: 'lenticularis_01', preset: 'golden', yaw: 0.28, pitch: -0.04, dist: 2.3 },
};

async function captureSkies(session) {
  await session.applyRecipe(HERO);
  await session.capturePNG(path.join(MEDIA_DIR, 'hero.jpg'), { convergeFrames: 24 });
  await session.setViewport(1200, 630);
  await session.capturePNG(OG_CARD, { convergeFrames: 24 });
  await session.setViewport(1280, 720);
  for (const [name, recipe] of Object.entries(SKIES)) {
    await session.applyRecipe(recipe);
    await session.capturePNG(path.join(MEDIA_DIR, `${name}.jpg`), { convergeFrames: 24 });
  }
}

async function captureClouds(session) {
  await session.setViewport(1280, 720);
  for (const [name, c] of Object.entries(CLOUDS)) {
    await session.evalJs(`(async () => {
      window.__skyFactory.setSingleMode('${c.id}', '${c.preset}');
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      await wait(400);
      for (let i = 0; i < 100 && window.__skyFactory.getStats().loading; i++) await wait(100);
      await wait(300);
      const e = window.__cloudEngine;
      e.orbitYaw = e.orbitYawGoal = ${c.yaw};
      e.orbitPitch = e.orbitPitchGoal = ${c.pitch};
      e.orbitDist = e.orbitDistGoal = ${c.dist};
      e.applySingleOrbitToCamera();
    })()`);
    await session.capturePNG(path.join(MEDIA_DIR, `${name}.jpg`), { convergeFrames: 24 });
  }
}

// Tone-mapped preview of the same linear 360° buffer that the .hdr export writes to disk
async function captureHdrPreview(session) {
  await session.applyRecipe(HERO);
  const url = await session.evalJs(`(() => {
    const w = 2048, h = 1024;
    const src = window.__cloudEngine.captureEquirectangularHDR(w, h, 4);
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = ((h - 1 - y) * w + x) * 4, o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) img.data[o + c] = 255 * Math.pow(1 - Math.exp(-src[i + c] * 1.4), 1 / 2.2);
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return canvas.toDataURL('image/jpeg', 0.86);
  })()`);
  fs.writeFileSync(path.join(MEDIA_DIR, 'hdr-360.jpg'), Buffer.from(url.split(',')[1], 'base64'));
}

const only = process.argv[2];
const jobs = { skies: captureSkies, clouds: captureClouds, hdr: captureHdrPreview };
for (const [name, job] of Object.entries(jobs)) {
  if (only && only !== name) continue;
  await withHeadlessSkySession({ width: 1920, height: 1080, initialRecipe: HERO }, async (session) => {
    await session.setQuality('ultra');
    await job(session);
  });
  console.log(`${name}: done`);
}
