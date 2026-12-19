/**
 * Reproducible Launch Visual Proofs, Hero-Cloud 360° HDRI Validation, Benchmarks, OG Card & Live GIF Recorder
 * Captures 100% real frames directly from the production WebGL2 build (`dist/`).
 */

import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { withHeadlessSkySession } from '../cli/render-headless.mjs';
import { computeSolarAngles } from '../cli/sky-recipe.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const PROOFS_DIR = path.join(ROOT, 'docs', 'proofs');
const GIF_FRAMES_DIR = path.join(ROOT, 'tmp', 'gif_frames');
const DEMO_GIF_PATH = path.join(ROOT, 'docs', 'demo.gif');
const OG_CARD_PATH = path.join(ROOT, 'public', 'og-card.png');

fs.mkdirSync(PROOFS_DIR, { recursive: true });
fs.mkdirSync(GIF_FRAMES_DIR, { recursive: true });

const BASE_RECIPES = {
  cumulus: {
    seed: 42017,
    timeOfDay: 13.4,
    sunElevation: 51.0,
    sunAzimuth: 162,
    manualSun: true,
    regime: 'fair',
    coverage: 0.48,
    breaks: 0.22,
    cloudType: 0.94,
    density: 3.15,
    detail: 0.72,
    windSpeed: 0.45,
    altitudeKm: 0.42,
    yawDeg: 8,
    pitchDeg: 14,
    fov: 58,
  },
  sunEdge: {
    seed: 42017,
    timeOfDay: 17.65,
    sunElevation: 10.6,
    sunAzimuth: 194,
    manualSun: true,
    regime: 'fair',
    coverage: 0.52,
    breaks: 0.28,
    cloudType: 0.90,
    density: 2.95,
    detail: 0.68,
    windSpeed: 0.45,
    altitudeKm: 0.42,
    yawDeg: 6,
    pitchDeg: 12,
    fov: 58,
  },
  groundGolden: {
    seed: 42017,
    timeOfDay: 17.65,
    sunElevation: 10.8,
    sunAzimuth: 196,
    manualSun: true,
    regime: 'fair',
    coverage: 0.50,
    breaks: 0.28,
    cloudType: 0.90,
    density: 2.95,
    detail: 0.68,
    windSpeed: 0.55,
    altitudeKm: 0.002,
    yawDeg: 6,
    pitchDeg: 12,
    fov: 66,
  },
  dusk: {
    seed: 88421,
    timeOfDay: 18.88,
    sunElevation: 2.2,
    sunAzimuth: 192,
    manualSun: true,
    regime: 'broken',
    coverage: 0.64,
    breaks: 0.46,
    cloudType: 0.76,
    density: 2.85,
    detail: 0.66,
    windSpeed: 0.55,
    altitudeKm: 0.55,
    yawDeg: 10,
    pitchDeg: 11,
    fov: 60,
  },
  above: {
    seed: 73904,
    timeOfDay: 17.35,
    sunElevation: 12.5,
    sunAzimuth: 186,
    manualSun: true,
    regime: 'broken',
    coverage: 0.78,
    breaks: 0.46,
    cloudType: 0.80,
    density: 2.95,
    detail: 0.68,
    windSpeed: 0.50,
    altitudeKm: 5.45,
    yawDeg: 10,
    pitchDeg: -13,
    fov: 58,
  },
  overcast: {
    seed: 55109,
    timeOfDay: 13.0,
    sunElevation: 44.0,
    sunAzimuth: 166,
    manualSun: false,
    regime: 'overcast',
    coverage: 1.0,
    breaks: 0.0,
    cloudType: 0.36,
    density: 2.85,
    detail: 0.68,
    windSpeed: 0.90,
    altitudeKm: 0.42,
    yawDeg: 8,
    pitchDeg: 18,
    fov: 62,
  },
  storm: {
    seed: 96215,
    timeOfDay: 16.6,
    sunElevation: 17.0,
    sunAzimuth: 178,
    manualSun: true,
    regime: 'storm',
    coverage: 0.86,
    breaks: 0.34,
    cloudType: 0.84,
    density: 3.20,
    detail: 0.66,
    windSpeed: 1.50,
    altitudeKm: 0.35,
    yawDeg: 4,
    pitchDeg: 14,
    fov: 62,
  },
};

const SIX_SEEDS = [
  { seed: 10421, label: 'Seed #10421 · Midday Cumulus', timeOfDay: 12.8, regime: 'fair', coverage: 0.46, breaks: 0.20, cloudType: 0.92, altitudeKm: 0.42, pitchDeg: 14 },
  { seed: 29813, label: 'Seed #29813 · Dawn Glow', timeOfDay: 6.28, regime: 'fair', coverage: 0.52, breaks: 0.28, cloudType: 0.85, altitudeKm: 0.45, pitchDeg: 12 },
  { seed: 55109, label: 'Seed #55109 · Broken Holes', timeOfDay: 15.2, regime: 'broken', coverage: 0.78, breaks: 0.74, cloudType: 0.70, altitudeKm: 0.38, pitchDeg: 20 },
  { seed: 73904, label: 'Seed #73904 · Sea of Clouds', timeOfDay: 17.3, regime: 'broken', coverage: 0.76, breaks: 0.48, cloudType: 0.80, altitudeKm: 5.45, pitchDeg: -13 },
  { seed: 88421, label: 'Seed #88421 · Dusk Horizon', timeOfDay: 18.86, regime: 'fair', coverage: 0.56, breaks: 0.34, cloudType: 0.86, altitudeKm: 0.48, pitchDeg: 11 },
  { seed: 96215, label: 'Seed #96215 · Storm Front', timeOfDay: 16.5, regime: 'storm', coverage: 0.86, breaks: 0.32, cloudType: 0.84, altitudeKm: 0.35, pitchDeg: 14 },
];

async function main() {
  const report = {
    capturedAt: new Date().toISOString(),
    benchmarks: {},
    hdri: {},
    proofs: {},
  };

  console.log('[1/6] Launching headless WebGL2 proof & 1080p benchmark session...');
  await withHeadlessSkySession({ width: 1920, height: 1080, initialRecipe: BASE_RECIPES.groundGolden }, async (session) => {
    await session.setQuality('high');

    // Measure 1920x1080 High across key viewpoints
    await session.applyRecipe(BASE_RECIPES.groundGolden);
    report.benchmarks.desktop1080pHighGround = await session.measureStats(1600);
    report.proofs.ground = await session.capturePNG(path.join(PROOFS_DIR, '09_ground_view.png'));

    await session.applyRecipe(BASE_RECIPES.above);
    report.benchmarks.desktop1080pHighAbove = await session.measureStats(1600);
    report.proofs.above = await session.capturePNG(path.join(PROOFS_DIR, '07_above_clouds_horizon.png'));

    await session.applyRecipe(BASE_RECIPES.overcast);
    report.proofs.overcast = await session.capturePNG(path.join(PROOFS_DIR, '08_overcast_sculpted.png'));

    await session.applyRecipe(BASE_RECIPES.storm);
    report.benchmarks.desktop1080pHighStorm = await session.measureStats(1600);
    report.proofs.storm = await session.capturePNG(path.join(PROOFS_DIR, '10_storm_anvil_virga.png'));

    await session.applyRecipe(BASE_RECIPES.cumulus);
    report.benchmarks.desktop1080pHighMidday = await session.measureStats(1600);

    // Capture crisp 1200x630 Open Graph / X social card with golden god rays behind cumulus + ground shadows!
    console.log('[2/6] Capturing 1200x630 OG card (Golden Hour God Rays + Ground Shadows)...');
    await session.setViewport(1200, 630, false);
    await session.applyRecipe(BASE_RECIPES.groundGolden);
    report.proofs.ogCard = await session.capturePNG(OG_CARD_PATH, { hideHud: true, convergeFrames: 20 });

    // 1280x720 proofs + 720p High/Fast benchmarks
    console.log('[3/6] Capturing 720p visual proofs (Cumulus, Sun Edge + God Rays, Dusk)...');
    await session.setViewport(1280, 720, false);
    await session.setQuality('high');
    await session.applyRecipe(BASE_RECIPES.cumulus);
    report.proofs.cumulus = await session.capturePNG(path.join(PROOFS_DIR, '01_cumulus_flat_base.png'));
    report.benchmarks.desktopHigh1280x720 = await session.measureStats(1500);

    await session.setQuality('fast');
    report.benchmarks.desktopFast1280x720 = await session.measureStats(1500);
    await session.setQuality('high');

    await session.applyRecipe(BASE_RECIPES.sunEdge);
    report.proofs.sunEdge = await session.capturePNG(path.join(PROOFS_DIR, '02_sun_piercing_edge.png'));

    await session.applyRecipe(BASE_RECIPES.dusk);
    report.proofs.dusk = await session.capturePNG(path.join(PROOFS_DIR, '03_dusk_crepuscule.png'));

    // Real 2048x1024 360° Linear Radiance .hdr export (with Hero fluid clouds!) & Three.js RGBELoader validation
    console.log('[4/6] Exporting & validating 2048x1024 360° Radiance .hdr (6-face cubemap + Hero clouds)...');
    await session.applyRecipe({
      ...BASE_RECIPES.sunEdge,
      sunElevation: 11.2,
      sunAzimuth: 185,
      windSpeed: 0.0,
      yawDeg: 0,
    });
    const hdrPath = path.join(ROOT, 'sky-exports', 'sample_golden_2k.hdr');
    const hdrInfo = await session.captureHDR(hdrPath, { width: 2048, height: 1024, samples: 4 });
    const rawBuf = fs.readFileSync(hdrPath);
    const parsed = new RGBELoader().parse(
      rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength)
    );
    report.hdri = {
      path: path.relative(ROOT, hdrPath),
      bytes: hdrInfo.bytes,
      width: parsed.width,
      height: parsed.height,
      peakLuminance: Number(hdrInfo.peakLuminance.toFixed(2)),
      rgbeLoaderVerified: parsed.width === 2048 && parsed.height === 1024 && hdrInfo.peakLuminance > 10,
      includesHeroFluidClouds: true,
    };

    // 6 visibly distinct skies by seed
    console.log('[5/6] Capturing 6 visibly distinct seeded skies...');
    const seedPaths = [];
    for (let i = 0; i < SIX_SEEDS.length; i++) {
      const s = SIX_SEEDS[i];
      const solar = computeSolarAngles(s.timeOfDay);
      await session.applyRecipe({
        seed: s.seed,
        timeOfDay: s.timeOfDay,
        sunElevation: solar.sunElevation,
        sunAzimuth: solar.sunAzimuth,
        manualSun: false,
        regime: s.regime,
        coverage: s.coverage,
        breaks: s.breaks,
        cloudType: s.cloudType,
        density: s.regime === 'storm' ? 3.2 : 2.95,
        detail: 0.68,
        windSpeed: 0.4,
        altitudeKm: s.altitudeKm,
        yawDeg: 8,
        pitchDeg: s.pitchDeg,
        fov: 60,
      });
      const p = path.join(ROOT, 'tmp', `seed_${i}_${s.seed}.png`);
      await session.capturePNG(p, { hideHud: true, convergeFrames: 14 });
      seedPaths.push({ path: p, label: s.label });
    }

    // Real 36-frame Dawn -> Dusk animated GIF frames at 720x405 (16:9, Ground view with shadows & god rays!)
    console.log('[6/6] Recording 36 live Dawn->Dusk frames for README demo.gif & Mobile 390x844 proof...');
    await session.setViewport(720, 405, false);
    await session.setQuality('high');
    await session.setHudVisible(false);
    await new Promise((r) => setTimeout(r, 260));
    const totalFrames = 36;
    for (let i = 0; i < totalFrames; i++) {
      const u = i / (totalFrames - 1);
      const hour = 6.2 + u * (19.25 - 6.2);
      const solar = computeSolarAngles(hour);
      await session.applyRecipe({
        ...BASE_RECIPES.groundGolden,
        seed: 42017,
        timeOfDay: hour,
        sunElevation: solar.sunElevation,
        sunAzimuth: solar.sunAzimuth,
        manualSun: false,
        coverage: 0.46 + Math.sin(u * Math.PI) * 0.10,
        breaks: 0.28,
        yawDeg: 4 + u * 5,
        pitchDeg: 13,
      });
      const framePath = path.join(GIF_FRAMES_DIR, `frame_${String(i).padStart(3, '0')}.png`);
      await session.capturePNG(framePath, { hideHud: false, convergeFrames: 10 });
    }

    // Mobile viewport UI screenshot + benchmark
    await session.setViewport(390, 844, true);
    await session.setHudVisible(true);
    await session.setQuality('fast');
    await session.applyRecipe(BASE_RECIPES.groundGolden);
    report.benchmarks.mobileFast390x844 = await session.measureStats(1600);
    await session.capturePNG(path.join(PROOFS_DIR, '06_mobile_ui.png'), {
      hideHud: false,
      convergeFrames: 14,
    });

    // Stitch 6-seed contact sheet using Python Pillow
    const stitchPy = `
from PIL import Image, ImageDraw

items = ${JSON.stringify(seedPaths)}
tw, th = 640, 360
grid = Image.new('RGB', (tw * 3, th * 2), (10, 14, 22))
draw = ImageDraw.Draw(grid)
for idx, it in enumerate(items):
    im = Image.open(it['path']).convert('RGB').resize((tw, th), Image.LANCZOS)
    x = (idx % 3) * tw
    y = (idx // 3) * th
    grid.paste(im, (x, y))
    draw.rectangle([x + 10, y + th - 34, x + 280, y + th - 10], fill=(12, 16, 26))
    draw.text((x + 18, y + th - 28), it['label'], fill=(248, 250, 252))
grid.save(r'${path.join(PROOFS_DIR, '04_six_seeds_grid.png')}', optimize=True)
print('STITCHED_6_SEEDS_OK')
`;
    execFileSync('python', ['-c', stitchPy], { stdio: 'inherit' });
  });

  // Encode real animated GIF via FFmpeg 2-pass palettegen/paletteuse
  const palettePath = path.join(ROOT, 'tmp', 'palette.png');
  execFileSync(
    'ffmpeg',
    [
      '-y',
      '-framerate',
      '12',
      '-i',
      path.join(GIF_FRAMES_DIR, 'frame_%03d.png'),
      '-vf',
      'fps=12,scale=720:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff',
      palettePath,
    ],
    { stdio: 'pipe' }
  );
  execFileSync(
    'ffmpeg',
    [
      '-y',
      '-framerate',
      '12',
      '-i',
      path.join(GIF_FRAMES_DIR, 'frame_%03d.png'),
      '-i',
      palettePath,
      '-lavfi',
      'fps=12,scale=720:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3',
      DEMO_GIF_PATH,
    ],
    { stdio: 'pipe' }
  );
  const gifBytes = fs.statSync(DEMO_GIF_PATH).size;
  report.demoGif = {
    path: path.relative(ROOT, DEMO_GIF_PATH),
    bytes: gifBytes,
    sizeMB: Number((gifBytes / (1024 * 1024)).toFixed(2)),
  };

  // Tonemap the 2K .hdr using Three.js RGBELoader + Pillow ACES Filmic for docs/proofs/05_hdri_360_preview.png
  const hdrBuf = fs.readFileSync(path.join(ROOT, 'sky-exports', 'sample_golden_2k.hdr'));
  const parsedHdr = new RGBELoader().parse(
    hdrBuf.buffer.slice(hdrBuf.byteOffset, hdrBuf.byteOffset + hdrBuf.byteLength)
  );
  const rawRgb8 = Buffer.alloc(parsedHdr.width * parsedHdr.height * 3);
  const halfToFloat = (h) => {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  };
  const aces = (x) => {
    const v = x * 0.85;
    const m = Math.max(0, Math.min(1, (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)));
    return Math.round(Math.pow(m, 1 / 2.2) * 255);
  };
  const w = parsedHdr.width;
  const h = parsedHdr.height;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const si = (y * w + x) * 4;
      const di = (y * w + x) * 3;
      rawRgb8[di] = aces(halfToFloat(parsedHdr.data[si]));
      rawRgb8[di + 1] = aces(halfToFloat(parsedHdr.data[si + 1]));
      rawRgb8[di + 2] = aces(halfToFloat(parsedHdr.data[si + 2]));
    }
  }
  const tmpRaw = path.join(ROOT, 'tmp', 'hdr_preview.rgb');
  fs.writeFileSync(tmpRaw, rawRgb8);
  execFileSync(
    'python',
    [
      '-c',
      `from PIL import Image; im = Image.frombytes('RGB', (${w}, ${h}), open(r'${tmpRaw}','rb').read()); im.resize((1024, 512), Image.LANCZOS).save(r'${path.join(PROOFS_DIR, '05_hdri_360_preview.png')}', optimize=True)`,
    ],
    { stdio: 'inherit' }
  );

  fs.writeFileSync(path.join(PROOFS_DIR, 'benchmarks.json'), JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log('ALL_PROOFS_DONE');
  console.log(JSON.stringify(report, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
