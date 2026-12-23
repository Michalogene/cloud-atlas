/**
 * Frame time of the production build (`npm run build` first), in a local headless Chrome or Edge.
 * Each figure is the median of 7 runs of 24 consecutive frames, with a GPU sync (readPixels) at both ends.
 */

import { withHeadlessSkySession } from '../cli/render-headless.mjs';
import { computeSolarAngles } from '../cli/sky-recipe.mjs';

const sky = (view, over = {}) => ({
  seed: 42017,
  timeOfDay: 15.3,
  ...computeSolarAngles(15.3),
  manualSun: false,
  regime: 'fair',
  coverage: 0.36,
  breaks: 0.14,
  cloudType: 0.88,
  density: 2.85,
  detail: 0.64,
  windSpeed: 0.65,
  ...view,
  ...over,
});

const GROUND = { altitudeKm: 0.002, yawDeg: 3.4, pitchDeg: 17, fov: 66 };
const BELOW = { altitudeKm: 0.32, yawDeg: -13.8, pitchDeg: 16, fov: 62 };
const INSIDE = { altitudeKm: 2.65, yawDeg: 13.8, pitchDeg: 1, fov: 64 };
const ABOVE = { altitudeKm: 5.45, yawDeg: 16, pitchDeg: -12.6, fov: 58 };
const STORM = { regime: 'storm', coverage: 0.88, breaks: 0.34, cloudType: 0.82, density: 3.2, windSpeed: 1.55 };
const OVERCAST = { regime: 'overcast', coverage: 1, breaks: 0, cloudType: 0.36, windSpeed: 0.95 };

const CASES = [
  ['Ground, fair', sky(GROUND)],
  ['Below, fair', sky(BELOW)],
  ['Inside, fair', sky(INSIDE)],
  ['Above, fair', sky(ABOVE)],
  ['Below, overcast', sky(BELOW, OVERCAST)],
  ['Below, storm', sky(BELOW, STORM)],
];

const MEASURE = `(() => {
  const e = window.__cloudEngine;
  const gl = e.getCanvas().getContext('webgl2');
  const px = new Uint8Array(4);
  const sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };
  const runs = [];
  e.renderConvergedFrames(24);
  for (let r = 0; r < 7; r++) {
    sync();
    const t0 = performance.now();
    e.renderConvergedFrames(24);
    sync();
    runs.push((performance.now() - t0) / 24);
  }
  runs.sort((a, b) => a - b);
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  return {
    ms: runs[3], min: runs[0], max: runs[6],
    size: gl.drawingBufferWidth + 'x' + gl.drawingBufferHeight,
    gpu: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : 'unknown',
  };
})()`;

await withHeadlessSkySession({ width: 1920, height: 1080, initialRecipe: CASES[0][1] }, async (session) => {
  let gpu = '';
  for (const quality of ['high', 'low']) {
    await session.setQuality(quality);
    for (const [label, recipe] of CASES) {
      await session.applyRecipe(recipe);
      const r = await session.evalJs(MEASURE);
      gpu = r.gpu;
      console.log(`${quality.padEnd(5)} ${r.size}  ${label.padEnd(16)} ${r.ms.toFixed(1)} ms  (${r.min.toFixed(1)}-${r.max.toFixed(1)})`);
    }
  }
  console.log(gpu);
});
