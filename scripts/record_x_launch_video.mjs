/**
 * Real-Time WebGL2 Launch Demo Video Recorder for X (1920x1080, 30 fps, H.264 yuv420p)
 * Records 100% genuine frames directly from the production build (`dist/`) via Chrome CDP + FFmpeg.
 */

import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { findBrowserExecutable } from '../cli/render-headless.mjs';
import { computeSolarAngles } from '../cli/sky-recipe.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT, 'dist');
const FRAMES_DIR = path.join(ROOT, 'tmp', 'x_video_frames');
const OUT_MP4 = path.join(ROOT, 'docs', 'launch_demo_x.mp4');

fs.rmSync(FRAMES_DIR, { recursive: true, force: true });
fs.mkdirSync(FRAMES_DIR, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.gz': 'application/octet-stream',
};

function startStaticServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      const fullPath = path.resolve(rootDir, rel);
      if (!fullPath.startsWith(rootDir) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      res.writeHead(200, { 'Content-Type': MIME[path.extname(fullPath)] || 'application/octet-stream' });
      fs.createReadStream(fullPath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

class CDP {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.id = 1;
    this.pending = new Map();
  }
  connect() {
    return new Promise((resolve, reject) => {
      this.ws = new WebSocket(this.wsUrl);
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
      this.ws.addEventListener('message', (ev) => {
        const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : Buffer.from(ev.data).toString('utf8'));
        if (msg.id && this.pending.has(msg.id)) {
          const { res, rej } = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          if (msg.error) rej(new Error(msg.error.message || JSON.stringify(msg.error)));
          else res(msg.result);
        }
      });
    });
  }
  send(method, params = {}) {
    return new Promise((res, rej) => {
      const cid = this.id++;
      this.pending.set(cid, { res, rej });
      this.ws.send(JSON.stringify({ id: cid, method, params }));
    });
  }
  async evalJs(expression) {
    const r = await this.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) {
      throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text || 'eval error');
    }
    return r.result?.value;
  }
  close() {
    try { this.ws?.close(); } catch { /* ignore */ }
  }
}

const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (t) => {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
};

async function main() {
  const width = 1920;
  const height = 1080;
  const { server, port } = await startStaticServer(DIST_DIR);
  const exe = findBrowserExecutable();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'x-video-cdp-'));
  const proc = spawn(
    exe,
    [
      '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${userDataDir}`,
      `--window-size=${width},${height}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] }
  );

  const wsBrowserUrl = await new Promise((resolve, reject) => {
    let buf = '';
    proc.stderr.on('data', (c) => {
      buf += c.toString('utf8');
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) resolve(m[1]);
    });
    proc.on('exit', (code) => reject(new Error(`Chrome exited (${code})`)));
  });

  const debugOrigin = wsBrowserUrl.replace(/^ws:\/\//, 'http://').replace(/\/devtools\/.*$/, '');
  const targets = await (await fetch(`${debugOrigin}/json/list`)).json();
  const cdp = new CDP(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });

  let frameIdx = 0;
  const saveFrame = async () => {
    const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
    const fp = path.join(FRAMES_DIR, `frame_${String(frameIdx).padStart(4, '0')}.png`);
    fs.writeFileSync(fp, Buffer.from(data, 'base64'));
    frameIdx++;
    if (frameIdx % 45 === 0) console.log(`  Captured ${frameIdx}/540 frames...`);
  };

  try {
    console.log('[1/5] Opening Sky mode at 1920x1080 High...');
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?seed=42017&time=17.65&alt=0.002` });
    for (let i = 0; i < 100; i++) {
      if (await cdp.evalJs('Boolean(window.__skyFactory && window.__cloudEngine)')) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    await cdp.evalJs('window.__skyFactory.waitForReady()');
    await cdp.evalJs('window.__skyFactory.setQuality("high")');
    await cdp.evalJs('window.__skyFactory.setHudVisible(false)');
    await new Promise((r) => setTimeout(r, 300));

    // Helper to apply recipe + step wind smoothly + render converged TAA frame
    const renderSkyFrame = async (recipe, windStepKm = 0.045, lightningOverride = null) => {
      await cdp.evalJs(`(() => {
        const eng = window.__cloudEngine;
        window.__skyFactory.applyRecipe(${JSON.stringify(recipe)});
        const sys = eng.skyscapeSystem;
        if (sys && sys.windOffset) {
          sys.windOffset.x += ${windStepKm};
          sys.windOffset.y += ${windStepKm * 0.62};
        }
        if (${lightningOverride !== null ? 'true' : 'false'} && sys && sys.material) {
          sys.material.uniforms.uLightningIntensity.value = ${lightningOverride ?? 0};
          sys.material.uniforms.uLightningDir.value.set(-0.22, 0.24, -0.94).normalize();
        }
        eng.renderConvergedFrames(8);
      })()`);
      await saveFrame();
    };

    // ACT 1 (0.0s - 4.0s, 120 frames): Ground (2 m) Golden Hour with drifting cloud shadows & god rays
    console.log('[2/5] Act 1: Ground (2 m) — drifting cloud shadows & golden god rays (120 frames)...');
    for (let i = 0; i < 120; i++) {
      const u = i / 119;
      const e = smooth(u);
      await renderSkyFrame(
        {
          seed: 42017,
          timeOfDay: 17.65,
          sunElevation: lerp(11.4, 9.8, e),
          sunAzimuth: lerp(189, 198, e),
          manualSun: true,
          regime: 'fair',
          coverage: 0.50,
          breaks: 0.28,
          cloudType: 0.90,
          density: 2.95,
          detail: 0.68,
          windSpeed: 0.0,
          altitudeKm: 0.002,
          yawDeg: lerp(3.5, 8.0, e),
          pitchDeg: lerp(11.5, 13.0, e),
          fov: 66,
        },
        0.055
      );
    }

    // ACT 2 (4.0s - 9.5s, 165 frames): Smooth Dawn -> Midday -> Golden Hour -> Dusk sun sweep behind cumulus!
    console.log('[3/5] Act 2: Dawn -> Midday -> Golden Hour -> Dusk sweep (165 frames)...');
    for (let i = 0; i < 165; i++) {
      const u = i / 164;
      // Spend rich cinematic time on Dawn, crisp Midday, and slow dramatic Golden Hour -> Dusk!
      let hour;
      if (u < 0.38) {
        hour = lerp(6.25, 13.0, smooth(u / 0.38));
      } else {
        hour = lerp(13.0, 19.05, smooth((u - 0.38) / 0.62));
      }
      const solar = computeSolarAngles(hour);
      await renderSkyFrame(
        {
          seed: 42017,
          timeOfDay: hour,
          sunElevation: solar.sunElevation,
          sunAzimuth: solar.sunAzimuth,
          manualSun: false,
          regime: 'fair',
          coverage: 0.49 + Math.sin(u * Math.PI) * 0.05,
          breaks: 0.28,
          cloudType: 0.90,
          density: 2.95,
          detail: 0.68,
          windSpeed: 0.0,
          altitudeKm: lerp(0.002, 0.36, smooth(Math.min(1, u * 1.4))),
          yawDeg: lerp(5.0, 9.5, u),
          pitchDeg: lerp(13.0, 11.5, u),
          fov: lerp(64, 59, smooth(Math.min(1, u * 1.4))),
        },
        0.045
      );
    }

    // ACT 3A (9.5s - 12.0s, 75 frames): Above (5.45 km) Sea of Clouds over 285 km horizon
    console.log('[4/5] Act 3: Above (5.5 km) sea of clouds & Storm Cumulonimbus Anvil (150 frames)...');
    for (let i = 0; i < 75; i++) {
      const u = i / 74;
      const e = smooth(u);
      await renderSkyFrame(
        {
          seed: 73904,
          timeOfDay: 17.35,
          sunElevation: lerp(13.2, 10.6, e),
          sunAzimuth: lerp(183, 189, e),
          manualSun: true,
          regime: 'broken',
          coverage: 0.78,
          breaks: 0.46,
          cloudType: 0.80,
          density: 2.95,
          detail: 0.68,
          windSpeed: 0.0,
          altitudeKm: 5.45,
          yawDeg: lerp(5.0, 16.0, e),
          pitchDeg: lerp(-12.5, -14.0, e),
          fov: 58,
        },
        0.06
      );
    }

    // ACT 3B (12.0s - 14.5s, 75 frames): Storm Front (Cumulonimbus Anvil + virga + internal trunk lightning!)
    for (let i = 0; i < 75; i++) {
      const u = i / 74;
      const e = smooth(u);
      // Realistic double-pulse convective sheet lightning at frames 22..32 and 48..57
      let flash = 0.0;
      if (i >= 22 && i <= 32) {
        const d = i - 22;
        flash = d === 0 ? 1.35 : d === 3 ? 1.10 : Math.max(0, 1.2 * Math.exp(-d * 0.35));
      } else if (i >= 48 && i <= 58) {
        const d = i - 48;
        flash = d === 0 ? 1.45 : d === 4 ? 0.95 : Math.max(0, 1.3 * Math.exp(-d * 0.32));
      }
      await renderSkyFrame(
        {
          seed: 96215,
          timeOfDay: 16.6,
          sunElevation: 16.5,
          sunAzimuth: 178,
          manualSun: true,
          regime: 'storm',
          coverage: 0.86,
          breaks: 0.34,
          cloudType: 0.84,
          density: 3.20,
          detail: 0.66,
          windSpeed: 0.0,
          altitudeKm: 0.35,
          yawDeg: lerp(2.0, 7.5, e),
          pitchDeg: lerp(13.5, 14.8, e),
          fov: 62,
        },
        0.08,
        flash
      );
    }

    // ACT 4 (14.5s - 18.0s, 105 frames): Cloud mode (A100 Navier-Stokes Specimen rotating in Golden Hour)
    console.log('[5/5] Act 4: Cloud specimen 3D mode + sober closing card (105 frames)...');
    await cdp.send('Page.navigate', {
      url: `http://127.0.0.1:${port}/?mode=cloud&vol=cumulus_congestus_03&sunEl=12&sunAz=184`,
    });
    for (let i = 0; i < 120; i++) {
      const ready = await cdp.evalJs(
        'Boolean(window.__skyFactory && window.__cloudEngine && !window.__skyFactory.getStats().loading)'
      );
      if (ready) break;
      await new Promise((r) => setTimeout(r, 120));
    }
    await cdp.evalJs('window.__skyFactory.setQuality("high")');
    await cdp.evalJs('window.__skyFactory.setHudVisible(false)');
    await new Promise((r) => setTimeout(r, 300));

    for (let i = 0; i < 105; i++) {
      const u = i / 104;
      const yaw = 0.25 + u * 1.15;
      const pitch = lerp(-0.10, -0.02, smooth(u));
      const sunEl = lerp(16.0, 8.5, smooth(u));
      const sunAz = lerp(172.0, 198.0, smooth(u));
      await cdp.evalJs(`(() => {
        const eng = window.__cloudEngine;
        eng.orbitYaw = eng.orbitYawGoal = ${yaw};
        eng.orbitPitch = eng.orbitPitchGoal = ${pitch};
        eng.orbitDist = eng.orbitDistGoal = 2.65;
        eng.params.preset = 'golden';
        eng.params.sunElevation = ${sunEl};
        eng.params.sunAzimuth = ${sunAz};
        eng.applySingleOrbitToCamera();
        eng.syncUniforms();
        eng.renderConvergedFrames(8);
      })()`);
      await saveFrame();
    }
  } finally {
    cdp.close();
    try { proc.kill(); } catch { /* ignore */ }
    server.close();
    setTimeout(() => { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch { /* ignore */ } }, 400);
  }

  console.log(`Recorded ${frameIdx} raw 1080p frames. Encoding X-ready H.264 MP4 with sober editorial captions...`);

  // Clean, subtle lower-left editorial typography (Segoe UI / Arial on Windows) + subtle closing card
  const fontFile = 'C\\:/Windows/Fonts/seguisb.ttf';
  const fontReg = 'C\\:/Windows/Fonts/segoeui.ttf';

  const drawLabel = (text, t0, t1) => {
    const fade = `if(lt(t,${t0}),0,if(lt(t,${t0 + 0.35}),(t-${t0})/0.35,if(lt(t,${t1 - 0.35}),1,if(lt(t,${t1}),(${t1}-t)/0.35,0))))`;
    const esc = text.replace(/:/g, '\\:').replace(/'/g, "\\'");
    return `drawtext=fontfile='${fontFile}':text='${esc}':fontsize=28:fontcolor=white@0.92:shadowcolor=black@0.55:shadowx=0:shadowy=2:x=56:y=h-76:alpha='${fade}'`;
  };

  const endFade = `if(lt(t,16.1),0,if(lt(t,16.55),(t-16.1)/0.45,1))`;
  const vf = [
    drawLabel('Ground (2 m)  ·  Real-time cloud shadows & crepuscular rays', 0.35, 3.85),
    drawLabel('Dawn -> Dusk  ·  Direct 3D sun control', 4.25, 9.25),
    drawLabel('Above (5.5 km)  ·  285 km curved-Earth horizon', 9.7, 11.85),
    drawLabel('Storm  ·  3D Navier-Stokes Supercell Anvil & virga', 12.2, 14.35),
    drawLabel('Cloud Mode  ·  14 pre-simulated 3D fluid specimens', 14.7, 16.05),
    // Subtle dark scrim only on final 1.9s closing card
    `drawbox=x=0:y=0:w=iw:h=ih:color=black@0.38:t=fill:enable='gte(t,16.15)'`,
    `drawtext=fontfile='${fontFile}':text='Cloud Atlas':fontsize=72:fontcolor=white@0.96:shadowcolor=black@0.45:shadowx=0:shadowy=4:x=(w-text_w)/2:y=(h-text_h)/2-28:alpha='${endFade}'`,
    `drawtext=fontfile='${fontReg}':text='Real-time WebGL2 volumetric skies  ·  360° .hdr export  ·  CLI & MCP  ·  MIT':fontsize=28:fontcolor=white@0.86:shadowcolor=black@0.45:shadowx=0:shadowy=2:x=(w-text_w)/2:y=(h-text_h)/2+42:alpha='${endFade}'`,
  ].join(',');

  execFileSync(
    'ffmpeg',
    [
      '-y',
      '-framerate', '30',
      '-i', path.join(FRAMES_DIR, 'frame_%04d.png'),
      '-vf', vf,
      '-c:v', 'libx264',
      '-profile:v', 'high',
      '-level', '4.2',
      '-pix_fmt', 'yuv420p',
      '-crf', '17',
      '-preset', 'slow',
      '-movflags', '+faststart',
      OUT_MP4,
    ],
    { stdio: 'inherit' }
  );

  const bytes = fs.statSync(OUT_MP4).size;
  console.log(`DONE: ${OUT_MP4} (${(bytes / (1024 * 1024)).toFixed(2)} MB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
