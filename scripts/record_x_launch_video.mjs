/**
 * Real-Time WebGL2 Launch Demo Video, Specimen Contact Sheet, OG Card & GIF Recorder for X
 * Leads with isolated 3D Navier-Stokes fluid clouds (`Cloud` mode), 100% captured from `dist/`.
 */

import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { findBrowserExecutable } from '../cli/render-headless.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT, 'dist');
const FRAMES_DIR = path.join(ROOT, 'tmp', 'x_cloud_frames');
const GIF_FRAMES_DIR = path.join(ROOT, 'tmp', 'x_cloud_gif');
const GRID_DIR = path.join(ROOT, 'tmp', 'x_cloud_grid');
const OUT_MP4 = path.join(ROOT, 'docs', 'launch_demo_x.mp4');
const OUT_GIF = path.join(ROOT, 'docs', 'demo.gif');
const OUT_OG = path.join(ROOT, 'public', 'og-card.png');
const OUT_GRID = path.join(ROOT, 'docs', 'proofs', '11_cloud_specimens_grid.png');

for (const d of [FRAMES_DIR, GIF_FRAMES_DIR, GRID_DIR]) {
  fs.rmSync(d, { recursive: true, force: true });
  fs.mkdirSync(d, { recursive: true });
}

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
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'x-cloud-cdp-'));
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

  const setViewport = async (w, h) => {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
    await new Promise((r) => setTimeout(r, 220));
  };

  const waitLoaded = async () => {
    for (let i = 0; i < 140; i++) {
      const ok = await cdp.evalJs(
        'Boolean(window.__skyFactory && window.__cloudEngine && !window.__skyFactory.getStats().loading)'
      );
      if (ok) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    await new Promise((r) => setTimeout(r, 340));
  };

  const openSpecimen = async (volId, preset) => {
    await cdp.evalJs(`window.__skyFactory.setSingleMode(${JSON.stringify(volId)}, ${JSON.stringify(preset)})`);
    // Wait a tick for React effect to kick off loadVolume, then wait until loaded
    await new Promise((r) => setTimeout(r, 180));
    await waitLoaded();
  };

  const renderSinglePose = async ({ yaw, pitch, dist, sunEl, sunAz, converge = 8 }) => {
    await cdp.evalJs(`(() => {
      const eng = window.__cloudEngine;
      eng.params.turntable = false;
      eng.params.sunElevation = ${sunEl};
      eng.params.sunAzimuth = ${sunAz};
      eng.orbitYaw = eng.orbitYawGoal = ${yaw};
      eng.orbitPitch = eng.orbitPitchGoal = ${pitch};
      eng.orbitDist = eng.orbitDistGoal = ${dist};
      eng.applySingleOrbitToCamera();
      eng.syncUniforms();
      eng.renderConvergedFrames(${converge});
    })()`);
  };

  let frameIdx = 0;
  const saveFrame = async () => {
    const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(FRAMES_DIR, `frame_${String(frameIdx).padStart(4, '0')}.png`), Buffer.from(data, 'base64'));
    frameIdx++;
    if (frameIdx % 45 === 0) console.log(`  Captured ${frameIdx}/540 frames...`);
  };

  try {
    console.log('[1/6] Opening Cloud Atlas directly on isolated 3D cloud mode...');
    await setViewport(1200, 630);
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/` });
    await waitLoaded();
    await cdp.evalJs('window.__skyFactory.setQuality("high"); window.__skyFactory.setHudVisible(false);');
    await new Promise((r) => setTimeout(r, 400));

    // Capture crisp 1200x630 OG card: sculptural Cumulus Congestus I in crisp sunlit sky (zero HUD!)
    console.log('[2/6] Capturing Cloud-focused 1200x630 OG card...');
    await openSpecimen('cumulus_congestus_01', 'midday');
    await renderSinglePose({ yaw: 0.44, pitch: -0.09, dist: 2.48, sunEl: 21.0, sunAz: 162.0, converge: 20 });
    const ogShot = await cdp.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(OUT_OG, Buffer.from(ogShot.data, 'base64'));

    // Capture 2x2 specimen gallery grid (4 signature archetypes at 1280x720 -> stitched 1920x1080)
    console.log('[3/6] Capturing 4 signature 3D fluid specimens contact sheet...');
    await setViewport(1280, 720);
    const gridSpecs = [
      { id: 'cumulus_congestus_01', preset: 'midday', label: 'Cumulus Congestus · 240×224×176', yaw: 0.44, pitch: -0.09, dist: 2.50, sunEl: 22, sunAz: 162 },
      { id: 'cumulonimbus_anvil_01', preset: 'storm', label: 'Supercell Anvil · 272×208×176', yaw: 0.26, pitch: -0.06, dist: 3.00, sunEl: 15, sunAz: 146 },
      { id: 'kelvin_helmholtz_01', preset: 'golden', label: 'Kelvin-Helmholtz Waves · 320×144×144', yaw: 0.16, pitch: 0.06, dist: 2.55, sunEl: 10.5, sunAz: 186 },
      { id: 'lenticularis_01', preset: 'golden', label: 'Altocumulus Lenticularis · 256×144×192', yaw: 0.28, pitch: -0.04, dist: 2.50, sunEl: 9.8, sunAz: 192 },
    ];
    const gridPaths = [];
    for (let i = 0; i < gridSpecs.length; i++) {
      const g = gridSpecs[i];
      await openSpecimen(g.id, g.preset);
      await renderSinglePose({ yaw: g.yaw, pitch: g.pitch, dist: g.dist, sunEl: g.sunEl, sunAz: g.sunAz, converge: 18 });
      const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const p = path.join(GRID_DIR, `spec_${i}.png`);
      fs.writeFileSync(p, Buffer.from(shot.data, 'base64'));
      gridPaths.push({ path: p, label: g.label });
    }

    // Record 36-frame 720x405 README demo.gif (Cumulus orbiting smoothly from crisp Midday -> Golden Hour!)
    console.log('[4/6] Recording 36-frame Cloud specimen README demo.gif...');
    await setViewport(720, 405);
    await openSpecimen('cumulus_congestus_01', 'midday');
    for (let i = 0; i < 36; i++) {
      const u = i / 35;
      await renderSinglePose({
        yaw: lerp(0.18, 1.38, u),
        pitch: lerp(-0.10, -0.04, smooth(u)),
        dist: 2.52,
        sunEl: lerp(26.0, 5.5, smooth(u)),
        sunAz: lerp(150.0, 198.0, smooth(u)),
        converge: 10,
      });
      const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(path.join(GIF_FRAMES_DIR, `frame_${String(i).padStart(3, '0')}.png`), Buffer.from(shot.data, 'base64'));
    }

    // Record 540-frame 1920x1080 30 fps X Launch Video focused on isolated 3D fluid clouds!
    console.log('[5/6] Recording 540-frame 1080p30 Cloud-focused X launch video...');
    await setViewport(width, height);

    // ACT 1 (0.0s - 5.0s, 150 frames): Cumulus Congestus I orbiting + sun sweeping Midday -> Golden Hour behind cloud!
    await openSpecimen('cumulus_congestus_01', 'midday');
    for (let i = 0; i < 150; i++) {
      const u = i / 149;
      const e = smooth(u);
      await renderSinglePose({
        yaw: lerp(0.22, 1.48, u),
        pitch: lerp(-0.11, -0.04, e),
        dist: lerp(2.52, 2.38, Math.sin(u * Math.PI)),
        sunEl: lerp(27.0, 5.2, smooth(Math.max(0, (u - 0.12) / 0.88))),
        sunAz: lerp(148.0, 196.0, e),
        converge: 8,
      });
      await saveFrame();
    }

    // ACT 2 (5.0s - 9.0s, 120 frames): Supercell Cumulonimbus Anvil orbiting in dramatic Storm light!
    await openSpecimen('cumulonimbus_anvil_01', 'storm');
    for (let i = 0; i < 120; i++) {
      const u = i / 119;
      const e = smooth(u);
      await renderSinglePose({
        yaw: lerp(-0.18, 0.78, u),
        pitch: lerp(-0.08, 0.02, e),
        dist: lerp(3.05, 2.88, Math.sin(u * Math.PI)),
        sunEl: lerp(20.0, 8.5, e),
        sunAz: lerp(132.0, 178.0, e),
        converge: 8,
      });
      await saveFrame();
    }

    // ACT 3 (9.0s - 12.2s, 96 frames): Kelvin-Helmholtz Breaking Wave Billows in Golden Hour!
    await openSpecimen('kelvin_helmholtz_01', 'golden');
    for (let i = 0; i < 96; i++) {
      const u = i / 95;
      const e = smooth(u);
      await renderSinglePose({
        yaw: lerp(-0.22, 0.62, u),
        pitch: lerp(0.08, 0.02, e),
        dist: lerp(2.60, 2.45, e),
        sunEl: lerp(12.5, 7.5, e),
        sunAz: lerp(172.0, 198.0, e),
        converge: 8,
      });
      await saveFrame();
    }

    // ACT 4 (12.2s - 15.2s, 90 frames): Altocumulus Lenticularis stacked mountain-wave lenses!
    await openSpecimen('lenticularis_01', 'golden');
    for (let i = 0; i < 90; i++) {
      const u = i / 89;
      const e = smooth(u);
      await renderSinglePose({
        yaw: lerp(0.05, 0.92, u),
        pitch: lerp(-0.07, 0.05, e),
        dist: lerp(2.55, 2.42, e),
        sunEl: lerp(11.5, 7.2, e),
        sunAz: lerp(176.0, 200.0, e),
        converge: 8,
      });
      await saveFrame();
    }

    // ACT 5 (15.2s - 18.0s, 84 frames): Cumulus Congestus III in blazing Golden Hour + sober closing card
    await openSpecimen('cumulus_congestus_03', 'golden');
    for (let i = 0; i < 84; i++) {
      const u = i / 83;
      const e = smooth(u);
      await renderSinglePose({
        yaw: lerp(0.30, 1.05, u),
        pitch: lerp(-0.09, -0.04, e),
        dist: 2.58,
        sunEl: lerp(12.0, 8.2, e),
        sunAz: lerp(178.0, 196.0, e),
        converge: 8,
      });
      await saveFrame();
    }

    // Stitch 2x2 specimens contact sheet via Pillow
    const stitchPy = `
from PIL import Image, ImageDraw

items = ${JSON.stringify(gridPaths)}
tw, th = 960, 540
grid = Image.new('RGB', (tw * 2, th * 2), (10, 14, 22))
draw = ImageDraw.Draw(grid)
for idx, it in enumerate(items):
    im = Image.open(it['path']).convert('RGB').resize((tw, th), Image.LANCZOS)
    x = (idx % 2) * tw
    y = (idx // 2) * th
    grid.paste(im, (x, y))
    draw.rectangle([x + 16, y + th - 46, x + 360, y + th - 14], fill=(12, 16, 26))
    draw.text((x + 26, y + th - 36), it['label'], fill=(248, 250, 252))
grid.save(r'${OUT_GRID}', optimize=True)
print('STITCHED_SPECIMENS_GRID_OK')
`;
    execFileSync('python', ['-c', stitchPy], { stdio: 'inherit' });
  } finally {
    cdp.close();
    try { proc.kill(); } catch { /* ignore */ }
    server.close();
    setTimeout(() => { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch { /* ignore */ } }, 400);
  }

  console.log('[6/6] Encoding X-ready H.264 MP4 & README demo.gif...');

  // Encode demo.gif
  const palettePath = path.join(ROOT, 'tmp', 'cloud_palette.png');
  execFileSync(
    'ffmpeg',
    [
      '-y', '-framerate', '12',
      '-i', path.join(GIF_FRAMES_DIR, 'frame_%03d.png'),
      '-vf', 'fps=12,scale=720:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff',
      palettePath,
    ],
    { stdio: 'pipe' }
  );
  execFileSync(
    'ffmpeg',
    [
      '-y', '-framerate', '12',
      '-i', path.join(GIF_FRAMES_DIR, 'frame_%03d.png'),
      '-i', palettePath,
      '-lavfi', 'fps=12,scale=720:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3',
      OUT_GIF,
    ],
    { stdio: 'pipe' }
  );

  // Encode X-ready 1080p30 H.264 MP4 with crisp, minimal editorial labels
  const fontFile = 'C\\:/Windows/Fonts/seguisb.ttf';
  const fontReg = 'C\\:/Windows/Fonts/segoeui.ttf';

  const drawLabel = (text, t0, t1) => {
    const fade = `if(lt(t,${t0}),0,if(lt(t,${t0 + 0.32}),(t-${t0})/0.32,if(lt(t,${t1 - 0.32}),1,if(lt(t,${t1}),(${t1}-t)/0.32,0))))`;
    const esc = text.replace(/:/g, '\\:').replace(/'/g, "\\'");
    return `drawtext=fontfile='${fontFile}':text='${esc}':fontsize=28:fontcolor=white@0.92:shadowcolor=black@0.55:shadowx=0:shadowy=2:x=56:y=h-76:alpha='${fade}'`;
  };

  const endFade = `if(lt(t,15.8),0,if(lt(t,16.3),(t-15.8)/0.5,1))`;
  const vf = [
    drawLabel('Cumulus Congestus  ·  3D Navier-Stokes fluid volume (240×224×176)', 0.3, 4.8),
    drawLabel('Supercell Cumulonimbus Anvil  ·  Real-time WebGL2 raymarch', 5.2, 8.8),
    drawLabel('Kelvin-Helmholtz Waves  ·  Shear instability billows', 9.2, 12.0),
    drawLabel('Altocumulus Lenticularis  ·  Laminar mountain waves', 12.4, 15.0),
    `drawbox=x=0:y=0:w=iw:h=ih:color=black@0.36:t=fill:enable='gte(t,15.85)'`,
    `drawtext=fontfile='${fontFile}':text='Cloud Atlas':fontsize=72:fontcolor=white@0.96:shadowcolor=black@0.45:shadowx=0:shadowy=4:x=(w-text_w)/2:y=(h-text_h)/2-28:alpha='${endFade}'`,
    `drawtext=fontfile='${fontReg}':text='14 3D fluid clouds  ·  Draggable 3D sun  ·  Sky & 360° .hdr mode  ·  MIT':fontsize=27:fontcolor=white@0.88:shadowcolor=black@0.45:shadowx=0:shadowy=2:x=(w-text_w)/2:y=(h-text_h)/2+42:alpha='${endFade}'`,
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

  const mp4MB = (fs.statSync(OUT_MP4).size / (1024 * 1024)).toFixed(2);
  const gifMB = (fs.statSync(OUT_GIF).size / (1024 * 1024)).toFixed(2);
  console.log(`ALL_CLOUD_MEDIA_DONE: MP4=${mp4MB}MB GIF=${gifMB}MB`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
