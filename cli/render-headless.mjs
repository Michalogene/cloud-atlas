/**
 * Zero-dependency Headless WebGL2 Sky Renderer over Chrome DevTools Protocol (CDP)
 * Serves `dist/` locally on an ephemeral port, launches local Chrome/Edge/Chromium,
 * renders the exact WebGL2 engine, and extracts real PNGs, 360° Radiance .hdr files, and FPS stats.
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { encodeRecipeQuery } from './sky-recipe.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(PROJECT_ROOT, 'dist');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.gz': 'application/octet-stream',
};

export function findBrowserExecutable() {
  if (process.env.SKYFACTORY_CHROME && fs.existsSync(process.env.SKYFACTORY_CHROME)) {
    return process.env.SKYFACTORY_CHROME;
  }
  const candidates =
    process.platform === 'win32'
      ? [
          path.join(process.env.ProgramFiles || 'C:\\Program Files', 'Google\\Chrome\\Application\\chrome.exe'),
          path.join(process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)', 'Google\\Chrome\\Application\\chrome.exe'),
          path.join(process.env.ProgramFiles || 'C:\\Program Files', 'Microsoft\\Edge\\Application\\msedge.exe'),
          path.join(process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)', 'Microsoft\\Edge\\Application\\msedge.exe'),
        ]
      : process.platform === 'darwin'
        ? [
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
            '/Applications/Chromium.app/Contents/MacOS/Chromium',
          ]
        : [
            '/usr/bin/google-chrome',
            '/usr/bin/google-chrome-stable',
            '/usr/bin/chromium',
            '/usr/bin/chromium-browser',
            '/usr/bin/microsoft-edge',
          ];

  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error(
    'No local Chrome, Edge, or Chromium executable found. Set SKYFACTORY_CHROME=/path/to/chrome to render headlessly.'
  );
}

function startStaticServer(rootDir) {
  return new Promise((resolve, reject) => {
    if (!fs.existsSync(path.join(rootDir, 'index.html'))) {
      reject(new Error(`Built app not found in ${rootDir}. Run "npm run build" first.`));
      return;
    }

    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      let rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      const fullPath = path.resolve(rootDir, rel);
      if (!fullPath.startsWith(rootDir) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(fullPath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
      fs.createReadStream(fullPath).pipe(res);
    });

    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
  }

  connect() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.addEventListener('open', () => resolve());
      ws.addEventListener('error', (err) => reject(err));
      ws.addEventListener('message', (ev) => {
        const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : Buffer.from(ev.data).toString('utf8'));
        if (msg.id && this.pending.has(msg.id)) {
          const { resolve: res, reject: rej } = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          if (msg.error) rej(new Error(msg.error.message || JSON.stringify(msg.error)));
          else res(msg.result);
        }
      });
    });
  }

  send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalJs(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'JS eval error');
    }
    return res.result?.value;
  }

  close() {
    try {
      this.ws?.close();
    } catch {
      // ignore
    }
  }
}

async function launchChromeWithCDP(width, height) {
  const exe = findBrowserExecutable();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'skyfactory-cdp-'));
  const args = [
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
  ];

  const proc = spawn(exe, args, { stdio: ['ignore', 'pipe', 'pipe'] });

  const wsBrowserUrl = await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools URL')), 15000);
    let stderrBuf = '';
    proc.stderr.on('data', (chunk) => {
      stderrBuf += chunk.toString('utf8');
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timeout);
        resolve(m[1]);
      }
    });
    proc.on('exit', (code) => {
      clearTimeout(timeout);
      reject(new Error(`Chrome exited early (${code}): ${stderrBuf.slice(0, 400)}`));
    });
  });

  // Get first page target WebSocket URL
  const debugOrigin = wsBrowserUrl.replace(/^ws:\/\//, 'http://').replace(/\/devtools\/.*$/, '');
  const targetsResp = await fetch(`${debugOrigin}/json/list`);
  const targets = await targetsResp.json();
  const pageTarget = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
  if (!pageTarget) {
    proc.kill();
    throw new Error('Could not find Chrome page target');
  }

  const cdp = new CDPClient(pageTarget.webSocketDebuggerUrl);
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width,
    height,
    deviceScaleFactor: 1,
    mobile: width < 600,
  });

  const cleanup = () => {
    cdp.close();
    try {
      proc.kill();
    } catch {
      // ignore
    }
    setTimeout(() => {
      try {
        fs.rmSync(userDataDir, { recursive: true, force: true });
      } catch {
        // ignore
      }
    }, 300);
  };

  return { cdp, cleanup };
}

/**
 * Opens a headless WebGL2 session against `dist/` and passes a session helper to `fn`.
 */
export async function withHeadlessSkySession(opts, fn) {
  const width = opts.width || 1280;
  const height = opts.height || 720;
  const { server, port } = await startStaticServer(DIST_DIR);
  const { cdp, cleanup } = await launchChromeWithCDP(width, height);

  try {
    const initialQuery = opts.initialRecipe ? `?${encodeRecipeQuery(opts.initialRecipe)}` : '?seed=42017&time=15.80';
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/${initialQuery}` });

    // Wait for window.__skyFactory to initialize
    for (let i = 0; i < 100; i++) {
      const ready = await cdp.evalJs('Boolean(window.__skyFactory)');
      if (ready) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    const ready = await cdp.evalJs('Boolean(window.__skyFactory)');
    if (!ready) throw new Error('Sky Factory WebGL2 bridge did not initialize.');
    await cdp.evalJs('window.__skyFactory.waitForReady ? window.__skyFactory.waitForReady() : true');

    const session = {
      evalJs: (expression) => cdp.evalJs(expression),
      async setViewport(w, h, mobile = false) {
        await cdp.send('Emulation.setDeviceMetricsOverride', {
          width: w,
          height: h,
          deviceScaleFactor: 1,
          mobile,
        });
        await new Promise((r) => setTimeout(r, 150));
      },
      async setHudVisible(visible) {
        await cdp.evalJs(`window.__skyFactory.setHudVisible(${Boolean(visible)})`);
      },
      async setQuality(quality) {
        await cdp.evalJs(`window.__skyFactory.setQuality(${JSON.stringify(quality)})`);
      },
      async applyRecipe(recipe) {
        await cdp.evalJs(`window.__skyFactory.applyRecipe(${JSON.stringify(recipe)})`);
        await cdp.evalJs('window.__skyFactory.waitForReady ? window.__skyFactory.waitForReady() : true');
        await new Promise((r) => setTimeout(r, 120));
      },
      async renderConverged(frames = 10) {
        await cdp.evalJs(`window.__skyFactory.renderConverged(${frames})`);
        await new Promise((r) => setTimeout(r, 60));
      },
      async measureStats(waitMs = 1200) {
        await new Promise((r) => setTimeout(r, waitMs));
        return cdp.evalJs('window.__skyFactory.getStats()');
      },
      async capturePNG(outPath, { hideHud = true, convergeFrames = 18 } = {}) {
        if (hideHud) {
          await this.setHudVisible(false);
          await new Promise((r) => setTimeout(r, 280));
        }
        await this.renderConverged(convergeFrames);
        const { data } = await cdp.send(
          'Page.captureScreenshot',
          /\.jpe?g$/i.test(outPath) ? { format: 'jpeg', quality: 88 } : { format: 'png' }
        );
        const buf = Buffer.from(data, 'base64');
        fs.mkdirSync(path.dirname(outPath), { recursive: true });
        fs.writeFileSync(outPath, buf);
        if (hideHud) await this.setHudVisible(true);
        return { path: outPath, bytes: buf.length };
      },
      async captureHDR(outPath, { width: hw = 2048, height: hh = 1024, samples = 4 } = {}) {
        const meta = await cdp.evalJs(`(() => {
          const r = window.__skyFactory.renderHDRBase64(${hw}, ${hh}, ${samples});
          window.__skyHdrTransfer = r.base64;
          return { bytes: r.bytes, peakLuminance: r.peakLuminance, len: r.base64.length };
        })()`);
        let b64 = '';
        const chunk = 512 * 1024;
        for (let off = 0; off < meta.len; off += chunk) {
          b64 += await cdp.evalJs(`window.__skyHdrTransfer.slice(${off}, ${off + chunk})`);
        }
        await cdp.evalJs('delete window.__skyHdrTransfer');
        const buf = Buffer.from(b64, 'base64');
        fs.mkdirSync(path.dirname(outPath), { recursive: true });
        fs.writeFileSync(outPath, buf);
        return { path: outPath, bytes: buf.length, peakLuminance: meta.peakLuminance };
      },
    };

    return await fn(session);
  } finally {
    cleanup();
    server.close();
  }
}

/**
 * Convenience one-shot export for CLI & MCP server.
 */
export async function renderSkyAssets({
  recipe,
  outDir,
  name = `sky-seed-${recipe.seed}`,
  exportPng = true,
  exportHdr = true,
  hdrWidth = 2048,
  hdrHeight = 1024,
  pngWidth = 1280,
  pngHeight = 720,
  quality = 'high',
}) {
  fs.mkdirSync(outDir, { recursive: true });
  const recipePath = path.join(outDir, `${name}.recipe.json`);
  fs.writeFileSync(recipePath, JSON.stringify(recipe, null, 2) + '\n', 'utf8');

  const outputs = { recipePath };

  if (exportPng || exportHdr) {
    await withHeadlessSkySession(
      { width: pngWidth, height: pngHeight, initialRecipe: recipe },
      async (session) => {
        await session.setQuality(quality);
        await session.applyRecipe(recipe);

        if (exportPng) {
          const pngPath = path.join(outDir, `${name}.png`);
          outputs.png = await session.capturePNG(pngPath, { hideHud: true, convergeFrames: 12 });
        }

        if (exportHdr) {
          const hdrPath = path.join(outDir, `${name}.hdr`);
          outputs.hdr = await session.captureHDR(hdrPath, {
            width: hdrWidth,
            height: hdrHeight,
            samples: 4,
          });
        }
      }
    );
  }

  return outputs;
}
