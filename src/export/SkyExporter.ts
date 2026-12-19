import type { CloudEngine } from '../scene/CloudEngine';
import type { SkyRecipe } from '../sky/SkyRecipe';

/**
 * Converts a linear RGB triplet into 4-byte Radiance RGBE format.
 */
function floatToRGBE(r: number, g: number, b: number, out: Uint8Array, offset: number): void {
  const cr = Number.isFinite(r) && r > 0 ? r : 0;
  const cg = Number.isFinite(g) && g > 0 ? g : 0;
  const cb = Number.isFinite(b) && b > 0 ? b : 0;
  const v = Math.max(cr, cg, cb);

  if (v < 1e-32) {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    out[offset + 3] = 0;
    return;
  }

  // Exact frexp equivalent: v = mantissa * 2^exp with mantissa in [0.5, 1.0)
  const exp = Math.floor(Math.log2(v)) + 1;
  const scale = Math.pow(2, -exp) * 256.0;
  out[offset] = Math.min(255, Math.max(0, Math.floor(cr * scale)));
  out[offset + 1] = Math.min(255, Math.max(0, Math.floor(cg * scale)));
  out[offset + 2] = Math.min(255, Math.max(0, Math.floor(cb * scale)));
  out[offset + 3] = Math.min(255, Math.max(0, exp + 128));
}

/**
 * Encodes one planar channel of a scanline using Radiance adaptive RLE.
 */
function writeRleChannel(channel: Uint8Array, out: number[]): void {
  const len = channel.length;
  let cur = 0;

  while (cur < len) {
    let runStart = cur;
    let runCount = 0;
    while (runCount < 4 && runStart < len) {
      let i = runStart + 1;
      while (i < len && i - runStart < 127 && channel[i] === channel[runStart]) {
        i++;
      }
      runCount = i - runStart;
      if (runCount < 4) {
        runStart = i;
      }
    }

    // Write non-run literal bytes before runStart
    while (cur < runStart) {
      const chunk = Math.min(128, runStart - cur);
      out.push(chunk);
      for (let k = 0; k < chunk; k++) {
        out.push(channel[cur + k]);
      }
      cur += chunk;
    }

    // Write run if found
    if (runCount >= 4) {
      out.push(128 + runCount);
      out.push(channel[runStart]);
      cur = runStart + runCount;
    }
  }
}

/**
 * Encodes an RGBA Float32 buffer (bottom-to-top WebGL order) into a standard
 * Radiance RGBE `.hdr` binary file compatible with Unity, Unreal, Blender, and Three.js RGBELoader.
 */
export function encodeRadianceHDR(
  rgbaFloat: Float32Array,
  width: number,
  height: number
): Uint8Array {
  const headerStr =
    '#?RADIANCE\n' +
    'FORMAT=32-bit_rle_rgbe\n' +
    'EXPOSURE=1.0\n\n' +
    `-Y ${height} +X ${width}\n`;

  const headerBytes = new TextEncoder().encode(headerStr);
  const useRle = width >= 8 && width <= 32767;

  if (!useRle) {
    const out = new Uint8Array(headerBytes.length + width * height * 4);
    out.set(headerBytes, 0);
    let ptr = headerBytes.length;
    for (let y = height - 1; y >= 0; y--) {
      const rowBase = y * width * 4;
      for (let x = 0; x < width; x++) {
        const i = rowBase + x * 4;
        floatToRGBE(rgbaFloat[i], rgbaFloat[i + 1], rgbaFloat[i + 2], out, ptr);
        ptr += 4;
      }
    }
    return out;
  }

  const scanlineRgbe = new Uint8Array(width * 4);
  const chR = new Uint8Array(width);
  const chG = new Uint8Array(width);
  const chB = new Uint8Array(width);
  const chE = new Uint8Array(width);
  const chunks: Uint8Array[] = [headerBytes];
  let totalBytes = headerBytes.length;

  const rleBuf: number[] = [];
  const wHi = (width >> 8) & 0xff;
  const wLo = width & 0xff;

  for (let y = height - 1; y >= 0; y--) {
    const rowBase = y * width * 4;
    for (let x = 0; x < width; x++) {
      const i = rowBase + x * 4;
      floatToRGBE(rgbaFloat[i], rgbaFloat[i + 1], rgbaFloat[i + 2], scanlineRgbe, x * 4);
      chR[x] = scanlineRgbe[x * 4];
      chG[x] = scanlineRgbe[x * 4 + 1];
      chB[x] = scanlineRgbe[x * 4 + 2];
      chE[x] = scanlineRgbe[x * 4 + 3];
    }

    rleBuf.length = 0;
    rleBuf.push(2, 2, wHi, wLo);
    writeRleChannel(chR, rleBuf);
    writeRleChannel(chG, rleBuf);
    writeRleChannel(chB, rleBuf);
    writeRleChannel(chE, rleBuf);

    const lineBytes = new Uint8Array(rleBuf);
    chunks.push(lineBytes);
    totalBytes += lineBytes.length;
  }

  const result = new Uint8Array(totalBytes);
  let offset = 0;
  for (const c of chunks) {
    result.set(c, offset);
    offset += c.length;
  }
  return result;
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

/** Export current viewport as a crisp lossless PNG (HUD-free) */
export async function exportSkyPNG(
  engine: CloudEngine,
  seed: number
): Promise<string> {
  engine.renderConvergedFrames(6);
  const canvas = engine.getCanvas();
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error('Canvas PNG export failed'));
    }, 'image/png');
  });
  const filename = `cloud-atlas-seed-${seed}.png`;
  triggerBlobDownload(blob, filename);
  return filename;
}

/** Export 360°×180° Linear Radiance HDRI (.hdr) directly usable in Unity, Unreal, Blender & Three.js */
export async function exportSkyHDRI(
  engine: CloudEngine,
  seed: number,
  width = 2048,
  height = 1024
): Promise<{ filename: string; bytes: number; peakLuminance: number }> {
  // Yield one paint tick so UI loading indicator updates before synchronous GPU readback
  await new Promise((r) => setTimeout(r, 30));
  await engine.waitForHeroClouds();
  const linearRgba = engine.captureEquirectangularHDR(width, height, 4);

  let peakLuminance = 0;
  for (let i = 0; i < linearRgba.length; i += 4) {
    const lum = 0.2126 * linearRgba[i] + 0.7152 * linearRgba[i + 1] + 0.0722 * linearRgba[i + 2];
    if (lum > peakLuminance) peakLuminance = lum;
  }

  const hdrBytes = encodeRadianceHDR(linearRgba, width, height);
  const filename = `cloud-atlas-seed-${seed}-${width}x${height}.hdr`;
  const copy = new Uint8Array(hdrBytes.byteLength);
  copy.set(hdrBytes);
  triggerBlobDownload(new Blob([copy], { type: 'application/octet-stream' }), filename);
  return { filename, bytes: hdrBytes.byteLength, peakLuminance };
}

/** Export a 4-second live video clip (.webm) sweeping smoothly from Dawn to Dusk */
export async function exportDawnToDuskVideo(
  engine: CloudEngine,
  seed: number,
  onTimeTick: (timeOfDay: number) => void,
  onProgress?: (pct: number) => void,
  durationMs = 4000
): Promise<string> {
  const canvas = engine.getCanvas();
  if (typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
    throw new Error('Video recording (MediaRecorder) is not supported by this browser.');
  }

  const mimeCandidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ];
  const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? '';

  const stream = canvas.captureStream(30);
  const recorder = new MediaRecorder(
    stream,
    mimeType ? { mimeType, videoBitsPerSecond: 6_500_000 } : undefined
  );
  const chunks: Blob[] = [];
  recorder.ondataavailable = (ev) => {
    if (ev.data.size > 0) chunks.push(ev.data);
  };

  const donePromise = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
    recorder.onerror = () => reject(new Error('Video recording failed'));
  });

  recorder.start(100);
  const tStart = performance.now();
  const startHour = 6.1;
  const endHour = 19.35;

  await new Promise<void>((resolve) => {
    const step = (now: number) => {
      const u = Math.min(1, (now - tStart) / durationMs);
      // Smooth ease-in-out sweep across the full day arc
      const eased = u * u * (3 - 2 * u);
      onTimeTick(startHour + (endHour - startHour) * eased);
      onProgress?.(Math.round(u * 100));
      if (u < 1) {
        requestAnimationFrame(step);
      } else {
        resolve();
      }
    };
    requestAnimationFrame(step);
  });

  recorder.stop();
  stream.getTracks().forEach((t) => t.stop());

  const blob = await donePromise;
  const filename = `cloud-atlas-seed-${seed}-sweep.webm`;
  triggerBlobDownload(blob, filename);
  return filename;
}

/** Export portable SkyRecipe JSON for CLI/MCP/game integration */
export function exportRecipeJSON(recipe: SkyRecipe): string {
  const filename = `cloud-atlas-seed-${recipe.seed}.json`;
  const blob = new Blob([JSON.stringify(recipe, null, 2) + '\n'], {
    type: 'application/json',
  });
  triggerBlobDownload(blob, filename);
  return filename;
}
