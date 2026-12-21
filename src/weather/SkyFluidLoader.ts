import * as THREE from 'three';

/**
 * Sky v4 Periodic Navier-Stokes Fluid Texture Loader (`SFV4` binary container)
 * Zero React/DOM dependencies — cleanly streams & decodes gzipped 3D/2D RGBA8 fluid volumes
 * produced by `scripts/generate_sky_v4_fluid.ipynb`, with transparent fallback to `sky-v3` procedural textures.
 *
 * Binary container layout (`SFV4`, 24-byte header + planar channel payload):
 *   bytes 0..3   : ASCII "SFV4"
 *   byte  4      : uint8 version (1)
 *   byte  5      : uint8 flags (bit 0 = 1 -> 3D/2D causal average predictor applied)
 *   byte  6      : uint8 channels (4 = RGBA8)
 *   byte  7      : uint8 reserved (0)
 *   bytes 8..9   : uint16 LE dimX (width)
 *   bytes 10..11 : uint16 LE dimY (height)
 *   bytes 12..13 : uint16 LE dimZ (depth; 1 for 2D weather basis)
 *   bytes 14..17 : uint8[4] bit-shifts (0..3) per channel [R, G, B, A]
 *   bytes 18..23 : reserved (0)
 *   bytes 24..   : planar channel bytes [plane R][plane G][plane B][plane A], each dimX*dimY*dimZ bytes
 */

export type SkyTextureMode = 'auto' | 'procedural' | 'fluid';
export type SkyTextureActiveSource = 'procedural' | 'fluid';

export interface SkyFluidManifest {
  version: number;
  ready: boolean;
  pipeline?: string;
  files?: {
    shape?: string;
    detail?: string;
    weather?: string;
  };
  totalCompressedBytes?: number;
}

export interface DecodedSFV4 {
  dims: [number, number, number];
  channels: number;
  shifts: [number, number, number, number];
  rgba: Uint8Array<ArrayBuffer>;
}

export interface SkyFluidTextureBundle {
  shapeTex: THREE.Data3DTexture;
  detailTex: THREE.Data3DTexture;
  weatherBasisTex: THREE.DataTexture | null;
  dims: {
    shape: [number, number, number];
    detail: [number, number, number];
    weather: [number, number] | null;
  };
  vramBytes: number;
  dispose: () => void;
}

export interface SkyTextureStatus {
  requestedMode: SkyTextureMode;
  activeSource: SkyTextureActiveSource;
  fluidAvailable: boolean;
  fluidLoaded: boolean;
  loading: boolean;
  dims: {
    shape: [number, number, number];
    detail: [number, number, number];
    weather: [number, number] | null;
  };
}

const DEFAULT_MANIFEST_URL = './sky-fluid/manifest.json';
const DEFAULT_SHAPE_URL = './sky-fluid/sky_shape_fluid.bin.gz';
const DEFAULT_DETAIL_URL = './sky-fluid/sky_detail_fluid.bin.gz';
const DEFAULT_WEATHER_URL = './sky-fluid/sky_weather_fluid.bin.gz';

const SFV4_HEADER_BYTES = 24;

export function parseSkyTextureMode(raw: string | null | undefined): SkyTextureMode {
  if (!raw) return 'auto';
  const v = raw.trim().toLowerCase();
  if (v === 'procedural' || v === 'proc' || v === 'v3' || v === 'sky-v3' || v === 'off' || v === '0') {
    return 'procedural';
  }
  if (v === 'fluid' || v === 'v4' || v === 'sky-v4' || v === 'colab' || v === 'ns' || v === '1') {
    return 'fluid';
  }
  return 'auto';
}

async function fetchAndDecompressBytes(url: string): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`Sky fluid fetch failed (${response.status}): ${url}`);
  }
  const rawBuffer = await response.arrayBuffer();
  const bytes = new Uint8Array(rawBuffer);

  const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!isGzip) return bytes;

  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support DecompressionStream("gzip")');
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const decompressed = await new Response(stream).arrayBuffer();
  return new Uint8Array(decompressed);
}

/**
 * Decodes an uncompressed `SFV4` binary buffer into an interleaved RGBA8 `Uint8Array`
 * ordered identically to WebGL2 `texImage3D`/`texImage2D` (`x + y*nx + z*nx*ny`).
 */
export function decodeSFV4Buffer(bytes: Uint8Array): DecodedSFV4 {
  if (bytes.byteLength < SFV4_HEADER_BYTES) {
    throw new Error(`Invalid SFV4 payload: truncated header (${bytes.byteLength} B)`);
  }
  if (
    bytes[0] !== 0x53 || // 'S'
    bytes[1] !== 0x46 || // 'F'
    bytes[2] !== 0x56 || // 'V'
    bytes[3] !== 0x34    // '4'
  ) {
    throw new Error('Invalid SFV4 magic header');
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint8(4);
  if (version !== 1) {
    throw new Error(`Unsupported SFV4 version: ${version}`);
  }
  const flags = view.getUint8(5);
  const channels = view.getUint8(6);
  if (channels !== 4) {
    throw new Error(`Expected 4 RGBA channels in SFV4, got ${channels}`);
  }

  const nx = view.getUint16(8, true);
  const ny = view.getUint16(10, true);
  const nz = view.getUint16(12, true);
  if (nx < 2 || ny < 2 || nz < 1 || nx > 1024 || ny > 1024 || nz > 512) {
    throw new Error(`Invalid SFV4 dimensions: ${nx}x${ny}x${nz}`);
  }

  const shifts: [number, number, number, number] = [
    Math.min(4, view.getUint8(14)),
    Math.min(4, view.getUint8(15)),
    Math.min(4, view.getUint8(16)),
    Math.min(4, view.getUint8(17)),
  ];

  const voxelCount = nx * ny * nz;
  const expectedBytes = SFV4_HEADER_BYTES + voxelCount * channels;
  if (bytes.byteLength < expectedBytes) {
    throw new Error(`Truncated SFV4 payload: got ${bytes.byteLength}, expected ${expectedBytes}`);
  }

  const usePredictor = (flags & 1) !== 0;
  const rgba = new Uint8Array(new ArrayBuffer(voxelCount * 4));
  const sliceStride = nx * ny;
  const planeWork = usePredictor ? new Uint8Array(voxelCount) : null;

  for (let c = 0; c < 4; c++) {
    const sh = shifts[c];
    const maxLevel = (1 << (8 - sh)) - 1;
    const lut = new Uint8Array(256);
    for (let q = 0; q < 256; q++) {
      const clamped = q > maxLevel ? maxLevel : q;
      lut[q] = sh === 0 ? q : Math.min(255, Math.round((clamped * 255) / maxLevel));
    }

    const srcBase = SFV4_HEADER_BYTES + c * voxelCount;

    if (!usePredictor || !planeWork) {
      for (let i = 0; i < voxelCount; i++) {
        rgba[i * 4 + c] = lut[bytes[srcBase + i]];
      }
      continue;
    }

    // Reconstruct causal 3D/2D average predictor in-place inside planeWork and interleave into RGBA
    for (let z = 0; z < nz; z++) {
      const zOff = z * sliceStride;
      for (let y = 0; y < ny; y++) {
        const yOff = zOff + y * nx;
        for (let x = 0; x < nx; x++) {
          const idx = yOff + x;
          let pred = 0;
          if (z === 0) {
            if (y === 0) {
              pred = x > 0 ? planeWork[idx - 1] : 0;
            } else if (x === 0) {
              pred = planeWork[idx - nx];
            } else {
              pred = (planeWork[idx - 1] + planeWork[idx - nx]) >> 1;
            }
          } else if (y === 0) {
            if (x === 0) {
              pred = planeWork[idx - sliceStride];
            } else {
              pred = (planeWork[idx - 1] + planeWork[idx - sliceStride]) >> 1;
            }
          } else if (x === 0) {
            pred = (planeWork[idx - nx] + planeWork[idx - sliceStride]) >> 1;
          } else {
            pred =
              ((planeWork[idx - 1] + planeWork[idx - nx] + planeWork[idx - sliceStride]) * 21846) >> 16;
          }
          const q = (bytes[srcBase + idx] + pred) & 0xff;
          planeWork[idx] = q;
          rgba[idx * 4 + c] = lut[q];
        }
      }
    }
  }

  return { dims: [nx, ny, nz], channels, shifts, rgba };
}

const SFV4_WORKER_SOURCE = `
self.onmessage = function (ev) {
  const bytes = new Uint8Array(ev.data.buffer, ev.data.byteOffset, ev.data.byteLength);
  try {
    if (bytes.byteLength < 24 || bytes[0] !== 83 || bytes[1] !== 70 || bytes[2] !== 86 || bytes[3] !== 52) {
      throw new Error('Invalid SFV4 header');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint8(4) !== 1 || view.getUint8(6) !== 4) {
      throw new Error('Unsupported SFV4 format');
    }
    const flags = view.getUint8(5);
    const nx = view.getUint16(8, true);
    const ny = view.getUint16(10, true);
    const nz = view.getUint16(12, true);
    const shifts = [
      Math.min(4, view.getUint8(14)),
      Math.min(4, view.getUint8(15)),
      Math.min(4, view.getUint8(16)),
      Math.min(4, view.getUint8(17)),
    ];
    const voxelCount = nx * ny * nz;
    if (bytes.byteLength < 24 + voxelCount * 4) throw new Error('Truncated SFV4');
    const usePredictor = (flags & 1) !== 0;
    const rgba = new Uint8Array(new ArrayBuffer(voxelCount * 4));
    const sliceStride = nx * ny;
    const planeWork = usePredictor ? new Uint8Array(voxelCount) : null;
    for (let c = 0; c < 4; c++) {
      const sh = shifts[c];
      const maxLevel = (1 << (8 - sh)) - 1;
      const lut = new Uint8Array(256);
      for (let q = 0; q < 256; q++) {
        const cl = q > maxLevel ? maxLevel : q;
        lut[q] = sh === 0 ? q : Math.min(255, Math.round((cl * 255) / maxLevel));
      }
      const srcBase = 24 + c * voxelCount;
      if (!usePredictor || !planeWork) {
        for (let i = 0; i < voxelCount; i++) rgba[i * 4 + c] = lut[bytes[srcBase + i]];
        continue;
      }
      for (let z = 0; z < nz; z++) {
        const zOff = z * sliceStride;
        for (let y = 0; y < ny; y++) {
          const yOff = zOff + y * nx;
          for (let x = 0; x < nx; x++) {
            const idx = yOff + x;
            let pred = 0;
            if (z === 0) {
              if (y === 0) pred = x > 0 ? planeWork[idx - 1] : 0;
              else if (x === 0) pred = planeWork[idx - nx];
              else pred = (planeWork[idx - 1] + planeWork[idx - nx]) >> 1;
            } else if (y === 0) {
              if (x === 0) pred = planeWork[idx - sliceStride];
              else pred = (planeWork[idx - 1] + planeWork[idx - sliceStride]) >> 1;
            } else if (x === 0) {
              pred = (planeWork[idx - nx] + planeWork[idx - sliceStride]) >> 1;
            } else {
              pred = ((planeWork[idx - 1] + planeWork[idx - nx] + planeWork[idx - sliceStride]) * 21846) >> 16;
            }
            const q = (bytes[srcBase + idx] + pred) & 255;
            planeWork[idx] = q;
            rgba[idx * 4 + c] = lut[q];
          }
        }
      }
    }
    self.postMessage(
      { ok: true, dims: [nx, ny, nz], channels: 4, shifts, buffer: rgba.buffer },
      [rgba.buffer]
    );
  } catch (err) {
    self.postMessage({ ok: false, error: err && err.message ? err.message : 'SFV4 decode error' });
  }
};
`;

/** Decodes SFV4 off the main thread via a zero-copy transferable Blob Worker (0 ms main-thread freeze!). */
function decodeSFV4BufferAsync(bytes: Uint8Array<ArrayBuffer>): Promise<DecodedSFV4> {
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL === 'undefined') {
    return Promise.resolve(decodeSFV4Buffer(bytes));
  }
  return new Promise<DecodedSFV4>((resolve) => {
    let url = '';
    try {
      url = URL.createObjectURL(new Blob([SFV4_WORKER_SOURCE], { type: 'application/javascript' }));
      const worker = new Worker(url);
      const cleanup = () => {
        worker.terminate();
        URL.revokeObjectURL(url);
      };
      worker.onmessage = (ev: MessageEvent<{
        ok: boolean;
        dims?: [number, number, number];
        channels?: number;
        shifts?: [number, number, number, number];
        buffer?: ArrayBuffer;
        error?: string;
      }>) => {
        cleanup();
        if (ev.data.ok && ev.data.buffer && ev.data.dims && ev.data.shifts) {
          resolve({
            dims: ev.data.dims,
            channels: ev.data.channels ?? 4,
            shifts: ev.data.shifts,
            rgba: new Uint8Array(ev.data.buffer),
          });
        } else {
          resolve(decodeSFV4Buffer(bytes));
        }
      };
      worker.onerror = () => {
        cleanup();
        resolve(decodeSFV4Buffer(bytes));
      };
      // Transfer a copy if view is sub-array; otherwise transfer buffer directly with zero copy
      const transferBuf =
        bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? bytes.buffer
          : bytes.slice().buffer;
      worker.postMessage(
        { buffer: transferBuf, byteOffset: 0, byteLength: transferBuf.byteLength },
        [transferBuf]
      );
    } catch {
      if (url) URL.revokeObjectURL(url);
      resolve(decodeSFV4Buffer(bytes));
    }
  });
}

function yieldFrame(): Promise<void> {
  if (typeof requestAnimationFrame === 'function') {
    return new Promise((r) => requestAnimationFrame(() => r()));
  }
  return Promise.resolve();
}

function makePeriodicRGBA3DTexture(decoded: DecodedSFV4): THREE.Data3DTexture {
  const [nx, ny, nz] = decoded.dims;
  const tex = new THREE.Data3DTexture(decoded.rgba, nx, ny, nz);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.internalFormat = 'RGBA8';
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.wrapR = THREE.RepeatWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

function makePeriodicRGBA2DTexture(decoded: DecodedSFV4): THREE.DataTexture {
  const [nx, ny] = decoded.dims;
  const tex = new THREE.DataTexture(decoded.rgba, nx, ny, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.internalFormat = 'RGBA8';
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.flipY = false;
  tex.generateMipmaps = true;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Probes `public/sky-fluid/manifest.json` cleanly (HTTP 200 even when empty placeholder -> zero 404 console spam)
 * and loads the Navier-Stokes fluid volumes when present.
 * When `forceProbeFiles` is true (`?skytex=fluid`), attempts loading the `.bin.gz` files even if `manifest.ready`
 * is false, gracefully returning `null` if they are not yet deposited.
 */
export async function loadSkyFluidTextures(
  forceProbeFiles = false
): Promise<SkyFluidTextureBundle | null> {
  if (typeof fetch === 'undefined') return null;

  let manifest: SkyFluidManifest | null = null;
  try {
    const res = await fetch(DEFAULT_MANIFEST_URL, { cache: 'no-cache' });
    if (res.ok) {
      manifest = (await res.json()) as SkyFluidManifest;
    }
  } catch {
    manifest = null;
  }

  if (!manifest?.ready && !forceProbeFiles) {
    return null;
  }

  const shapeUrl = manifest?.files?.shape ?? DEFAULT_SHAPE_URL;
  const detailUrl = manifest?.files?.detail ?? DEFAULT_DETAIL_URL;
  const weatherUrl = manifest?.files?.weather ?? DEFAULT_WEATHER_URL;

  try {
    const [shapeRaw, detailRaw, weatherRaw] = await Promise.all([
      fetchAndDecompressBytes(shapeUrl),
      fetchAndDecompressBytes(detailUrl),
      fetchAndDecompressBytes(weatherUrl).catch(() => null),
    ]);

    const [shapeDecoded, detailDecoded, weatherDecoded] = await Promise.all([
      decodeSFV4BufferAsync(shapeRaw),
      decodeSFV4BufferAsync(detailRaw),
      weatherRaw ? decodeSFV4BufferAsync(weatherRaw) : Promise.resolve(null),
    ]);

    if (shapeDecoded.dims[2] < 2 || detailDecoded.dims[2] < 2) {
      throw new Error('Expected 3D volumes for shape and detail fluid textures');
    }

    const shapeTex = makePeriodicRGBA3DTexture(shapeDecoded);
    await yieldFrame();
    const detailTex = makePeriodicRGBA3DTexture(detailDecoded);
    await yieldFrame();
    const weatherBasisTex =
      weatherDecoded && weatherDecoded.dims[2] === 1
        ? makePeriodicRGBA2DTexture(weatherDecoded)
        : null;

    const shapeBytes = shapeDecoded.dims[0] * shapeDecoded.dims[1] * shapeDecoded.dims[2] * 4;
    const detailBytes = detailDecoded.dims[0] * detailDecoded.dims[1] * detailDecoded.dims[2] * 4;
    const weatherBytes = weatherDecoded
      ? Math.round(weatherDecoded.dims[0] * weatherDecoded.dims[1] * 4 * 1.333)
      : 0;

    return {
      shapeTex,
      detailTex,
      weatherBasisTex,
      dims: {
        shape: shapeDecoded.dims,
        detail: detailDecoded.dims,
        weather: weatherDecoded ? [weatherDecoded.dims[0], weatherDecoded.dims[1]] : null,
      },
      vramBytes: shapeBytes + detailBytes + weatherBytes,
      dispose: () => {
        shapeTex.dispose();
        detailTex.dispose();
        weatherBasisTex?.dispose();
      },
    };
  } catch {
    return null;
  }
}
