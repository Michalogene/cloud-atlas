# Cloud Atlas — The Sky Factory for Agents & Games

> **Describe a sky, generate it by seed, export it to Unity, Unreal, Blender, or Three.js.**
> 100% local · 0 € infrastructure · No API keys · MIT open source.

![Cloud Atlas live Dawn-to-Dusk volumetric sky capture](docs/demo.gif)

*Captured directly from the live WebGL2 engine (no offline renderer, no post-editing).*

---

## Why Cloud Atlas?

Paid sky generators charge monthly subscriptions to generate exportable skies, while browser cloud demos usually stop at a pretty viewport with no export path and no way for tools to drive them.

**Cloud Atlas** is a local, open-source **sky factory** built for both humans and coding agents:

- **One-link web demo, zero install, mobile-ready**: Fly through 3D volumetric clouds, drag the sun directly across the sky, roll random seeds, or sweep from **Dawn → Dusk** in one swipe (`6` time-of-day presets + `4` weather formations).
- **One-click real exports (100% local in the browser)**:
  - **360° Linear Radiance HDRI (`.hdr`)** (`2048×1024` or `4096×2048`, 32-bit RLE RGBE) — drop straight into **Unity, Unreal Engine, Blender, or Three.js `RGBELoader`**.
  - **Lossless PNG** (HUD-free converged frame).
  - **4-second WebM Video** (live Dawn → Dusk sweep).
  - **Portable Recipe JSON** + **Shareable Seed URL** (every sky is a link: `?seed=42017&time=17.65&...`).
- **Agent-native CLI & MCP Server**: Any coding agent (Claude Code, Cursor, Antigravity, Windsurf) can describe a sky in plain English or French, iterate on it, and export `.hdr` + `.png` assets directly into a project folder with zero external APIs.

---

## Visual Proofs (Captured Live from `dist/`)

| Crisp Cumulus (Flat LCL Base & Internal Shadows) | Sun Piercing Cloud Edge (Golden Rim) | Credible Dusk / Crépuscule |
| :---: | :---: | :---: |
| ![Cumulus flat base](docs/proofs/01_cumulus_flat_base.png) | ![Sun piercing cloud edge](docs/proofs/02_sun_piercing_edge.png) | ![Credible dusk](docs/proofs/03_dusk_crepuscule.png) |

### 6 Visibly Distinct Skies by Seed
![Six visibly distinct skies by seed](docs/proofs/04_six_seeds_grid.png)

### Real 360° Equirectangular Radiance HDRI (`.hdr`), Above-Clouds Horizon & Mobile UI
| 360° Linear `.hdr` Export (Verified in `RGBELoader`) | Above the Sea of Clouds (`5.5 km`, 285 km Horizon) | Mobile-First Touch UI (`390×844`) |
| :---: | :---: | :---: |
| ![360 HDRI preview](docs/proofs/05_hdri_360_preview.png) | ![Above clouds horizon](docs/proofs/07_above_clouds_horizon.png) | <img src="docs/proofs/06_mobile_ui.png" width="180" alt="Mobile UI" /> |

---

## Measured Performance (Honest Benchmarks)

Measured directly on the production Vite build (`dist/`) via headless WebGL2 GPU timer queries (`EXT_disjoint_timer_query_webgl2`) on **NVIDIA RTX 4060 Laptop GPU + AMD Ryzen 7 7435HS (144 Hz display)**:

| Profile / Viewport | Quality | Measured FPS | Measured GPU Time | Boot Volume Download |
| :--- | :---: | :---: | :---: | :---: |
| Desktop `1920×1080` (Cumulus / Above Clouds / Dusk) | High (`56` steps, capped `1024 px` continuous TAA) | **144 FPS** | **2.7–5.7 ms** | **0 MB** |
| Desktop `1280×720` | High (`56` steps) / Fast (`40` steps) | **144 FPS** | **4.2 ms / 3.0 ms** | **0 MB** |
| Mobile viewport `390×844` (emulated on RTX 4060) | Fast (`40` steps, `96³` compact textures) | **144 FPS** | **2.0 ms** | **0 MB** |

> **Honesty note**: Mobile viewport numbers above were captured on desktop hardware with mobile DPR (`≤ 1.35×`), compact `96³`/`48³` GPU textures (~4.8 MB VRAM), and `Fast` quality auto-selected. Real-device FPS on mid-range smartphones and integrated laptop GPUs has not yet been benchmarked in hardware labs; the mobile preset is explicitly tuned (`48` steps, `0.56×` continuous raymarch + wind-compensated TAA) to avoid 2×2 checkerboard artifacts while staying lightweight on mobile GPUs.

---

## Quick Start

### 1. Run the Web Demo Locally

```bash
npm install
npm run dev
```

Build the static site (ready for **free hosting** on GitHub Pages via `.github/workflows/deploy.yml` or Vercel via `vercel.json`):

```bash
npx tsc --noEmit && npm run build
npm run preview
```

### 2. Use the CLI (`skyfactory`)

Describe a sky semantically and get a deterministic recipe + shareable URL:

```bash
npm run sky -- describe "dramatic golden hour cumulus with sun piercing cloud edges" --seed 42017
```

Render and export real `.hdr` (360° Radiance HDRI) + `.png` + `.recipe.json` into any game project (uses your local Chrome/Edge/Chromium over CDP — zero external dependencies):

```bash
npm run sky -- export "credible dusk cumulus over alpine sky" \
  --seed 88421 \
  --out ./my-game/public/skies \
  --name alpine_dusk \
  --hdr 2048x1024 \
  --snippet threejs
```

Iterate on an existing sky recipe in plain language:

```bash
npm run sky -- iterate ./my-game/public/skies/alpine_dusk.recipe.json "lower sun, more breaks, crisper cumulus" --render
```

### 3. Connect the Local MCP Server to a Coding Agent

Add this to your MCP client config (Claude Code, Cursor, Antigravity, Windsurf, etc.):

```json
{
  "mcpServers": {
    "cloud-atlas": {
      "command": "node",
      "args": ["/absolute/path/to/cloud-atlas/mcp/server.mjs"]
    }
  }
}
```

**Exposed MCP tools (zero dependencies, stdio JSON-RPC 2.0):**
- `describe_sky` — Natural-language prompt + optional seed → deterministic `SkyRecipe` JSON + shareable URL.
- `list_sky_presets` — Lists the 6 time-of-day presets (`dawn`, `morning`, `midday`, `golden`, `dusk`, `bluehour`) and 4 formations (`fair`, `broken`, `overcast`, `storm`).
- `export_sky` — Renders and writes `<name>.hdr`, `<name>.png`, and `<name>.recipe.json` directly into a target project folder.
- `iterate_sky` — Updates an existing `.recipe.json` with a natural-language delta and re-renders.
- `get_engine_snippet` — Returns drop-in HDRI skybox code for `threejs`, `unity`, `unreal`, or `blender`.

---

## Using Exported `.hdr` Skies in Game Engines

**Three.js**
```ts
import * as THREE from 'three';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';

new RGBELoader().load('/skies/alpine_dusk.hdr', (tex) => {
  tex.mapping = THREE.EquirectangularReflectionMapping;
  scene.background = tex;
  scene.environment = tex;
});
```

- **Unity**: Copy `.hdr` into `Assets/Skies/`, set *Texture Shape* to **Cube (Latitude-Longitude)**, assign to a `Skybox/Cubemap` material.
- **Unreal Engine 5**: Import `.hdr` (`TC_HDR`), drop an `HDRIBackdrop` actor, assign the cubemap.
- **Blender**: World Shader → `Environment Texture` node → load `.hdr`.

> **About `.vdb` export**: Real-time Sky Factory exports `.hdr`, `.png`, `.webm`, and `.json` locally in the browser. For isolated single-cloud OpenVDB (`.vdb`) volumes, run [`colab/generate_cloud_atlas.ipynb`](colab/generate_cloud_atlas.ipynb) on Google Colab, which exports both web `.bin.gz` and full-resolution `.vdb` files.

---

## How It Works (Honest Engineering — Zero ML Overpromises)

There is **no neural network, no diffusion model, and no ML training** in Cloud Atlas. Every pixel is generated deterministically and locally by real-time graphics math and optional offline fluid simulation:

1. **Sky Factory Engine (`src/weather/`, `src/shaders/skyscapeCloudShader.ts`)**:
   - Curved-Earth spherical cloud shell (`R = 6371 km`, base `1.6 km`, top `4.8 km`).
   - GPU-baked periodic 3D Perlin-Worley + Worley detail textures (`128³`/`64³` on desktop; `96³`/`48³` on mobile) and a `512²` 2D weather/hole map re-baked on GPU in `< 0.3 ms` per seed.
   - Continuous sub-resolution raymarching (`0.56×` / `0.74×` / `0.88×`) with distance-adaptive fine in-cloud stepping (`48–160 m` inside nearby clouds), unified world-space wind advection, and 3×3 variance-clamped TAA (zero 2×2 Bayer checkerboard grid).
   - 3D convective domain warping, Dual-Regime density (crisp `firmCore` + soft atmospheric `vaporFringe`), real 3D vertical sky occlusion (`upOcc`), dual-lobe Henyey-Greenstein phase function, 4-octave multiple scattering, backlit silver/golden rim scattering, and a 360° equirectangular linear Float32 HDR output mode for `.hdr` encoding.
2. **Optional Single-Voxel Fluid Atlas (`public/volumes/`, `colab/generate_cloud_atlas.ipynb`)**:
   - 14 pre-simulated `.bin.gz` cloud volumes generated by a PyTorch CUDA 3D Navier-Stokes fluid solver (MacCormack advection, buoyancy, vorticity confinement, FFT pressure projection, curl noise) — lazy-loaded only if you switch to **Single Voxel** mode.
3. **What AI agents actually did**:
   - AI coding agents architected the WebGL2 shaders, fluid simulation notebook, and HDRI encoder, then ran automated headless visual-inspection loops to catch and fix real defects (horizon banding, twilight shadow color casts, HDRI Y-orientation, and mobile HUD overflow) — and now drive the same engine programmatically via the CLI and MCP server.

---

## License

- **Source Code**: [MIT License](LICENSE)
- **Generated Skies (`.hdr`, `.png`, `.webm`, `.json`) & Pre-simulated Volumes (`.bin.gz`, `.vdb`)**: CC0 1.0 Universal (Public Domain) — free for commercial and open-source games.
