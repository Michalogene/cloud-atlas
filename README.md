# Cloud Atlas

Real-time volumetric sky and cloud studio in WebGL2.
Generate infinite skies by seed, grab and drag the sun directly in 3D, watch real-time crepuscular rays and wind-driven cloud shadows on the ground, inspect fluid-simulated cloud specimens, and export 360° `.hdr` HDRIs locally for Unity, Unreal, Blender, or Three.js.

**[Live Demo](https://michalogene.github.io/cloud-atlas/)** · 100% local · No API keys · MIT License.

![Cloud Atlas live Dawn-to-Dusk capture](docs/demo.gif)

---

## Highlights

- **Direct tactile sky & crepuscular rays**: Grab the sun directly on screen (mouse or touch) and drag it behind cloud edges to shift the entire sky from midday to golden hour, dusk, and blue hour, with a quarter-resolution screen-space crepuscular rays (*God Rays*) pass (`<= 0.5 ms` GPU) that responds naturally to cloud transmittance in all viewpoints and in `Cloud` specimen mode.
- **Physical Sky & Animated Ocean (`Sky`)**: Convective cumulus domes, stratocumulus decks and storm cells raymarched out to 285 km over a curved Earth, lit by a precomputed physical atmosphere (Rayleigh, Mie, ozone, multiple scattering) shared by the clouds, cirrus, haze and a GPU-baked JONSWAP/trochoidal animated ocean. Navier-Stokes fluid volumes (`public/sky-fluid/`, decoded off the main thread in a Worker) shape the torn cloud edges and the cirrus wind. Includes 6 time-of-day presets, 4 weather formations (with `Current` / `Billowy` form toggle), continuous Dawn → Dusk sweep, and 4 viewpoints:
  - **`Ground` (2 m)**: Sea-level horizon with animated ocean reflections, wind-advected sun-projected shadows cast by the same cloud field that is raymarched, and crepuscular rays.
  - **`Below` (320 m)**, **`Inside` (2.65 km)** in a clearing between the towers, and **`Above` (5.45 km)** sea of clouds.
- **Fluid-simulated cloud gallery (`Cloud`)**: 14 pre-simulated 3D Navier-Stokes cloud volumes across 6 archetypes (*Cumulus*, *Fair Puff*, *Stratocumulus*, *Supercell Anvil*, *Kelvin-Helmholtz*, *Lenticular*), lazy-loaded only when opened.
- **1-click local exports**:
  - **360° Linear Radiance `.hdr`** (`2048×1024` or `4096×2048`, 32-bit RLE RGBE) — rendered via a seamless 6-face linear HDR cubemap of the full 285 km sky, with the same exposure as the viewport and an unclipped sun.
  - **Lossless `.png`**
  - **4-second `.webm` sweep**
  - **Shareable URL** (`?seed=...` or `?mode=cloud&vol=...`) and **Recipe `.json`**
- **CLI & MCP server**: Zero-dependency Node CLI (`skyfactory`) and stdio MCP server so coding agents or build scripts can describe, iterate, and export `.hdr` / `.png` skies straight into a project directory.

---

## Captures (Live WebGL2 Build)

| Ground (`2 m`, Weather Shadows & God Rays) | Sun Piercing Cloud Edge (God Rays) | Dusk / Crépuscule |
| :---: | :---: | :---: |
| ![Ground view](docs/proofs/09_ground_view.png) | ![Sun piercing cloud edge](docs/proofs/02_sun_piercing_edge.png) | ![Dusk](docs/proofs/03_dusk_crepuscule.png) |

| Cumulus (Flat LCL Base & Internal Shadows) | Storm | Above the Clouds (`5.5 km`) |
| :---: | :---: | :---: |
| ![Cumulus flat base](docs/proofs/01_cumulus_flat_base.png) | ![Storm anvil virga](docs/proofs/10_storm_anvil_virga.png) | ![Above clouds horizon](docs/proofs/07_above_clouds_horizon.png) |

### 6 Distinct Skies by Seed
![Six distinct skies by seed](docs/proofs/04_six_seeds_grid.png)

### 360° Radiance `.hdr` & Mobile UI
| 360° `.hdr` Export (`RGBELoader` verified) | Mobile (`390×844`) |
| :---: | :---: |
| ![360 HDRI preview](docs/proofs/05_hdri_360_preview.png) | <img src="docs/proofs/06_mobile_ui.png" width="180" alt="Mobile UI" /> |

Launch reel (`1920×1080`, 30 fps H.264 `yuv420p`, recorded directly from `dist/`): [`docs/launch_demo_x.mp4`](docs/launch_demo_x.mp4).

---

## Benchmarks

Average frame time of 24 consecutive frames with a GPU sync at both ends, production build, headless Chrome on an **NVIDIA RTX 4060 Laptop GPU**, `High` quality:

| Viewport & Viewpoint | sky-v4 | sky-v5 |
| :--- | :---: | :---: |
| `1920×1080` — `Below`, fair cumulus | 6.8 ms | 4.9 ms |
| `1920×1080` — `Above`, fair cumulus | 8.0 ms | 4.5 ms |
| `1920×1080` — next to a cloud (3.1 km) | 10.0 ms | 4.4 ms |
| `1920×1080` — `Inside` | 8.6 ms | 6.8 ms |
| `1920×1080` — `Storm` | 10.0 ms | 5.0 ms |
| `390×844` — `Below`, `Fast` quality, emulated on the same GPU | – | 1.5 ms |

Production JS chunks (`vite.config.ts` `manualChunks`): app entry `214.0 kB` (`62.9 kB` gzip), `react-vendor` `223.1 kB` (`69.2 kB` gzip), `three` `465.0 kB` (`116.7 kB` gzip), CSS `12.5 kB` (`3.2 kB` gzip).

*Note: real physical smartphone and integrated-GPU numbers have not been measured in a device lab yet; mobile defaults (`Fast`, compact textures, DPR ≤ 1.35) are sized to stay lightweight on mobile GPUs.*

---

## Run Locally

```bash
npm install
npm run dev
```

Production build (static output in `dist/`, ready for GitHub Pages via `.github/workflows/deploy.yml` or Vercel via `vercel.json`):

```bash
npx tsc --noEmit && npm run build
npm run preview
```

---

## CLI & MCP Server

Describe a sky and get a deterministic recipe + shareable URL:

```bash
npm run sky -- describe "golden hour cumulus with sun piercing cloud edges" --seed 42017
```

Render and export real `.hdr` (360° Radiance HDRI) + `.png` + `.recipe.json` into a project folder using local Chrome/Edge over CDP (no external APIs or paid services):

```bash
npm run sky -- export "dusk cumulus over alpine sky" \
  --seed 88421 \
  --out ./my-game/public/skies \
  --name alpine_dusk \
  --hdr 2048x1024 \
  --snippet threejs
```

Iterate on an existing recipe:

```bash
npm run sky -- iterate ./my-game/public/skies/alpine_dusk.recipe.json "lower sun, more breaks" --render
```

### MCP Server (`mcp/server.mjs`)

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

Tools: `describe_sky`, `list_sky_presets`, `export_sky`, `iterate_sky`, `get_engine_snippet`.

---

## Using Exported `.hdr` Files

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

- **Unity**: Drop `.hdr` in `Assets/Skies/`, set *Texture Shape* to **Cube (Latitude-Longitude)**, assign to a `Skybox/Cubemap` material.
- **Unreal Engine 5**: Import `.hdr` (`TC_HDR`) and assign it to an `HDRIBackdrop` actor.
- **Blender**: World Shader → `Environment Texture` node → load `.hdr`.
- **OpenVDB (`.vdb`)**: Isolated single-cloud `.vdb` volumes can be regenerated on Google Colab using [`colab/generate_cloud_atlas.ipynb`](colab/generate_cloud_atlas.ipynb).

---

## Architecture

No neural networks or cloud inference — all rendering and simulation run deterministically in real-time shaders and classic fluid math:

- **Sky renderer (`src/weather/`, `src/shaders/`)**:
  1. **Atmosphere (`atmosphereGLSL.ts`, `AtmosphereLuts.ts`)**: transmittance, multiple-scattering, sky-view and sky-irradiance look-up tables (Bruneton / Hillaire), redrawn only when the sun, turbidity or altitude change. No hand-painted twilight colours.
  2. **Cloud field (`cloudFieldGLSL.ts`, `CloudTextures.ts`)**: a per-seed weather map holds convective cells (dome height, cell radius, synoptic cover). It defines an implicit surface with a flat condensation base and domed tops, displaced by billow volumes measured in km. The raymarch, the ocean shadows and the ocean reflections all read this one field.
  3. **Cloud lighting (`skyscapeCloudShader.ts`)**: sphere-traced march, Beer-Lambert sun light with a forward lobe, diffusion-like multiple scattering, sky light from above and below, and air integrated up to each cloud. Rays are jittered and upsampled over time.
  4. **Composite (`skyCompositeShader.ts`)**: sky, sun, fibrous cirrus (noise convolved along the wind), 28-wave ocean, quarter-resolution crepuscular rays, AgX tone mapping, and the 6-face linear `.hdr` export.
- **Single Cloud Specimens (`public/volumes/`, `colab/generate_cloud_atlas.ipynb`)**: 14 gzipped `Uint8` density grids simulated with a PyTorch CUDA 3D Navier-Stokes solver (MacCormack advection, buoyancy, vorticity confinement, FFT pressure projection) and rendered via `src/shaders/cloudShader.ts`.

---

## License

- **Code**: [MIT License](LICENSE)
- **Exported Skies & Simulated Volumes**: CC0 1.0 Universal (Public Domain)
