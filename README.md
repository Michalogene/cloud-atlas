# Cloud Atlas

Real-time volumetric sky and cloud studio in WebGL2.
Generate infinite skies by seed, grab and drag the sun directly in 3D, watch real-time crepuscular rays and wind-driven cloud shadows on the ground, inspect fluid-simulated cloud specimens, and export 360° `.hdr` HDRIs locally for Unity, Unreal, Blender, or Three.js.

**[Live Demo](https://michalogene.github.io/cloud-atlas/)** · 100% local · No API keys · MIT License.

![Cloud Atlas live Dawn-to-Dusk capture](docs/demo.gif)

---

## Highlights

- **Direct tactile sky & crepuscular rays**: Grab the sun directly on screen (mouse or touch) and drag it behind cloud edges to shift the entire sky from midday to golden hour, dusk, and blue hour, with a quarter-resolution screen-space crepuscular rays (*God Rays*) pass (`<= 0.5 ms` GPU) that responds naturally to cloud transmittance in all viewpoints and in `Cloud` specimen mode.
- **Fluid-Powered Sky & Animated Ocean (`Sky`)**: Streams periodic 3D/2D Navier-Stokes sky fluid volumes (`public/sky-fluid/`, ~3.3 MB gzip, decoded off the main thread in a Worker) together with PyTorch CUDA 3D Hero cloud volumes (36 seeded cloud cathedrals + Storm `Cumulonimbus Anvil` with subtle *virga* rain curtains and convective-trunk sheet lightning), blended via hardware premultiplied-alpha radiative transfer into a 285 km horizon over a GPU-baked JONSWAP/trochoidal animated ocean surface. Includes 6 time-of-day presets, 4 weather formations (with `Current` / `Billowy` form toggle), continuous Dawn → Dusk sweep, and 4 viewpoints:
  - **`Ground` (2 m)**: Sea-level horizon with animated ocean reflections, wind-advected sun-projected cloud shadows sampled directly from the weather map, and crepuscular rays.
  - **`Below` (320 m)**, **`Inside` (2.65 km)** with enveloping atmospheric cloud mist, and **`Above` (5.45 km)** sea of clouds.
- **Fluid-simulated cloud gallery (`Cloud`)**: 14 pre-simulated 3D Navier-Stokes cloud volumes across 6 archetypes (*Cumulus*, *Fair Puff*, *Stratocumulus*, *Supercell Anvil*, *Kelvin-Helmholtz*, *Lenticular*), lazy-loaded only when opened.
- **1-click local exports**:
  - **360° Linear Radiance `.hdr`** (`2048×1024` or `4096×2048`, 32-bit RLE RGBE) — rendered via a seamless 6-face linear HDR cubemap combining both the 285 km procedural sky and the real Navier-Stokes `HeroCloudField` volumes (`RGBELoader` verified, peak solar luminance `> 18`).
  - **Lossless `.png`**
  - **4-second `.webm` sweep**
  - **Shareable URL** (`?seed=...` or `?mode=cloud&vol=...`) and **Recipe `.json`**
- **CLI & MCP server**: Zero-dependency Node CLI (`skyfactory`) and stdio MCP server so coding agents or build scripts can describe, iterate, and export `.hdr` / `.png` skies straight into a project directory.

---

## Captures (Live WebGL2 Build)

| Ground (`2 m`, Weather Shadows & God Rays) | Sun Piercing Cloud Edge (God Rays) | Dusk / Crépuscule |
| :---: | :---: | :---: |
| ![Ground view](docs/proofs/09_ground_view.png) | ![Sun piercing cloud edge](docs/proofs/02_sun_piercing_edge.png) | ![Dusk](docs/proofs/03_dusk_crepuscule.png) |

| Cumulus (Flat LCL Base & Internal Shadows) | Storm (`Cumulonimbus Anvil` & Virga) | Above the Clouds (`5.5 km`) |
| :---: | :---: | :---: |
| ![Cumulus flat base](docs/proofs/01_cumulus_flat_base.png) | ![Storm anvil virga](docs/proofs/10_storm_anvil_virga.png) | ![Above clouds horizon](docs/proofs/07_above_clouds_horizon.png) |

### 6 Distinct Skies by Seed
![Six distinct skies by seed](docs/proofs/04_six_seeds_grid.png)

### 360° Radiance `.hdr` (with Hero Fluid Clouds) & Mobile UI
| 360° `.hdr` Export (`RGBELoader` verified, Hero clouds included) | Mobile (`390×844`) |
| :---: | :---: |
| ![360 HDRI preview](docs/proofs/05_hdri_360_preview.png) | <img src="docs/proofs/06_mobile_ui.png" width="180" alt="Mobile UI" /> |

Launch reel (`1920×1080`, 30 fps H.264 `yuv420p`, recorded directly from `dist/`): [`docs/launch_demo_x.mp4`](docs/launch_demo_x.mp4).

---

## Benchmarks

Measured on the production build (`dist/`) via `EXT_disjoint_timer_query_webgl2` on an **NVIDIA RTX 4060 Laptop GPU + AMD Ryzen 7 7435HS (144 Hz)**:

| Viewport & Viewpoint | Quality | FPS | GPU Time | Background Hero Stream |
| :--- | :---: | :---: | :---: | :---: |
| Desktop `1920×1080` — Midday Cumulus (`Below`) | High (Hybrid Fluid Hero + `54`-step horizon + quarter-res God Rays) | 144 FPS | 4.8 ms | ~3.0 MB (non-blocking) |
| Desktop `1920×1080` — `Ground` (2 m, Weather Shadows + God Rays) | High | 144 FPS | 4.9–6.2 ms | ~3.0 MB (non-blocking) |
| Desktop `1920×1080` — `Inside` (2.65 km, Mist Veil + God Rays) | High | 144 FPS | 4.8 ms | ~3.0 MB (non-blocking) |
| Desktop `1920×1080` — `Above` (5.45 km, 285 km horizon) | High | 144 FPS | 5.8 ms | ~3.0 MB (non-blocking) |
| Desktop `1920×1080` — `Storm` (`Cumulonimbus Anvil` + Virga) | High | 121–144 FPS | 6.5–7.5 ms | ~3.5 MB (non-blocking) |
| Desktop `1280×720` | High / Fast | 144 FPS | 3.1 ms / 2.1 ms | ~3.0 MB (non-blocking) |
| Mobile viewport `390×844` (emulated on RTX 4060) | Fast (`40` steps, `96³`/`48³` compact textures, 3 compact hero volumes) | 144 FPS | 1.7–2.3 ms | ~1.3 MB (non-blocking) |

Production JS chunks (`vite.config.ts` `manualChunks`): app entry `213.5 kB` (`59.0 kB` gzip), `react-vendor` `223.1 kB` (`69.2 kB` gzip), `three` `463.4 kB` (`116.1 kB` gzip), CSS `11.6 kB` (`3.1 kB` gzip).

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

Render and export real `.hdr` (360° Radiance HDRI including Hero fluid clouds) + `.png` + `.recipe.json` into a project folder using local Chrome/Edge over CDP (no external APIs or paid services):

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

- **Hybrid Sky Renderer (`src/weather/HeroCloudField.ts`, `src/weather/VolumetricCloudSystem.ts`, `src/shaders/`)**: Combines synchronized volumetric layers inside a single render target and temporal resolve pass:
  1. **Foreground & Midground Fluid Hero Field**: Asynchronously streams 6 real PyTorch CUDA 3D Navier-Stokes cumulus volumes (~3.0 MB gzip desktop / 3 volumes ~1.3 MB mobile; plus `Cumulonimbus Anvil` lazily in Storm mode with dedicated *virga* rain curtains), places up to 36 deterministic seeded clouds grounded on the curved-Earth condensation level (`LCL`), frustum-culls and back-to-front sorts them, and composites them via exact hardware premultiplied-alpha radiative transfer (`L_out = L_hero + T_hero * L_bg`, `T_out = T_hero * T_bg`).
  2. **285 km Navier-Stokes Sky & Animated Ocean (`public/sky-fluid/`, `src/weather/SkyFluidLoader.ts`, `src/weather/CloudTextures.ts`)**: Spherical Earth cloud shell (`R = 6371 km`) driven by periodic 3D/2D Navier-Stokes fluid textures (`SFV4` gzipped volumes, seamless fallback to GPU-baked Perlin-Worley/Worley), `< 0.3 ms` per-seed 2D weather re-bake, Dual-Regime density (`firmCore` + `vaporFringe`), 4-octave multiple scattering, GPU-baked 28-wave JONSWAP ocean spectrum, and seamless 6-face linear HDR cubemap-to-equirectangular `.hdr` export.
  3. **Post-Composite Atmosphere (`src/shaders/cloudShader.ts`)**: Quarter-resolution screen-space crepuscular rays pass, sun-projected and wind-advected `Ground` (2 m) cloud shadows sampled from `uWeatherTex`, and enveloping `Inside` cloud mist veil.
- **Single Cloud Specimens (`public/volumes/`, `colab/generate_cloud_atlas.ipynb`)**: 14 gzipped `Uint8` density grids simulated with a PyTorch CUDA 3D Navier-Stokes solver (MacCormack advection, buoyancy, vorticity confinement, FFT pressure projection) and rendered via `src/shaders/cloudShader.ts`.

---

## License

- **Code**: [MIT License](LICENSE)
- **Exported Skies & Simulated Volumes**: CC0 1.0 Universal (Public Domain)
