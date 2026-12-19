# Cloud Atlas

Real-time volumetric sky and cloud studio in WebGL2.
Generate infinite skies by seed, grab and drag the sun directly in 3D, inspect fluid-simulated cloud specimens, and export 360° `.hdr` HDRIs locally for Unity, Unreal, Blender, or Three.js.

100% local · No API keys · MIT License.

![Cloud Atlas live Dawn-to-Dusk capture](docs/demo.gif)

---

## Highlights

- **Direct tactile sky**: Grab the sun directly on screen (mouse or touch) and drag it behind cloud edges to shift the entire sky from midday to golden hour, dusk, and blue hour.
- **Infinite seeded skies (`Sky`)**: Deterministic GPU-baked weather fields, 6 time-of-day presets, 4 weather formations, continuous Dawn → Dusk sweep, and hands-free cloud flight (`Below`, `Inside`, `Above`).
- **Fluid-simulated cloud gallery (`Cloud`)**: 14 pre-simulated 3D Navier-Stokes cloud volumes across 6 archetypes (*Cumulus*, *Fair Puff*, *Stratocumulus*, *Supercell Anvil*, *Kelvin-Helmholtz*, *Lenticular*), lazy-loaded only when opened.
- **1-click local exports**:
  - **360° Linear Radiance `.hdr`** (`2048×1024` or `4096×2048`, 32-bit RLE RGBE)
  - **Lossless `.png`**
  - **4-second `.webm` sweep**
  - **Shareable URL** (`?seed=...` or `?mode=cloud&vol=...`) and **Recipe `.json`**
- **CLI & MCP server**: Zero-dependency Node CLI (`skyfactory`) and stdio MCP server so coding agents or build scripts can describe, iterate, and export `.hdr` / `.png` skies straight into a project directory.

---

## Captures (Live WebGL2 Build)

| Cumulus (Flat LCL Base & Internal Shadows) | Sun Piercing Cloud Edge | Dusk / Crépuscule |
| :---: | :---: | :---: |
| ![Cumulus flat base](docs/proofs/01_cumulus_flat_base.png) | ![Sun piercing cloud edge](docs/proofs/02_sun_piercing_edge.png) | ![Dusk](docs/proofs/03_dusk_crepuscule.png) |

### 6 Distinct Skies by Seed
![Six distinct skies by seed](docs/proofs/04_six_seeds_grid.png)

### 360° Radiance `.hdr`, Above-Clouds Horizon & Mobile UI
| 360° `.hdr` Export (`RGBELoader` verified) | Above the Clouds (`5.5 km`) | Mobile (`390×844`) |
| :---: | :---: | :---: |
| ![360 HDRI preview](docs/proofs/05_hdri_360_preview.png) | ![Above clouds horizon](docs/proofs/07_above_clouds_horizon.png) | <img src="docs/proofs/06_mobile_ui.png" width="180" alt="Mobile UI" /> |

---

## Benchmarks

Measured on the production build (`dist/`) via `EXT_disjoint_timer_query_webgl2` on an **NVIDIA RTX 4060 Laptop GPU + AMD Ryzen 7 7435HS (144 Hz)**:

| Viewport | Quality | FPS | GPU Time | Boot Volume Download |
| :--- | :---: | :---: | :---: | :---: |
| Desktop `1920×1080` (Cumulus / Above / Dusk) | High (`56` steps, `1024 px` cloud RT + native composite) | 144 FPS | 2.7–5.7 ms | 0 MB |
| Desktop `1280×720` | High / Fast | 144 FPS | 4.2 ms / 3.0 ms | 0 MB |
| Mobile viewport `390×844` (emulated on RTX 4060) | Fast (`40` steps, `96³`/`48³` compact textures) | 144 FPS | 2.0 ms | 0 MB |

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

- **Sky Renderer (`src/weather/`, `src/shaders/skyscapeCloudShader.ts`)**: Spherical Earth cloud shell (`R = 6371 km`), GPU-baked 3D Perlin-Worley/Worley textures, `< 0.3 ms` per-seed 2D weather re-bake, continuous sub-resolution raymarching with distance-adaptive in-cloud stepping, Dual-Regime density (`firmCore` + `vaporFringe`), 3D sky occlusion, 4-octave multiple scattering, and 360° linear Float32 equirectangular HDR output.
- **Single Cloud Specimens (`public/volumes/`, `colab/generate_cloud_atlas.ipynb`)**: 14 gzipped `Uint8` density grids simulated with a PyTorch CUDA 3D Navier-Stokes solver (MacCormack advection, buoyancy, vorticity confinement, FFT pressure projection) and rendered via `src/shaders/cloudShader.ts`.

---

## License

- **Code**: [MIT License](LICENSE)
- **Exported Skies & Simulated Volumes**: CC0 1.0 Universal (Public Domain)
