# Cloud Atlas

Real-time WebGL2 volumetric cloud viewer powered by Three.js, paired with a PyTorch CUDA 3D Navier-Stokes fluid generator for Google Colab.

## Features

- **Real-Time Volumetric Raymarching**: Decoupled sub-resolution HDR render target (`HalfFloat`), 2x empty-space skipping, early ray termination, dual-lobe Henyey-Greenstein phase (`g1 = 0.78`, `g2 = -0.25`), 4-octave Wrenninge multi-scattering, Nubis multi-scale Worley cauliflower sculpting, and a Rayleigh/Mie atmospheric sky with ACES Filmic tone mapping.
- **Native Zero-Dependency Volume Streaming**: Loads gzipped `Uint8` 3D density grids (`.bin.gz`) directly in the browser via `DecompressionStream('gzip')`.
- **Orbit & Fly Camera**: Smoothly orbit or fly inside clouds (`WASD` / `ZQSD` + mouse drag, `H` toggles the HUD).
- **6 Fluid-Simulated Cloud Archetypes**: `Cumulus Congestus`, `Cumulus Humilis`, `Cumulonimbus Anvil`, `Stratocumulus Field`, `Altocumulus Lenticularis`, and `Kelvin-Helmholtz Billow Plume`.

## Quick Start

```bash
npm install
npm run dev
```

To regenerate the lightweight local procedural fallback volume (`128^3`):

```bash
npm run gen
```

To type-check and build for production:

```bash
npx tsc --noEmit && npm run build
```

## Regenerating High-Resolution Clouds on Google Colab

1. Upload [`colab/generate_cloud_atlas.ipynb`](colab/generate_cloud_atlas.ipynb) to [Google Colab](https://colab.research.google.com).
2. Select **Runtime -> Change runtime type -> L4 GPU** (24 GB VRAM; default simulation resolution `320^3`, configurable to `384^3`).
3. Run all cells. The notebook mounts Google Drive, runs the PyTorch CUDA Navier-Stokes solver (semi-Lagrangian advection, buoyancy, vorticity confinement, FFT pressure projection, 3D Perlin-Worley edge erosion), exports `192^3` `.bin.gz`, full-resolution `.vdb` (if `openvdb` is available), control PNGs, and `manifest.json` to `MyDrive/cloud_atlas_exports/`, then flushes Drive and automatically calls `runtime.unassign()` to prevent CCU drain.
4. Copy the generated `.bin.gz` files and `manifest.json` into `public/volumes/`.

## License

- **Source Code**: [MIT License](https://opensource.org/licenses/MIT)
- **Generated Cloud Volumes (`.vdb` / `.bin.gz`)**: [CC0 1.0 Universal (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/)
