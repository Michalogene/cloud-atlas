# Cloud Atlas

### [Open the live demo →](https://michalogene.github.io/cloud-atlas/)

Real-time volumetric skies, clouds and ocean in the browser, in WebGL2.
Pick a seed, drag the sun, fly through the clouds, then export the sky as a linear 360° `.hdr` for Blender, Unreal, Unity or Three.js.

No neural networks and no generated images: a physical atmosphere, raymarched clouds and Navier-Stokes fluid volumes. Everything runs on your GPU, with no account and no server. MIT licensed.

<!-- V2 VIDEO: edit this file on github.com, drag the .mp4 onto the line below, and remove the hero image if the video replaces it. -->

[![Cumulus over the ocean at sunrise](docs/media/hero.jpg)](https://michalogene.github.io/cloud-atlas/?seed=29813&time=6.40&regime=fair&cov=0.42&brk=0.20&type=0.90&dens=2.95&det=0.68&wind=0.65&alt=0.32&yaw=-14&pitch=12)

<sub>Unretouched frame from the engine. Click it to open this exact sky.</sub>

## Two modes

**Sky** is an endless cloudscape above an animated ocean, reproducible from a seed.

| Ground, 2 m | Midday | Above, 5.45 km |
| :---: | :---: | :---: |
| ![Sun over the ocean from 2 m](docs/media/sky-ground.jpg) | ![Midday cumulus](docs/media/sky-midday.jpg) | ![Cloud tops from 5.45 km](docs/media/sky-above.jpg) |
| **Storm** | **Dusk** | **Blue hour** |
| ![Storm over a rough sea](docs/media/sky-storm.jpg) | ![Low sun behind cumulus](docs/media/sky-dusk.jpg) | ![Clouds lit after sunset](docs/media/sky-blue-hour.jpg) |

- Four formations (fair, broken, overcast, storm), with sliders for coverage, breaks, shape, density, detail and wind
- Dawn to blue hour, by time of day or by dragging the sun itself
- Four viewpoints from sea level to above the clouds, plus free flight
- An ocean that follows the wind and receives the shadows and reflections of the clouds overhead

**Cloud** is a gallery of 14 single clouds, each a 3D density grid from a Navier-Stokes simulation, that you can orbit and relight.

| Cumulus congestus | Supercell anvil | Kelvin-Helmholtz | Lenticular |
| :---: | :---: | :---: | :---: |
| ![Cumulus congestus](docs/media/cloud-cumulus.jpg) | ![Supercell anvil](docs/media/cloud-supercell.jpg) | ![Kelvin-Helmholtz billows](docs/media/cloud-kelvin-helmholtz.jpg) | ![Lenticular cloud](docs/media/cloud-lenticular.jpg) |

Shortcuts: `S` switches mode, `1`–`4` change viewpoint, `R` draws a new seed, `T` toggles the turntable, `H` hides the interface.

## Exports

| Export | Details |
| :--- | :--- |
| 360° `.hdr` | 2048×1024 or 4096×2048, linear Radiance RGBE, not tone mapped |
| `.png` | The current view |
| `.webm` | A 4-second dawn-to-dusk sweep |
| Link or `.json` | The full recipe of the sky, to reopen or share it |

![A 360° export, tone mapped for display](docs/media/hdr-360.jpg)

- **Blender**: World shader → Environment Texture → open the `.hdr`
- **Unreal Engine 5**: import the `.hdr` and assign it to an HDRI Backdrop actor
- **Unity**: set Texture Shape to Cube, then use it in a Skybox/Cubemap material
- **Three.js**: load it with `RGBELoader` and `EquirectangularReflectionMapping`

## Run it locally

Requires Node 22 or later. The history contains old media, so a shallow clone is much smaller.

```bash
git clone --depth 1 https://github.com/Michalogene/cloud-atlas.git
cd cloud-atlas
npm install
npm run dev
```

`npm run build` writes a static site to `dist/`, with relative paths, so it can be hosted under any folder.

## CLI and MCP server

The CLI renders skies with the same engine, in a local headless Chrome or Edge. Run `npm run build` once first.

```bash
# Print a recipe and a link to it
npm run sky -- describe "golden hour cumulus" --seed 42017

# Write a .hdr, a .png and the recipe to a folder
npm run sky -- export "golden hour cumulus" --seed 42017 --out ./skies --name golden --hdr 4096x2048

# Change an existing recipe and render it again
npm run sky -- iterate ./skies/golden.recipe.json "lower sun, more breaks" --render
```

Prompts are matched against a fixed list of English and French keywords. No language model is involved. If the browser is not found, set `SKYFACTORY_CHROME` to its path.

The MCP server gives coding agents the same features over stdio (`describe_sky`, `list_sky_presets`, `export_sky`, `iterate_sky`, `get_engine_snippet`):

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

## How it works

1. **Atmosphere.** Rayleigh, Mie and ozone, with multiple scattering, stored in look-up tables after Bruneton 2008 and Hillaire 2020. The sky, clouds, haze and ocean all take their light from these tables. ([`atmosphereGLSL.ts`](src/shaders/atmosphereGLSL.ts))
2. **Cloud field.** Each seed defines a map of convective cells with flat bases and domed tops, displaced by 3D noise. The raymarch, the shadows on the sea and the reflections read the same field. ([`cloudFieldGLSL.ts`](src/shaders/cloudFieldGLSL.ts))
3. **Fluid data.** Precomputed Navier-Stokes textures tear the cloud edges and set the wind that draws out the cirrus. The simulation does not run live in the browser.
4. **Raymarch.** Clouds are marched up to 285 km over a curved Earth, with Beer-Lambert sunlight and an approximation of multiple scattering, then upsampled over time. ([`skyscapeCloudShader.ts`](src/shaders/skyscapeCloudShader.ts))
5. **Composite.** Sun, cirrus, ocean (a 28-wave JONSWAP-style spectrum), light shafts and AgX tone mapping. The `.hdr` export takes the linear light before tone mapping. ([`skyCompositeShader.ts`](src/shaders/skyCompositeShader.ts))

Both fluid solvers are in [`colab/`](colab/) and run on a Colab GPU. They use PyTorch as an array library: nothing is trained. [`generate_cloud_atlas.ipynb`](colab/generate_cloud_atlas.ipynb) makes the 14 clouds and also exports OpenVDB files. [`generate_sky_fluid.ipynb`](colab/generate_sky_fluid.ipynb) makes the textures used in Sky mode.

## Performance

Frame time in Sky mode in a 1920×1080 window, on an NVIDIA RTX 4060 Laptop GPU:

| View | High | Low |
| :--- | ---: | ---: |
| Ground, fair | 4.1 ms | 1.7 ms |
| Below, fair | 4.5 ms | 1.8 ms |
| Inside, fair | 3.7 ms | 1.5 ms |
| Above, fair | 4.3 ms | 1.8 ms |
| Below, overcast | 2.9 ms | 1.0 ms |
| Below, storm | 4.1 ms | 1.6 ms |

Each figure is the median of 7 runs of 24 frames, synchronised with the GPU. Low also caps the output at 1.25 megapixels. Run `npm run bench` after a build to measure your own machine.

## Limits

- Phones and integrated GPUs have not been benchmarked. Phones start on Low or Medium, and quality drops automatically if the frame rate does.
- Light shafts are a screen-space effect, so they are not in the `.hdr`.
- The `.hdr` keeps the exposure of the viewport. It is not calibrated in physical units.

## Contributing

Bug reports and pull requests are welcome. For a rendering bug, please include the link from **Copy Link**, your GPU and your browser. Run `npm run typecheck` and `npm run build` before opening a pull request. `npm run media` regenerates the images on this page.

## License

Code is under the [MIT License](LICENSE). Exported skies and the simulated volumes are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
