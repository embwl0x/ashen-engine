# Ashen Engine for Apple Silicon

This independent fork brings [Nick’s Ashen Engine](https://github.com/nkieswetter/ashen-engine) to the Mac with native Metal renderers for **Core** and **Bridge**. See the engine at work in an original celestial animation and Nick’s flight through a burning city.

[**Astra 6.3 · 4K60**](#astra-63-orrery) · [**Bridge · 1080p60**](#bridge-flight) · [Run Bridge on your Mac](#render-bridge-on-your-mac) · [Download the Mac source](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip)

[Create an original shot with Python, Metal or a local AI agent](STUDIO.md) · [Quick reference](AGENTS.md) · [Render headless on Linux](LINUX.md)

[Render Ashen Core on a headless NVIDIA GPU](gpu/README.md) · The optional CUDA backend shares the scene and camera API. The Mac launcher continues to use Metal.

## Astra 6.3 Orrery

[![A solar eclipse gives way to an intricate brass orrery as the planets orbit and the Astra 6.3 title appears](docs/astra-orrery.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/astra-orrery-4k60)

**[Download Astra in 4K at 60 fps](https://github.com/embwl0x/ashen-engine/releases/download/astra-orrery-4k60/Astra-6.3-Orrery-4K60.mp4)** · 3840 × 2160 · 8 seconds · stereo · 95 MiB

The camera pulls back from an eclipse to reveal a mechanical model of the solar system. Ashen Core rendered the moving planets and brass rings on an M5 Max using custom Metal shaders for the star field, corona and planetary surfaces. FFmpeg added the glow, title, fades and original score.

The silent preview runs at 20 fps. The MP4 contains all 480 rendered frames and the soundtrack. Astra is a separate scene made with this fork. The setup commands below render Bridge.

## Bridge flight

**[Download Bridge in 1080p at 60 fps](https://github.com/embwl0x/ashen-engine/releases/download/mac-metal-rc6/Ashen-Metal-60fps.mp4)** · [Full-resolution still](docs/bridge-metal.png) · 8 seconds · silent · 51 MiB

[![Camera flying over the bridge, through a burning arch and toward the cathedral](docs/bridge-flight.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/mac-metal-rc6)

*The preview runs at 20 fps. The eight-second MP4 contains 480 individually rendered frames at 60 fps, with eight samples per frame. Original scene and artwork by Nick.*

## Render Bridge on your Mac

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Apple Command Line Tools or Xcode. Install the command line tools with `xcode-select --install` if needed. Allow about 2 GB for setup and one full 60 fps take.

```sh
git clone https://github.com/embwl0x/ashen-engine.git
cd ashen-engine
./run.sh photo
```

The first run sets up Python and the pinned ARM64 packages inside the checkout, builds the Metal library and renders the arch at 1920 × 1080. The original scene assets are included. Subsequent renders work offline.

To render the Bridge flight at 60 fps, run

```sh
./run.sh full --fps 60
```

Open the new folder under `takes/` to find **Bridge-60fps.mp4**, the lossless PNG sequence, camera settings and a render receipt. Every run creates a fresh folder.

| To try something else | Command |
| --- | --- |
| Preview the route at 640 × 360 | `./run.sh preview` |
| Lower the camera under the arch | `./run.sh photo --edit Lower.json` |
| Render the original 30 fps flight | `./run.sh full` |
| Render the Meridian House water and reflections | `./run.sh core render meridian --time 2.5 --output takes/meridian.png` |

## Render on Linux

On Linux the same `./run.sh` commands render headless through OpenGL and EGL, on a GPU or on the CPU with Mesa llvmpipe. Install `libegl1` and `libgl1-mesa-dri`, then run `./run.sh setup`. See the [Linux guide](LINUX.md).

## What changed on the Mac

The fork uses the original scene geometry, artwork and camera path from [Ashen 0.1.0rc6](https://github.com/nkieswetter/ashen-engine/releases/tag/v0.1.0rc6). The Mac code lives in [mac/](mac/). Both original release directories remain intact.

- **Core** draws the sky, shaded geometry, directional shadows, reflections and multisampled edges in Metal.
- **Bridge** uses GPU compute for visibility and sample averaging. Metal shaders draw the terrain, city, water, smoke, fire, fog and embers.
- **Export** writes PNGs while the next frame renders. AVFoundation and VideoToolbox encode H.264 for QuickTime. WebM is also available.

## Bridge render times

On one Apple M5 Max running macOS 27.0.1, the 30 fps flight finished **2.59× faster** than the earlier Mac port. Both runs used the same geometry, camera samples and 1080p output.

| Mac renderer | Frames | Render time including PNGs |
| --- | ---: | ---: |
| Earlier OpenGL renderer with Metal sample averaging | 240 | 107.25 s |
| Native Metal · 30 fps | 240 | 41.35 s |
| Native Metal · 60 fps | 480 | 55.55 s |

The 60 fps MP4 took another 15.56 seconds to encode. These are single offline renders. The 60 fps figure describes playback. At full quality the M5 Max produced about 8.6 frames per second during that run. The speedup includes overlapping PNG writes. Other Apple Silicon models remain unverified, and Intel Macs are unsupported.

[Mac guide and timing details](MAC.md) · [Linux guide](LINUX.md) · [Python scene API](Ashen%20Core/API.md) · [Original Windows guide](WINDOWS.md)

## Credits

Nick created and directed Ashen Engine and Ashen Reach. This fork is an independent Mac adaptation. Eligible original code is covered by the [Apache License 2.0](Ashen%20Core/LICENSE.txt).

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. The Bridge demo uses the original camera path and filtered textures, rendered in Metal at 60 fps. Its README animation is a reduced preview. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

See the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) for the original credits, licence terms and disclaimers.
