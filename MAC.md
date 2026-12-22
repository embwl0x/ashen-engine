# Running Ashen on a Mac

Use a native Apple Silicon terminal in the repository root. A first launch needs internet access, [uv](https://docs.astral.sh/uv/), Apple Command Line Tools or Xcode, and a writable checkout. If you downloaded a ZIP and the executable bit was lost, use `bash run.sh` in place of `./run.sh`.

```sh
./run.sh setup
./run.sh photo
./run.sh full --fps 60
```

The launcher creates `.python/`, `.venv-metal/`, `.build/` and `takes/` locally. It uses CPython 3.14.11 and the ARM64 wheels pinned in [mac-arm64.lock](mac-arm64.lock). The operating system compiles the Metal shaders at runtime. Keep the checkout in place after setup. For another Mac, copy the source archive and run setup there.

## Bridge

| Command | What it renders |
| --- | --- |
| `./run.sh photo` | The full-quality view under the arch |
| `./run.sh gate` | The original opening, arch and arrival |
| `./run.sh crossing` | Two seconds as the camera flies under the arch |
| `./run.sh full` | The eight-second original at 30 fps |
| `./run.sh full --fps 60` | The same route with 480 independently sampled frames |
| `./run.sh still` | A 640 × 360 single-sample draft |
| `./run.sh preview` | A 48-frame draft at 6 fps |

Full-size modes use 1920 × 1080 with eight time and subpixel offsets per frame. At 60 fps the shutter covers the same fraction of a shorter frame interval. Preview and still keep their fixed draft sampling. The launcher prints each new take folder. It never resumes over a previous flight.

- Choose `--format mp4` (default), `--format webm`, `--format both` or `--format png` for videos. All modes retain lossless PNGs.
- MP4 uses AVFoundation and requires hardware H.264 encoding. To retry an interrupted export, run `./run.sh encode takes/NAME` on the complete take. WebM uses the original Pillow writer.
- A finished render includes `receipt.json` and `settings.json`. The receipt identifies the shader, device, input checks, camera samples, scene geometry and timings. A missing receipt means the take is incomplete.
- Use `./run.sh photo --edit Lower.json` for the alternate camera. To direct a shot, copy a take's settings to a new file and pass its path after `--edit`. Adjust `lower_metres` from 0 to 3, the three `sun_xyz` components from −1 to 1 with Z above 0.05, `stone_rgb` multipliers from 0 to 2 and the `slate_blocks` switch. The gate always uses the original settings.
- Run `./run.sh compare OLD NEW` with two Metal take folder names under `takes/` using the same mode and frame rate. Open `takes/Compare.html` to inspect the pair. Use `--output Another.html` for another comparison.

## Direct an original film

Check `./run.sh agent capabilities` for ray tracing, MetalFX spatial scaling and hardware HEVC. The [cinema preset](STUDIO.md#choosing-render-quality) uses these together on supported Macs. Use `./run.sh agent render halo --quality cinema --dry-run` for a plan before encoding.

Run `./run.sh shot examples/observatory.py board` for a six-frame storyboard or `./run.sh shot examples/observatory.py render --size 4k` for a six-second film with a stereo score. The score needs FFmpeg on PATH. Use `./run.sh agent guide` for the data-only interface. See [the shot and MCP guide](STUDIO.md) for shader hooks, camera tracks and hardware H.264 or ProRes export.

## Core and custom scenes

```sh
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh core render courtyard --light east --output takes/courtyard.png
./run.sh core sequence mobile --frames 60 --fps 60 --output takes/mobile
./run.sh gallery shot "First light"
./run.sh gallery scene "First scene"
```

The gallery creates editable `shot.py` and `scene.py` copies in `takes/gallery/` and a local Gallery.html. Keep each take name unique. Add `--film` for a gallery movie. Run `./run.sh script my_scene.py` for a trusted custom script importing `ashen_core`. The standard scene, material, geometry, camera, PNG and sequence APIs come from [Core](Ashen%20Core/API.md). The native renderer supports 1×, 2× and 4× multisampling where supported by the device. The device report uses `backend` and `name`.

The optional ordered pass API preserves frame planning, ordered stages, sample timing, resource cleanup and trace output. A Python pack can write top-down RGB8 to the NumPy display or batch its samples in a native renderer as Bridge does. A third-party pack that issues ModernGL calls needs its own port. The Windows installer, Windows receipts and raw GL context are outside the Mac interface.

## Performance on the M5 Max

Single local runs on macOS 27.0.1, Apple M5 Max. Timings include scene preparation, drawing and lossless PNG output. They exclude first-time installation, Python startup, kit verification and video conversion.

| Renderer | Frames | Draw loop | Total render |
| --- | ---: | ---: | ---: |
| Earlier Mac port with OpenGL and Metal sample averaging | 240 | 63.69 s | 107.25 s |
| Native Metal at 30 fps | 240 | 36.75 s | 41.35 s |
| Native Metal at 60 fps | 480 | 51.64 s | 55.55 s |

The matched 30 fps run completed **2.59× faster**. The draw loop itself was **1.73× faster**. The new path also overlaps up to four PNG writers with drawing, so the total gain includes CPU scheduling and output changes. The earlier renderer checked each sample average against the CPU. The new one averages quantized samples entirely on the GPU. The 60 fps MP4 took another 15.56 seconds to encode. At full quality the 60 fps take rendered about 8.6 frames per second offline. Performance varies by machine, load and shader cache state.

The two 30 fps runs used identical time and subpixel samples and the same generated mesh of 1,752,391 triangles. RGB structural similarity (SSIM) compared with the earlier PNGs ranged from 0.99896 to 0.99979 at frames 0, 80, 126, 143, 174 and 239. The images differ slightly. Both MP4s decoded to eight seconds with evenly spaced presentation timestamps. The M5 Max was the only machine used for this comparison. Other Apple Silicon models and macOS versions remain unverified. Intel Macs are unsupported.

## Code map

- [Core](mac/ashen_core/renderer.py) builds geometry for [Metal scene rendering](mac/metal/Core.mm), including slope-corrected shadows, sky, water reflections and multisample resolve.
- [Bridge](mac/flight.py) builds the original scene and camera constants. [Bridge.mm](mac/metal/Bridge.mm) submits the visibility bake, shadows, scene, effects, grading and final RGB resolve. [Bridge.metal](mac/metal/Bridge.metal) contains the shader code.
- [Video export](mac/metal/Encode.mm) decodes PNGs in bounded groups and feeds VideoToolbox through AVFoundation.
- The two original release directories remain intact. The Bridge launcher verifies their manifests and records access to the seven artwork maps, terrain and native shader file. The original GLSL files are retained for reference.

See [the project overview](README.md) for artwork attribution and links to the original notices and licence terms.
