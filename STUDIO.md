# Ashen shot and agent reference

[Install on Mac](ONBOARDING.md) · [Feature index](FEATURES.md) · [Quality](#choosing-render-quality) · [Python](#python-shots) · [JSON edits](#data-edits-and-agent-tools) · [MCP](#connecting-an-mcp-client) · [Output](#output)

Use the checkout root for all commands. Relative paths start there even when you launch the script from another directory. Choose JSON for editable scenes, Python for custom geometry or sound, and MCP for a local tool connection. These interfaces use Core. [Bridge](MAC.md#bridge) has its own commands and renderer.

## Choosing render quality

Start with [Halo](examples/halo.json), an editable corridor with a mirrored sphere and emissive strips. These commands work from the checkout root. The same quality options work after `./run.sh shot FILE.py` for trusted scripts.

```sh
./run.sh agent capabilities
./run.sh agent board halo --quality quick
./run.sh agent preview halo --quality cinema --size hd --at 1.5
./run.sh agent render halo --quality cinema --dry-run
./run.sh agent render halo --quality cinema
```

| Quality | Lighting | Internal dimensions | Default film |
| --- | --- | --- | --- |
| `standard` (default) | Original raster pipeline and optional planar reflections | Native | H.264 SDR |
| `quick` | Ray reflections and 2 diffuse samples, 1× MSAA | 50% per axis, MetalFX spatial | H.264 SDR |
| `cinema` | Ray reflections and 8 diffuse samples | 75% per axis, MetalFX spatial | HEVC Main 10 HDR |
| `master` | Ray reflections and 24 diffuse samples | Native | HEVC Main 10 HDR |

For example, a 4K cinema movie starts at 2880 × 1620 and uses MetalFX to reach 3840 × 2160. Choose master for native 4K. Still previews and boards are always SDR. Check fine lines, reflections and titles at the intended output size. Use `--codec h264` with cinema for an SDR sharing copy.

### Overrides and planning

| CLI flag | MCP field | Values |
| --- | --- | --- |
| `--quality` | `quality` | `standard`, `quick`, `cinema`, `master` |
| `--lighting` | `lighting` | `raster`, `reflections`, `gi` |
| `--gi-samples` | `gi_samples` | 1 to 64 diffuse rays with `gi` only |
| `--scale` | `scale` | `native`, `quality` (75%), `performance` (50%) |
| `--exposure` | `exposure` | −6 to +6 stops |
| `--samples` | `samples` | 1, 2 or 4 multisamples |
| `--dry-run` | `dry_run` | Set to true for a plan on preview, board or render |

Explicit flags override the preset. **Pass quality on each call.** Scene revisions store the scene independently of render options. A dry run checks the settings and returns the planned dimensions, frame count and format without creating a take. Python still executes top-level code. The actual render compiles shaders and checks the requested encoder.

Check `./run.sh agent capabilities` before choosing a preset. MetalFX spatial scaling requires a compatible GPU and macOS 13 or later. Ray modes require Metal ray tracing in render passes. The hardware HEVC probe checks availability at 1080p. The final profile and size must also be supported. The engine reports an error when a requested mode is unavailable.

### What the renderer computes

The camera pass rasterizes triangles. Reflections trace secondary rays on metal and reflective surfaces. GI adds one diffuse bounce with a depth and color filter. Sun shadows use a shadow map. Thin reflected details can shimmer, and low sample counts can show noise.

Secondary rays see Core materials, emission and the environment gradient. They do not re-run custom shaders. A procedural sky alone has no triangles to trace. `shadow=False` in Python excludes an object from the sun shadow map. In JSON use `casts_shadow`.

## Python shots

For an original shot, save this as `takes/light.py` after setup.

```python
DURATION = 4
ASPECT = "wide"

def build(s, t):
    s.camera((2-4*s.u, -8+2*s.u, 1.8), (0, 0, 1.4), 36)
    s.light((-.6, .7, .3), power=3, clouds=.48, stars=.4)
    s.water()
    s.add("sphere", "#267798", (0,0,1.4), .82, name="planet", tag=1)
    s.add("ring", "#ffc275", (0,0,1.4), 1.23, (67,15,40*t), metallic=.9)

SURFACE = """
if (tag == 1.) rgb += float3(.12,.6,1.) * pow(1.-saturate(dot(n,v)),3.);
"""
```

```sh
./run.sh shot takes/light.py board
./run.sh shot takes/light.py --at 2
./run.sh shot takes/light.py render --size 4k --fps 60
```

Review Python before running it, including during a dry run. A trusted script can also come from stdin with `./run.sh shot - board`. Python has the same access as the launching user. The source copy in each take captures the top-level script. External files and imports stay where they were. Python revision hashes identify the source and cannot be passed as JSON scene IDs.

| Call or field | Meaning |
| --- | --- |
| `DURATION`, `ASPECT` | Defaults are 4 seconds and wide. Portrait and square are available as `"portrait"` and `"square"`. |
| `build(s,t)` | Build one frame at time t in seconds. Use `s.u` for progress, `s.scene` for Core access and `s.view` for the current camera. |
| `s.camera(eye,target,fov)`, `s.orbit(radius,azimuth,elevation,target,fov)` | Metres, Z up, angles in degrees, vertical FOV. The default camera looks at the origin. |
| `s.light(direction,power,color,ambient,fog,horizon,zenith,clouds,stars)` | Direction points toward the sun. Linear sun color, sky RGB, clouds and stars from 0 to 1. Use keyword arguments to change individual settings. |
| `s.add(shape,color,pos,scale,rot)` | Supply a Core Mesh or a shape name. Color is hex. Scale is scalar or XYZ. Rotate about X then Y then Z. Returns the Core instance. |
| `s.mesh(vertices,faces,color,...)` | Indexed triangles with zero-based indices. Use [Core](Ashen%20Core/API.md) for custom smooth normals, revolved profiles, prisms and other reusable meshes. |
| `s.water(z=0,size=120)` | Add a reflective horizontal surface. Use one height per shot. |
| `score(t)` | Optional NumPy function receiving a vector of absolute sample times at 48 kHz in blocks of up to one second. Return mono or N×2 stereo in −1 to 1. FFmpeg on PATH adds AAC while copying the native video stream. |

Shapes include `sphere` and `ring` of radius 1, a unit `box` and `cylinder` rising from zero, a two-metre `terrain` or `city` tile, and ballistic `sparks`. Set `tube` on rings, `count` on cities or sparks, and `seed` on procedural shapes. Material options include `metallic`, `roughness`, `grain`, `reflection`, `emission` and `shadow`. Give subjects a `name` for inspection and a numeric `tag` to distinguish surfaces in Metal.

### Custom Metal

All four module-level strings are optional. They compile once per renderer. Keep scene-specific code in the shot file. See [First Light](examples/observatory.py) for a moving camera, custom geometry, four shader hooks and music.

| String | Available inputs and output |
| --- | --- |
| `COMMON` | Shared Metal Shading Language helpers. `coreGrain(float3)` and `studioHash(float3)` are available. |
| `SKY` | Write `sky` using the world-space `ray` and time `t`. |
| `SURFACE` | Write `rgb` after lighting and reflections. Use world position `p`, normal `n`, direction to camera `v`, `light`, `tag` and `t`. It runs in the raster mirror pass. Traced secondary hits use Core materials. |
| `POST` | Write `color` in the final Metal pass with top-left `uv`, pixel `xy`, `t` and read-only `image`. Clamp neighboring coordinates. Enhanced modes supply linear light in `image` and display-encoded values in `color`. HDR values may exceed one before PQ conversion. |

## Data edits and agent tools

Use `start` for a [gold sphere above water](examples/start.json), `halo` for the [mirrored corridor](examples/halo.json), or a JSON file for a new scene. The CLI also accepts `-` for JSON on stdin. Run `./run.sh agent guide` for a compact example.

### Edit without losing a take

This example changes the sphere to blue and adds a camera move. Save the revision returned by the first command. Use that ID as `SCENE` on the next call.

```sh
./run.sh agent preview start --at 2 --patch '{"materials":{"gold":{"color":"#008ACC"}},"tracks":{"camera.eye":[[0,[1,-8,3]],[4,[-2,-5,1]]]}}'
```

```sh
./run.sh agent board SCENE
./run.sh agent render SCENE --size full --fps 60 --codec h264
```

The 20-character ID names a local revision under `takes/scenes/`. Pass a new `--patch` or `--patch @changes.json` to update it. Patches merge objects, replace whole arrays and remove keys with JSON null. Earlier revisions remain available. To move a scene to another Mac, copy the take’s `scene.json` and any required assets.

Use `./run.sh agent frame start --subject orb --fill .75` for a static camera fitted to the subject. This replaces camera animation in the new revision only. For animated framing, edit the camera track instead.

### Scene format

- Use the string `"1"` for `version`. Include `duration` in seconds, a camera with `eye` and `target`, named materials and named objects. Coordinates use metres with Z up. Angles are degrees. A material needs a hex color. Each object names a shape and a material.
- Use `wide`, `portrait` or `square` for `aspect`. Use XYZ arrays for position, rotation and scale. Set a seed on procedural shapes to repeat a result.
- Tracks use dotted property names such as `objects.orb.position` and ordered pairs of seconds and values. Set `"ease":"smooth"` for easing. Linear interpolation is the default. Values hold outside the key range. A track overrides the static field.
- For exact field names and ranges, request `schema`. Run `validate` for timeline and material checks. The data interface allows 1 MiB, 128 named objects, 750,000 triangles and up to 60 seconds per film.
- Framing boxes are normalized left, top, right and bottom edges. Coordinates outside 0 to 1 indicate cropping. An object crossing the camera plane may lack a box. Inspect the preview for occlusion and composition.

## Connecting an MCP client

Run [setup](ONBOARDING.md) on the rendering Mac. In the checkout, `pwd -P` gives the absolute directory. Append `/run.sh` and use that path in your client's local stdio configuration. The executable and the client must have access to the same checkout. Use the client's own configuration format if it differs from this example.

```json
{
  "mcpServers": {
    "ashen": {
      "command": "/absolute/path/to/ashen-engine/run.sh",
      "args": ["agent", "serve"]
    }
  }
}
```

The client starts the process. There is no network listener or background service to start separately. The server speaks [MCP over stdio](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports) and handles one call at a time. Configure a timeout long enough for the film or use the CLI for long exports.

### First tool calls

| Call | Arguments | Check |
| --- | --- | --- |
| `ashen_capabilities` | `{}` | Read `device` and `suggested_render`. |
| `ashen_preview` | `{"scene":"halo","at":1.5,"quality":"cinema"}` | Look at the returned JPEG. Keep the revision. |
| `ashen_render` | `{"scene":"halo","quality":"cinema","dry_run":true}` | On a compatible Mac, expect 180 frames of 1080p60 HEVC HDR. |
| `ashen_render` | `{"scene":"halo","quality":"cinema"}` | Use `file` and `receipt` to inspect the finished movie. |

The example assumes Cinema support. If the device suggests overrides, apply the lighting and scale to the preview and render, and the codec only to the render. For a patched scene, substitute its revision for `halo`. MCP accepts a scene object, built-in name or revision. File paths, Python scripts, custom Metal and soundtrack code stay on the CLI. Tool results contain JSON in `content[0].text`. Previews and boards also return a JPEG. Check `isError` before reading the result. Use `path` and `message` to fix a bad argument.

### All 11 tools

The CLI column follows `./run.sh agent`. Replace `SCENE` with a built-in name, revision or local JSON path.

| MCP tool | CLI | Result |
| --- | --- | --- |
| `ashen_capabilities` | `capabilities` | GPU, modes and suggested settings |
| `ashen_guide` | `guide` | Compact example and editing hints |
| `ashen_schema` | `schema` | Scene schema and animatable fields |
| `ashen_read` | `read SCENE` | Scene document |
| `ashen_validate` | `validate SCENE` | Semantic checks, triangle count and duration |
| `ashen_edit` | `edit SCENE --patch @changes.json` | Saved revision and JSON path |
| `ashen_inspect` | `inspect SCENE --at 1` | Projected bounds without drawing |
| `ashen_frame` | `frame SCENE --subject orb` | New static camera revision for a scene containing `orb` |
| `ashen_preview` | `preview SCENE --at 1` | One PNG and framing summary |
| `ashen_board` | `board SCENE` | Six moments in reading order |
| `ashen_render` | `render SCENE` | Silent movie from scene data |

## Output

| Option | Values |
| --- | --- |
| `--size` / `size` | `draft` 640 × 360, `hd` 1280 × 720, `full` 1920 × 1080, `4k` 3840 × 2160 |
| `--fps` / `fps` | 24, 30 or 60 |
| `--codec` / `codec` | `h264` SDR MP4, `prores` SDR ProRes 422 MOV, `hdr` HEVC Main 10 MP4 |

Portrait swaps dimensions. Square uses the shorter side. Stills default to draft. Boards use six draft frames. Films default to 1080p60. Frame count rounds to the nearest whole frame, starting at time zero. The quick preset uses one sample. Other presets default to one for draft and four for larger sizes.

All three codecs require hardware encoding. SDR movies use RGB8 input. HDR keeps RGBA16Float scene light through scaling, applies a highlight roll-off toward 1,000 nits with a 203-nit reference white, converts to Rec.2020 PQ and writes video-range 10-bit 4:2:0. Playback depends on the display and player.

### Verify a take

1. Check the exit status or tool result. Open the returned `file` on the rendering Mac. A CLI scene error returns a nonzero exit and a JSON error. Launcher and build failures may appear on stderr.
2. Read the `receipt`. Check `device.name`, `device.backend`, `plan`, `frames`, `fps`, `seconds` and `codec` for a movie. Compare `device.internal_size` with `device.output_size`. For ray modes, `device.ray_pass_frames` counts frames with a geometry pass and `device.acceleration_builds` counts scene builds.
3. Check the file itself when possible. If FFprobe is available, replace the path below with the returned movie. Inspect the first, middle and last moments. Report whether the film has audio.

```sh
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,channels,color_transfer,color_primaries "takes/NAME/film.mp4"
```

A take contains its JSON scene or top-level Python source. Keep any external files the script uses. To rescore a completed shot without drawing the frames again, run `./run.sh shot FILE.py score --film takes/NAME/film.mp4` with the original receipt alongside the movie. A failed soundtrack leaves the silent film available.

See [troubleshooting](MAC.md#troubleshooting) for setup and export problems.
