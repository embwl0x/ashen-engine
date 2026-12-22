# Making films with Ashen on Mac

An agent with shell access can take a short brief, write one file, inspect six moments and deliver a movie. The agent supplies the creative direction and code. Ashen renders the scene. No model, API key, web server or browser is required by the engine.

Run `./run.sh setup` once from the checkout root on Apple Silicon. See [Mac setup](MAC.md) for prerequisites. Use a trusted local checkout. Each preview, board and film gets its own folder under `takes/`, including source and a receipt. The launcher resolves relative paths from the checkout root.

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

- Call `ashen_capabilities` with `{}` for the local GPU, supported features and a suggested rendering configuration. Follow it with `ashen_board` and `ashen_render`. Use `{"scene":"halo","quality":"cinema","dry_run":true}` on the latter to see the plan. Omit `dry_run` to make the movie. This checks settings and scene structure. Shader compilation and codec acceptance happen at render time. Trusted Python still runs top-level code during planning.
- Each request selects its own quality. Scene revisions store the scene independently. Reuse the revision and pass `quality` again. The receipt includes `plan` and `device`. Compare `device.internal_size` with `device.output_size` and check `ray_pass_frames`, `acceleration_builds`, `scaler` and `pixel_format`. A ray pass count records frames containing geometry.
- To override a preset, use `--lighting raster|reflections|gi`, `--gi-samples 1…64` for GI, `--scale native|quality|performance` for full, 75% or 50% per axis, and `--exposure -6…6` in stops. MCP uses `gi_samples` and `dry_run`. Unsupported options return a specific error. No automatic downgrade is applied.
- The camera pass rasterizes geometry. In reflection mode Metal traces secondary rays against the triangle scene on reflective and metallic surfaces. GI adds one cosine-weighted diffuse bounce with a depth and color filter. Sun shadows use the shadow map. The acceleration structure is reused for unchanged vertex streams. Thin reflected details can shimmer, and low sample counts can show noise.
- Reflected and indirect lighting use Core materials, emission and the environment gradient. They do not recursively execute custom shaders or reproduce sky-only procedural imagery. `shadow=False` excludes a mesh from the sun shadow map only. In the enhanced pipeline the raw `image` texture in `POST` is floating-point linear light. The `color` variable is display-encoded and can exceed one before PQ conversion.
- These settings apply to Core shots, including the JSON and MCP tools. Bridge has its own Metal pipeline. MetalFX spatial scaling requires a compatible GPU and macOS 13 or later. Ray modes require Metal ray tracing in render passes.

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

A trusted script can also come from stdin with `./run.sh shot - board`. Python has the same access as the launching user. The source copy in each take captures the top-level script. External files and imports stay where they were. Python revision hashes identify the source and cannot be passed as JSON scene IDs.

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
| `SURFACE` | Write `rgb` after lighting and reflections. Use world position `p`, normal `n`, direction to camera `v`, `light`, `tag` and `t`. This also runs in reflections. |
| `POST` | Write `color` in the final Metal pass with top-left `uv`, pixel `xy`, `t` and read-only `image`. Clamp coordinates for neighboring pixels. |

## Data edits and agent tools

```sh
./run.sh agent preview start --patch '{"objects":{"orb":{"position":[0,0,1.55]}}}'
./run.sh agent board start --patch '{"tracks":{"camera.eye":[[0,[1,-8,3]],[4,[-2,-5,1]]]}}'
./run.sh agent frame start --subject orb --fill .75
```

Use a returned 20-character revision in place of `start` to continue a take. CLI inputs can also be a JSON path or stdin via `-`. Patches combine objects recursively, replace arrays and delete keys with JSON null. Use `--patch @changes.json` for larger edits. Revisions live in `takes/scenes/`. The same content reuses a revision. Patches leave the original intact. `frame` creates a static view at the chosen time, replacing camera animation in the new revision only.

Start from [a minimal scene](examples/start.json) or construct one from `./run.sh agent schema`. Tracks use dotted property names and ordered pairs of seconds and values. Choose `"ease":"smooth"` or the linear default. Keys hold their end values outside their range. A track overrides its field. Edit the track to change a moving object. The data path allows 1 MiB documents, 128 named objects, 750,000 triangles and up to 60 seconds per film.

| Command after `./run.sh agent` | Result |
| --- | --- |
| `guide`, `schema` | Compact example or the structural JSON Schema with animatable fields |
| `read SCENE`, `edit SCENE` | Get the document or save a revised copy |
| `validate SCENE`, `inspect SCENE --at 1` | Check inputs and report complexity or projected object bounds |
| `frame SCENE --subject ID` | Fit the camera to the subject's bounding sphere |
| `preview SCENE`, `board SCENE` | One still or six samples in reading order |
| `render SCENE` | A silent movie from the same data |

Boxes use normalized left, top, right and bottom edges. Coordinates outside 0 to 1 indicate cropping. Objects crossing the camera plane may have no box. These are projection estimates. Check the preview for occlusion, light and composition. Errors return a path and message. Use `validate` for semantic rules such as timeline order and material references.

### Connecting an MCP client

Launch the executable with arguments `agent` and `serve` after setup. Example client configuration follows. Replace the path with the absolute path in your local checkout.

```json
{"mcpServers":{"ashen":{"command":"/absolute/path/to/ashen-engine/run.sh","args":["agent","serve"]}}}
```

This is a local, serial [MCP stdio server](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports) with eleven [tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) named after the data commands. Call `ashen_guide` with `{}` or `ashen_preview` with `{"scene":"start"}`. Previews include an inline JPEG. MCP accepts a scene object, `start`, `halo` or a revision ID. There is no client-supplied file path, script loader, remote listener or publishing tool. The client controls approvals and timeouts. A render occupies that server until it finishes. Use the CLI for long films.

## Output

Both interfaces support `--size draft|hd|full|4k` for 640×360, 1280×720, 1920×1080 and 3840×2160 in wide mode. Portrait swaps dimensions and square uses the shorter side. Still previews default to draft. Boards always use six draft frames. Stills and movies accept `--samples 1|2|4`. Draft defaults to one sample and larger sizes to four.

Movies default to 1080p60. Choose `--fps 24|30|60` and `--codec h264|prores|hdr`. H.264 MP4 and ProRes 422 MOV use RGB8 input. HDR keeps RGBA16Float scene light through scaling, applies a highlight roll-off toward 1,000 nits with a 203-nit reference white, converts to Rec.2020 PQ, and writes 10-bit video-range 4:2:0 into HEVC Main 10 MP4. All three require hardware encoding. HDR playback depends on the display and player. Frame count rounds to the nearest whole frame, starting at time zero.

To rescore a previous film without rendering again, use `./run.sh shot FILE.py score --film takes/NAME/film.mp4`. Keep its receipt alongside the original movie. Silent video is retained if FFmpeg fails.

## Further development

The current release of this interface focuses on directing shots. A native timeline and viewport could edit the same camera tracks and scene IDs. Asset import and animation would need persistent mesh references, skinning and material conversion. Multi-bounce path tracing and temporal reconstruction remain future work. The terrain, city and spark generators are procedural geometry, with no general rigid-body, destruction or fluid solver. External agent apps have to connect explicitly.
