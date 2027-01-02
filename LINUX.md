# Running Ashen on Linux

Ashen draws through OpenGL and EGL without a display. With no usable GPU driver, Mesa llvmpipe can draw on the CPU. Check the device before committing to a long film. [Optional CUDA](gpu/README.md) covers a smaller set of shots.

## Set up

Use x86_64 or ARM64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/) and internet at setup. Install what’s missing.

| Need | Debian or Ubuntu | Fedora |
| --- | --- | --- |
| GL, EGL and Mesa | `sudo apt install libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri` | `sudo dnf install libglvnd-glx mesa-libEGL mesa-dri-drivers` |
| ARM64 builds of ModernGL and glcontext | `sudo apt install build-essential libgl-dev libx11-dev` | `sudo dnf install gcc-c++ libglvnd-devel libX11-devel` |
| C++17 for dressed people, cloth, sculpture or turning pictures into places | `sudo apt install g++` | `sudo dnf install gcc-c++` |
| Spoken dialogue | `sudo apt install espeak-ng` | `sudo dnf install espeak-ng` |

Already have the engine? Work in its folder and skip the download. For the original Bridge flight clone the [full repository](https://github.com/embwl0x/ashen-engine). Otherwise extract the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) in a fresh folder.

```sh
folder="$(mktemp -d ./Ashen.XXXXXXXX)" &&
curl -fL https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz -o "$folder/engine.tar.gz" &&
tar xzf "$folder/engine.tar.gz" -C "$folder" &&
cd "$folder/ashen-engine"
```

From the folder containing `run.sh`, run

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start --size draft
```

The [launcher](linux/run.sh) installs CPython 3.14.11 and [locked packages](linux.lock) including FFmpeg in `.venv-linux/`. Repeat setup after an interruption. Setup and `./run.sh doctor` report the device and check shadows. Open the preview at `file`, read `receipt` and [make the film](AGENTS.md#first-picture). Keep `takes/` with this folder. [Updates](ONBOARDING.md#stay-up-to-date)

### Cloth and strands

Check `cloth.status` and `sculpting.status` in capabilities. Each solver builds in `.build/` on first use with g++ or clang++. Expect `build_on_use` or `cached`. For `compiler_required` install the compiler above. For `source_unavailable` check the files in [NATIVE](mac/studio/cloth.py). After reviewing [Standard](examples/standard.py), try `./run.sh shot examples/standard.py preview --size 320x180 --at 2.2`.

### Pictures, sculptures and voices

- Check `places`, then try `./run.sh agent bring citadel`. For your own [place](PICTURES.md#a-whole-picture-as-a-place), run `./run.sh agent bring PICTURE --kind place`. Outline foreground objects by hand. Linux lacks Apple's Vision. Filling hidden areas needs a compiler even if `places` is true.
- To turn one drawing or photo of a figure on a plain backdrop into a [figure that walks](PICTURES.md#one-command-repeated), try `./run.sh agent bring fox`, then `./run.sh agent bring PICTURE`. It needs the compiler above and no other download. The joints and the shape are worked out on the CPU. The sheet takes a minute or two and about 2 GB of memory. On the CPU a film can take hours, so begin with `--size draft --quality standard --fps 24`.
- For a figure from [several sides](PICTURES.md#several-pictures-on-linux), put pictures named by side in a folder, one or as many as you have, and try `./run.sh agent bring FOLDER --kind person`. It uses the same compiler, and no model is downloaded. On an RTX 5060 under WSL2 four pictures of 1080 x 1350 took 2 to 4 minutes and up to 4.5 GB of memory to the finished sheet, and eight took 5 minutes and 4.4 GB. A film of 6 seconds at 1080 x 1080 and 30 fps took 47 seconds, with 4.1 GB of the card in use, 1 GB of it by other programs. On the CPU all of it takes much longer.
- To [sculpt](SCULPTING.md) here try `./run.sh agent sculpt NAME --start traveler`. Open `look`, read `do` and review `next`. To [export](MODELS.md#open-it-somewhere-else) try `./run.sh agent export NAME --format glb`. Read `left_behind`.
- For a [spoken line](PERFORMANCE.md), check `sound.dialogue` and `espeak-ng --voices`. Run `./run.sh agent render dialogue --mix @examples/dialogue.mix.json`. Set the voice in the mix and match mouth keys in the scene.

### Environment variables

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264, and libx265 for HEVC and small copies) |
| `ASHEN_THREE_POSES=1` | Pose a shutter of 16 or more subframes at nine times and let the card fill in the rest (OpenGL 4.3). Off by default, and not for previews or drafts. A frame where that would show a dot is posed in full. A flash or blink shorter than an eighth of the shutter can fall between the nine poses and be lost |
| `ASHEN_THREE_POSES_MIB=2048` | The most card memory the nine poses may take. A frame that would need more, or more than the card says is free, is posed in full |
| `ASHEN_PEACH_FUZZ=0.1` | With [`--lifelike`](#quality) the fine down of a face catches the light, up to 0.2 |
| `ASHEN_SOFT_FILTER=0.5` | With `--lifelike` edges and thin strands come out softer, from 0.35 to 1 pixel |
| `ASHEN_HAIR_COVERAGE=0.65` | With `--lifelike` and High quality, the loose hair and fur of sculptures come out with less grain, from 0.01 to 1. Brows, lashes and beards stay as they are |
| `ASHEN_MOUTH_LIGHT=1` | With `--lifelike`, light gets into the mouths of sculptures as far as their posed lips let it: the hard shadow across the upper teeth goes, a high sun stays out under the upper lip, a sun beside or behind the head stays out at the corners, and a mouth in shade stays dark. Sunlight that gets in comes back a little onto the teeth, into the shadow under the lip too. The edges of the lips are read from the posed skin of the figure, so a mouth with no lips around it is lit as without. Lamps light it as without. Not drawn with `--lighting paths` |
| `ASHEN_SKIN_LIGHT=1` | With `--lifelike` and High quality, light spreads under the skin of sculptures, as far in millimeters as on a Mac with rays. From 0.25 to 4 scales that distance. With `--lighting paths` the paths scatter that light themselves and this setting changes nothing on the skin |
| `ASHEN_CARD_HAIR=1` | Bend and lay out the hair of sculptures on the card with compute shaders (OpenGL 4.3). Off by default. With this and the next setting the pictures differ only by rounding |
| `ASHEN_CARD_FACES=1` | The same for large parts of sculptures with faces, such as thick hair or clothes |
| `ASHEN_CARD_SKIN=1` | With `ASHEN_CARD_FACES=1` large skin goes to the card as well. The lips are measured there, and the skin around the eyes comes back, for the lids are found on the processor. Eyes stay on the processor |
| `ASHEN_CARD_SHAPES=1` | The card also mixes the shapes, such as a smile, of the parts it takes |
| `ASHEN_CARD_FROM=2000000` | Points from which a part with faces goes to the card. A small one costs little on the processor |
| `ASHEN_CARD_KEEP=2048` | MiB of parts at rest that stay on the card |

`ASHEN_CARD_HAIR=1` and `ASHEN_CARD_FACES=1` bend the hair and the large parts of sculptures on the card (OpenGL 4.3). They and the other `ASHEN_CARD_` settings count only with `--lifelike`. Without it nothing changes.

### Draw on another device

When a card is too full or fails, close other programs that use it, or draw somewhere else:

1. `./run.sh doctor` names the device in use.
2. With several GPUs try `ASHEN_EGL_DEVICE=1 ./run.sh doctor`, then 2 and so on, until it names the one you want.
3. To draw on the CPU run `LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe ./run.sh doctor`. It should name llvmpipe. If it still names an NVIDIA card, add `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`.
4. Put the same settings before your own command, such as `ASHEN_EGL_DEVICE=1 ./run.sh agent bring PICTURE`. The CPU gives the same scene and is much slower.

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Shots, agent scenes and Core

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k --fps 60
./run.sh agent preview start
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh gallery scene "Take 2" --film
```

For Python, review the script and imports before running. For JSON use [the launcher or MCP](STUDIO.md#one-json-request). Studio writes a new take with `scene.json` or `shot.py`, `receipt.json` and the requested output. FFmpeg encodes H.264 MP4, HEVC MP4 (`--codec hevc`) or ProRes MOV (`--codec prores`). For [audio](SOUND.md) deliver the returned `file`. Use `./run.sh agent score MOVIE` to rescore.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_MATERIAL`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

### Plants and cover

Try `./run.sh agent board growth`. OpenGL uses the same [plants and cover](STUDIO.md#plants-and-cover) as Metal. Both cut the leaf outlines in the picture and its shadows and move them with the wind. Keep groves small here as OpenGL expands the triangles of each copy.

[Land](STUDIO.md#land) can carry woods and streets. Try `./run.sh agent preview examples/inlet.json --size draft`. OpenGL also draws [fire, waves and weather](STUDIO.md#fire-water-and-weather).

### City, flight and pieces

[Daylight](STUDIO.md#daylight) uses the same sky rows, bodies and layers on OpenGL. The first body casts shadows. OpenGL estimates light in shade from the open sky.

Start with [Metropolis](examples/metropolis.json) at street level. For a town, adapt [Harbour](examples/harbour.py). Names are starting settings. Try `./run.sh agent describe town harbour` and change the row. Set `snow` for tracks or `wet` for reflections. In Python use `s.city(seed=4, wet=True)`. OpenGL draws the reflected view at half width and height. For the NVIDIA Warp backend use the small tower tile with `count` or `scale`.

```sh
./run.sh agent preview metropolis --size draft --at .8
./run.sh agent board flight --fps 24
./run.sh agent render beacon --size draft --fps 24 --impacts
./run.sh agent describe s.city,s.fly,object.build,object.break
```

[Flight](examples/flight.json) banks around a moving pillar. [Beacon](examples/beacon.json) assembles and breaks on cue. OpenGL poses each shutter sample separately, so [one name can replace another](examples/sunburst.py) during a frame. Before packing a moving swarm without shadows it drops copies outside both the picture and its reflection. Frozen geometry and shots with a `MOVE` hook keep every copy.

## Import a model

Use [the model workflow](MODELS.md) with a local GLB, glTF, FBX, OBJ, STL, PLY or USD file. Keep its textures beside it. For a single GLB model leave out `--kind`.

```sh
./run.sh agent bring robot.glb
```

Check `models` in capabilities. Open `look`, resolve `missing` textures with `change` and check `notes`. When ready, use the revision in `scene` for a preview with `--quality film`. Use the returned model name in JSON or `s.model`. To correct a model's scale, run `./run.sh agent bring robot --height 1.8` with its name and height in metres. Use the local CLI to read files and change import settings. Use saved model names in scenes over MCP or `agent call`.

OpenGL draws base colour, roughness, metallic, occlusion, normal and glow maps. glTF maps can have separate UV sets (0–7), transforms, wrapping and filters. [Mesh instances](MODELS.md) share geometry and follow animated nodes. Check `notes` for unsupported attributes. Skinning and shape changes run on the CPU before upload. Large animated meshes can be expensive, especially with many subframes. Each pose counts against the [geometry budget](#what-differs-from-the-mac).

For a whole scene follow `world` if offered or run `./run.sh agent bring FILE --kind scene`. [Connect](CONNECT.md) also takes scenes out and keeps edits in step. On Linux, bricks, bark and windows drawn by the shader leave in plain colours.

## Films and titles

Review the Python shots in [Lightkeeper](examples/lightkeeper/film.json) first. Run `./run.sh agent film lightkeeper`. Follow `next` while drawing. Open `look` and check `found` if present. Review any existing movie with `./run.sh agent watch MOVIE`.

[Films](FILMS.md) use the same shot list, sheet and `--stop` as on the Mac. At full size Film starts at 24 subframes per frame. This can be slow without a GPU. Put `"look": {"subframes": 8}` in `film.json` for fewer samples. Review the draft, then use `./run.sh agent film lightkeeper --final` for the finished example.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). Pillow provides a limited fallback for flat titles. For Arabic and Hebrew titles, the engine orders each line before adding letter spacing. Arabic letters in the same word and font stay joined. For mixed directions or joining scripts install FriBidi with `sudo apt install libfribidi0` on Debian or Ubuntu.

### Solid letters

Use the JSON shape `text` or Python's `s.text` for letters that stand in the scene, catch light and cast shadows. Use `s.title` for a flat caption.

```sh
./run.sh agent preview examples/solid-letters.json --quality high --size 480x270
./run.sh shot examples/titles.py preview --quality film --size 480x270 --at 4
```

Edit `objects.type.text` in [Solid letters](examples/solid-letters.json). Capitals stand on the baseline facing −Y. The depth, bevel and spacing are fractions of capital height. [Titles](examples/titles.py) uses `letters=True` to animate each shaped cluster around its own center.

The launcher installs pinned HarfBuzz Python bindings and Shapely. Solid letters use outline fonts from the same folders as titles. A shop sign in a script that no font here has, such as 茶 without a Japanese font, stays a lit board, and a line on stderr says which letter is missing. `sudo apt install fonts-noto-cjk` brings Chinese, Japanese and Korean. Fonts and line widths can differ from the Mac. Each line takes its direction from the first strong character. Numbers keep their reading order and the objects returned by `s.text(..., letters=True)` stay in source order. Without FriBidi, use separate objects for different directions. Set `bevel` to zero to reduce triangle count or keep thin strokes sharp.

### Depth, things and lines beside a film

```sh
./run.sh agent render examples/crowd.json --passes depth,things,lines
```

In JSON this is `"passes": ["depth", "things", "lines"]`. Beside `NAME.mp4` the render writes `NAME.passes/`, one PNG for each frame of the movie, the same size and numbered from 0. The movie does not change.

- `depth/`: 16-bit grey, the distance from the camera plane on a logarithmic scale. `distance = near × (far / near) ^ ((65535 − value) / 65534)`, so 65535 is near, 1 is far and 0 is nothing. The ends are 0.1 m and 10 km unless `--depth-range NEAR FAR` or `"depth_range": [near, far]` gives others.
- `things/`: one flat colour for each thing, black for nothing, with hard edges. Names are those `agent point` gives, except that a person or a sculpture is one thing with its hair and clothes, each of a crowd has its own colour (`crowd.12`) and copies of an object share one.
- `lines/`: 8-bit grey, white on black: where a thing ends before another or nothing, where it steps in depth by more than 1% of its distance beyond its slope, and where neighbouring pixels of a thing face more than 40 degrees apart. Lines lie on the nearer side and none between hair and what it belongs to. `passes.json` records both numbers as `depth_step_percent` and `crease_degrees`.
- `passes.json`: the size, rate and number of frames, `near`, `far` and the formula, the colour of each name, and for each frame its second, view, `eye`, `target`, up-down `fov` and `roll`.

All are taken at the middle of the shutter through a pinhole, so they have no motion blur or lens blur. A colour comes from the name alone. If two names in a film land on one colour, the later one moves to a free one and `moved` says so. Clear glass is looked through and its names are listed in `clear`. Smoke, fog, glow and light are nothing. Water is solid. Strands of hair are drawn at least 1.5 pixels wide.

A dry run says how much room the files can take before PNG packs them. The passes are drawn by the render and its helpers in a context of their own, so each frame is posed and drawn once more. Only film renders write them, not films from a shot list, previews or boards, and only the OpenGL renderer on Linux does so for now. A shot with its own `core.glsl` needs the `ASHEN_PASSES` lines of this one. Holes that a `MATERIAL` hook cuts show in the passes. What a `SURFACE` hook hides after lighting does not.

## Quality

Shots and agent scenes take `--quality standard`, `film` or `high`. Film is the default. `photo` needs a Mac with ray tracing. On Linux use `--quality high` when adapting a photo shot. `--lighting paths` adds [ray tracing](#ray-tracing) on cards that have it.

These historical CPU measurements predate lamp shadows and scene reflections.

| Quality | What it adds | 1080p `halo` frame, 4 cores, no GPU |
| --- | --- | ---: |
| `standard` | One raster pass | 1.7 s |
| `film` | Four subframes for antialiasing and 180° shutter motion, bloom, local detail and exposure in linear light. | 5.7 s |
| `high` | Film plus screen-space lighting with ambient occlusion in corners and under objects, reflections of what is on screen, and light collected from the sky and nearby surfaces | 10.6 s |

```sh
./run.sh agent preview halo --quality high
./run.sh shot examples/observatory.py render --size full --quality high
./run.sh agent preview person --quality film --aperture 40 --focus 3
```

For a named subject such as `"focus": "hero"` or `"focus": "auto"`, leave out `--aperture` to let the scene adjust the lens as the subject moves. A Python shot can pass a point or a placed object to `s.camera(..., focus=...)` too. Lens blur needs at least two subframes. With few of them a blurred window or railing can show upright stripes. `s.camera(..., lens_even=True)`, or `"lens_even": true` in a JSON camera, spreads the lens points more evenly. Use `--aperture 0` for a pinhole, a positive diameter to fix the opening, or add `--focus` in metres to fix the distance too. For a changing lens the receipt's device values describe the last sample.

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the screen-space passes directly. On a Mac the same names trace rays. Here they can only use what is on screen. A reflection of something off-screen or hidden behind another object falls back to the sky, and a bounce only comes from visible surfaces. Rough surfaces spread what they show as on the Mac, reading a blurred copy of the image to keep the noise low. Paint mirrors nothing until its material has some `reflection`. A `SURFACE` hook works on the finished color, after lighting. A color it sets outright stays exact, and a tint or glow is applied over the occlusion and reflections. Glass in Film and High bends the picture behind it using the measured depth of the mesh, so use closed shapes with outward normals. The material’s `thickness` controls absorption independently of that depth.

`--lifelike` takes more care over [sculpted people](SCULPTING.md) in any quality. Without it every picture stays as it was.

- **Skin:** sunlight spreads below the surface before it leaves, red the furthest, so shadow edges turn warm and thin places such as ears glow when the sun is behind them. Up close pores and oil break up the shine. The depth of the skin comes from the sun's shadow maps. Lamps and an area light keep the usual skin.
- **Hair:** a lock takes light away and gives it its color the deeper it lies, and shades itself and the skin under it from the light all around.
- **Eyes:** they mirror what stands in front of the face, also behind the camera. The lids shade them, and tears stand along the lower one. One picture per frame is drawn for this, from the face nearest to the camera.
- **Light from all around:** on people it takes the colors of the horizon and the zenith and keeps its strength.

Give it a scene with a [sculpture of a person](SCULPTING.md#use-it-in-a-scene). A `person` is a model and stays as it is.

```sh
./run.sh agent preview portrait.json --quality high --lifelike
```

A Mac traces light through skin and into eyes instead, and has no such option.

Metal, eyes, skin and polished leather look flat under an even sky, because there is nothing in it to mirror. `light.panels` puts soft boxes and black flags around the scene that only shiny things see:

```json
"light": {"panels": [
  {"toward": [0, -1, 0], "size": [360, 180], "color": "#8a8a8e", "power": 0.6},
  {"toward": [-0.1, -1, 0.2], "size": [18, 13], "power": 60},
  {"toward": [-1, -0.3, 0], "size": [14, 80], "color": "#f4f8ff", "power": 4},
  {"toward": [0, 0, -1], "size": [180, 180], "color": "#202022"}
]}
```

Use up to 16 panels. `turn` rotates one in degrees. `toward` is the direction from the scene to the middle of the panel and `size` its width and height in degrees. `[360, 180]` goes all the way round and `[180, 180]` covers one half, such as the ground. A later panel covers those before it. Panels light nothing and never show in the picture, so keep the lamps and put a panel where each soft box would stand. A small bright one makes the spark in an eye and a large dim one a soft sheen on steel. With panels, metal also mirrors them from below instead of taking the bottom of the picture for the ground. They count as far away and do not move with the camera. Without panels every picture stays as it was. A Mac ignores them.

With raster lighting, `--samples` requests 1, 2 or 4 spatial samples per pixel. The default is 1 for draft or at least 12 subframes, otherwise 4. The driver can round up, for example from 2 to 4 on Mesa llvmpipe. Check `device.samples` in the receipt for the actual count. High and Reflections use one depth and normal per pixel. Increase `--subframes` to smooth edges in those modes.

## Ray tracing

Off unless asked for. `--lighting paths` adds Vulkan ray queries to the screen pipeline. OpenGL draws the picture as for `gi`, with patterns, hooks, fog and the mirrored view of water. Rays then take over what a picture alone cannot know:

- **Shadows of the sun and the area light.** Rays find how much of the disc each dot sees, so a wide `softness` gives a smooth penumbra and not one copy per subframe. The other lamps keep their shadow maps.
- **Reflections**, also of what is off screen, hidden or behind the camera.
- **Light from all around**, from the whole scene and over all its bounces, in place of ambient occlusion and the one bounce of `gi`. Under a sky of a place or studio panels the first surface a ray meets keeps the sky light it is drawn with. Without both the sky of the shot is what lights from around, whatever the sun gives: rays take it from the horizon to the zenith and by `ambient`, and under the horizon its colour, as the Mac's paths do, and no grey fill is left. What of that sky lights a surface a ray meets comes along the path from there, so a closed room takes none of it. Clouds and stars of that sky light people and not what is around them.
- **People.** On the skin, eyes, cloth and mouths of people made with `s.sculpt`, light is followed along whole paths, as in the Mac's traced picture: under the skin and through thin flesh, into the eyes, between the lips and into the folds. On people made with `s.person` it is followed in the same way on the skin and the clothes, while their eyes and mouths are drawn as before. Hair keeps the light it is drawn with and shades what is around it. On people made with `s.sculpt`, where rays alone cut hard edges or drew shapes High does not have, paths follow High. On an eye, the shade of the lids is painted as High paints it and rays pass them by, the sun and lamps reach a little past where the ball turns from them, the shade of nose and brow on the sun is gathered softly, and the clear front mirrors what is around smeared, with studio panels sharp. What is held or hangs before an eye, such as a hand or the peak of a cap, shades it as rays find it, though a hand that touches the face counts as part of the face. Under a low sun from the side the white of an eye comes out about a tenth darker beside the skin than in High. On teeth and gums, the sun comes only through the shadow maps, lamps light them as they do without rays, and they mirror nothing of their surroundings. The animals of `s.person(rig=...)` are lit like other things, with rays for their reflections, the light from all around and the shadows they cast. Beside Film and High, a dressed person under a low sun loses the orange rim and the wrapped light of the raster skin, and looks paler where the sky shines on the skin and where the ground lights it from below. Where a path goes on from a person to the sky, the sky lights by the `ambient` of the shot, as on the Mac, so a person in a shot without a sun is not left dark; eyes and shots with studio `panels` keep the sky as it shows. On people and sculptures, what paths do not light keeps the shadows of the maps, which lie softer on a face than those that rays cast from flat triangles.

```sh
./run.sh shot examples/observatory.py preview --lighting paths --size 1280x720
```

The first shot that asks fetches [SlangPy](https://github.com/shader-slang/slangpy) 0.43.1 from PyPI into `.build/`, about 90 MB to download and 286 MB on disk, checked against the hashes in [paths.lock](linux/paths.lock). It does not touch `.venv-linux/`. SlangPy is under Apache 2.0 with the LLVM exception. Its wheel also carries NVIDIA OptiX headers under NVIDIA's own license, which Ashen does not use.

It needs x86_64 or ARM64 Linux with glibc 2.34 or newer, OpenGL 4.3, the Vulkan loader (`libvulkan1` on Debian or Ubuntu) and a card whose driver offers acceleration structures and ray queries. It was tried on an NVIDIA RTX 4090 and on lavapipe. `test_paths` of 97cf1629 also passed on an AMD Radeon RX 9070 with Mesa 26.3.3. Without these, a warning says why and the picture is that of its quality without the option, subframes included. The receipt says `rays: not used:` and the reason.

`--paths` sets the rays per pixel of each frame, 128 unless set. More rays give less grain and take longer. They are shared among 12 subframes unless `--subframes` says otherwise, because the picture rays start from has one sample a pixel. Fewer are quicker, about three times with 4, and leave thin lines and small stars rougher than Film without rays.

Not everything is traced yet:

- A shot with people in a town, or with a `MOVE` hook, is drawn without rays, all of it. Studio looks at every frame of a shot before it draws the first, so the light never changes inside a shot. One warning names the first such moment and the reason, and the picture is that of its quality without this option. A film from a list of shots decides for each shot, and a still is lit as the movie of its shot would be. Looking ahead builds each frame's scene without laying out its points, from 0.1 s for a short product shot to a few seconds for several hundred frames of many parts.
- Code that drives `Renderer` itself decides pose by pose. `Renderer.shot_reason(moments)` answers for a whole shot from pairs of a time and a scene.
- People, made either way, are not traced yet with growing leaves and cover, water, rain, snow, wet streets or the fire, smoke or fog of `s.volume` about them, or with parts bent on the card (`ASHEN_CARD_HAIR`, `ASHEN_CARD_FACES`). Such a shot is drawn without rays, all of it. So is a shot with a person and one subframe, or with a `core.glsl` of the shot that is older than this.
- Crowds are followed. The Mac keeps all that a shot says `traced=False` out of its rays, what `s.crowd` places included. Here a part that throws a shadow is met by them whatever it says, or rays would lose the shadow.
- Rays pass through glass, smoke and pictures of light, which are drawn as before. The coloured shadow of glass stays. A figure behind glass is lit there by rays as a thing is, not by paths on its skin, and the sun comes to a figure through glass in the glass's colour. Smoke and light in front of a figure are put over what the rays found, and the rays on a figure do not see smoke.
- Where a surface has holes cut by its picture, the pose keeps the shadow maps, and rays see such a part whole.
- What a ray finds off screen is the plain colour of its part, with its own light. Under a natural sky the sun on it is shaded as where the camera looks, no farther than 100 m, and under water it is that of its depth and the waves. A picture counts as its mean colour, and patterns of materials and what hooks paint are left out. What is on screen is taken from the picture as drawn.
- A town is followed, its walls, streets and cars, unless people stand in it: streets fill themselves, so give `people=0`. Off screen its lamps, signs and the lights of its cars shine by night; lit windows and what is painted on walls do not.
- Water, rain, snow and wet streets are drawn as without rays, with waves, drops, glint and mirrored view. Rays pass the waves by and meet the water at rest, which throws no shadow. Where a ray meets water that the picture does not show, it takes the sky or the ground, as High does. A mirror low over water, as the sphere of `orrery`, shows the water without what the water mirrors, so its lower half is darker than in the Mac's traced picture. Off screen snow lies white on what faces up, without its drifts, and the wet of a surface shows only where the picture does. In the mirrored view and behind glass the shadows come from the maps. Fire, smoke and fog of `s.volume` are drawn and shade as without rays, which pass them by. They are drawn along the view alone, so a mirror shows the light of a fire and not its flames, and no fog, with rays or without.
- Plants, in a town or a garden, are followed: a mirror shows them and they take their part of the sky from what stands under them. Their shadows are drawn, cut by the outline of each leaf, from maps of the sun that hold nothing but plants, so the shadows of walls stay as rays throw them; under an area light a shot with plants keeps its shadow maps. Rays meet the card of a leaf whole and before the wind moves it, so a mirror shows a plant a little fuller, with its bark and painted branches each in one mean colour. What only a mirror shows gets no shadow from plants: there a trunk or a floor behind a tree stands in the full sun.

Where OpenGL and Vulkan can share memory on the card, pictures pass without leaving it. Elsewhere they are copied through the processor. `ASHEN_PATHS_SHARE=0` asks for copies.

## Bridge

Only the full repository has the artwork. Use `./run.sh photo` for the arch or `./run.sh full --fps 60` for the eight-second flight. [Linux Bridge](linux/bridge.py) uses the original OpenGL passes. Full-size modes draw 1920 × 1080 with eight samples at 30 or 60 fps. Draft `still` and `preview` use 6 fps. Add `--require-gpu` to reject software rendering. See [Bridge controls](MAC.md#bridge) for edits, formats, comparison and encoding.

## What differs from the Mac

- Studio accepts `standard`, `film` and `high`, with native SDR output. For MetalFX or HDR use a compatible Mac, and for `photo` too. OpenGL estimates reflections and bounce from visible surfaces, unless [rays are asked for](#ray-tracing). Glass inside glass is approximate.
- Set sun power to zero or its colour to black to remove the disk and halo from the sky and reflections. The disk takes the colour of its light. It fades below a power of one and keeps its brightness above that, while direct light grows stronger.
- Lamp shadows come from shadow maps instead of rays, apart from the area light with [ray tracing](#ray-tracing). A spotlight up to 120° takes one map. Wider spots, other lamps and the area light each take six. There is room for 48 maps. With eight or more subframes, lamps can take turns in groups, one group per four subframes. Try `--subframes 24` for many bulbs. With the built-in shader, above-average lights can use spare maps to stay on every turn. Changing the active set during an exposure can still affect lights that take turns. The weakest lamps that get no turn cast no shadow. Sunlight takes the colour of glass. Lamps shine through clear glass without taking its colour.
- OpenGL expands copies and model poses into triangles. The packed scene fits 24 million rows, normally eight million triangles. Sculpture triangles can share a row where their corners meet. Reduce cover, visible copies or model detail if a landscape exceeds it. Sculptures can lose detail even with `--geometry original`.
- Hair and brow shadows use maps. Backlit ears glow less. In High, skin and eyes reflect sky and ground. Use `--lifelike` for nearby objects in sculpted eyes.
- The MCP server identifies as `ashen-opengl`. Use `ashen_bring` with a saved model name. Import model files and change their settings with the local launcher.

## Who made it

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)), then [much more](https://github.com/embwl0x/ashen-engine/pulls?q=is%3Apr+author%3Anirzaf+is%3Amerged): 3D models, solid letters, cloth, [places from pictures](https://github.com/embwl0x/ashen-engine/pull/50), spoken dialogue, steadier lamps and faster drawing. [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)), got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)) and turned one picture, or several sides of somebody, into a figure here. [ptyll](https://github.com/ptyll) brought sculpting to Linux ([52](https://github.com/embwl0x/ashen-engine/pull/52)), made the color of a stroke stay on that stroke ([53](https://github.com/embwl0x/ashen-engine/pull/53)) and added the optional looks and the shutter filled in from a few poses. To help, read the [contributing guide](CONTRIBUTING.md).
