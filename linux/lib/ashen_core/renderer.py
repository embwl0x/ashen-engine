"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: four sun shadow maps with caster slopes, an
optional half-size mirror view, the multisampled camera view, light in dusty air
and a final per-pixel pass that runs the shot's POST hook.

The Mac traces rays for what OpenGL has to draw first. Lamps and the area light
look at the scene from one of their own points and keep a shadow map of it, from
another point in each part of an exposure. Metal, glass and mirrors are drawn a
second time and look for what they show in the picture without them.

Film settings (subframes, shutter, lens, bloom, detail, exposure) work in linear
light like the Metal renderer. lighting="reflections" and "gi" use screen-space
passes in place of rays: ambient occlusion, reflections of what is on screen and,
for "gi", one diffuse bounce.
"""
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import importlib.util
from pathlib import Path
import re
from threading import RLock
from types import SimpleNamespace

import moderngl as gl
import numpy as np

from gl import create_standalone_context, describe
from studio.flatten import flatten
from .scene import Camera, Scene, unit, vector, view_matrix

# How the sun's maps follow the camera is worked out in one place, for the Mac and here.
_spec = importlib.util.spec_from_file_location("ashen_core.metal_renderer", Path(__file__).resolve().parents[3] / "mac/ashen_core/renderer.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
_Sun, _SHADOW_WORK = _metal._Sun, _metal._SHADOW_WORK

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
EXTRA = {"air": ("screen.vert", "air.frag"), "thick": ("surface.vert", "thick.frag")}  # built when a scene has some
FILM = {"integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag")}
SCREEN = {"light": ("screen.vert", "light.frag"), "ao": ("screen.vert", "ao.frag"), "ssr": ("screen.vert", "ssr.frag"),
          "gi": ("screen.vert", "gi.frag"), "compose": ("screen.vert", "compose.frag")}
SHARED = {"ssr.frag": ("trace",), "gi.frag": ("trace",), "air.frag": ("shadows",), "surface.frag": ("shadows", "thickness", "trace", "looking")}
VIEW_VECTORS = 349
LAMPS, ROW, ROWS = 64, 8, 6  # lamps in a scene, and the lamp maps in one picture
VERTEX = "3f 3f 3f 3f 1f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag", "optics")
LOCAL = " 3f", ("local",)  # only for a hook that reads in.local
UNITS = dict(shadowMap=0, slopeMap=1, mirrorMap=2, lampMap=16, paintMap=17, litMap=18, depthMap=19, thickMap=20,
             finishMap=21, normalMap=22, glowMap=23, paletteMap=24)
GL_CLAMP_TO_EDGE, GL_MIRRORED_REPEAT = 33071, 33648
PAINT_MAPS = ("paintMap", "finishMap", "normalMap", "glowMap")


def sections(source, kind=()):
    """Split core.glsl into named sections. Returns {name: text}."""
    if isinstance(source, bytes):
        source = source.decode()
    parts, name, lines = {}, None, []
    for line in source.splitlines():
        match = re.match(r"^//// (\S+)\s*$", line)
        if match:
            if name:
                parts[name] = "\n".join(lines) + "\n"
            name, lines = match.group(1), []
        elif name:
            lines.append(line)
    if name:
        parts[name] = "\n".join(lines) + "\n"
    missing = {"prelude", "fragment", "shadows", "thickness", "trace", "looking"} | {s for pair in (*PROGRAMS.values(), *EXTRA.values()) for s in pair}
    if "screen" in kind:
        missing |= {s for pair in SCREEN.values() for s in pair}
    if "film" in kind:
        missing |= {s for pair in FILM.values() for s in pair}
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    return parts


def stage_source(parts, stage, defines=None):
    text = parts["prelude"]
    if defines:
        # Defines must follow the version line, which opens the prelude.
        head, _, rest = text.partition("#version 410 core\n")
        text = head + "#version 410 core\n" + "".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + rest
    if stage.endswith(".frag"):
        text += parts["fragment"]
    for name in SHARED.get(stage, ()):
        if not (name in ("trace", "looking") and stage == "surface.frag" and defines and defines["ASHEN_SCREEN"]):
            text += parts[name]
    return text + parts[stage]


def _explain(error, text, stage):
    """Point at the failing lines of a stage, so a shot author can fix their hook."""
    message = str(error).strip()
    lines = text.splitlines()
    numbers = sorted({int(n) for n in re.findall(r"\b\d+:(\d+)\(", message)})[:3]
    context = []
    for n in numbers:
        for k in range(max(1, n - 1), min(len(lines), n + 1) + 1):
            context.append(f"{stage}:{k}: {lines[k-1]}")
    return message + ("\n" + "\n".join(context) if context else "")


def _set(program, name, value):
    # The GLSL compiler drops uniforms that a shot's hooks leave unused.
    member = program.get(name, None)
    if member is not None:
        member.value = value


def _runs(chosen, starts, sizes, most=0, eligible=None):
    """Vertex ranges of chosen parts. Only bridge gaps containing eligible parts."""
    at = np.flatnonzero(np.diff(np.r_[False, chosen, False].astype(np.int8)))
    if not len(at):
        return []
    begin, end = at[::2], at[1::2] - 1
    first, last = starts[begin], starts[end] + sizes[end]
    if most and len(first) > most:
        # Off-camera casters may be cheaper to draw than to skip. An object
        # excluded from this light must stay out even if that costs more draws.
        gaps = first[1:] - last[:-1]
        required = np.zeros(len(gaps), bool)
        if eligible is not None and not eligible.all():
            # Interior transitions alternate gap starts and run starts.
            # Reduce each gap without a full integer prefix sum per light.
            required = ~np.logical_and.reduceat(eligible, at[1:-1])[::2]
        room = most - 1 - required.sum()
        if room > 0:
            gaps[required] = -1
            required[np.argpartition(gaps, -room)[-room:]] = True
        keep = np.flatnonzero(required)
        first, last = np.r_[first[0], first[1:][keep]], np.r_[last[:-1][keep], last[-1]]
    return list(zip(first.tolist(), (last - first).tolist()))


def _axes(way):
    """The same right and up that lampSeen() finds for a way to look."""
    right = np.cross((0., 0., 1.) if abs(way[2]) < .98 else (0., 1., 0.), way)
    right /= np.linalg.norm(right)
    return right, np.cross(way, right)


@lru_cache(maxsize=1)
def _texture_parameter():
    # ModernGL exposes repeat and clamp only. Set MIRRORED_REPEAT on the
    # bound 2D texture so anisotropic filtering spans tile edges correctly.
    import ctypes
    try:
        library = ctypes.CDLL("libOpenGL.so.0")
    except OSError:
        library = ctypes.CDLL("libGL.so.1")
    parameter = library.glTexParameteri
    parameter.restype = None
    parameter.argtypes = (ctypes.c_uint, ctypes.c_uint, ctypes.c_int)
    return parameter


def _mirror(texture, wraps):
    parameter = _texture_parameter()
    texture.use()
    for axis, mode in zip((0x2802, 0x2803), wraps):  # GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T
        if mode == GL_MIRRORED_REPEAT:
            parameter(0x0DE1, axis, GL_MIRRORED_REPEAT)  # GL_TEXTURE_2D


def _palette(paints, limit):
    """Give opaque paints with the same read-only maps a shared draw key."""
    groups, seen = {}, set()
    for k, paint in enumerate(paints):
        if paint is None or paint.veil or id(paint) in seen:
            continue
        seen.add(id(paint))
        if any(a is not None and a.flags.writeable for a in paint.pictures):
            continue
        groups.setdefault((tuple(map(id, paint.pictures)), paint.samplers, paint.unlit), []).append(k)
    rows = {}
    for group in groups.values():
        if len(group) > 1 and len(rows)+len(group) <= limit:
            for k in group:
                rows[id(paints[k])] = (len(rows), group[0])
    return rows


def _paint_runs(keys, chosen, starts, sizes):
    """Selected ranges in scene order. A hidden part always breaks a range."""
    if not len(keys):
        return ()
    draw = np.where(chosen, keys, -1)
    edges = np.flatnonzero(draw[1:] != draw[:-1]) + 1
    first, last = np.r_[0, edges], np.r_[edges, len(draw)] - 1
    keep = draw[first] >= 0
    first, last = first[keep], last[keep]
    counts = starts[last] + sizes[last] - starts[first]
    return zip(draw[first].tolist(), starts[first].tolist(), counts.tolist())


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL",
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


class Renderer:
    """Offscreen OpenGL renderer. A render returns a top-down RGB8 NumPy array."""

    supports_models = True

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi"):
            raise ValueError("Use lighting raster, reflections or gi")
        if scale != "native":
            raise ValueError("MetalFX scaling needs Metal. Use scale=native on Linux")
        if hdr:
            raise ValueError("The OpenGL backend exports SDR only. Use codec h264, hevc or prores")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 128 or not 0 <= aperture <= 150:
            raise ValueError("Use 1–128 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._shadow = shadow_size
        self._reuse_sun = source is None  # A custom caster may read other uniforms.
        self._size = (width, height)
        self._screen = {"raster": 0, "reflections": 1, "gi": 2}[lighting]
        # Screen-space passes read one depth and normal per pixel. The subframe
        # jitter does the antialiasing there, as on Metal with ray tracing.
        self._samples = 1 if self._screen else samples
        self._rays = gi_samples if lighting == "gi" else 0
        self._exposure = 2.0 ** exposure
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        order = lambda step: np.argsort(np.argsort((rank * step) % 1))
        self._offsets = (np.column_stack((order(.754877666), order(.569840291))) + .5) / subframes - .5
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0
        self._linear = self._film or exposure != 0 or bool(self._screen)
        # A supplied shader can replace the integration or highlight pass,
        # or sample glowMap even when the standard film bloom is off.
        self._custom = source is not None
        self._lock = RLock()
        self._resources = ExitStack()
        self._mirror = self._scratch = self._air = None
        self._uploads = ExitStack()
        self._resources.callback(self._uploads.close)
        self._geometry_key = self._packed = self._loaded = self._sunlit = self._lamplit = self._seen = None
        self._turns = (None,)                            # map requirements and sharing schedule
        self._paints = {}
        self._pictures = {}
        self._white = None
        # Custom GLSL can read gl_PrimitiveID, which restarts on each draw.
        self._batch_paint = source is None
        if source is None:
            source = SOURCE.read_bytes()
        self.shader_sha256 = sha256(source.encode() if isinstance(source, str) else source).hexdigest()
        defines = dict(ASHEN_LINEAR=self._linear, ASHEN_FILM=self._film, ASHEN_SCREEN=bool(self._screen))
        programs = dict(PROGRAMS)
        if self._linear:
            if subframes > 1 or self._custom:
                programs["integrate"] = FILM["integrate"]
            else:
                defines["ASHEN_SINGLE_LINEAR"] = True
            if self._bloom or self._custom:
                programs["highlights"] = FILM["highlights"]
        if self._screen:
            programs.update(SCREEN)
        kind = (("film",) if self._linear else ()) + (("screen",) if self._screen else ())
        scene_dtype = "f2" if self._linear else "f1"
        try:
            self.ctx = self._keep(create_standalone_context(require=410))
            self._resources.callback(self._release_paints)
            ctx = self.ctx
            self._lamp_resources = ExitStack()
            self._resources.callback(self._lamp_resources.close)
            self.lamp_maps = None
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(width, height, 2 * shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if self._samples > 1 and self._samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            self._work = _SHADOW_WORK / (16 if describe(ctx.info)[1] else 1)  # a processor draws far fewer triangles
            self._parts, self._defines, self.programs = sections(source, kind), defines, {}
            default = sections(SOURCE.read_bytes())
            self._builtin_sky = all(stage_source(self._parts, stage) == stage_source(default, stage)
                                    for stage in PROGRAMS["sky"])
            # Depth-tested multisample sky draws can be slower on llvmpipe.
            self._sky_last = self._builtin_sky and not describe(ctx.info)[1]
            if self._sky_last:
                self._parts["sky.vert"] = "#define ASHEN_FAR_SKY 1\n" + self._parts["screen.vert"]
                programs["sky"] = ("sky.vert", "sky.frag")
            self._sky_key = None
            # A shot's hook can turn anything into metal.
            self._anywhere = self._parts["surface.frag"].count("metalness") > default["surface.frag"].count("metalness")
            for name, stages in programs.items():
                self._program(name, *stages)
            self._local = self.programs["surface"].get("local", None) is not None
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in self.programs if name not in ("caster", "surface", "sky")}
            self.post_vao = self.vaos["post"]
            for name in ("post", "integrate", "highlights"):
                if name in self.programs:
                    _set(self.programs[name], "coreImage", 3)
            _set(self.programs["post"], "glowMap", 4)
            # Shadow depth plus the caster slope of the winning triangle, for four maps of the sun.
            self._lamp_side = max(256, shadow_size // 3)
            self._sun_resources = ExitStack()
            self._resources.callback(self._sun_resources.close)
            self.shadow_target = None
            if self._reuse_sun:
                # Keep valid sampler bindings until the first sunlit pose.
                self._sun_dummy = self._keep(ctx.texture((2, 2), 1, bytes(4)))
                self.shadow = self.slopes = self._sun_dummy
            else:
                self._sun_atlas(4)  # Custom shaders can inspect the full maps.
            # Camera colour, resolved to a texture that the final pass reads.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((width, height), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            if self._screen:
                self._make_screen_targets()
            else:
                n = self._samples
                self.depth = depth = self._depth((width, height), 0 if n == 1 else n)
                if n == 1:
                    self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                    self.resolved = None
                else:
                    msaa = self._keep(ctx.renderbuffer((width, height), 4, samples=n, dtype=scene_dtype))
                    self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                    self.resolved = self._keep(ctx.framebuffer([self.color]))
            if "integrate" in programs:
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
            if "highlights" in programs:
                half = (max(1, width // 2), max(1, height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
            self.dummy.filter = gl.NEAREST, gl.NEAREST
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=self._samples,
                            shadow_size=shadow_size,
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})
        if self._linear:
            self._device.update(lighting=lighting, lighting_method="screen space" if self._screen else "raster",
                                diffuse_rays=self._rays, exposure=exposure, scene_format="RGBA16Float",
                                subframes=subframes, aperture_mm=aperture, focus_m=focus or "target",
                                bloom=self._bloom, detail=detail, ray_pass_frames=0)

    def _make_screen_targets(self):
        ctx, size = self.ctx, self._size

        def texture(components=4, dtype="f2"):
            t = self._keep(ctx.texture(size, components, dtype=dtype))
            t.filter = gl.NEAREST, gl.NEAREST
            t.repeat_x = t.repeat_y = False
            return t

        self.depth = self._depth(size)
        self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean = (
            texture() for _ in range(7))
        self.camera_target = self._keep(ctx.framebuffer(
            [self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean], self.depth))
        self.resolved = None
        # Composition reads only the red channel of ambient occlusion.
        self.occlusion, self.reflections = texture(1, "f1"), texture()
        self.bounce = texture() if self._screen >= 2 else None
        self.lit = texture()
        self.behind = None
        self.sky_panorama = self._keep(ctx.texture((512, 256), 4, dtype="f2"))
        self.sky_panorama.repeat_x, self.sky_panorama.repeat_y = True, False
        self.sky_panorama.build_mipmaps()
        self.sky_panorama.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.sky_target = self._keep(ctx.framebuffer([self.sky_panorama]))
        self.lit.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.screen_targets = {name: self._keep(ctx.framebuffer([t])) for name, t in
                               (("light", self.lit), ("ao", self.occlusion), ("ssr", self.reflections),
                                ("gi", self.bounce), ("compose", self.color)) if t is not None}
        units = dict(depthMap=5, directMap=6, ambientMap=7, normalMap=8, materialMap=9, mirrorMap=10,
                     occlusionMap=11, reflectionMap=12, bounceMap=13, litMap=14, skyMap=15, hookMap=4, leanMap=3, behindMap=2)
        for name in SCREEN:
            for uniform, unit_ in units.items():
                _set(self.programs[name], uniform, unit_)

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _depth(self, size, samples=0, *, resources=None):
        depth = self.ctx.depth_texture(size, samples=samples)
        (self._resources if resources is None else resources).callback(depth.release)
        if not samples:
            depth.compare_func = ""
            depth.filter = gl.NEAREST, gl.NEAREST
            depth.repeat_x = depth.repeat_y = False
        return depth

    def _program(self, name, vertex=None, fragment=None):
        """One pass's program. "surface paint" is the surface with a picture on it, built when a scene has one."""
        if name not in self.programs:
            if vertex is None:
                vertex, fragment = (PROGRAMS | EXTRA)[name.split()[0]]
            defines = self._defines | dict(ASHEN_PAINT="paint" in name, ASHEN_MANY=name == "air" and self._samples > 1)
            if name == "post" and not self._custom:
                defines["ASHEN_TOP_DOWN"] = True
            texts = stage_source(self._parts, vertex, defines), stage_source(self._parts, fragment, defines)
            try:
                program = self.ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
            except gl.Error as exc:
                stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
            self.programs[name] = self._keep(program)
            if program.get("CoreView", None) is not None:
                program["CoreView"].binding = 0
            if vertex != "screen.vert" or name == "air":
                for uniform, unit_ in UNITS.items():
                    _set(program, uniform, unit_)
                _set(program, "coverage_", self._samples)
                _set(program, "sunTileSize", self._shadow)
        return self.programs[name]

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        return self._device.copy()

    def _release_paints(self, keep=()):
        self._paints.clear()
        for key in self._pictures.keys() - keep:
            _, _, texture = self._pictures.pop(key)
            texture.release()

    def _load_paints(self, paints):
        # Imported images are read-only. Different material settings can use
        # the same pixels, but color and data maps need different GL formats.
        # Writable images stay scoped to their paint, as for video frames.
        needed, slots = {}, {}
        for paint in paints:
            if paint is None or id(paint) in slots:
                continue
            keys = slots[id(paint)] = []
            for i, image in enumerate(paint.pictures):
                key = None
                if image is not None:
                    owner = paint if image.flags.writeable else None
                    key = id(image), i in (0, 3), id(owner), paint.samplers[i]
                    needed[key] = image, owner
                keys.append(key)
        self._release_paints(needed)
        if slots and self._white is None:
            self._white = self._keep(self.ctx.texture((1, 1), 4, bytes([255])*4))
        # Keep references to the identity keys and publish bindings only
        # after every upload succeeds. A retry can reuse completed uploads.
        for key, (image, owner) in needed.items():
            if key not in self._pictures:
                self._pictures[key] = image, owner, self._picture(image, key[1], key[3])
        for paint_id, keys in slots.items():
            self._paints[paint_id] = [None if k is None else self._pictures[k][2] for k in keys]

    def close(self):
        with self._lock:
            self._resources.close()
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _mirror_target(self):
        if self._mirror is None:
            size = (max(1, self.width // 2), max(1, self.height // 2))
            texture = self._keep(self.ctx.texture(size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def _scratch_color(self):
        # Raster reflections need the opaque picture only until the second
        # surface draw. Air can overwrite it once that draw has finished.
        if self._scratch is None:
            self._scratch = self._keep(self.ctx.texture(self._size, 4, dtype=self._scene_dtype))
            self._scratch.repeat_x = self._scratch.repeat_y = False
        return self._scratch

    def _air_target(self):
        if self._screen:
            # Composition has finished reading the light pyramid. The next
            # subframe redraws level zero and rebuilds all its mip levels.
            return self.lit, self.screen_targets["light"]
        if self._air is None:
            texture = self._scratch_color()
            self._air = texture, self._keep(self.ctx.framebuffer([texture]))
        return self._air

    def _seen_target(self):
        """The picture and its depth, for what looks at it while more is drawn."""
        if self._seen is None:
            texture = self._scratch_color()
            depth = self._depth(self._size)
            self._seen = texture, depth, self._keep(self.ctx.framebuffer([texture], depth)), self._keep(self.ctx.framebuffer([self.color]))
        return self._seen

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. With subframes only the camera sample changes."""
        with self._lock:
            geometry = self._geometry(scene, shadows)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return lambda: result

    def expose(self, poses, frame_time, *, shadows=True):
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Draw one pose per subframe and return a function that gives the pixels."""
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                result = self._sample(scene, camera, shadows, i, frame_time, self._geometry(scene, shadows))
            return lambda: result

    def _geometry(self, scene, shadows):
        # Only immutable Studio geometry gets a token, as on the Mac. Every other
        # pose is packed again, and a frozen one stays on the GPU between subframes.
        stamp = getattr(scene, "_static_token", None)
        key = stamp, shadows
        if stamp is not None and self._geometry_key == key:
            return self._packed
        if any(hasattr(item.mesh, "rest") for item in scene.objects):
            from .deform import pose_scene
            scene = pose_scene(scene)
        vertices = flatten(scene, False, self._local, optics=True)[0]
        items = [(item, getattr(item, "count", 1)) for item in scene.objects]
        each = [len(getattr(item.mesh, "corners", None) if getattr(item.mesh, "corners", None) is not None else item.mesh.positions) for item, _ in items]
        # A part is one object, or one copy in a swarm.
        sizes = np.repeat(each, [n for _, n in items]).astype(int)
        sizes = sizes[sizes > 0]
        starts = np.cumsum(sizes) - sizes
        first = vertices[starts]
        clear = (np.where(first[:, 15] < 0, -1 - first[:, 15], first[:, 15]).astype(np.uint32) % 256) / 255
        paints, extra = [getattr(item.mesh, "paint", None) for item, _ in items], None
        palette = {}
        paint_keys = caster_paint = None
        glass = clear > 0
        shiny = (first[:, 11] >= 0) & ((first[:, 10] > 0) | (first[:, 12] > 0) | self._anywhere) & ~glass
        if any(paints):
            owner = np.repeat(np.arange(len(items)), [n if size else 0 for (_, n), size in zip(items, each)])
            if self._batch_paint and len(paints) > 1:
                palette = _palette(paints, self.ctx.info["GL_MAX_TEXTURE_SIZE"])
            extra = np.zeros((len(vertices), 3), "f4")
            # A swarm repeats the same UV and vertex color rows. Expand
            # indexed corners once per item and broadcast to all its copies.
            start = 0
            for (item, count), size, paint in zip(items, each, paints):
                end = start + count*size
                if paint is not None and end > start:
                    mesh = item.mesh
                    rows = mesh.wrap[mesh.corners] if mesh.corners is not None else mesh.wrap
                    extra[start:end].reshape(count, size, 3)[:] = rows
                    if id(paint) in palette:
                        # Only custom hooks use tag. In built-in draws it can
                        # carry the flat row index without disturbing UVs.
                        vertices[start:end, 14] = palette[id(paint)][0]
                start = end
            # Adjacent opaque parts can share a draw even with different transforms
            # and tints. Alpha coverage uses gl_PrimitiveID, so keep its boundaries.
            keys = np.full(len(paints), -1, dtype=int)
            for k, paint in enumerate(paints):
                if paint is not None:
                    merge = self._batch_paint and not paint.veil and k > 0 and paint is paints[k-1]
                    keys[k] = keys[k-1] if merge else k
                    if id(paint) in palette:
                        keys[k] = palette[id(paint)][1]
            paint_keys = keys[owner]
            painted = paint_keys >= 0
            # Only cutouts need texture lookups for shadows. Classify once per
            # item before expanding swarms, then reuse across all lamp faces.
            if any(paint and paint.veil for paint in paints):
                veil = np.array([p is not None and bool(p.veil) for p in paints])
                caster_paint = np.where(veil, keys, -1)[owner]
            glass &= ~painted
            shiny &= ~painted
            metallic = np.array([p is not None and p.numbers[5] > 0 for p in paints], bool)
            shiny |= metallic[owner]
        # The later passes of the screen-space modes light what is behind glass, so it casts no shadow there.
        casts = (first[:, 15] >= 0) & shadows & ~(glass & bool(self._screen))
        sun = spheres = None
        if casts.any():
            low, high = (f.reduceat(vertices[:, :3], starts) for f in (np.minimum, np.maximum))
            spheres = np.column_stack(((low + high) / 2, np.linalg.norm(high - low, axis=1) / 2)).astype(float)
            sun = _Sun(low[casts].min(axis=0), high[casts].max(axis=0), spheres * casts[:, None], sizes / 3 * casts)
        geometry = SimpleNamespace(vertices=vertices, extra=extra, starts=starts, sizes=sizes, casts=casts, glass=glass, shiny=shiny,
                                   paint=paint_keys, paints=paints, palette=palette, palette_keys={k for _, k in palette.values()},
                                   caster_paint=caster_paint, spheres=spheres, sun=sun,
                                   shades=casts & (clear < .5))
        self._geometry_key, self._packed = key, geometry if stamp is not None else None
        return geometry

    def _sample(self, scene, camera, shadows, i, frame_time, geometry):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        total = self._subframes
        jitter = np.zeros(2)
        if total > 1:
            # The same centred patterns and thin-lens model as the Metal renderer.
            if total == 4:
                offset = ((-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125))[i]
            else:
                offset = self._offsets[i]
            jitter = 2 * np.asarray(offset) / self._size
            if self._aperture:
                radius = .0005 * self._aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = self._focus or getattr(scene, "focus_m", None) or np.linalg.norm(np.asarray(camera.target) - eye)
                focal = np.linalg.norm(vp[:2, :3], axis=1)
                delta = (pupil / focal) @ vp[:2, :3]
                eye = eye + delta
                vp[:, 3] -= vp[:, :3] @ delta
                vp[:2] += np.outer(pupil * focal / distance, vp[3])
            vp[:2] -= np.outer(jitter, vp[3])
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        if self.ctx is None:
            raise RuntimeError("Renderer has been closed")
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if len(lamps) > LAMPS or not np.isfinite(lamps).all():
            raise ValueError(f"Use up to {LAMPS} lamps with finite settings")
        self._load(geometry)
        area = *getattr(scene, "area_position", (0, 0, 0)), getattr(scene, "area_radius", 0)
        # An area emitter uses the lamp atlas instead. Keep geometry.sun
        # intact: it also tells the lamps whether there are shadow casters.
        sun = geometry.sun
        if self._reuse_sun and (area[3] > 0 or scene.sun.power == 0):
            sun = None
        light, levels = self._draw_sun(scene, camera, eye, geometry, i, sun)
        lamps, shade, shades = self._draw_lamps(lamps, area, geometry, i)

        def view(matrix, position, mirror_mode):
            # Same layout as CoreView in Core.metal and core.glsl, column-major matrices.
            values = np.zeros((VIEW_VECTORS, 4), "f4")
            values[22, :2] = len(lamps), getattr(scene, "air", 0)
            values[23:27] = levels
            values[27:27+4*len(lamps)] = lamps.reshape(-1, 4)
            values[283:348], values[348] = shade, shades
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:22] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, sun is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), self._rays, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, self._screen),
                area,
            ]
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection:
            flip = np.diag([1., 1., -1., 1.])
            flip[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ flip, mirrored_eye, -1)
        # The built-in panorama is world-aligned. Only clouds and custom
        # shaders can make it depend on position, time or subframe jitter.
        sky_key = None
        if self._screen and self._builtin_sky and not getattr(scene, "clouds", 0):
            sky_key = (tuple(direction), tuple(horizon), tuple(zenith), getattr(scene, "stars", 0), total)
        return self._draw(geometry, main, reflected, i, total, sky_key)

    def _load(self, geometry):
        """Put a pose on the GPU, once for all subframes that share it."""
        if self._loaded is geometry:
            return
        self._loaded = self._sunlit = self._lamplit = None
        self._uploads.close()
        ctx = self.ctx

        def own(obj):
            self._uploads.callback(obj.release)
            return obj

        self._load_paints(geometry.paints)
        if geometry.palette:
            table = np.empty((len(geometry.palette), 12), "f4")
            for paint in geometry.paints:
                if id(paint) in geometry.palette:
                    table[geometry.palette[id(paint)][0]] = paint.numbers[:12]
            self._palette = own(ctx.texture((3, len(table)), 4, table, dtype="f4"))
        self._vaos = {}
        # ModernGL takes contiguous arrays through the buffer protocol.
        # Keep them until all VAOs succeed so a failed upload can be retried.
        vertices, extra = geometry.vertices, geometry.extra
        if len(vertices):
            buffer = own(ctx.buffer(vertices))
            # GLSL can optimise out any input unused by the shot (e.g. tag
            # without a SURFACE hook). Keep its slot in the packed stride.
            layout, names = (VERTEX+LOCAL[0], ATTRIBUTES+LOCAL[1]) if self._local else (VERTEX, ATTRIBUTES)
            if geometry.glass.any():
                self._vaos["thick"] = own(ctx.vertex_array(self._program("thick"), [(buffer, layout, *names)], skip_errors=True))
            inputs = {"caster": [(buffer, "3f 64x" if self._local else "3f 52x", "point")], "surface": [(buffer, layout, *names)]}
            wrap = [(own(ctx.buffer(extra)), "2f 4f1", "wrap", "ink")] if extra is not None else None
            for name, content in inputs.items():
                self._vaos[name] = own(ctx.vertex_array(self._program(name), content, skip_errors=True))
                if wrap and (name == "surface" or geometry.caster_paint is not None):
                    self._vaos[name+" paint"] = own(ctx.vertex_array(self._program(name+" paint"), content+wrap, skip_errors=True))
        # A cached pose reuses these GPU buffers. Only the draw ranges,
        # materials and lighting bounds are needed on the CPU from here.
        geometry.vertices = geometry.extra = geometry.palette = None
        self._loaded = geometry

    def _bind_paint(self, name, paint):
        program = self._program(name+" paint")
        for uniform, at in (("paintColor", 0), ("paintMatter", 4), ("paintLight", 8)):
            _set(program, uniform, tuple(paint.numbers[at:at+4]))
        maps = self._paints[id(paint)]
        _set(program, "hasNormalMap", maps[2] is not None)
        _set(program, "paintUnlit", paint.unlit)
        # Perspective interpolation can round even constant vertex alpha
        # slightly down. Keep equal values on the opaque side in both passes.
        cutoff = paint.cutoff
        if cutoff >= 0.:
            cutoff = cutoff * (1. - 4 * 2**-23) if cutoff <= 1. else 2.
        _set(program, "paintCutoff", cutoff)
        for uniform, texture in zip(PAINT_MAPS, maps):
            if uniform in program:
                (texture or self._white).use(UNITS[uniform])

    def _picture(self, rgba, srgb, sampler):
        wraps, (minimum, maximum) = sampler[:2], sampler[2:]
        # glTF uses the OpenGL enum values. Never pass unknown values to GL.
        if minimum not in (gl.NEAREST, gl.LINEAR, gl.NEAREST_MIPMAP_NEAREST, gl.LINEAR_MIPMAP_NEAREST,
                           gl.NEAREST_MIPMAP_LINEAR, gl.LINEAR_MIPMAP_LINEAR):
            minimum = 0
        if maximum not in (gl.NEAREST, gl.LINEAR):
            maximum = 0
        # Base and glow store display colors. Finish and normal maps store linear data.
        texture = self.ctx.texture(rgba.shape[1::-1], 4, np.ascontiguousarray(rgba),
                                   internal_format=0x8C43 if srgb else 0x8058)
        try:
            if minimum not in (gl.NEAREST, gl.LINEAR):
                texture.build_mipmaps()
            if GL_CLAMP_TO_EDGE in wraps:
                texture.repeat_x, texture.repeat_y = (mode != GL_CLAMP_TO_EDGE for mode in wraps)
            if GL_MIRRORED_REPEAT in wraps:
                _mirror(texture, wraps)
            texture.filter = minimum or gl.LINEAR_MIPMAP_LINEAR, maximum or gl.LINEAR
            # Anisotropy can blend neighboring texels even for nearest sampling.
            if not minimum and not maximum:
                texture.anisotropy = min(8., self.ctx.max_anisotropy)
            return texture
        except BaseException:
            texture.release()
            raise

    def _render(self, name, geometry, chosen):
        """Draw the chosen parts of a pose with the caster or the surface program."""
        if not chosen.any():
            return
        keys = geometry.paint if name == "surface" else geometry.caster_paint
        if keys is not None:
            bound = None
            for k, first, count in _paint_runs(keys, chosen, geometry.starts, geometry.sizes):
                paint = geometry.paints[k]
                if paint is not bound:
                    self._bind_paint(name, paint)
                    if name == "surface" and self._batch_paint:
                        _set(self.programs["surface paint"], "usePalette", k in geometry.palette_keys)
                    bound = paint
                self._vaos[name+" paint"].render(vertices=count, first=first)
            chosen = chosen & (keys < 0)
        for first, count in _runs(chosen, geometry.starts, geometry.sizes):
            self._vaos[name].render(vertices=count, first=first)

    def _cast(self, geometry, eligible, visible, light, fit=(1, 1, 0, 0)):
        for name in ("caster", "caster paint"):
            if name in self.programs:
                self.programs[name]["light"].write(np.asarray(light, "f4").T.tobytes())
                self.programs[name]["fit"].value = tuple(map(float, fit))
        chosen = eligible & visible
        if geometry.caster_paint is not None or (geometry.paint is not None and not self._batch_paint):
            # Keep cutouts and custom model shaders on exact draw ranges.
            self._render("caster", geometry, chosen)
        elif chosen.any():
            # A skipped imported mesh can contain thousands of triangles.
            # Only fill gaps made of small parts (up to 64 triangles each).
            bridgeable = eligible if geometry.paint is None else eligible & (geometry.sizes <= 3*64)
            for first, count in _runs(chosen, geometry.starts, geometry.sizes, 48, bridgeable):
                self._vaos["caster"].render(vertices=count, first=first)

    def _sun_atlas(self, count):
        """Keep one row for up to three maps, or the original two by two."""
        side = self._shadow
        if self.shadow_target is not None:
            width, height = self.shadow_target.size
            if count <= (width//side)*(height//side):
                return
            self._sunlit = self.shadow_target = None
            self.shadow = self.slopes = self._sun_dummy
            self._sun_resources.close()
            self.ctx.finish()
        row = count < 4 and count*side <= self.ctx.info["GL_MAX_TEXTURE_SIZE"]
        size = (count*side, side) if row else (2*side, 2*side)
        with ExitStack() as pending:
            depth = self._depth(size, resources=pending)
            slopes = self.ctx.texture(size, 2, dtype="f2")
            pending.callback(slopes.release)
            slopes.filter = gl.NEAREST, gl.NEAREST
            target = self.ctx.framebuffer([slopes], depth)
            pending.callback(target.release)
            self._sun_resources.enter_context(pending.pop_all())
        self.shadow, self.slopes, self.shadow_target = depth, slopes, target
        if self._reuse_sun:
            # Retire temporary driver storage after each allocation.
            self.ctx.finish()

    def _draw_sun(self, scene, camera, eye, geometry, i, sun):
        """The four maps of the sun, again and again through the exposure, each time from another
        point of its disc and another moment, as often as the size of the scene allows."""
        total = self._subframes
        if not i:
            self._sun_parts = 0
        if sun is None:
            self._sunlit = None
            return np.eye(4), [(1, 1, 0, 0)]+[(0, 0, 2, 2)]*3
        fit = lambda *part: sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow, *part)
        initial = None
        if not self._sun_parts:
            initial = fit()
            near = initial[2]
            work = float((sun.triangles*(1+(near >> 1 & 1)+(near >> 2 & 1)+(near >> 3 & 1))).sum())
            self._sun_parts = int(np.clip(self._work/max(1., work), 1, total))
        part = i*self._sun_parts//total
        # An exposure can move the camera within one sun sample. Refit the
        # close maps for the actual lens position, even on frozen geometry.
        key = (part, tuple(scene.sun.direction), getattr(scene, "softness", .27),
               tuple(eye), tuple(camera.target), camera.fov)
        if not i or self._sunlit != key:
            light, levels, within = initial if initial is not None and self._sun_parts == 1 else fit(part, self._sun_parts)
            active = tuple(k for k, level in enumerate(levels) if level[0])
            self._sun_atlas(len(active))
            row = self.shadow_target.height == self._shadow
            # Pack only the view's level rows. Caster masks keep the original
            # bit positions, and custom shaders keep their original layout.
            slots = active if row else (0, 1, 2, 3)
            # _load invalidates all four maps when the geometry changes.
            # With the same light matrix, camera motion can move just the
            # closer maps. Check caster membership too at rounded tile edges.
            reuse = (self._reuse_sun and self._sunlit is not None and slots == self._sun_slots
                     and np.array_equal(light, self._light[0]))
            self._sunlit = None
            ctx, size = self.ctx, self._shadow
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.shadow_target.use()
            if not reuse:
                self.shadow_target.clear(0, 0, 0, 0, depth=1)
            for tile, k in enumerate(slots):
                level = levels[k]
                if not level[0]:
                    continue
                if reuse and np.array_equal(level, self._light[1][k]) and (
                        not k or not np.any((within ^ self._light[2]) & (1 << k))):
                    continue
                ctx.viewport = (tile*size, 0, size, size) if row else (size*(k & 1), size*(k >> 1), size, size)
                if reuse:
                    self.shadow_target.clear(depth=1, viewport=ctx.viewport)
                self._cast(geometry, geometry.casts, (within >> k & 1) > 0, light, level)
            self._light = light, levels, within
            self._sun_slots = slots
            if row:
                packed = levels.copy()
                packed[:len(slots)] = levels[list(slots)]
                packed[len(slots):] = (0, 0, 2, 2)
            else:
                packed = levels
            self._sun_view = light, packed
            self._sunlit = key
        return self._sun_view

    def _lamp_atlas(self, count):
        """Grow to fit this pose, keeping the largest layout for later frames."""
        side = self._lamp_side
        if self.lamp_maps is not None:
            width, height = self.lamp_maps.size
            if count <= (width//side)*(height//side):
                return width//side
            self._lamplit = self.lamp_maps = None
            self._lamp_resources.close()
            # On growth only, let the driver retire the old depth storage
            # before allocating the larger atlas.
            self.ctx.finish()
        columns = min(count, ROW)
        size = columns*side, ((count+columns-1)//columns)*side
        with ExitStack() as pending:
            depth = self._depth(size, resources=pending)
            self.lamp_target = self.ctx.framebuffer([], depth)
            pending.callback(self.lamp_target.release)
            self._lamp_resources.enter_context(pending.pop_all())
        self.lamp_maps = depth
        return columns

    def _draw_lamps(self, lamps, area, geometry, i):
        """What the lamps and the area light see. Returns the lamps to light this sample with, where
        each looked from and how to read its maps.

        A spotlight takes one map and any other lamp six. When a scene has more than fit, they take
        turns through the exposure, each time brighter by as much. Lamps past that cast no shadow."""
        shade, total = np.zeros((LAMPS+1, 4), "f4"), self._subframes
        shade[:, 3] = -1
        none = ROW, 0, 1, 2
        if not i:
            self._turns = (None,)
        if geometry.sun is None or not (len(lamps) or area[3] > 0):
            return lamps, shade, none
        maps = np.where(lamps[:, 3, 3] >= .5, 1, 6)
        # A cone can widen past the one-map cutoff between subframes.
        layout = maps.tobytes(), area[3] > 0
        if self._turns[0] != layout:
            room, sets, left = ROW*ROWS-6*(area[3] > 0), [[]], []
            for k in np.argsort(-lamps[:, 2, :3].max(axis=1), kind="stable"):
                if sum(maps[sets[-1]])+maps[k] > room:
                    if len(sets) == max(1, total//4):
                        left.append(k)
                        continue
                    sets.append([])
                sets[-1].append(k)
            work = 1.5*geometry.sizes[geometry.shades].sum()/3*max(1, len(lamps)/len(sets)+(area[3] > 0))
            self._turns = layout, sets, left, int(np.clip(self._work/max(1., work), len(sets), total))
        _, sets, left, parts = self._turns
        part = i*parts//total
        turn = part % len(sets)
        mine = sorted(sets[turn])
        share = total/sum(j*parts//total % len(sets) == turn for j in range(total))
        lamps, maps = lamps[mine+left].copy(), maps[mine]
        lamps[:len(mine), 2, :3] *= share
        # Each look comes from another point of the lamp. What lies between them is softened.
        looks = len(range(turn, parts, len(sets)))
        at = part//len(sets)
        u, v, w = ((at+1)*np.array([.7548777, .5698403, .6180340])+.5) % 1 if looks > 1 else (.5, 0, 0)
        z = 2*w-1
        ball = np.array([np.sqrt(1-z*z)*np.cos(6.2831853*v), np.sqrt(1-z*z)*np.sin(6.2831853*v), z])*(u*looks % 1)**(1/3)*.9*(looks > 1)
        views, first = [], 0
        for k in (*range(len(mine)), *([LAMPS] if area[3] > 0 else [])):
            if k == LAMPS:
                point, aim, size = np.array(area[:3])+ball*area[3], None, 6
            else:
                point = lamps[k, 0, :3]+(lamps[k, 1, :3]-lamps[k, 0, :3])*u+ball*lamps[k, 0, 3]
                aim, size = (lamps[k, 3] if maps[k] == 1 else None), maps[k]
            shade[k] = *point, first
            ways = [(aim[:3].astype(float), 1.04*np.sqrt(1-aim[3]**2)/aim[3])] if aim is not None else \
                   [(np.eye(3)[a]*side, 1.06) for a in range(3) for side in (1, -1)]
            views += [(first+j, point.astype(float), *way) for j, way in enumerate(ways)]
            first += size
        spheres, near = geometry.spheres, .02
        points = [p for j, p, *_ in views]
        far = 1.01*max(1., max(float((np.linalg.norm(spheres[geometry.shades, :3]-p, axis=1)+spheres[geometry.shades, 3]).max(initial=1)) for p in points)) if points else 1.
        columns = self._lamp_atlas(len(views))
        shades = columns, 1/np.sqrt(looks), near, far
        now = at, looks, len(mine), id(geometry), lamps.tobytes(), area
        if self._lamplit != now:
            self._lamplit = None
            ctx, side = self.ctx, self._lamp_side
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.lamp_target.use()
            self.lamp_target.clear(depth=1)
            for j, point, way, wide in views:
                right, up = _axes(way)
                light = np.zeros((4, 4))
                light[:3, :3] = right/wide, up/wide, way*(far+near)/(far-near)
                light[3, :3] = way
                light[:, 3] = -light[:, :3] @ point
                light[2, 3] -= 2*far*near/(far-near)
                to, reach = spheres[:, :3]-point, spheres[:, 3]
                deep = to @ way
                inside = (deep > near-reach) & (np.maximum(abs(to @ right), abs(to @ up))-wide*deep < reach*np.sqrt(1+wide*wide))
                ctx.viewport = side*(j % columns), side*(j//columns), side, side
                self._cast(geometry, geometry.shades, inside, light)
            self._lamplit = now
        return lamps, shade, shades

    def _draw(self, geometry, main, reflected, i, total, sky_key):
        ctx, programs = self.ctx, self.programs
        self.view_buffer.bind_to_uniform_block(0)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow.use(0)
        self.slopes.use(1)
        if self.lamp_maps is not None:
            self.lamp_maps.use(UNITS["lampMap"])
        if geometry.palette_keys:
            self._palette.use(UNITS["paletteMap"])
        behind = ~geometry.glass

        def draw_view(target, size, values, mirror, chosen, *, seen=0, fresh=True):
            target.use()
            self.view_buffer.write(values.tobytes())
            for name in ("sky", "surface", "surface paint"):
                if name in programs:
                    _set(programs[name], "targetSize", size)
                    _set(programs[name], "seen", seen)
            if fresh:
                target.clear(0, 0, 0, 0, depth=1)
                if not self._sky_last:
                    ctx.disable(gl.DEPTH_TEST)
                    self.empty.render(vertices=3)
            ctx.enable(gl.DEPTH_TEST)
            mirror.use(2)
            self._render("surface", geometry, chosen)
            if fresh and self._sky_last:
                # Shade the sky only where no surface wrote depth. Keep custom
                # skies in their original pass so hooks still see the same z.
                ctx.depth_func = "=="
                self.empty.render(vertices=3)
                ctx.depth_func = "<"

        mirrored = self.dummy
        if reflected is not None:
            texture, target = self._mirror_target()
            draw_view(target, texture.size, reflected, self.dummy, np.ones(len(behind), bool))
            mirrored = texture
        if self._screen and (sky_key is None or self._sky_key != sky_key):
            self._sky_key = None
            self.sky_target.use()
            _set(programs["sky"], "targetSize", self.sky_panorama.size)
            _set(programs["sky"], "panorama", 1)
            self.view_buffer.write(main.tobytes())
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            _set(programs["sky"], "panorama", 0)
            self.sky_panorama.build_mipmaps()
            self._sky_key = sky_key
        draw_view(self.camera_target, self._size, main, mirrored, behind)
        looking = geometry.glass | geometry.shiny
        raster_looking = not self._screen and looking.any()
        if raster_looking:
            # Resolve the opaque color and depth before measuring glass.
            # Both glass thickness and the later refraction use this depth.
            picture, depth, target, _ = self._seen_target()
            ctx.copy_framebuffer(target, self.camera_target)
            depth.use(UNITS["depthMap"])
        if geometry.glass.any():
            if not hasattr(self, "thick_target"):
                self.thick = self._keep(ctx.texture(self._size, 2, dtype="f4"))
                self.thick_target = self._keep(ctx.framebuffer([self.thick]))
            self.thick_target.use()
            self.thick_target.clear()
            if self._screen:
                self.depth.use(UNITS["depthMap"])
            self.view_buffer.write(main.tobytes())
            ctx.enable_only(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            self._render("thick", geometry, geometry.glass)
            ctx.enable_only(gl.DEPTH_TEST)
            self.thick.use(UNITS["thickMap"])
        if raster_looking:
            picture.build_mipmaps()
            picture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            picture.use(UNITS["litMap"])
            ctx.depth_func = "<="
            draw_view(self.camera_target, self._size, main, mirrored, looking, seen=1, fresh=False)
            ctx.depth_func = "<"
        if self.resolved is not None:
            ctx.copy_framebuffer(self.resolved, self.camera_target)
        ctx.disable(gl.DEPTH_TEST)
        if self._screen:
            # Compose directly into the background on glass frames. Allocate
            # it on first use, since a later pose can introduce glass.
            glass = geometry.glass.any()
            if glass and self.behind is None:
                self.behind = self._keep(ctx.texture(self._size, 4, dtype="f2"))
                self.behind.repeat_x = self.behind.repeat_y = False
                self.behind_target = self._keep(ctx.framebuffer([self.behind]))
            steps = ["light", "ao", "ssr"] + (["gi"] if self._screen >= 2 else []) + ["compose"]
            self._screen_passes(steps, background=glass)
            if glass:
                self.behind.build_mipmaps()
                draw_view(self.camera_target, self._size, main, mirrored, geometry.glass, fresh=False)
                ctx.disable(gl.DEPTH_TEST)
                self.behind.use(2)
                self._screen_passes(["ssr", "compose"], glass=1)
            if len(geometry.sizes) and i + 1 == total:
                # Studio reads this to warn when lighting passes had no geometry.
                self._device["ray_pass_frames"] += 1
        image = self.color
        if main[22, 1] > 0:
            if self._custom:
                # A supplied air pass may discard fragments. Preserve the
                # original picture underneath it in that case.
                picture, _, target, finished = self._seen_target()
                ctx.copy_framebuffer(target, finished)
            else:
                picture = self.color
                image, finished = self._air_target()
            if "air" not in programs:
                self.vaos["air"] = self._keep(ctx.vertex_array(self._program("air"), []))
            picture.use(UNITS["litMap"])
            self.depth.use(UNITS["depthMap"])
            finished.use()
            self.vaos["air"].render(vertices=3)
        if "integrate" in programs:
            self.mean_target.use()
            # The first built-in sample covers the whole target. Later
            # samples add to it. A custom shader may discard fragments.
            if i == 0 and self._custom:
                self.mean_target.clear(0, 0, 0, 0)
            if i or self._custom:
                ctx.enable(gl.BLEND)
                ctx.blend_func = gl.ONE, gl.ONE
            image.use(3)
            self.vaos["integrate"].render(vertices=3)
            ctx.disable(gl.BLEND)
            image = self.mean
        if i + 1 < total:
            return None
        if "highlights" in programs:
            self.glow_target.use()
            image.use(3)
            self.vaos["highlights"].render(vertices=3)
            self.glow.build_mipmaps()
            self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            self.glow.use(4)
        elif self._film:
            self.dummy.use(4)
        self.output.use()
        image.use(3)
        self.post_vao.render(vertices=3)
        if not self._custom:
            pixels = np.empty((self.height, self.width, 3), np.uint8)
            self.output.read_into(pixels, components=3, alignment=1)
            return pixels
        # A custom post pass can depend on native gl_FragCoord or ndc.
        raw = self.output.read(components=3, alignment=1)
        return np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()

    def _screen_passes(self, steps, glass=0, background=False):
        ctx = self.ctx
        for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient), (8, self.normals),
                         (9, self.material), (10, self.mirror_term), (4, self.hook), (3, self.lean)):
            t.use(unit_)
        for name in steps:
            _set(self.programs[name], "glass", glass)
            if name == "ao":
                self.lit.build_mipmaps()
                self.lit.use(14)
            if name == "compose":
                for unit_, t in ((11, self.occlusion), (12, self.reflections), (13, self.bounce or self.dummy),
                                 (15, self.sky_panorama)):
                    t.use(unit_)
            target = self.behind_target if background and name == "compose" else self.screen_targets[name]
            target.use()
            self.vaos[name].render(vertices=3)
