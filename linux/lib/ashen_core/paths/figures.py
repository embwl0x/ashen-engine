"""Light on people along real paths.

rays.slang takes the place of what a picture alone cannot know. Skin, eyes and cloth need more: light that goes under
and through them and finds the lids, the lips and the folds. In a pose with a figure, OpenGL says what every surface
of those is (the "surface ... paths" programs, ASHEN_TRACED in core.glsl), Vulkan follows the light from those
surfaces (paths.slang), and the finished linear picture of the figures is added to the mean of the subframes, which
leaves them out. The structures made here hold the whole scene, so rays.slang walks them too.
"""
import math

import moderngl as gl
import numpy as np

from . import interop
from .engine import open_sky, passed_by
from .pathtracer import CASTS, CLOTH, EYE, FAR, FORE, MOUTH, SEEN, SKIN, SKIN_KIND, THING, PathTracer

# Attachments of the G-buffer of one subframe and what each holds, as paths.slang reads them.
LAYERS = (("own", "f2"), ("where", "f4"), ("colour", "f2"), ("ways", "f4"), ("round", "f4"), ("shares", "f2"))
PANORAMA = (1024, 512)
# The card packs the layers of the G-buffer as floats into one buffer, one after another, to be handed over as one.
# Units and binding are ones nothing else uses then.
PACK_UNIT, PACK_BINDING = 30, 12
KINDS_UNIT = 31         # where each dot of the G-buffer is, and in w what kind of surface
PACK = """#version 430
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = %d) uniform sampler2D layer_;
layout(std430, binding = %d) writeonly buffer Packed { vec4 dots[]; };
uniform uint first;
layout(binding = %d) uniform sampler2D kinds_;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy), size = textureSize(layer_, 0);
    if (at.x >= size.x || at.y >= size.y) return;
    // Only skin, eyes, cloth and mouths are handed on, all else is left black.
    vec4 dot_ = texelFetch(kinds_, at, 0).w < 1.5 ? vec4(0.0) : texelFetch(layer_, at, 0);
    dots[first + uint(at.y * size.x + at.x)] = dot_;
}
""" % (PACK_UNIT, PACK_BINDING, KINDS_UNIT)


def _linear(rgb):
    return np.power(np.clip(rgb, 0, None), 2.2)


def _plain(vertices):
    """Normals, colours and others of rows, as far as their finish says them."""
    rows = len(vertices)
    finish = vertices[:, 9:12]
    x, z = finish[:, 0], finish[:, 2]
    normals = vertices[:, 3:6].astype("f4")
    colours = np.zeros((rows, 4), "f4")
    colours[:, :3] = vertices[:, 6:9]
    others = np.zeros((rows, 4), "f4")
    others[:, 1] = np.clip(vertices[:, 13], 0, None)

    # Plain surfaces say their roughness and metal. A figure (z below zero) is rough as its part says.
    figure = z < 0
    flesh = figure & (z > -2.5)
    colours[:, 3] = np.where(figure, np.where(flesh, .48, np.where(z > -3.5, .6, np.where(z > -4.5, .08, .85))), np.clip(x, 0, 1))
    # Two more means that the shot chose it over the pictures of its model, as core.glsl reads it.
    metal = np.where(finish[:, 1] > 1.5, finish[:, 1] - 2, finish[:, 1])
    others[:, 0] = np.where(figure, 0, np.clip(metal, 0, 1))
    others[:, 2] = np.where(flesh, .027, .04)
    return normals, colours, others


ORBIT = 0.08        # how far about an eyeball its face goes, metres


def _welded(points):
    """A number for every corner, the same for those that lie together, or a seam would part a mesh."""
    cells = np.rint(points * 2e4).astype(np.int64) + (1 << 20)
    return np.unique(cells[:, 0] << 42 | cells[:, 1] << 21 | cells[:, 2], return_inverse=True)[1].ravel()


def _joined(points, triangles):
    """A number for each triangle, the same for all that hang together by their corners."""
    used, named = np.unique(triangles, return_inverse=True)
    named = _welded(points[used])[named.ravel()].reshape(-1, 3)
    up = np.arange(named.max() + 1)
    while True:
        roots = up[named]
        if (roots == roots[:, :1]).all():
            return roots[:, 0]
        np.minimum.at(up, roots.ravel(), np.repeat(roots.min(1), 3))
        while not np.array_equal(up, up[up]):
            up = up[up]


def _face(points, eyes, skin, hair):
    """Which of the triangles `skin` and `hair` are of the face round the eyeballs `eyes`: lids, brow, nose and cheek,
    which hang together with the lids close by, and lashes and brows. What is held or hangs before an eye does not."""
    points = points - points[eyes[0, 0]]

    def within(triangles, centre, reach):
        """Which of the triangles lie wholly within reach of the centre. By one corner first, which is far quicker."""
        close = np.flatnonzero((np.abs(points[triangles[:, 0]] - centre) < reach).all(1))
        return close[(np.linalg.norm(points[triangles[close]] - centre, axis=2) < reach).all(1)]

    of_skin, of_hair = np.zeros(len(skin), bool), np.zeros(len(hair), bool)
    balls = _joined(points, eyes)
    for ball in np.unique(balls):
        own = points[eyes[balls == ball]].reshape(-1, 3)
        centre = (own.min(0) + own.max(0)) / 2
        radius = np.ptp(own, axis=0).max() / 2
        of_hair[within(hair, centre, ORBIT + radius)] = True
        inside = within(skin, centre, ORBIT + radius)
        if len(inside):
            piece = _joined(points, skin[inside])
            lids = np.unique(piece[(np.linalg.norm(points[skin[inside]] - centre, axis=2) < radius + .004).any(1)])
            of_skin[inside[np.isin(piece, lids)]] = True
    return of_skin, of_hair


class _Laid:
    """What _lay_out made of a pose, and what tells whether the next one is laid out the same."""

    def __init__(self, shape, parts, triangles, groups, slices):
        self.shape, self.parts, self.triangles, self.groups = shape, parts, triangles, groups
        self.slices = slices            # (corners in the index, first in the triangles, count) of each chunk

    def holds(self, index):
        """Whether the index still has the corners the triangles were made of. It is written over in place."""
        if index is None or self.triangles is None:
            return True
        corners = self.triangles.reshape(-1)
        return all(np.array_equal(index[which], corners[at:at + n]) for which, at, n in self.slices)


class Figures:
    """The part of one Renderer that follows light along paths on its figures."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.tracer = PathTracer()
        self.scene = None           # gathered rows of a pose, until they are on the card
        self.hand = None            # hands the G-buffer of each subframe to Vulkan
        self.pixels = self.packer = None    # the buffer of OpenGL the G-buffer is packed in for that, and what packs it
        self.laid = None            # what of the last gathered pose stays while its parts do, see _lay_out
        self.painted = {}           # mean colours of the pictures of the last gathered pose
        self.eye = np.zeros(3)
        self.origin = np.zeros(3)
        self.target = None
        self.sky_key = None

    def close(self):
        """With the OpenGL context current."""
        self.tracer.close()
        if self.hand is not None:
            self.hand.close()
        self.hand = self.laid = None
        self.painted = {}

    # --- the scene

    def gather(self, geometry):
        """Read the rows of a pose before they leave the processor."""
        # Places are kept near the eye, as OpenGL draws them.
        origin = np.rint(np.asarray(self.eye, float) / 16) * 16
        vertices = geometry.vertices
        rows = len(vertices)
        normals, colours, others = _plain(vertices)
        kinds = np.full(rows, THING, "f4")
        finish = vertices[:, 9:12]

        laid = self._lay_out(geometry, rows)
        painted = {}
        for k, life, own in laid.parts:
            paint = geometry.paints[geometry.paint[k]] if geometry.paint is not None and geometry.paint[k] >= 0 else None
            if life == 0:
                part = np.rint(-finish[own, 2])
                skin = ((part == 1) | (part == 2)) & ~((finish[own, 0] < 0) & (np.abs(finish[own, 2] + 2.43) < .065))
                for where, kind, rough, mirror in ((skin, SKIN_KIND, .48, .027), (part == 5, CLOTH, .85, .03)):
                    at = own[where]
                    kinds[at], colours[at, 3], others[at, 0], others[at, 2] = kind, rough, 0, mirror
            if life == 1:
                x, z = finish[own, 0], finish[own, 2]
                mouth = (x < 0) & ((np.abs(z + 9.43) < .065) | (np.abs(z + 2.43) < .065))
                kinds[own] = np.where(mouth, MOUTH, SKIN_KIND)
                colours[own, 3] = np.where(mouth, .2, .48)
                others[own, 0] = 0
                others[own, 2] = np.where(mouth, .05, .027)
            elif life == 2:
                kinds[own] = EYE
                colours[own, 3], others[own, 0], others[own, 2] = .08, 0, .027
            elif life == 3:
                # The normal of a strand runs along it. Bounced light meets its flat ribbon.
                normals[own] = 0
                colours[own, 3], others[own, 0], others[own, 2] = .6, 0, .04
            elif life == 4:
                kinds[own] = CLOTH
                colours[own, 3], others[own, 0], others[own, 2] = .85, 0, .03
            if paint is not None:
                picture = paint.pictures[0]
                if picture is not None and not isinstance(picture, tuple):
                    colours[own, :3] *= self._mean_colour(paint, picture, painted)
                colours[own, :3] *= np.asarray(paint.numbers[:3], "f4")
        self.painted = painted
        self.origin = origin
        if laid.triangles is None:
            self.scene = None
            return
        points = np.empty((rows, 4), "f4")
        points[:, :3] = vertices[:, :3].astype("f4") - origin.astype("f4")     # whole multiples of 16, exact in float32
        points[:, 3] = others[:, 0]
        # Water and wet floors show a mirrored view, which rays.slang cannot give off screen.
        points[(vertices[:, 12] > 0) & (finish[:, 2] >= 0), 3] = -1
        self.scene = points, normals, colours, others, kinds, laid.triangles, laid.groups

    def _lay_out(self, geometry, rows):
        """What of a pose stays while its parts and their corners do: the triangles of the rays in groups of one mask,
        and for every part met (its number, kind of life and rows). Poses of a shutter and frames of a shot mostly
        share all of it."""
        index, starts, sizes = geometry.index, geometry.starts, geometry.sizes
        kind_of = np.zeros(len(starts), int)
        for key, mask in geometry.life.items():
            kind_of[mask] = int(key.split()[0])
        casts = geometry.solid
        # Rays pass glass, smoke and pictures of light by, as they do among things without figures.
        passed = passed_by(geometry) | geometry.glass | geometry.light | geometry.smoky
        shape = (rows, index is None, *(np.asarray(a).tobytes() for a in
                                        (starts, sizes, passed, casts, kind_of)))
        laid = self.laid
        if laid is not None and laid.shape == shape and laid.holds(index):
            return laid
        self.laid = None                # the old triangles go before the new are made
        chunks_of, met, whole = [], [], True
        for k, (start, size) in enumerate(zip(starts, sizes)):
            # What rays pass by (traced=False, such as the bulb of a lamp) is seen, but no path meets it.
            if size < 3 or passed[k]:
                continue
            corners = index[start:start + size] if index is not None else np.arange(start, start + size)
            corners = np.asarray(corners, "u4")
            life = int(kind_of[k])
            dressed = np.rint(-geometry.vertices[corners, 11])
            mask = SEEN | (CASTS if casts[k] else 0) | (SKIN if life == 1 or not life and ((dressed == 1) | (dressed == 2)).any() else 0)
            whole &= len(corners) % 3 == 0
            count = len(corners) // 3 * 3
            chunks_of.append((mask, life, int(start), corners[:count]))
            met.append((k, life, np.unique(corners)))
        # Light round an eye treats the face about it apart: it goes in without FAR and FORE, as the eyes themselves do.
        gathered = {life: [c.reshape(-1, 3) for _, of, _, c in chunks_of if of == life] for life in (1, 2, 3)}
        eyes, skin, hair = (np.concatenate(gathered[life]) if gathered[life] else np.zeros((0, 3), "u4") for life in (2, 1, 3))
        of_skin, of_hair = np.zeros(len(skin), bool), np.zeros(len(hair), bool)
        if len(eyes):
            of_skin, of_hair = _face(np.asarray(geometry.vertices[:, :3], float), eyes, skin, hair)
        found, done = {}, {1: 0, 3: 0}
        for mask, life, start, corners in chunks_of:
            size = len(corners) // 3
            if life == 2:
                face = np.ones(size, bool)
            elif life in done:
                face = (of_skin if life == 1 else of_hair)[done[life]:done[life] + size]
                done[life] += size
            else:
                face = np.zeros(size, bool)
            for of, bits in ((face, mask), (~face, mask | FAR | (FORE if mask & CASTS else 0))):
                if of.all():
                    found.setdefault(bits, []).append((slice(start, start + size * 3), corners))
                elif of.any():
                    picked = (3 * np.flatnonzero(of)[:, None] + np.arange(3)).ravel()
                    found.setdefault(bits, []).append((start + picked, corners[picked]))
        triangles, groups, slices, at = None, [], [], 0
        if found:
            ordered = sorted(found.items())
            triangles = np.concatenate([chunk for _, chunks in ordered for _, chunk in chunks]).reshape(-1, 3)
            for mask, chunks in ordered:
                begun = at
                for which, chunk in chunks:
                    slices.append((which, at, len(chunk)))
                    at += len(chunk)
                groups.append((begun // 3, (at - begun) // 3, mask))
        self.laid = _Laid(shape if whole else None, met, triangles, groups, slices)
        return self.laid

    def _mean_colour(self, paint, picture, painted):
        """The mean linear colour of a picture of a paint. It is taken once while the picture stays, told as the
        renderer tells its textures apart: a picture that can be written to belongs to its paint."""
        key = id(picture), id(paint) if picture.flags.writeable else None
        held = painted.get(key) or self.painted.get(key)
        if held is None:
            held = picture, paint, _linear(picture[..., :3].reshape(-1, 3)[::7] / 255).mean(0).astype("f4")
        painted[key] = held
        return held[2]

    def upload(self):
        """Put the gathered pose on the card."""
        if self.scene is not None:
            self.tracer.scene(*self.scene)
            self.scene = None       # the card has it, and the rows are large

    def structures(self):
        """What rays.slang walks, about self.origin."""
        tracer = self.tracer
        return dict(scene=tracer.tlas, positions=tracer.positions, colours=tracer.shown, corners=tracer.indices)

    # --- one subframe

    def _targets(self):
        r = self.renderer
        if self.target is None:
            ctx, size = r.ctx, r._size
            textures = []
            for _, dtype in LAYERS:
                t = r._keep(ctx.texture(size, 4, dtype=dtype))
                t.filter = gl.NEAREST, gl.NEAREST
                t.repeat_x = t.repeat_y = False
                textures.append(t)
            self.depth = r._keep(ctx.depth_texture(size))
            self.textures = textures
            self.target = r._keep(ctx.framebuffer(textures, self.depth))
            self.sky_only = r._keep(ctx.framebuffer([textures[0]], self.depth))
            self.image = r._keep(ctx.texture(size, 4, dtype="f4"))
            self.image.filter = gl.NEAREST, gl.NEAREST
            self.panorama = r._keep(ctx.texture(PANORAMA, 4, dtype="f4"))
            self.panorama_target = r._keep(ctx.framebuffer([self.panorama]))
            vertex = "sky.vert" if r._sky_last else "screen.vert"
            r.vaos["sky paths"] = r._keep(ctx.vertex_array(r._program("sky paths", vertex, "sky.frag"), []))
        return self.target

    def _sky(self, main, panels):
        """The sky around the eye without the sun's disc, and the same with the studio panels."""
        from ..renderer import _set
        r = self.renderer
        key = main[13:17].tobytes(), main[18, :2].tobytes(), panels.tobytes()
        if key == self.sky_key:
            return
        program = r.programs["sky paths"]
        r.view_buffer.write(main.tobytes())                 # the sky reads its colours from the view
        _set(program, "openSky", open_sky(main, panels))
        pictures = []
        for count in ([0, len(panels) // 3] if len(panels) else [0]):
            self.panorama_target.use()
            r.ctx.disable(gl.DEPTH_TEST)
            _set(program, "targetSize", PANORAMA)
            _set(program, "panorama", 1)
            _set(program, "panelCount", count)
            if count:
                _set(program, "panels", [tuple(p) for p in np.vstack((panels, np.zeros((48 - len(panels), 4))))])
            r.vaos["sky paths"].render(vertices=3)
            _set(program, "panorama", 0)
            pictures.append(np.frombuffer(self.panorama.read(), "f4").reshape(PANORAMA[1], PANORAMA[0], 4).copy())
        self.tracer.sky(pictures[0], pictures[1] if len(pictures) > 1 else None)
        self.sky_key = key

    def _gbuffer(self, geometry, main):
        from ..renderer import AT, _set
        r = self.renderer
        ctx = r.ctx
        target = self._targets()
        sky = r.vaos["sky paths"]
        r.view_buffer.write(main.tobytes())
        for name, program in r.programs.items():
            if name.endswith(" paths"):
                _set(program, "targetSize", r._size)
                _set(program, "seen", 0)
                _set(program, "shining", 0)
        target.use()
        target.clear(0, 0, 0, 0, depth=1)
        if not r._sky_last:
            self.sky_only.use()
            ctx.disable(gl.DEPTH_TEST)
            sky.render(vertices=3)
        target.use()
        ctx.enable(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        r.dummy.use(2)
        # Glass stays: where it stands before a figure, the dot is not one of a figure to the paths, and rays light it
        # as they light a thing. Smoke and light are left out, and put over the figure by the finish.
        r._render("surface paths", geometry, ~(geometry.light | geometry.smoky))
        if r._sky_last:
            self.sky_only.use()
            ctx.depth_func = "=="
            sky.render(vertices=3)
            ctx.depth_func = "<"
        ctx.disable(gl.DEPTH_TEST)
        layer = r.width * r.height
        if self.pixels is None:
            self.packer = r._keep(ctx.compute_shader(PACK))
            self.pixels = r._keep(ctx.buffer(reserve=len(LAYERS) * layer * 16))
        self.pixels.bind_to_storage_buffer(PACK_BINDING)
        self.textures[1].use(KINDS_UNIT)
        for k, texture in enumerate(self.textures):
            texture.use(PACK_UNIT)
            self.packer["first"].value = k * layer
            self.packer.run(-(-r.width // 8), -(-r.height // 8))
        ctx.memory_barrier()
        self._hand_over(len(LAYERS) * layer * 16)
        self.tracer.take(self.hand, main[AT.origin, :3].astype(float) - self.origin)

    def _hand_over(self, size):
        """Put `size` bytes of the packed G-buffer where Vulkan reads them."""
        spy, device = self.tracer.spy, self.tracer.device
        if self.hand is None:
            self.hand, why = interop.transport(spy, device, self.renderer.ctx)
            self.renderer._device["paths_figures_handover"] = "shared memory" if why is None else f"copied: {why}"
        try:
            self.hand.fill(self.pixels, size)
        except interop.Unshared as exc:
            self.hand.close()
            self.hand = interop.Copied(spy, device)
            self.renderer._device["paths_figures_handover"] = f"copied: {exc}"
            self.hand.fill(self.pixels, size)

    def draw(self, scene, geometry, main, panels, i, total, paths):
        """Follow the light for one subframe, with its share of the `paths` of a dot."""
        from ..renderer import AT, _path_range
        r = self.renderer
        self.upload()
        width, height = r._size
        self.tracer.target(width, height)
        self._targets()
        self._sky(main, panels)
        self._gbuffer(geometry, main)
        count, first = _path_range(paths, total, i)
        eye = main[AT.eye, :3].astype(float) + main[AT.origin, :3] - self.origin
        matrix = main[:4].T.astype(float)
        sun = main[13, :3].astype(float)
        beam = main[13, 3] * main[14, :3].astype(float)
        # core.glsl takes the light from all around by the ambient of the shot, of which .39 leaves the sky as it
        # shows. A natural sky says how strong it is itself.
        lift = 1.0 if main[-1, 0] > 0 else max(0.0, float(main[14, 3])) / .39
        area = main[21].astype(float)
        lamps = np.asarray(getattr(scene, "lamps", ()), float).reshape(-1, 4, 4).copy()
        if len(lamps):
            lamps = lamps[lamps[:, 2, :3].any(axis=1)]
            lamps[:, :2, :3] -= self.origin
        if area[3] > 0:
            # A round lamp takes the place of the sun.
            at = np.array(area[:3], float)
            made = np.zeros((1, 4, 4))
            made[0, 0] = *(at - self.origin), area[3]
            made[0, 1] = *(at - self.origin), 0
            made[0, 2, :3] = beam
            made[0, 3] = 0, 0, 0, -1
            lamps = np.concatenate((lamps, made))
            beam = np.zeros(3)
        self.tracer.lamps(lamps.reshape(-1, 16))
        radius = math.radians(max(getattr(scene, "softness", .27), .01))
        fog, fog_color = float(main[15, 3]), _linear(main[15, :3].astype(float))
        self.tracer.walk(first, count, paths, eye=eye, fine=2 / (np.linalg.norm(matrix[1, :3]) * height),
                         sun=sun, sunCap=1 - math.cos(radius), beam=beam,
                         most=1.2 * math.sqrt(paths) / float(main[18, 3]), fog=fog, fogColor=fog_color, lift=lift,
                         openSky=open_sky(main, panels))

    def picture(self, main, paths):
        """The linear picture of the figures from all the subframes drawn, as a texture."""
        fog, fog_color = float(main[15, 3]), _linear(main[15, :3].astype(float))
        self.image.write(self.tracer.settle(paths, fog=fog, fogColor=fog_color).astype("f4").tobytes())
        return self.image
