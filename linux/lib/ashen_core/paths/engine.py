"""Ray tracing inside the renderer.

OpenGL draws the picture as for lighting=gi. Its surfaces are drawn twice: from the first picture rays find how
much of the sun each dot sees, and the second is lit with that in place of the shadow maps. In place of its three screen-space passes (ao.frag, gi.frag, ssr.frag)
Vulkan follows rays through the whole scene (rays.slang) and writes the same textures, so compose.frag and all after
it stay as they are. The picture of one subframe goes over through interop.py. The geometry is the same rows that
OpenGL draws, gathered before they leave the processor.

A pose with a person goes through figures.py. On the skin, eyes, cloth and mouths of sculpted people, and on the skin
and clothes of dressed ones, it follows light along whole paths. The rest of a person, and animals with their coats,
are lit by rays.slang as other things are, and the structures made for the paths are the ones rays.slang walks.

Poses that rays cannot follow keep the screen-space passes, and that is said.
"""
import moderngl as gl
import numpy as np
from studio.flatten import _plant
from studio.threads import batches, together

from . import interop
from .tracer import Tracer

# The card packs the picture as floats into one buffer, the layers of rays.slang one after another, to be handed over
# as one. Units and binding are ones nothing else uses.
LAYERS = 4
# Units for packing. The screen passes bind theirs there only after the rays are done.
PACK_UNITS, PACK_BINDING = (11, 12, 13), 12
# Where core.glsl reads what each dot sees of the sun. No other picture of a surface is bound there.
SHADE_UNIT = 28
# The shade of the clouds is asked where the camera looks, no farther than this in metres. It may aim at the horizon.
AIM = 100.0
PACK = """#version 430
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = %d) uniform sampler2D first_;
layout(binding = %d) uniform sampler2D second_;
layout(binding = %d) uniform sampler2D third_;
layout(std430, binding = %d) writeonly buffer Packed { vec4 dots[]; };
uniform int kind;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy), size = textureSize(first_, 0);
    if (at.x >= size.x || at.y >= size.y) return;
    vec4 a = texelFetch(first_, at, 0), b = texelFetch(second_, at, 0);
    // Light and depth. Normal and roughness. Colour and metalness. Sky light and whether compose.frag asks for a
    // mirror: a is the metalness, b.r the share of a guess and b.a, below zero, the weight of a whole mirror. Far below
    // zero it is skin under ASHEN_SKIN_LIGHT, whose numbers mean something else and which mirrors nothing by them.
    dots[kind * size.x * size.y + at.y * size.x + at.x] =
        kind == 0 ? vec4(a.rgb, b.r) : kind == 1 || kind == 2 ? a :
        vec4(a.rgb, b.a < -1.5 ? 0.0 : max(b.a > 0.0 ? texelFetch(third_, at, 0).a : b.r, -b.a));
}
""" % (*PACK_UNITS, PACK_BINDING)


NOTHING = "there is no surface for rays to meet"
MOVED = "a MOVE hook moves points on the card"
# Of a pose with a figure, what the paths on it cannot follow.
TOWNSFOLK = "people in a town are not traced yet"
BESIDE = "people beside glass, smoke or pictures of light are not traced yet"
ONCE = "people need more than one subframe to be traced"
OLDER = "the core.glsl of this shot is older than rays on people"
CARD = "parts bent on the card (ASHEN_CARD_HAIR, ASHEN_CARD_FACES) are not traced yet"
LAND = "people with water, rain, snow, wet streets, fire, smoke or fog about them are not traced yet"
AMONG = "people among plants outside a town are not traced yet"
UNMET = "no surface of this shot is met by rays"


def figured(geometry):
    """Whether this geometry holds a figure: parts lit as living ones, or a finish below zero on its points."""
    return bool(geometry.life) or _figures(geometry)


def _outdoors(scene):
    """Whether water, weather or anything natural is about. Paths on figures show nothing of it yet."""
    atmosphere = getattr(scene, "atmosphere", ())
    if len(atmosphere) > 11 and float(atmosphere[10, 2]) > 0:
        return True
    # Water, weather and what hangs in the air are laid out later, as studio/render.py asks for them.
    state = getattr(scene, "world", None) or {}
    return bool(hasattr(scene, "_nature") or state.get("rain") or state.get("snow") or state.get("wet"))


def geometry_reason(renderer, geometry):
    """Why rays cannot follow this pose, or None. Reads the rows, so ask before they are freed."""
    if not len(geometry.starts):
        return NOTHING
    if not renderer._stays:
        return MOVED
    # What the card bends is only there.
    if geometry.card:
        return CARD
    town = geometry.city is not None or bool(geometry.batches)
    if figured(geometry):
        if geometry.outdoors:
            return LAND
        if geometry.grow is not None and not town:
            return AMONG
        if town:
            return TOWNSFOLK
        if geometry.glass.any() or geometry.light.any() or geometry.smoky.any():
            return BESIDE
        if renderer._subframes < 2:
            return ONCE
        if "gPlace" not in renderer._parts["surface.frag"]:
            return OLDER
    if not _met(geometry).any():
        return UNMET
    return None


def _plants(geometry):
    """The ranges that are grown plants."""
    return geometry.grow if geometry.grow is not None else np.zeros(len(geometry.starts), bool)


def _casts(geometry):
    """The ranges whose shadows rays find. The leaves of a plant are cut and stirred on the card, and rays meet their
    cards whole and at rest: what bounces and mirrors takes them so, their shadows stay with the maps."""
    return geometry.solid & ~_plants(geometry)


def _moved(geometry):
    """How many corners the parts that move have. Those of a town that is kept on the card come after them."""
    return len(geometry.index) if geometry.index is not None else len(geometry.vertices)


def _figures(geometry):
    """Whether a figure stands here. A town writes numbers of its own, below zero too, where a figure has its mark."""
    below = geometry.vertices[:, 11] < 0
    if geometry.city is not None and below.any():
        town = np.repeat(geometry.city, geometry.sizes)[:_moved(geometry)]
        below[geometry.index[:len(town)][town] if geometry.index is not None else np.flatnonzero(town)] = False
    return bool(below.any())


def scene_reason(scene, known):
    """What geometry_reason would say of a scene, from its objects alone, before a point of them is laid out. A shot
    is asked about all of its moments before any is drawn. `known` keeps what was found of each surface."""
    people = met = beside = plants = town = False
    for item in scene.objects:
        mesh = item.mesh
        kind = getattr(mesh, "alive", 0)
        town |= kind == 20
        people |= bool(kind) and kind != 20
        surface = getattr(mesh, "surface", None)
        # A figure says in the finish of its points what each is. Smoke and painted matter write their own there.
        if kind != 20 and surface is not None and not hasattr(mesh, "smoke") and not getattr(getattr(item, "material", None), "matter", 0):
            key = id(surface)
            if key not in known:
                known[key] = surface, bool((np.asarray(surface)[:, 5] < 0).any())        # held, so its id stays
            people |= known[key][1]
        if hasattr(item, "drawn") or hasattr(mesh, "rule"):       # a grown plant, met whatever else it says
            plants = met = True
            continue
        traced = getattr(item, "traced", True) or getattr(item, "casts_shadow", True)
        paint = getattr(mesh, "paint", None)
        glass = paint is None and getattr(getattr(item, "material", None), "transmission", 0) > 0
        light = paint is None and getattr(item, "light", False)
        beside |= glass or bool(light) or hasattr(mesh, "smoke")
        met |= bool(traced) and not (glass or light or hasattr(mesh, "smoke"))
    if not len(scene.objects):
        return NOTHING
    if people and _outdoors(scene):
        return LAND
    if people and plants and not town:
        return AMONG
    if people and town:
        return TOWNSFOLK
    if people and beside:
        return BESIDE
    return None if met else UNMET


def passed_by(geometry):
    """The ranges rays do not meet although they may be seen. The Mac keeps all that a shot says traced=False out of
    its rays, crowds too. Here what throws a shadow is met, or rays would lose it."""
    return geometry.untraced & ~geometry.casts


def _met(geometry):
    """The ranges rays meet. They pass through glass, smoke and pictures of light, which are drawn after, and
    pass a sheet of water by, whose waves are made on the card."""
    return (geometry.sizes >= 3) & ~(passed_by(geometry) | geometry.glass | geometry.light | geometry.smoky | geometry.waves)


def _linear(rgb):
    return np.power(np.clip(rgb, 0, None), 2.2)


def holes(geometry):
    """Whether a shadow here has holes, as that of lace or a leaf cut from a picture. Rays see such a part whole."""
    cut = geometry.caster_paint
    return cut is not None and bool(((cut >= 0) & geometry.solid).any())


def _town(positions, colours, vertices, own):
    """A town keeps numbers of its own beside its points: none of them is metal or water, and lamps, signs and the
    lights of cars shine. As citySurface of core.glsl reads them. A light below zero grows with the night."""
    positions[own, 3] = 0
    seed, mark = vertices[own, 9], vertices[own, 11]
    code = np.rint(np.abs(np.where(mark == -20, 13 / 128, mark)) * 128).astype(int)
    part, lens = code % 16, np.where(code % 16 == 13, code >> 7 & 31, 0)
    shines = np.where(part == 8, -7.0, np.where(part == 9, np.where(seed < 0, seed, -1.6), 0.0))
    for kind, colour, strength in ((5, (1, .90, .72), 11.0), (6, (1, .018, .006), 3.2), (7, (1, .3, .02), 3.0),
                                   (9, None, 1.6)):
        lit = lens == kind
        shines[lit] = -strength
        if colour:
            colours[own[lit], :3] = colour
    colours[own[shines != 0], 3] = shines[shines != 0]


def _grown(positions, colours, vertices, grown):
    """A plant keeps where a point lies along its leaf or bark where others keep metal and a finish, and its bark gets
    its colour from the shader. As the Mac gives a plant to rays: a leaf is no metal, and bark and painted branches
    have the mean colour of their recipe. `grown` marks the points of plants."""
    np.copyto(positions[:, 3], 0, where=grown)
    # Whole columns, as a meadow has millions of points and most of them are leaves, which keep their colour.
    bark = np.flatnonzero(grown & ((vertices[:, 11] >= 32) | (vertices[:, 11] == .5)))
    made = _plant(vertices[bark, 6:12])
    colours[bark, :3] = made[:, :3]
    positions[bark, 3] = made[:, 4]


def channel(sheets, swell):
    """Where a river lies, as the middle and the half lengths of its sheets along and across them, and how far below
    its level the trough of a wave can lie. The waves move water a little past the banks. Open water, which has no
    swell here, is taken to lie everywhere."""
    if swell is None or not sheets:
        return None
    corners = np.concatenate(sheets)[:, :2]
    along = sheets[0][1, :2] - sheets[0][0, :2]
    along = along / np.linalg.norm(along)
    axes = np.array((along, (-along[1], along[0])))
    spans = corners @ axes.T
    low, high = spans.min(0), spans.max(0)
    return axes, (low + high) / 2, (high - low) / 2 + 0.4 * swell + 0.01, swell + 0.35


def bed(river, origin):
    """The members of Params in rays.slang that say where rays start above water: along, across and trough."""
    if river is None:
        return dict(along=(0.0, 0.0, 0.0, 1.0), across=(0.0, 0.0, 0.0, 1.0), trough=1e30)
    axes, middle, reach, trough = river
    along, across = ((*axis, float(m - axis @ origin[:2]), float(r)) for axis, m, r in zip(axes, middle, reach))
    return dict(along=along, across=across, trough=trough)


DUSK = 0.5      # the sun power under which a shot passes into one without a sun


def sunless(main, panels):
    """How much of a shot without a sun this is, 0 to 1. In one with no sun, no sky of a place and no studio panels
    the sky of the shot is all the light from around, and rays take it as pathSky does on the Mac, from the horizon
    to the zenith and by the ambient, with no ground below. A sun under DUSK passes into that smoothly, so one that
    fades out draws no step."""
    if main[-1, 0] > 0 or len(panels):
        return 0.0
    t = min(max(float(main[13, 3]) / DUSK, 0.0), 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def rows(geometry):
    """(positions and metal, colours and light of their own, triangles, how many of them cast) of what rays meet,
    about an origin, and that origin. The triangles that cast shadows come first."""
    vertices, index, town = geometry.vertices, geometry.index, geometry.city
    moved, kept = _moved(geometry), len(vertices)
    if geometry.batches:
        vertices = np.concatenate([vertices[:, :20], *(batch.points for batch in geometry.batches)])
    origin = np.rint(vertices[::max(1, len(vertices) // 4096), :3].mean(0).astype(float) / 16) * 16
    triangles, casting = [], 0
    met, casts, plants = np.flatnonzero(_met(geometry)), _casts(geometry), _plants(geometry)
    order, parts = met[np.argsort(~casts[met], kind="stable")], []
    for k in order:
        start, size = geometry.starts[k], geometry.sizes[k]
        if start >= moved:
            corners = np.arange(start, start + size) - moved + kept
        else:
            corners = index[start:start + size] if index is not None else np.arange(start, start + size)
        parts.append(np.asarray(corners, "u4"))
    # A meadow has thousands of parts, so all plants are done at once, and before their pictures tint them.
    grown = np.zeros(len(vertices), bool)
    for k, corners in zip(order, parts):
        if plants[k]:
            grown[corners] = True
    positions = np.empty((len(vertices), 4), "f4")
    colours = np.empty((len(vertices), 4), "f4")

    # A forest has millions of points with many numbers each. They are read once, in pieces that stay near a core.
    def fill(piece):
        points, made, lit = vertices[piece], positions[piece], colours[piece]
        made[:, :3] = points[:, :3] - origin.astype("f4")           # whole multiples of 16, exact in float32
        metal = points[:, 10]
        # Two more means that the shot chose it over the pictures of its model, as core.glsl reads it.
        made[:, 3] = np.clip(np.where(metal > 1.5, metal - 2, metal), 0, 1)
        made[points[:, 12] > 0, 3] = -1                             # water and wet floors, which show a mirrored view
        lit[:, :3] = points[:, 6:9]                                 # linear already, as OpenGL draws them
        lit[:, 3] = np.clip(points[:, 13], 0, None)
        if grown[piece].any():
            _grown(made, lit, points, grown[piece])

    together(fill, batches(len(vertices)))
    for k, corners in zip(order, parts):
        if town is not None and town[k]:
            _town(positions, colours, vertices, np.unique(corners))
        paint = geometry.paints[geometry.paint[k]] if geometry.paint is not None and geometry.paint[k] >= 0 else None
        if paint is not None:
            # A ray past the edge of the picture meets the mean colour of a picture on a surface.
            own = np.unique(corners)
            picture = paint.pictures[0]
            if picture is not None and not isinstance(picture, tuple):
                colours[own, :3] *= _linear(picture[..., :3].reshape(-1, 3)[::7] / 255).mean(0).astype("f4")
            colours[own, :3] *= np.asarray(paint.numbers[:3], "f4")
        triangles.append(corners[:len(corners) // 3 * 3])
        casting += len(corners) // 3 if casts[k] else 0
    # Water at rest, last, among what throws no shadow: a mirror and the light from all around find it, and take the
    # sky or the ground there, as the picture does not have its mirrored view off screen.
    for sheet in geometry.sheets:
        first = len(positions)
        positions = np.concatenate((positions, np.column_stack((sheet - origin, np.full(4, -2.0))).astype("f4")))
        colours = np.concatenate((colours, np.zeros((4, 4), "f4")))
        triangles.append(np.array((0, 1, 2, 0, 2, 3), "u4") + first)
    return positions, colours, np.concatenate(triangles).reshape(-1, 3), casting, origin


class Along:
    """The part of one Renderer that traces rays."""

    outdoors = staticmethod(_outdoors)

    def __init__(self, renderer, paths):
        self.renderer = renderer
        self.paths = paths
        self.tracer = Tracer()
        self.why = None             # why rays cannot follow the pose that is loaded
        self.shaded = True          # whether rays find the shadows of the sun for it too
        self.soft = .27             # the radius of the sun in degrees, as the shot says
        self.scene = None           # gathered rows of a pose, until they are on the card
        self.level = -1e30          # of the lowest water with waves in that pose, in the world
        self.river = None           # where it lies, if it is a river
        self.origin = np.zeros(3)
        self.hand = None            # hands the picture of each subframe to Vulkan
        self.sampler = None         # reads the pictures as they are while they are packed
        self.pixels = self.packer = None    # the buffer of OpenGL the picture is packed in for that, and what packs it
        self.picture = None         # of the share of the sun each dot sees
        self.now = None             # the scene of the pose that is loaded next, and its eye
        self.eye = np.zeros(3)
        self.figures = None         # paths on figures (figures.py), once a pose has one
        self.figured = False        # whether the loaded pose has
        self.look = (0.0,) * 3, (0.0,) * 3      # the eye and the target of the camera, in the world
        self.shade = None           # what clouds leave of the sun where it looks, once it is read
        self.probe = None           # the view and the one dot that it is read with

    @property
    def total(self):
        # Every subframe sends at least one ray.
        return max(self.paths, self.renderer._subframes)

    def close(self):
        """With the OpenGL context current."""
        self.tracer.close()
        if self.figures is not None:
            self.figures.close()
        if self.hand is not None:
            self.hand.close()
        self.hand = None

    def gather(self, geometry):
        """Read the rows of a pose before they leave the processor."""
        self.why = geometry_reason(self.renderer, geometry)
        self.figured = not self.why and figured(geometry)
        if self.figured:
            if self.figures is None:
                from .figures import Figures
                self.figures = Figures(self.renderer)
            self.figures.eye = self.eye
            self.figures.gather(geometry)
        self.scene = None if self.why or self.figured else rows(geometry)
        self.level = min((float(sheet[:, 2].min()) for sheet in geometry.sheets), default=-1e30)
        self.river = channel(geometry.sheets, geometry.river)
        self.shaded = not self.why and not holes(geometry)

    def sees(self, camera, first):
        """Where a subframe looks from and to. What clouds leave of the sun is asked again for each picture, whose
        first subframe says so, and when the camera has moved: a pose may stay loaded over many of both."""
        look = tuple(map(float, camera.eye)), tuple(map(float, camera.target))
        if first or look != self.look:
            self.look, self.shade = look, None

    def _hand_over(self, kinds=LAYERS):
        """Pack what rays start from and put it where Vulkan reads it: self.hand holds it. `kinds` says how many
        of the layers are asked for; the others keep what they held."""
        r = self.renderer
        ctx = r.ctx
        size = LAYERS * r.width * r.height * 16
        if self.packer is None:
            self.packer = r._keep(ctx.compute_shader(PACK))
            self.pixels = r._keep(ctx.buffer(reserve=size))
            # Until its mipmaps are first made, a picture that is read through them reads as all zero.
            self.sampler = r._keep(ctx.sampler(filter=(gl.NEAREST, gl.NEAREST)))
        self.pixels.bind_to_storage_buffer(PACK_BINDING)
        ctx.memory_barrier()
        layers = (r.lit, r.depth), (r.normals,), (r.material,), (r.ambient, r.mirror_term, r.material)
        for kind, textures in enumerate(layers[:kinds]):
            for texture, unit_ in zip(textures, PACK_UNITS):
                texture.use(unit_)
                self.sampler.use(unit_)
            self.packer["kind"].value = kind
            self.packer.run(-(-r.width // 8), -(-r.height // 8))
        ctx.memory_barrier()
        for unit_ in PACK_UNITS:
            self.sampler.clear(unit_)
        spy, device = self.tracer.spy, self.tracer.device
        if self.hand is None:
            self.hand, why = interop.transport(spy, device, ctx)
            r._device["paths_handover"] = "shared memory" if why is None else f"copied: {why}"
        try:
            self.hand.fill(self.pixels, size)
        except interop.Unshared as exc:
            self.hand.close()
            self.hand = interop.Copied(spy, device)
            r._device["paths_handover"] = f"copied: {exc}"
            self.hand.fill(self.pixels, size)

    def _ready(self):
        if self.figured:
            self.figures.upload()
            self.tracer.borrow(**self.figures.structures())
            self.origin = self.figures.origin
        elif self.scene is not None:
            positions, colours, triangles, casting, self.origin = self.scene
            self.tracer.scene(positions, colours, triangles, casting)
            self.scene = None       # the card has it, and the rows are large
        self.tracer.target(*self.renderer._size)

    def _cloud(self, main):
        """What the clouds of a natural sky leave of the sun where the camera looks. Their shade changes over
        hundreds of metres, so one place stands for all that the picture does not show."""
        r = self.renderer
        if not (main[-1, 0] > 0 and main[18, 0] > 0 and "sunhere.frag" in r._parts):
            return 1.0
        if self.shade is None:
            eye, target = (np.asarray(point, float) for point in self.look)
            way = target - eye
            self.shade = self._shade_at(main, eye + way * min(1.0, AIM / max(float(np.linalg.norm(way)), 1e-9)))
        return self.shade

    def _shade_at(self, main, place):
        """What coreCloudShade says of a place, which the card is waited for."""
        r = self.renderer
        if self.probe is None:
            program = r._program("sunhere", "screen.vert", "sunhere.frag")
            r.vaos["sunhere"] = r._keep(r.ctx.vertex_array(program, []))
            dot = r._keep(r.ctx.texture((1, 1), 1, dtype="f4"))
            self.probe = r._keep(r.ctx.buffer(reserve=main.nbytes)), r._keep(r.ctx.framebuffer([dot]))
        view, target = self.probe
        view.write(main.tobytes())
        view.bind_to_uniform_block(0)       # a buffer of its own: the passes after this one still read theirs
        before = r.ctx.fbo
        target.use()
        r.programs["sunhere"]["place"].value = tuple(place)
        r.vaos["sunhere"].render(vertices=3)
        share = float(np.frombuffer(target.read(components=1, dtype="f4"), "f4")[0])
        before.use()
        r.view_buffer.bind_to_uniform_block(0)
        return share

    def _values(self, main, i, total):
        """The members of Params in rays.slang for one subframe."""
        from ..renderer import AT, _path_range
        rays, first = _path_range(self.total, total, i)
        day = np.clip((float(main[13, 2]) - .02) / .18, 0, 1), np.clip((float(main[13, 3]) - .18) / .94, 0, 1)
        night = 1 - np.prod([x * x * (3 - 2 * x) for x in day])     # as cityNight of core.glsl
        return dict(local=main[AT.camera:AT.inverse].T, back=main[AT.inverse:AT.eye].T, eye=main[AT.eye, :3],
                    shift=main[AT.origin, :3].astype(float) - self.origin, sun=main[13, :3],
                    power=float(main[13, 3]), light=main[14, :3], ambient=float(main[14, 3]), area=main[AT.area, :3],
                    radius=float(main[21, 3]), first=first, rays=rays, mirrored=min(rays, 16),
                    sunless=sunless(main, self.renderer._panels), horizon=main[15, :3], zenith=main[16, :3],
                    soft=float(np.radians(max(self.soft, .01))),
                    # The rows of a natural sky end the view: light off the ground, the sun, the dome.
                    natural=int(main[-1, 0] > 0), ground=main[-11, :3], beam=main[-7, :3], up=main[-6, :3],
                    night=float(night), snow=float(main[AT.sun + 1, 3]),
                    cloud=self._cloud(main), water=float(main[-12, 2]), seconds=float(main[16, 3]),
                    world=main[AT.origin, :3], level=self.level - float(main[AT.origin, 2]),
                    **bed(self.river, main[AT.origin, :3].astype(float)))

    def shadows(self, main, i, total):
        """With the surfaces of a subframe drawn once: leave at SHADE_UNIT the share of the sun or the round lamp
        that each dot sees, for them to be drawn again."""
        r = self.renderer
        self._ready()
        self._hand_over(2)          # depths and normals
        seen = self.tracer.shadows(self.hand, self._values(main, i, total))
        if self.picture is None:
            self.picture = r._keep(r.ctx.texture(r._size, 1, dtype="f4"))
            self.picture.filter = gl.NEAREST, gl.NEAREST
        self.picture.write(seen.tobytes())
        self.picture.use(SHADE_UNIT)

    def draw(self, main, i, total):
        """Write the occlusion, bounce and reflection textures of one subframe."""
        from ..renderer import AT
        r = self.renderer
        self._ready()
        self._hand_over()
        count = int(main[AT.room, 0])
        lamps = main[AT.lamps:AT.lamps + 4 * count].astype("f4").reshape(-1, 4, 4).copy()
        if count:
            lamps[:, :2, :3] = main[AT.ends:AT.ends + 2 * count, :3].reshape(-1, 2, 3)
            lamps = lamps[lamps[:, 2, :3].any(axis=1)]
        self.tracer.lamps(lamps.reshape(-1, 16))
        around, seen = self.tracer.walk(self.hand, self._values(main, i, total))
        r.occlusion.write((np.clip(around[..., 3].astype("f4"), 0, 1) * 255 + .5).astype("u1").tobytes())
        r.bounce.write(around.tobytes())
        r.reflections.write(seen.tobytes())
